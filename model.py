"""V4 AVaTER-inspired cross-modal attention classifier.

This module reproduces the Phase 6.2 V4 classifier used to train
artifacts/phase6_v4_cross_modal_attention_best.pt.

Expected batch keys:
    text:       [B, T, 768]
    audio:      [B, A, 768]
    visual:     [B, V, 2048]
    text_mask:  [B, T] bool
    audio_mask: [B, A] bool
    visual_mask:[B, V] bool

The production checkpoint uses learned attention pooling, no modality gate,
and zero modality dropout (A1_learned_pool_only).
"""

import math

import torch
import torch.nn as nn


LABELS = ["anger", "fear", "joy", "sadness"]


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        pos = torch.arange(
            length, device=x.device, dtype=torch.float32
        ).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, self.dim, 2, device=x.device, dtype=torch.float32)
            * (-math.log(10000.0) / self.dim)
        )
        pe = torch.zeros(length, self.dim, device=x.device)
        pe[:, 0::2] = torch.sin(pos * div)
        if self.dim % 2 == 0:
            pe[:, 1::2] = torch.cos(pos * div)
        else:
            pe[:, 1::2] = torch.cos(
                pos * div[: pe[:, 1::2].shape[1]]
            )
        return x + pe.unsqueeze(0).to(x.dtype)


class DirectionalCrossAttention(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 4, dropout: float = 0.35):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        qmask: torch.Tensor,
        kmask: torch.Tensor,
    ) -> torch.Tensor:
        y, _ = self.attn(
            q, kv, kv, key_padding_mask=~kmask, need_weights=False
        )
        x = self.norm1(q + self.drop(y))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x * qmask.unsqueeze(-1).to(x.dtype)


class LearnedAttentionPooling(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.35):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(x).squeeze(-1).masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1) * mask.to(x.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(1) / weights.sum(1).clamp_min(1.0)


class AVaTERV4Classifier(nn.Module):
    """Six-direction cross-modal attention classifier from the V4 notebook."""

    def __init__(
        self,
        text_dim: int = 768,
        audio_dim: int = 768,
        visual_dim: int = 2048,
        hidden: int = 256,
        heads: int = 4,
        dropout: float = 0.35,
        pooling: str = "mean",
        use_gate: bool = False,
        modality_dropout: float = 0.0,
    ):
        super().__init__()
        if pooling not in {"mean", "learned"}:
            raise ValueError("pooling must be either 'mean' or 'learned'")

        self.pooling = pooling
        self.use_gate = use_gate
        self.modality_dropout = modality_dropout

        self.tp = nn.Sequential(
            nn.Linear(text_dim, hidden), nn.LayerNorm(hidden)
        )
        self.ap = nn.Sequential(
            nn.Linear(audio_dim, hidden), nn.LayerNorm(hidden)
        )
        self.vp = nn.Sequential(
            nn.Linear(visual_dim, hidden), nn.LayerNorm(hidden)
        )

        self.tpos, self.apos, self.vpos = (
            SinusoidalPositionEncoding(hidden) for _ in range(3)
        )

        self.ta = DirectionalCrossAttention(hidden, heads, dropout)
        self.at = DirectionalCrossAttention(hidden, heads, dropout)
        self.tv = DirectionalCrossAttention(hidden, heads, dropout)
        self.vt = DirectionalCrossAttention(hidden, heads, dropout)
        self.av = DirectionalCrossAttention(hidden, heads, dropout)
        self.va = DirectionalCrossAttention(hidden, heads, dropout)

        if pooling == "learned":
            for name in ["ta", "at", "tv", "vt", "av", "va"]:
                setattr(
                    self,
                    "pool_" + name,
                    LearnedAttentionPooling(hidden, dropout),
                )

        if use_gate:
            self.gate = nn.Sequential(
                nn.Linear(hidden * 3, hidden),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 3),
            )

        self.classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 4),
        )

    def pool(
        self, x: torch.Tensor, mask: torch.Tensor, name: str
    ) -> torch.Tensor:
        if self.pooling == "learned":
            return getattr(self, "pool_" + name)(x, mask)
        return masked_mean(x, mask)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        t = self.tpos(self.tp(batch["text"]))
        a = self.apos(self.ap(batch["audio"]))
        v = self.vpos(self.vp(batch["visual"]))

        tm = batch["text_mask"].bool()
        am = batch["audio_mask"].bool()
        vm = batch["visual_mask"].bool()

        # Each direction's query stream defines its receiving modality.
        ta = self.ta(a, t, am, tm)
        va = self.va(a, v, am, vm)
        at = self.at(t, a, tm, am)
        vt = self.vt(t, v, tm, vm)
        tv = self.tv(v, t, vm, tm)
        av = self.av(v, a, vm, am)

        audio = 0.5 * (
            self.pool(ta, am, "ta") + self.pool(va, am, "va")
        )
        text = 0.5 * (
            self.pool(at, tm, "at") + self.pool(vt, tm, "vt")
        )
        visual = 0.5 * (
            self.pool(tv, vm, "tv") + self.pool(av, vm, "av")
        )

        modalities = torch.stack([text, audio, visual], dim=1)

        # Drop pooled modalities, not sequence masks, to avoid all-masked attention.
        if self.training and self.modality_dropout > 0:
            keep = (
                torch.rand(
                    modalities.size(0), 3, 1, device=modalities.device
                )
                >= self.modality_dropout
            )
            none = ~keep.squeeze(-1).any(1)
            if none.any():
                rows = torch.where(none)[0]
                cols = torch.randint(
                    0, 3, (len(rows),), device=modalities.device
                )
                keep[rows, cols, 0] = True
            modalities = modalities * keep.to(modalities.dtype) * (
                3.0 / keep.sum(1, keepdim=True).to(modalities.dtype)
            )

        if self.use_gate:
            weights = torch.softmax(
                self.gate(modalities.flatten(1)), dim=1
            ).unsqueeze(-1)
            modalities = modalities * weights

        return self.classifier(modalities.flatten(1))


def build_v4_model(checkpoint: dict) -> AVaTERV4Classifier:
    """Construct the model using the configuration saved in a V4 checkpoint."""
    config = checkpoint.get("config", {})
    return AVaTERV4Classifier(
        hidden=int(checkpoint.get("hidden_dim", 256)),
        heads=int(checkpoint.get("num_heads", 4)),
        dropout=float(checkpoint.get("base_dropout", 0.35)),
        pooling=checkpoint.get("pooling", config.get("pooling", "learned")),
        use_gate=bool(
            checkpoint.get("modality_gating", config.get("use_gate", False))
        ),
        modality_dropout=float(
            checkpoint.get(
                "modality_dropout", config.get("modality_dropout", 0.0)
            )
        ),
    )


__all__ = [
    "LABELS",
    "AVaTERV4Classifier",
    "build_v4_model",
    "SinusoidalPositionEncoding",
    "DirectionalCrossAttention",
    "LearnedAttentionPooling",
    "masked_mean",
]
