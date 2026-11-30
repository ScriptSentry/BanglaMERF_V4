"""Checkpoint-compatible AVaTER V4 cross-modal attention classifier.

Architecture and registered parameter names follow Cell 10 of the Phase 6.2
training notebook. The supplied checkpoint selects A1_learned_pool_only.
Masks use True for valid positions and False for padding/missing positions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

LABELS = ["anger", "fear", "joy", "sadness"]
_REQUIRED_KEYS = ("text", "audio", "visual", "text_mask", "audio_mask", "visual_mask")


def _check_dropout(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]; got {value}.")
    return value


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer.")
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.size(-1) != self.dim:
            raise ValueError(
                f"Expected [B, L, {self.dim}], got {tuple(x.shape)}."
            )
        length = x.size(1)
        pos = torch.arange(length, device=x.device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, self.dim, 2, device=x.device, dtype=torch.float32)
            * (-math.log(10000.0) / self.dim)
        )
        pe = torch.zeros(length, self.dim, device=x.device)
        pe[:, 0::2] = torch.sin(pos * div)
        if self.dim % 2 == 0:
            pe[:, 1::2] = torch.cos(pos * div)
        else:
            pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        return x + pe.unsqueeze(0).to(dtype=x.dtype)


class DirectionalCrossAttention(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 4, dropout: float = 0.35):
        super().__init__()
        if dim <= 0 or heads <= 0 or dim % heads:
            raise ValueError("dim must be positive and divisible by heads.")
        dropout = _check_dropout("dropout", dropout)
        # Keep registered module names/shapes identical to the trained checkpoint.
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, qmask, kmask):
        if q.ndim != 3 or kv.ndim != 3:
            raise ValueError("q and kv must have shape [B, L, D].")
        if q.size(0) != kv.size(0) or q.size(-1) != kv.size(-1):
            raise ValueError("q and kv must have matching batch and feature dimensions.")
        if q.size(1) == 0 or kv.size(1) == 0:
            raise ValueError("Attention sequence lengths must be non-zero.")
        if q.device != kv.device:
            raise ValueError("q and kv must be on the same device.")

        qmask = qmask.to(device=q.device, dtype=torch.bool)
        kmask = kmask.to(device=kv.device, dtype=torch.bool)
        if tuple(qmask.shape) != tuple(q.shape[:2]):
            raise ValueError(f"qmask must have shape {tuple(q.shape[:2])}.")
        if tuple(kmask.shape) != tuple(kv.shape[:2]):
            raise ValueError(f"kmask must have shape {tuple(kv.shape[:2])}.")

        q_clean = torch.where(qmask.unsqueeze(-1), q, torch.zeros_like(q))
        kv_clean = torch.where(kmask.unsqueeze(-1), kv, torch.zeros_like(kv))
        has_kv = kmask.any(dim=1)
        safe_mask, safe_kv = kmask.clone(), kv_clean.clone()
        empty = ~has_kv
        if empty.any():
            # MultiheadAttention produces NaNs for rows with every key masked.
            safe_mask[empty, 0] = True
            safe_kv[empty, 0, :] = 0

        y, _ = self.attn(
            q_clean, safe_kv, safe_kv,
            key_padding_mask=~safe_mask, need_weights=False,
        )
        # The zero sentinel is numerical protection, not a feature.
        y = y * has_kv[:, None, None].to(dtype=y.dtype)
        x = self.norm1(q_clean + self.drop(y))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x * qmask.unsqueeze(-1).to(dtype=x.dtype)


class LearnedAttentionPooling(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.35):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive.")
        dropout = _check_dropout("dropout", dropout)
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.size(1) == 0:
            raise ValueError("Pooling expects [B, nonzero_sequence, D].")
        mask = mask.to(device=x.device, dtype=torch.bool)
        if tuple(mask.shape) != tuple(x.shape[:2]):
            raise ValueError(f"mask must have shape {tuple(x.shape[:2])}.")
        clean_x = torch.where(mask.unsqueeze(-1), x, torch.zeros_like(x))
        scores = self.score(clean_x).squeeze(-1).masked_fill(~mask, -torch.inf)
        has_valid = mask.any(dim=1, keepdim=True)
        scores = torch.where(has_valid, scores, torch.zeros_like(scores))
        weights = torch.softmax(scores, dim=1) * mask.to(dtype=x.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.sum(clean_x * weights.unsqueeze(-1), dim=1)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3 or x.size(1) == 0:
        raise ValueError("masked_mean expects [B, nonzero_sequence, D].")
    mask = mask.to(device=x.device, dtype=torch.bool)
    if tuple(mask.shape) != tuple(x.shape[:2]):
        raise ValueError(f"mask must have shape {tuple(x.shape[:2])}.")
    clean_x = torch.where(mask.unsqueeze(-1), x, torch.zeros_like(x))
    weights = mask.unsqueeze(-1).to(dtype=x.dtype)
    return clean_x.sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class AVaTERV4Classifier(nn.Module):
    def __init__(
        self, text_dim: int = 768, audio_dim: int = 768, visual_dim: int = 2048,
        hidden: int = 256, heads: int = 4, dropout: float = 0.35,
        pooling: str = "mean", use_gate: bool = False, modality_dropout: float = 0.0,
    ):
        super().__init__()
        if pooling not in {"mean", "learned"}:
            raise ValueError("pooling must be 'mean' or 'learned'.")
        for name, value in (("text_dim", text_dim), ("audio_dim", audio_dim),
                            ("visual_dim", visual_dim), ("hidden", hidden), ("heads", heads)):
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads.")
        dropout = _check_dropout("dropout", dropout)
        modality_dropout = _check_dropout("modality_dropout", modality_dropout)
        if not isinstance(use_gate, bool):
            raise TypeError("use_gate must be bool.")

        self.pooling = pooling
        self.use_gate = use_gate
        self.modality_dropout = modality_dropout

        # Registered names and parameter shapes intentionally match notebook Cell 10.
        self.tp = nn.Sequential(nn.Linear(text_dim, hidden), nn.LayerNorm(hidden))
        self.ap = nn.Sequential(nn.Linear(audio_dim, hidden), nn.LayerNorm(hidden))
        self.vp = nn.Sequential(nn.Linear(visual_dim, hidden), nn.LayerNorm(hidden))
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
            for name in ("ta", "at", "tv", "vt", "av", "va"):
                setattr(self, "pool_" + name, LearnedAttentionPooling(hidden, dropout))
        if use_gate:
            self.gate = nn.Sequential(
                nn.Linear(hidden * 3, hidden), nn.Tanh(), nn.Dropout(dropout),
                nn.Linear(hidden, 3),
            )
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 4),
        )

    def _validate_batch(self, batch: Mapping[str, Any]) -> None:
        if not isinstance(batch, Mapping):
            raise TypeError("batch must be a mapping of feature and mask tensors.")
        missing = [key for key in _REQUIRED_KEYS if key not in batch]
        if missing:
            raise KeyError(f"Missing required batch keys: {missing}.")
        dimensions = {
            "text": self.tp[0].in_features,
            "audio": self.ap[0].in_features,
            "visual": self.vp[0].in_features,
        }
        batch_size, device = None, None
        for modality, feature_dim in dimensions.items():
            x, mask = batch[modality], batch[f"{modality}_mask"]
            if not isinstance(x, torch.Tensor) or not isinstance(mask, torch.Tensor):
                raise TypeError(f"{modality} and its mask must be tensors.")
            if x.ndim != 3 or x.size(1) == 0 or x.size(2) != feature_dim:
                raise ValueError(
                    f"{modality} must be [B, nonzero_L, {feature_dim}], got {tuple(x.shape)}."
                )
            if not x.is_floating_point():
                raise TypeError(f"{modality} features must be floating-point tensors.")
            if tuple(mask.shape) != tuple(x.shape[:2]):
                raise ValueError(
                    f"{modality}_mask must have shape {tuple(x.shape[:2])}."
                )
            if x.size(0) == 0:
                raise ValueError("Batch size must be non-zero.")
            if batch_size is None:
                batch_size, device = x.size(0), x.device
            elif x.size(0) != batch_size or x.device != device:
                raise ValueError("All modalities must share batch size and device.")
            if mask.device != x.device:
                raise ValueError(f"{modality} and its mask must share a device.")

    def pool(self, x: torch.Tensor, mask: torch.Tensor, name: str) -> torch.Tensor:
        if self.pooling == "learned":
            return getattr(self, "pool_" + name)(x, mask)
        return masked_mean(x, mask)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        self._validate_batch(batch)
        tm, am, vm = (
            batch["text_mask"].bool(), batch["audio_mask"].bool(),
            batch["visual_mask"].bool(),
        )
        # Clean padded feature values; valid values retain the notebook computation.
        tx = torch.where(tm.unsqueeze(-1), batch["text"], torch.zeros_like(batch["text"]))
        ax = torch.where(am.unsqueeze(-1), batch["audio"], torch.zeros_like(batch["audio"]))
        vx = torch.where(vm.unsqueeze(-1), batch["visual"], torch.zeros_like(batch["visual"]))
        t, a, v = self.tpos(self.tp(tx)), self.apos(self.ap(ax)), self.vpos(self.vp(vx))

        # Directional query streams are the receiving modalities.
        ta = self.ta(a, t, am, tm)
        va = self.va(a, v, am, vm)
        at = self.at(t, a, tm, am)
        vt = self.vt(t, v, tm, vm)
        tv = self.tv(v, t, vm, tm)
        av = self.av(v, a, vm, am)

        audio = 0.5 * (self.pool(ta, am, "ta") + self.pool(va, am, "va"))
        text = 0.5 * (self.pool(at, tm, "at") + self.pool(vt, tm, "vt"))
        visual = 0.5 * (self.pool(tv, vm, "tv") + self.pool(av, vm, "av"))
        modalities = torch.stack([text, audio, visual], dim=1)

        if self.training and self.modality_dropout > 0.0:
            keep = torch.rand(
                modalities.size(0), 3, 1, device=modalities.device
            ) >= self.modality_dropout
            none = ~keep.squeeze(-1).any(dim=1)
            if none.any():
                rows = torch.where(none)[0]
                cols = torch.randint(0, 3, (len(rows),), device=modalities.device)
                keep[rows, cols, 0] = True
            modalities = modalities * keep.to(modalities.dtype) * (
                3.0 / keep.sum(dim=1, keepdim=True).to(modalities.dtype)
            )
        if self.use_gate:
            weights = torch.softmax(self.gate(modalities.flatten(1)), dim=1).unsqueeze(-1)
            modalities = modalities * weights
        return self.classifier(modalities.flatten(1))


def build_v4_model(checkpoint: Mapping[str, Any]) -> AVaTERV4Classifier:
    """Build the model from checkpoint metadata and infer feature dimensions."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a mapping.")
    config = checkpoint.get("config", {})
    if not isinstance(config, Mapping):
        raise TypeError("checkpoint config must be a mapping.")

    state = checkpoint.get("model_state_dict")
    dims = {}
    if state is not None:
        if not isinstance(state, Mapping):
            raise TypeError("model_state_dict must be a mapping.")
        for name, key in (("text_dim", "tp.0.weight"),
                          ("audio_dim", "ap.0.weight"),
                          ("visual_dim", "vp.0.weight")):
            weight = state.get(key)
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                raise ValueError(f"Missing or invalid checkpoint tensor {key!r}.")
            dims[name] = int(weight.shape[1])
        hidden = int(state["tp.0.weight"].shape[0])
        if any(int(state[k].shape[0]) != hidden for k in
               ("ap.0.weight", "vp.0.weight")):
            raise ValueError("Checkpoint modality projections have inconsistent hidden sizes.")
        if "hidden_dim" in checkpoint and int(checkpoint["hidden_dim"]) != hidden:
            raise ValueError("hidden_dim metadata conflicts with checkpoint weights.")
    else:
        hidden = int(checkpoint.get("hidden_dim", 256))

    def metadata(top_key, config_key, default):
        if top_key in checkpoint:
            value = checkpoint[top_key]
            if config_key in config and config[config_key] != value:
                raise ValueError(f"Conflicting checkpoint metadata: {top_key}/{config_key}.")
            return value
        return config.get(config_key, default)

    pooling = metadata("pooling", "pooling", "learned")
    use_gate = metadata("modality_gating", "use_gate", False)
    modality_dropout = metadata("modality_dropout", "modality_dropout", 0.0)
    labels = checkpoint.get("labels")
    if labels is not None and list(labels) != LABELS:
        raise ValueError(f"Checkpoint labels must be ordered as {LABELS}; got {list(labels)}.")
    if not isinstance(use_gate, bool):
        raise TypeError("Checkpoint gating metadata must be bool.")

    return AVaTERV4Classifier(
        text_dim=dims.get("text_dim", 768),
        audio_dim=dims.get("audio_dim", 768),
        visual_dim=dims.get("visual_dim", 2048),
        hidden=hidden,
        heads=int(checkpoint.get("num_heads", 4)),
        dropout=float(checkpoint.get("base_dropout", 0.35)),
        pooling=str(pooling),
        use_gate=use_gate,
        modality_dropout=float(modality_dropout),
    )


__all__ = [
    "LABELS", "AVaTERV4Classifier", "build_v4_model",
    "SinusoidalPositionEncoding", "DirectionalCrossAttention",
    "LearnedAttentionPooling", "masked_mean",
]
