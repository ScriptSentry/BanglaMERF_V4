"""Raw-modality encoders for BanglaMERF V4.

Training-compatible representations:
  text   -> BanglaBERT last_hidden_state [1, tokens, 768]
  audio  -> WavLM last_hidden_state [1, frames, 768]
  visual -> ResNet50 pooled frame features [frames, 2048]

Important:
- Text normalization and tokenization follow the T4 notebook.
- Audio is resampled to 16 kHz before WavLM.
- Visual inputs must be RetinaFace face crops, not arbitrary full video frames.
- The exact Phase 6.1 crop resize/normalization recipe must be checked against
  the original feature-extraction notebook before claiming numerical parity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

try:
    from normalizer import normalize as bangla_normalize
except ImportError:  # Give a clear setup error only when text encoding is used.
    bangla_normalize = None


DEFAULT_TEXT_CHECKPOINT = "artifacts/best_checkpoint"
DEFAULT_TEXT_BASE_MODEL = "csebuetnlp/banglabert"
DEFAULT_AUDIO_MODEL = "microsoft/wavlm-base-plus"
DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_MAX_TEXT_LENGTH = 128
DEFAULT_VISUAL_FRAMES = 5


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BanglaBERTTextEncoder:
    """Extract token-level hidden states from the fine-tuned T4 BanglaBERT."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_TEXT_CHECKPOINT,
        max_length: int = DEFAULT_MAX_TEXT_LENGTH,
        device: str | torch.device | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.device = _resolve_device(device)
        self.max_length = int(max_length)
        checkpoint_path = str(checkpoint_path)

        if Path(checkpoint_path).exists():
            model_source = checkpoint_path
        else:
            # Useful for an explicitly configured Hugging Face model ID.
            model_source = checkpoint_path
            if local_files_only:
                raise FileNotFoundError(
                    f"BanglaBERT checkpoint not found: {checkpoint_path}. "
                    "Place the fine-tuned T4 checkpoint in artifacts/best_checkpoint "
                    "or pass a valid model ID and set local_files_only=False."
                )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_source, local_files_only=local_files_only
        )
        # The checkpoint was fine-tuned as a sequence classifier. AutoModel
        # loads its encoder backbone; the task-specific classifier is unused.
        self.model = AutoModel.from_pretrained(
            model_source, local_files_only=local_files_only
        ).to(self.device)
        self.model.eval()

    @staticmethod
    def normalize_text(text: str) -> str:
        value = str(text).strip()
        if not value:
            raise ValueError("Transcript is empty.")
        if bangla_normalize is None:
            raise ImportError(
                "Install the BUET CSE NLP normalizer: "
                "pip install git+https://github.com/csebuetnlp/normalizer.git"
            )
        return bangla_normalize(value)

    @torch.inference_mode()
    def encode(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self.normalize_text(text)
        tokens = self.tokenizer(
            normalized,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(self.device)
        attention_mask = tokens["attention_mask"].to(self.device).bool()

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask.long(),
        )
        # Keep token-level states. Do not mean-pool here: V4 performs
        # cross-modal attention and learned pooling after projection.
        return outputs.last_hidden_state, attention_mask

    def encode_numpy(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        features, mask = self.encode(text)
        return (
            features.squeeze(0).cpu().numpy().astype(np.float32),
            mask.squeeze(0).cpu().numpy().astype(bool),
        )


class WavLMEncoder:
    """Extract frame-level WavLM Base Plus hidden states from one waveform."""

    def __init__(
        self,
        model_name: str = DEFAULT_AUDIO_MODEL,
        device: str | torch.device | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.device = _resolve_device(device)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModel.from_pretrained(
            model_name, local_files_only=local_files_only
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def encode(
        self,
        waveform: np.ndarray | torch.Tensor,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> torch.Tensor:
        """Return [1, audio_frames, 768] WavLM features.

        The caller must supply mono audio resampled to 16,000 Hz.
        """
        if int(sample_rate) != DEFAULT_SAMPLE_RATE:
            raise ValueError(
                f"WavLM expects {DEFAULT_SAMPLE_RATE} Hz audio; "
                f"received {sample_rate} Hz. Resample before calling encode()."
            )

        if isinstance(waveform, torch.Tensor):
            audio = waveform.detach().cpu().float().numpy()
        else:
            audio = np.asarray(waveform, dtype=np.float32)

        audio = np.squeeze(audio)
        if audio.ndim != 1:
            raise ValueError(
                "Expected mono waveform with shape [samples]; "
                f"received shape {audio.shape}."
            )
        if audio.size == 0:
            raise ValueError("Audio waveform is empty.")
        if not np.isfinite(audio).all():
            raise ValueError("Audio waveform contains NaN or infinite values.")

        inputs = self.feature_extractor(
            audio,
            sampling_rate=DEFAULT_SAMPLE_RATE,
            return_tensors="pt",
            padding=False,
        )
        input_values = inputs.input_values.to(self.device)
        outputs = self.model(input_values=input_values)
        return outputs.last_hidden_state

    def encode_numpy(
        self,
        waveform: np.ndarray | torch.Tensor,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> np.ndarray:
        return (
            self.encode(waveform, sample_rate)
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.float32)
        )


class ResNet50VisualEncoder(nn.Module):
    """Extract one 2048-D pooled feature vector per RetinaFace crop."""

    def __init__(
        self,
        pretrained: bool = True,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        try:
            from torchvision.models import ResNet50_Weights, resnet50
        except Exception as exc:
            raise ImportError(
                "A working torchvision installation is required for ResNet50."
            ) from exc

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.device = _resolve_device(device)
        self.to(self.device)
        self.eval()

        # Standard ImageNet inference transform. Confirm this against the
        # original Phase 6.1 feature-generation notebook before claiming
        # exact training/inference preprocessing parity.
        self.image_size = 224
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225], dtype=torch.float32
        ).view(1, 3, 1, 1)

    @staticmethod
    def _to_rgb_tensor(image: Image.Image | np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(image, Image.Image):
            image = image.convert("RGB")
            arr = np.asarray(image)
            tensor = torch.from_numpy(arr.copy())
        elif isinstance(image, np.ndarray):
            arr = image
            if arr.ndim != 3:
                raise ValueError(f"Expected HWC image, got {arr.shape}.")
            # Assume NumPy images are RGB unless explicitly converted by caller.
            tensor = torch.from_numpy(np.asarray(arr).copy())
        elif isinstance(image, torch.Tensor):
            tensor = image.detach().cpu()
        else:
            raise TypeError(f"Unsupported image type: {type(image)!r}")

        if tensor.ndim != 3:
            raise ValueError(f"Expected a 3-D image tensor, got {tuple(tensor.shape)}.")

        # Accept HWC (PIL/NumPy) and CHW tensors.
        if tensor.shape[-1] in (1, 3, 4):
            tensor = tensor[..., :3].permute(2, 0, 1)
        elif tensor.shape[0] in (1, 3, 4):
            tensor = tensor[:3]
        else:
            raise ValueError(f"Cannot infer image channel axis from {tuple(tensor.shape)}.")

        tensor = tensor.float()
        if tensor.max() > 1.0:
            tensor = tensor / 255.0
        if tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        return tensor.clamp(0.0, 1.0)

    def preprocess(self, images: Sequence[Image.Image | np.ndarray | torch.Tensor]) -> torch.Tensor:
        if not images:
            raise ValueError("At least one face crop is required.")
        batch = torch.stack([self._to_rgb_tensor(x) for x in images])
        batch = F.interpolate(
            batch,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        mean = self.mean.to(batch.device)
        std = self.std.to(batch.device)
        return (batch - mean) / std

    @torch.inference_mode()
    def encode(
        self,
        face_crops: Sequence[Image.Image | np.ndarray | torch.Tensor],
        batch_size: int = 16,
    ) -> torch.Tensor:
        """Return [number_of_crops, 2048] features in the supplied frame order."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if not face_crops:
            raise ValueError("No face crops supplied.")

        outputs = []
        for start in range(0, len(face_crops), batch_size):
            crop_batch = face_crops[start : start + batch_size]
            x = self.preprocess(crop_batch).to(self.device)
            outputs.append(self.backbone(x))
        return torch.cat(outputs, dim=0)

    def encode_five_frames(
        self,
        face_crops: Sequence[Image.Image | np.ndarray | torch.Tensor | None],
        batch_size: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode exactly five sampled frames; missing crops become masked zeros.

        A missing crop is represented by a zero feature and False mask, matching
        the V4 training notebook's missing-face policy.
        """
        if len(face_crops) != DEFAULT_VISUAL_FRAMES:
            raise ValueError(
                f"V4 expects {DEFAULT_VISUAL_FRAMES} sampled visual frames; "
                f"received {len(face_crops)}."
            )

        valid_indices = [i for i, crop in enumerate(face_crops) if crop is not None]
        features = torch.zeros(
            DEFAULT_VISUAL_FRAMES, 2048, dtype=torch.float32, device=self.device
        )
        mask = torch.zeros(DEFAULT_VISUAL_FRAMES, dtype=torch.bool, device=self.device)

        if valid_indices:
            valid_crops = [face_crops[i] for i in valid_indices]
            valid_features = self.encode(valid_crops, batch_size=batch_size)
            features[valid_indices] = valid_features
            mask[valid_indices] = True

        if not mask.any():
            raise ValueError(
                "No face was detected in any sampled frame. "
                "V4 training clips were required to have at least one valid face frame."
            )
        return features, mask


__all__ = [
    "BanglaBERTTextEncoder",
    "WavLMEncoder",
    "ResNet50VisualEncoder",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_MAX_TEXT_LENGTH",
    "DEFAULT_VISUAL_FRAMES",
]
