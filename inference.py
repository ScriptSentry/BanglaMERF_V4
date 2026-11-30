"""End-to-end V4 inference pipeline.

Loads the trained fusion checkpoint and modality scalers, extracts token/frame
representations from a transcript and video, normalizes valid feature positions,
and returns four-class probabilities.

IMPORTANT RESEARCH REPRODUCIBILITY NOTE:
The V4 notebook confirms the feature dimensions and scaler protocol. Exact
numerical parity of the raw-media encoders still requires comparison with the
Phase 6.1 feature-generation notebook, especially ResNet50 crop resize and
normalization. Do not describe this pipeline as fully training-identical until
that audit passes. Only load checkpoint files from trusted sources.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from encoders import (
    BanglaBERTTextEncoder,
    ResNet50VisualEncoder,
    WavLMEncoder,
)
from model import LABELS, build_v4_model
from preprocessing import (
    extract_audio_from_video,
    extract_five_face_crops,
    load_audio_mono,
)


DEFAULT_CHECKPOINT = Path("artifacts/phase6_v4_cross_modal_attention_best.pt")
DEFAULT_SCALER = Path("artifacts/phase6_v4_feature_scalers.npz")
DEFAULT_TEXT_CHECKPOINT = Path("artifacts/best_checkpoint")


class BanglaMERFInference:
    """Reusable V4 inference service for one transcript/video pair."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        scaler_path: str | Path = DEFAULT_SCALER,
        text_checkpoint_path: str | Path = DEFAULT_TEXT_CHECKPOINT,
        device: str | torch.device | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.checkpoint_path = Path(checkpoint_path)
        self.scaler_path = Path(scaler_path)

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"V4 fusion checkpoint not found: {self.checkpoint_path}. "
                "Place phase6_v4_cross_modal_attention_best.pt in artifacts/."
            )
        if not self.scaler_path.is_file():
            raise FileNotFoundError(
                f"V4 feature scalers not found: {self.scaler_path}. "
                "Place phase6_v4_feature_scalers.npz in artifacts/."
            )

        # This checkpoint is a trusted project artifact containing the
        # model_state_dict plus small metadata fields.
        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )
        except TypeError:  # Compatibility with older PyTorch releases.
            checkpoint = torch.load(
                self.checkpoint_path, map_location=self.device
            )

        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain model_state_dict.")

        checkpoint_labels = checkpoint.get("labels", LABELS)
        if list(checkpoint_labels) != list(LABELS):
            raise ValueError(
                f"Checkpoint label order {checkpoint_labels} does not match "
                f"the inference label order {LABELS}."
            )

        self.model = build_v4_model(checkpoint).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()

        self.scalers = self._load_scalers(self.scaler_path)

        self.text_encoder = BanglaBERTTextEncoder(
            checkpoint_path=text_checkpoint_path,
            max_length=128,
            device=self.device,
            local_files_only=local_files_only,
        )
        self.audio_encoder = WavLMEncoder(
            model_name="microsoft/wavlm-base-plus",
            device=self.device,
            local_files_only=local_files_only,
        )
        self.visual_encoder = ResNet50VisualEncoder(
            pretrained=True,
            device=self.device,
        )

    @staticmethod
    def _load_scalers(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        required = {
            "text_mean", "text_scale",
            "audio_mean", "audio_scale",
            "visual_mean", "visual_scale",
        }
        with np.load(path, allow_pickle=False) as data:
            missing = required.difference(data.files)
            if missing:
                raise ValueError(
                    f"Scaler archive is missing arrays: {sorted(missing)}"
                )
            scalers = {
                name: (
                    np.asarray(data[f"{name}_mean"], dtype=np.float32),
                    np.asarray(data[f"{name}_scale"], dtype=np.float32),
                )
                for name in ("text", "audio", "visual")
            }

        expected_dims = {"text": 768, "audio": 768, "visual": 2048}
        for name, (mean, scale) in scalers.items():
            dim = expected_dims[name]
            if mean.shape != (dim,) or scale.shape != (dim,):
                raise ValueError(
                    f"{name} scaler shape mismatch: mean={mean.shape}, "
                    f"scale={scale.shape}; expected ({dim},)."
                )
            if not np.isfinite(mean).all() or not np.isfinite(scale).all():
                raise ValueError(f"{name} scaler contains non-finite values.")
            if np.any(scale <= 0):
                raise ValueError(f"{name} scaler has non-positive scale values.")
        return scalers

    def _scale_valid(
        self,
        features: np.ndarray,
        mask: np.ndarray,
        modality: str,
    ) -> np.ndarray:
        """Apply the saved StandardScaler only to valid sequence positions."""
        x = np.asarray(features, dtype=np.float32)
        valid = np.asarray(mask, dtype=bool)
        if x.ndim != 2 or valid.shape != (x.shape[0],):
            raise ValueError(
                f"Invalid {modality} feature/mask shapes: {x.shape}, {valid.shape}"
            )
        if not valid.any():
            raise ValueError(f"{modality} has no valid sequence positions.")
        mean, scale = self.scalers[modality]
        if x.shape[1] != mean.shape[0]:
            raise ValueError(
                f"{modality} feature dimension {x.shape[1]} != "
                f"scaler dimension {mean.shape[0]}."
            )
        output = np.zeros_like(x, dtype=np.float32)
        output[valid] = (x[valid] - mean) / scale
        if not np.isfinite(output).all():
            raise ValueError(f"{modality} features became non-finite after scaling.")
        return output

    @torch.inference_mode()
    def predict_features(
        self,
        text_features: np.ndarray,
        text_mask: np.ndarray,
        audio_features: np.ndarray,
        visual_features: np.ndarray,
        visual_mask: np.ndarray,
    ) -> dict[str, Any]:
        """Predict from already-extracted raw feature sequences.

        Expected shapes:
          text_features:   [tokens, 768]
          audio_features:  [audio_frames, 768]
          visual_features: [5, 2048]
          masks:            [tokens], [5]
        """
        text_mask = np.asarray(text_mask, dtype=bool)
        visual_mask = np.asarray(visual_mask, dtype=bool)
        audio_mask = np.ones(len(audio_features), dtype=bool)

        if text_features.shape != (128, 768):
            raise ValueError(
                f"Expected text features [128, 768], got {text_features.shape}."
            )
        if text_mask.shape != (128,) or not text_mask.any():
            raise ValueError("Text mask must have 128 positions and valid tokens.")
        if audio_features.ndim != 2 or audio_features.shape[1] != 768:
            raise ValueError(
                f"Expected audio features [frames, 768], got {audio_features.shape}."
            )
        if len(audio_features) == 0:
            raise ValueError("WavLM returned an empty audio sequence.")
        if visual_features.shape != (5, 2048):
            raise ValueError(
                f"Expected visual features [5, 2048], got {visual_features.shape}."
            )
        if visual_mask.shape != (5,):
            raise ValueError("Visual mask must contain exactly five values.")
        if not visual_mask.any():
            raise ValueError(
                "No valid face crop was detected in the five sampled frames. "
                "The trained V4 model requires at least one valid visual frame."
            )

        text_scaled = self._scale_valid(text_features, text_mask, "text")
        audio_scaled = self._scale_valid(audio_features, audio_mask, "audio")
        visual_scaled = self._scale_valid(
            visual_features, visual_mask, "visual"
        )

        batch = {
            "text": torch.from_numpy(text_scaled).unsqueeze(0).to(self.device),
            "text_mask": torch.from_numpy(text_mask).unsqueeze(0).to(self.device),
            "audio": torch.from_numpy(audio_scaled).unsqueeze(0).to(self.device),
            "audio_mask": torch.from_numpy(audio_mask).unsqueeze(0).to(self.device),
            "visual": torch.from_numpy(visual_scaled).unsqueeze(0).to(self.device),
            "visual_mask": torch.from_numpy(visual_mask).unsqueeze(0).to(self.device),
        }

        logits = self.model(batch)
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        predicted_index = int(np.argmax(probabilities))

        return {
            "predicted_emotion": LABELS[predicted_index],
            "confidence": float(probabilities[predicted_index]),
            "probabilities": {
                label: float(probabilities[i])
                for i, label in enumerate(LABELS)
            },
        }

    @torch.inference_mode()
    def predict_video(
        self,
        video_path: str | Path,
        transcript: str,
    ) -> dict[str, Any]:
        """Run complete inference from a video file and its transcript."""
        video_path = Path(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if not isinstance(transcript, str) or not transcript.strip():
            raise ValueError("A non-empty transcript is required.")

        text_x, text_mask = self.text_encoder.encode_numpy(transcript)

        # Use a temporary WAV and always clean it up after WavLM extraction.
        audio_path = extract_audio_from_video(video_path)
        try:
            waveform, sample_rate = load_audio_mono(audio_path, 16_000)
            audio_x = self.audio_encoder.encode_numpy(waveform, sample_rate)
        finally:
            audio_path.unlink(missing_ok=True)

        face_crops, face_metadata = extract_five_face_crops(video_path)
        # RetinaFace crops are returned in OpenCV BGR order; the visual
        # encoder's NumPy convention is RGB, so convert explicitly.
        rgb_crops = [
            None if crop is None else crop[:, :, ::-1].copy()
            for crop in face_crops
        ]
        visual_x_tensor, visual_mask_tensor = (
            self.visual_encoder.encode_five_frames(rgb_crops)
        )
        visual_x = visual_x_tensor.detach().cpu().numpy().astype(np.float32)
        visual_mask = visual_mask_tensor.detach().cpu().numpy().astype(bool)

        result = self.predict_features(
            text_features=text_x,
            text_mask=text_mask,
            audio_features=audio_x,
            visual_features=visual_x,
            visual_mask=visual_mask,
        )
        result["visual_audit"] = {
            "sampled_frames": len(face_metadata),
            "valid_face_frames": int(visual_mask.sum()),
            "face_detection": face_metadata,
        }
        result["model"] = "BanglaMERF V4"
        result["disclaimer"] = (
            "Research prototype output; not a clinical or psychological assessment."
        )
        return result


__all__ = ["BanglaMERFInference", "DEFAULT_CHECKPOINT", "DEFAULT_SCALER"]
