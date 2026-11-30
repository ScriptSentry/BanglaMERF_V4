"""End-to-end inference pipeline for the trained BanglaMERF V4 model.

The pipeline:
1. Encodes the supplied transcript as 128 BanglaBERT token states.
2. Extracts mono 16 kHz audio and WavLM temporal states from the uploaded video.
3. Samples five frames and extracts RetinaFace/ResNet50 face representations.
4. Applies the saved Phase 6.2 StandardScaler parameters to valid positions.
5. Runs the trained V4 fusion model and returns four-class probabilities.

The fusion architecture, label order, feature dimensions, and final scaler-fit
protocol are checked against the Phase 6.2 training notebook. Raw media inference
still depends on the supplied pretrained encoder checkpoints and installed
runtime dependencies. Only load model checkpoints from trusted sources.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import gc
import logging
import time

import numpy as np
import torch
from PIL import Image

from encoders import (
    BanglaBERTTextEncoder,
    ResNet50VisualEncoder,
    WavLMEncoder,
)
from model import LABELS, build_v4_model
from preprocessing import (
    extract_audio_from_video,
    sample_video_frames,
    detect_largest_retinaface_crop,
    load_audio_mono,
)


DEFAULT_CHECKPOINT = Path("artifacts/phase6_v4_cross_modal_attention_best.pt")
DEFAULT_SCALER = Path("artifacts/phase6_v4_feature_scalers.npz")
DEFAULT_TEXT_CHECKPOINT = Path("artifacts/best_checkpoint")
LOGGER = logging.getLogger(__name__)
PREVIEW_FRAME_MAX_SIZE = (640, 640)
PREVIEW_FACE_MAX_SIZE = (320, 320)


def _current_rss_mb() -> float | None:
    """Return current resident memory in MiB on Linux, if available."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _preview_rgb(image_bgr: np.ndarray, max_size: tuple[int, int]) -> np.ndarray:
    """Create a small RGB preview without changing the model's input image."""
    preview = Image.fromarray(np.ascontiguousarray(image_bgr[:, :, ::-1]))
    preview.thumbnail(max_size, Image.Resampling.LANCZOS)
    return np.asarray(preview).copy()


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

        if "labels" not in checkpoint:
            raise ValueError("Checkpoint is missing its training label order.")
        checkpoint_labels = checkpoint["labels"]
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
        # Normalize input containers and dtypes before validating shapes.
        text_features = np.asarray(text_features, dtype=np.float32)
        audio_features = np.asarray(audio_features, dtype=np.float32)
        visual_features = np.asarray(visual_features, dtype=np.float32)
        text_mask = np.asarray(text_mask, dtype=bool)
        visual_mask = np.asarray(visual_mask, dtype=bool)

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
        if not (
            np.isfinite(text_features).all()
            and np.isfinite(audio_features).all()
            and np.isfinite(visual_features).all()
        ):
            raise ValueError("Input modality features contain NaN or infinite values.")

        # A single clip has no batch padding in the Phase 6.2 inference
        # equivalent, so every WavLM frame returned for this clip is valid.
        audio_mask = np.ones(len(audio_features), dtype=bool)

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
        if logits.ndim != 2 or tuple(logits.shape) != (1, len(LABELS)):
            raise RuntimeError(
                f"V4 model returned unexpected logits shape: {tuple(logits.shape)}."
            )
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        if not np.isfinite(probabilities).all():
            raise RuntimeError("V4 model produced non-finite class probabilities.")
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
        """Run complete inference and return compact, display-ready previews."""
        started = time.perf_counter()
        rss_before = _current_rss_mb()
        video_path = Path(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if not isinstance(transcript, str) or not transcript.strip():
            raise ValueError(
                "A non-empty transcript is required. The V4 application "
                "expects the transcript as user-provided text."
            )

        stage_started = time.perf_counter()
        text_x, text_mask = self.text_encoder.encode_numpy(transcript)
        LOGGER.info(
            "Text encoding completed in %.2fs; RSS=%s MiB",
            time.perf_counter() - stage_started, _current_rss_mb(),
        )

        # Use a temporary WAV and always clean it up after WavLM extraction.
        stage_started = time.perf_counter()
        audio_path = extract_audio_from_video(video_path)
        try:
            waveform, sample_rate = load_audio_mono(audio_path, 16_000)
            audio_x = self.audio_encoder.encode_numpy(waveform, sample_rate)
        finally:
            audio_path.unlink(missing_ok=True)
            if "waveform" in locals():
                del waveform
        LOGGER.info(
            "Audio extraction and encoding completed in %.2fs; RSS=%s MiB",
            time.perf_counter() - stage_started, _current_rss_mb(),
        )

        # Decode the five protocol frames once and run RetinaFace on those exact frames.
        stage_started = time.perf_counter()
        frame_records = sample_video_frames(video_path)
        LOGGER.info("Five video frames sampled; RSS=%s MiB", _current_rss_mb())
        face_crops: list[np.ndarray | None] = []
        face_metadata = []
        for record in frame_records:
            crop, face_info = detect_largest_retinaface_crop(record["frame_bgr"])
            face_crops.append(crop)
            face_metadata.append({
                "sample_no": record["sample_no"],
                "sampling_fraction": record["sampling_fraction"],
                "frame_index": record["frame_index"],
                "timestamp_seconds": record["timestamp_seconds"],
                "face_detected": crop is not None,
                "face": face_info,
            })

        LOGGER.info(
            "RetinaFace detection completed; valid_faces=%s/5; RSS=%s MiB",
            sum(crop is not None for crop in face_crops), _current_rss_mb(),
        )

        # Preserve the exact model inputs. Resizing below is only for UI previews.
        rgb_crops = [None if crop is None else crop[:, :, ::-1].copy() for crop in face_crops]
        visual_x_tensor, visual_mask_tensor = self.visual_encoder.encode_five_frames(
            rgb_crops, batch_size=1
        )
        visual_x = visual_x_tensor.detach().cpu().numpy().astype(np.float32)
        visual_mask = visual_mask_tensor.detach().cpu().numpy().astype(bool)
        LOGGER.info(
            "Frame sampling, face detection and visual encoding completed in %.2fs; RSS=%s MiB",
            time.perf_counter() - stage_started, _current_rss_mb(),
        )

        original_previews = [
            _preview_rgb(record["frame_bgr"], PREVIEW_FRAME_MAX_SIZE)
            for record in frame_records
        ]
        face_previews = [
            None if crop is None else _preview_rgb(crop, PREVIEW_FACE_MAX_SIZE)
            for crop in face_crops
        ]

        # Previews and feature arrays are sufficient; release full-resolution
        # decoded frames/crops before allocating fusion tensors.
        del frame_records, face_crops, rgb_crops
        gc.collect()
        LOGGER.info("Released full-resolution video intermediates; RSS=%s MiB", _current_rss_mb())

        stage_started = time.perf_counter()
        result = self.predict_features(
            text_features=text_x,
            text_mask=text_mask,
            audio_features=audio_x,
            visual_features=visual_x,
            visual_mask=visual_mask,
        )
        LOGGER.info(
            "Fusion prediction completed in %.2fs; RSS=%s MiB",
            time.perf_counter() - stage_started, _current_rss_mb(),
        )

        result["visual_audit"] = {
            "sampled_frames": len(face_metadata),
            "valid_face_frames": int(visual_mask.sum()),
            "face_detection": face_metadata,
            "original_frames_rgb": original_previews,
            "face_crops_rgb": face_previews,
            "preview_max_frame_size": list(PREVIEW_FRAME_MAX_SIZE),
            "preview_max_face_size": list(PREVIEW_FACE_MAX_SIZE),
        }
        result["model"] = "BanglaMERF V4"
        result["disclaimer"] = (
            "Research prototype output; not a clinical or psychological assessment."
        )

        # Release feature arrays and temporary tensors before returning.
        del text_x, text_mask, audio_x, visual_x, visual_mask
        del visual_x_tensor, visual_mask_tensor
        gc.collect()
        rss_after = _current_rss_mb()
        LOGGER.info(
            "Video inference completed in %.2fs; RSS before=%s MiB, after=%s MiB",
            time.perf_counter() - started, rss_before, rss_after,
        )
        return result


__all__ = ["BanglaMERFInference", "DEFAULT_CHECKPOINT", "DEFAULT_SCALER"]
