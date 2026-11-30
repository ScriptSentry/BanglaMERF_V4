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


class ResNet50VisualEncoder:
    """Extract 2048-D frame features with the exact Phase 6.1 Keras pipeline.

    Training used tf.keras.applications.ResNet50(
        include_top=False, weights="imagenet", pooling="avg"
    ). For each saved RetinaFace crop it performed:
      1. OpenCV BGR image read
      2. BGR -> RGB conversion
      3. cv2.resize((224, 224), interpolation=cv2.INTER_AREA)
      4. tf.keras.applications.resnet50.preprocess_input(float32 RGB)
      5. frozen Keras ResNet50 inference

    NumPy/PIL inputs to this class are interpreted as RGB, matching the
    explicit BGR -> RGB conversion in inference.py before this encoder.
    """

    def __init__(
        self,
        pretrained: bool = True,
        device: str | torch.device | None = None,
        image_size: int = 224,
    ) -> None:
        self.device = _resolve_device(device)
        self.image_size = int(image_size)
        if self.image_size != 224:
            raise ValueError(
                "Phase 6.1 visual preprocessing uses a fixed 224x224 input."
            )
        if not pretrained:
            raise ValueError(
                "V4 requires ImageNet-pretrained ResNet50 weights; "
                "randomly initialized weights are not supported."
            )

        try:
            import cv2
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError(
                "The V4 visual encoder requires OpenCV and TensorFlow. "
                "Install opencv-python-headless and tensorflow."
            ) from exc

        self.cv2 = cv2
        self.tf = tf
        available_gpus = tf.config.list_physical_devices("GPU")
        wants_cuda = self.device.type == "cuda"
        self.tf_device = "/GPU:0" if wants_cuda and available_gpus else "/CPU:0"

        try:
            with tf.device(self.tf_device):
                self.backbone = tf.keras.applications.ResNet50(
                    include_top=False,
                    weights="imagenet",
                    pooling="avg",
                    input_shape=(self.image_size, self.image_size, 3),
                )
        except Exception as exc:
            raise RuntimeError(
                "Could not load the ImageNet-pretrained TensorFlow Keras "
                "ResNet50 required by Phase 6.1. Check TensorFlow installation "
                "and availability of the ImageNet weights cache/network."
            ) from exc

        self.backbone.trainable = False
        if int(self.backbone.output_shape[-1]) != 2048:
            raise RuntimeError(
                f"Unexpected ResNet50 output dimension: {self.backbone.output_shape}"
            )

    @staticmethod
    def _to_rgb_array(
        image: Image.Image | np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Convert supported inputs to uint8/float RGB HWC without BGR guessing."""
        if isinstance(image, Image.Image):
            arr = np.asarray(image.convert("RGB"))
        elif isinstance(image, torch.Tensor):
            tensor = image.detach().cpu()
            if tensor.ndim != 3:
                raise ValueError(
                    f"Expected a 3-D image tensor, got {tuple(tensor.shape)}."
                )
            if tensor.shape[0] in (1, 3, 4):
                tensor = tensor[:3].permute(1, 2, 0)
            elif tensor.shape[-1] in (1, 3, 4):
                tensor = tensor[..., :3]
            else:
                raise ValueError(
                    f"Cannot infer image channel axis from {tuple(tensor.shape)}."
                )
            arr = tensor.numpy()
        elif isinstance(image, np.ndarray):
            arr = image
        else:
            raise TypeError(f"Unsupported image type: {type(image)!r}")

        if arr.ndim != 3:
            raise ValueError(f"Expected HWC image, got shape {arr.shape}.")
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        elif arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] != 3:
            raise ValueError(f"Expected 1, 3, or 4 channels; got {arr.shape}.")

        if not np.isfinite(arr).all():
            raise ValueError("Face crop contains NaN or infinite pixel values.")

        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
            # Float images in [0, 1] are converted to the 0..255 range because
            # the training notebook passed OpenCV uint8 pixels to preprocess_input.
            if arr.size and float(arr.max()) <= 1.0 and float(arr.min()) >= 0.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        return np.ascontiguousarray(arr)

    def preprocess(
        self,
        images: Sequence[Image.Image | np.ndarray | torch.Tensor],
    ) -> np.ndarray:
        """Apply Phase 6.1 OpenCV resize and Keras ResNet50 preprocessing."""
        if not images:
            raise ValueError("At least one face crop is required.")

        processed = []
        for image in images:
            rgb = self._to_rgb_array(image)
            resized = self.cv2.resize(
                rgb,
                (self.image_size, self.image_size),
                interpolation=self.cv2.INTER_AREA,
            )
            # Keras ResNet50 preprocess_input expects RGB pixel values in
            # 0..255 and internally converts RGB -> BGR and zero-centers
            # channels using the Caffe/ImageNet convention.
            x = self.tf.keras.applications.resnet50.preprocess_input(
                resized.astype(np.float32)
            )
            processed.append(x)

        return np.stack(processed).astype(np.float32)

    @torch.inference_mode()
    def encode(
        self,
        face_crops: Sequence[Image.Image | np.ndarray | torch.Tensor],
        batch_size: int = 1,
    ) -> torch.Tensor:
        """Return [number_of_crops, 2048] frozen Keras ResNet50 features.

        Small batches bound peak TensorFlow activation memory. The default of
        one preserves the same per-image preprocessing and model computation.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if not face_crops:
            raise ValueError("No face crops supplied.")

        outputs = []
        for start in range(0, len(face_crops), batch_size):
            crop_batch = face_crops[start : start + batch_size]
            x = self.preprocess(crop_batch)
            with self.tf.device(self.tf_device):
                # Direct eager inference avoids Keras predict() data-adapter
                # and prediction-loop overhead for these tiny (<=5) frame batches.
                x_tensor = self.tf.convert_to_tensor(x, dtype=self.tf.float32)
                features = self.backbone(x_tensor, training=False).numpy()
            outputs.append(np.asarray(features, dtype=np.float32))
            del x, x_tensor, features

        combined = np.concatenate(outputs, axis=0)
        return torch.from_numpy(combined).to(self.device)

    def encode_five_frames(
        self,
        face_crops: Sequence[Image.Image | np.ndarray | torch.Tensor | None],
        batch_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode five frame slots; missing crops become zero vectors + False mask."""
        if len(face_crops) != DEFAULT_VISUAL_FRAMES:
            raise ValueError(
                f"V4 expects {DEFAULT_VISUAL_FRAMES} sampled visual frames; "
                f"received {len(face_crops)}."
            )

        valid_indices = [i for i, crop in enumerate(face_crops) if crop is not None]
        features = torch.zeros(
            DEFAULT_VISUAL_FRAMES, 2048, dtype=torch.float32, device=self.device
        )
        mask = torch.zeros(
            DEFAULT_VISUAL_FRAMES, dtype=torch.bool, device=self.device
        )

        if valid_indices:
            valid_crops = [face_crops[i] for i in valid_indices]
            valid_features = self.encode(valid_crops, batch_size=batch_size)
            features[valid_indices] = valid_features
            mask[valid_indices] = True

        # Do not reject an all-missing clip here: Phase 6.1 explicitly represents
        # it as five zero vectors with five False mask values. The downstream
        # model/inference policy must decide whether such a clip is admissible.
        return features, mask


__all__ = [
    "BanglaBERTTextEncoder",
    "WavLMEncoder",
    "ResNet50VisualEncoder",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_MAX_TEXT_LENGTH",
    "DEFAULT_VISUAL_FRAMES",
]
