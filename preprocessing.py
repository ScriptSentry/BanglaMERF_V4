"""Video/audio preprocessing utilities for BanglaMERF V4.

Verified project protocol:
- Sample five temporally distributed video frames at 10%, 30%, 50%, 70%, 90%.
- RetinaFace detection threshold used in the project audit: 0.90.
- The V4 feature-generation metadata describes the largest RetinaFace crop
  per sampled frame; missing-face frames are represented by zero features and
  a False visual mask.
- WavLM input must be mono 16 kHz audio, produced by channel averaging
  followed by scipy.signal.resample_poly (in that order).
- RetinaFace crops are JPEG-encoded at quality 95 before ResNet50 preprocessing,
  matching the saved-crop/reload sequence used by Phase 3 and Phase 6.1.

This module deliberately does not infer speaker identity. Selecting the largest
face is a reproducibility rule from the V4 feature pipeline, not proof that the
largest face is speaking.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


SAMPLE_FRACTIONS = (0.10, 0.30, 0.50, 0.70, 0.90)
RETINAFACE_CONFIDENCE_THRESHOLD = 0.90
TARGET_AUDIO_SAMPLE_RATE = 16_000
JPEG_QUALITY = 95


def extract_audio_from_video(
    video_path: str | Path,
    output_path: str | Path | None = None,
    sample_rate: int | None = None,
) -> Path:
    """Extract PCM WAV while preserving the source audio channels and rate.

    The training pipeline first averages channels, then resamples with
    scipy.signal.resample_poly in load_audio_mono(). Keeping extraction at the
    source rate ensures inference follows that same operation order.

    ffmpeg must be installed and available on PATH. If output_path is omitted,
    a temporary WAV is created; the caller is responsible for deleting it.
    """
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found. Install ffmpeg and ensure it is on PATH."
        )

    if output_path is None:
        handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        handle.close()
        destination = Path(handle.name)
    else:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-vn", "-c:a", "pcm_s16le",
    ]
    if sample_rate is not None:
        if int(sample_rate) <= 0:
            raise ValueError("sample_rate must be positive when provided.")
        command.extend(["-ar", str(int(sample_rate))])
    command.append(str(destination))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            "ffmpeg audio extraction failed: "
            + (result.stderr.strip() or "unknown ffmpeg error")
        )
    if not destination.is_file() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg produced an empty audio file.")
    return destination


def load_audio_mono(
    audio_path: str | Path,
    target_sample_rate: int = TARGET_AUDIO_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Read audio, convert to mono, and resample to 16 kHz for WavLM."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    waveform, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if waveform.size == 0:
        raise ValueError("Audio file contains no samples.")
    waveform = waveform.mean(axis=1)

    source_rate = int(source_rate)
    target_sample_rate = int(target_sample_rate)
    if source_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive.")

    if source_rate != target_sample_rate:
        divisor = int(np.gcd(source_rate, target_sample_rate))
        up = target_sample_rate // divisor
        down = source_rate // divisor
        waveform = resample_poly(waveform, up=up, down=down).astype(np.float32)

    if not np.isfinite(waveform).all():
        raise ValueError("Audio contains NaN or infinite samples.")
    return waveform.astype(np.float32), target_sample_rate


def sample_video_frames(
    video_path: str | Path,
    fractions: tuple[float, ...] = SAMPLE_FRACTIONS,
) -> list[dict[str, Any]]:
    """Decode frames at the project's 10/30/50/70/90 percent positions.

    Returns frame records with BGR image arrays, frame indices and timestamps.
    Fails rather than silently returning fewer than five frames.
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    if len(fractions) != 5:
        raise ValueError("V4 requires exactly five temporal sampling fractions.")
    if any(not 0.0 <= p <= 1.0 for p in fractions):
        raise ValueError("Sampling fractions must be within [0, 1].")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {path}")

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if frame_count <= 0:
            raise RuntimeError("Video reports an invalid frame count.")

        indices = [
            max(0, min(frame_count - 1, int(round(p * (frame_count - 1)))))
            for p in fractions
        ]
        if len(set(indices)) != 5:
            raise RuntimeError(
                "The video is too short to provide five unique sampled frames "
                "under the training protocol."
            )

        records = []
        for sample_no, (fraction, frame_index) in enumerate(
            zip(fractions, indices), start=1
        ):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(
                    f"Could not decode sampled frame {sample_no} "
                    f"(frame index {frame_index})."
                )
            timestamp = frame_index / fps if fps > 0 else None
            records.append({
                "sample_no": sample_no,
                "sampling_fraction": float(fraction),
                "frame_index": int(frame_index),
                "timestamp_seconds": timestamp,
                "frame_bgr": frame,
            })
        return records
    finally:
        cap.release()


def create_retinaface_detector() -> Any:
    """Load the project's RetinaFace detector.

    The original GPU audit used the TensorFlow RetinaFace backend. This
    function does not guarantee GPU execution; it uses the available backend.
    """
    try:
        from retinaface import RetinaFace
    except ImportError as exc:
        raise ImportError(
            'Install RetinaFace with: pip install "retina-face[tensorflow]"'
        ) from exc
    return RetinaFace


def detect_largest_retinaface_crop(
    frame_bgr: np.ndarray,
    detector: Any | None = None,
    confidence_threshold: float = RETINAFACE_CONFIDENCE_THRESHOLD,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """Return the largest valid RetinaFace crop, or (None, None).

    The largest-area selection matches the V4 visual feature description.
    It is not speaker identification. Input and returned crops use BGR order.
    """
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        raise ValueError("Expected a valid HxWxC BGR frame.")
    if frame_bgr.shape[2] < 3:
        raise ValueError("Frame must have at least three color channels.")

    detector = detector or create_retinaface_detector()
    rgb = cv2.cvtColor(frame_bgr[:, :, :3], cv2.COLOR_BGR2RGB)
    detections = detector.detect_faces(
        rgb, threshold=float(confidence_threshold)
    )
    if not isinstance(detections, dict) or not detections:
        return None, None

    height, width = frame_bgr.shape[:2]
    candidates = []
    for key, info in detections.items():
        if not isinstance(info, dict) or "facial_area" not in info:
            continue
        coords = np.asarray(info["facial_area"], dtype=float).reshape(-1)
        if coords.size != 4 or not np.isfinite(coords).all():
            continue
        x1, y1, x2, y2 = np.rint(coords).astype(int).tolist()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        area = (x2 - x1) * (y2 - y1)
        score = float(info.get("score", np.nan))
        candidates.append((area, score, key, x1, y1, x2, y2))

    if not candidates:
        return None, None

    # Deterministic tie-breaking: largest area, then highest confidence.
    area, score, key, x1, y1, x2, y2 = max(
        candidates,
        key=lambda item: (item[0], item[1] if np.isfinite(item[1]) else -1.0),
    )
    crop = frame_bgr[y1:y2, x1:x2].copy()

    # Phase 3 saved each detected crop as JPEG quality 95; Phase 6.1 then
    # reloaded that JPEG before RGB conversion and ResNet50 preprocessing.
    # Reproduce that encode/decode step during raw-video inference.
    encoded_ok, encoded_crop = cv2.imencode(
        ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    if not encoded_ok:
        raise RuntimeError("Could not encode selected RetinaFace crop as JPEG.")
    crop = cv2.imdecode(encoded_crop, cv2.IMREAD_COLOR)
    if crop is None:
        raise RuntimeError("Could not decode selected RetinaFace JPEG crop.")

    metadata = {
        "detection_key": str(key),
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "width": x2 - x1, "height": y2 - y1,
        "area_pixels": int(area),
        "confidence": score,
        "detected_faces_in_frame": len(candidates),
    }
    return crop, metadata


def extract_five_face_crops(
    video_path: str | Path,
    detector: Any | None = None,
    confidence_threshold: float = RETINAFACE_CONFIDENCE_THRESHOLD,
) -> tuple[list[np.ndarray | None], list[dict[str, Any]]]:
    """Sample five frames and select the largest RetinaFace crop per frame.

    Missing detections remain None. ResNet50VisualEncoder.encode_five_frames()
    converts those missing entries to zero feature vectors and False masks.
    """
    frames = sample_video_frames(video_path)
    detector = detector or create_retinaface_detector()

    crops: list[np.ndarray | None] = []
    metadata: list[dict[str, Any]] = []
    for record in frames:
        crop, face_info = detect_largest_retinaface_crop(
            record["frame_bgr"],
            detector=detector,
            confidence_threshold=confidence_threshold,
        )
        crops.append(crop)
        metadata.append({
            "sample_no": record["sample_no"],
            "sampling_fraction": record["sampling_fraction"],
            "frame_index": record["frame_index"],
            "timestamp_seconds": record["timestamp_seconds"],
            "face_detected": crop is not None,
            "face": face_info,
        })
    return crops, metadata


def save_face_crops(
    crops: list[np.ndarray | None],
    output_dir: str | Path,
    clip_id: str,
) -> list[Path | None]:
    """Optionally save the five crops for local QA; None denotes a missed face."""
    if len(crops) != 5:
        raise ValueError("Expected exactly five crop slots.")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    outputs: list[Path | None] = []
    for index, crop in enumerate(crops, start=1):
        if crop is None:
            outputs.append(None)
            continue
        destination = root / f"{clip_id}_sample_{index:02d}.jpg"
        ok = cv2.imwrite(
            str(destination), crop,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        if not ok:
            raise RuntimeError(f"Could not save face crop: {destination}")
        outputs.append(destination)
    return outputs


__all__ = [
    "SAMPLE_FRACTIONS",
    "RETINAFACE_CONFIDENCE_THRESHOLD",
    "TARGET_AUDIO_SAMPLE_RATE",
    "extract_audio_from_video",
    "load_audio_mono",
    "sample_video_frames",
    "create_retinaface_detector",
    "detect_largest_retinaface_crop",
    "extract_five_face_crops",
    "save_face_crops",
]
