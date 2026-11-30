from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path

import streamlit as st
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "scriptSentry/BanglaMERF-V4-Models"
FUSION_FILE = "phase6_v4_cross_modal_attention_best.pt"
SCALER_FILE = "phase6_v4_feature_scalers.npz"
TEXT_ARCHIVE = "best_checkpoint.zip"

ROOT = Path(".model_cache")
ARTIFACTS = ROOT / "artifacts"
TEXT_DIR = ARTIFACTS / "best_checkpoint"


def _safe_extract(zip_path: Path, destination: Path) -> None:
    """Extract a model ZIP while rejecting paths that escape destination."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError("The model archive contains an unsafe file path.")
        archive.extractall(destination)


def _prepare_model_files(token: str) -> tuple[Path, Path, Path]:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    fusion_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=FUSION_FILE,
            token=token,
        )
    )
    scaler_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=SCALER_FILE,
            token=token,
        )
    )

    if not TEXT_DIR.exists() or not any(TEXT_DIR.iterdir()):
        archive_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=TEXT_ARCHIVE,
                token=token,
            )
        )
        extract_root = ARTIFACTS / "text_checkpoint_extracted"
        _safe_extract(archive_path, extract_root)

        # ZIP files may contain either the checkpoint files directly or
        # one enclosing directory. Locate the actual Hugging Face model folder.
        config_files = list(extract_root.rglob("config.json"))
        candidates = [
            p.parent
            for p in config_files
            if (
                (p.parent / "model.safetensors").is_file()
                or (p.parent / "pytorch_model.bin").is_file()
                or any(p.parent.glob("model-*.safetensors"))
            )
        ]
        if not candidates:
            raise FileNotFoundError(
                "Could not find config.json and model weights inside best_checkpoint.zip."
            )
        TEXT_DIR.mkdir(parents=True, exist_ok=True)
        source = candidates[0]
        for item in source.iterdir():
            target = TEXT_DIR / item.name
            if item.is_dir():
                import shutil
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                import shutil
                shutil.copy2(item, target)

    # Warm the public WavLM cache because inference is configured for
    # local-only model loading after this download.
    snapshot_download(repo_id="microsoft/wavlm-base-plus")

    return fusion_path, scaler_path, TEXT_DIR


@st.cache_resource(show_spinner="Loading BanglaMERF V4 encoders and classifier...")
def load_inference_service(_token: str):
    from inference import BanglaMERFInference

    fusion_path, scaler_path, text_dir = _prepare_model_files(_token)
    return BanglaMERFInference(
        checkpoint_path=fusion_path,
        scaler_path=scaler_path,
        text_checkpoint_path=text_dir,
        device="cpu",
        local_files_only=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="BanglaMERF V4",
        page_icon="",
        layout="centered",
    )
    st.title("BanglaMERF V4")
    st.subheader("Multimodal Bangla Emotion Recognition")
    st.write(
        "Upload a short video and provide its Bangla transcript. "
        "The research prototype analyses text, audio, and sampled facial frames."
    )

    st.warning(
        "Research prototype only. Predictions are not clinical or psychological assessments. "
        "The model predicts one of four trained labels: anger, fear, joy, or sadness."
    )

    if "HF_TOKEN" not in st.secrets:
        st.error(
            "Hugging Face access is not configured. Add HF_TOKEN and HF_REPO_ID "
            "in the Streamlit app's Secrets settings."
        )
        st.stop()

    token = str(st.secrets["HF_TOKEN"]).strip()
    configured_repo = str(st.secrets.get("HF_REPO_ID", REPO_ID)).strip()
    if configured_repo != REPO_ID:
        st.error(f"HF_REPO_ID must be set to {REPO_ID}.")
        st.stop()

    transcript = st.text_area(
        "Bangla transcript",
        placeholder="এখানে ভিডিওর বাংলা ট্রান্সক্রিপ্ট লিখুন...",
        height=140,
    )
    video = st.file_uploader(
        "Upload video",
        type=["mp4", "mov", "avi", "mkv"],
        help="Use a short clip with audible speech and visible face frames.",
    )

    if st.button("Analyze emotion", type="primary", use_container_width=True):
        if not transcript.strip():
            st.error("Please enter the transcript.")
            st.stop()
        if video is None:
            st.error("Please upload a video.")
            st.stop()

        suffix = Path(video.name).suffix or ".mp4"
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
                handle.write(video.getbuffer())
                temp_path = Path(handle.name)

            with st.spinner(
                "Preparing private model files and analysing the video. "
                "The first run may take several minutes."
            ):
                service = load_inference_service(token)
                result = service.predict_video(temp_path, transcript)

            st.success("Analysis complete")
            st.metric(
                "Predicted emotion",
                result["predicted_emotion"].replace("_", " ").title(),
                help="Highest model probability among the four trained emotion classes.",
            )
            st.write(f"Confidence: **{result['confidence']:.1%}**")

            st.markdown("#### Class probabilities")
            probabilities = result["probabilities"]
            st.bar_chart(probabilities)

            audit = result.get("visual_audit", {})
            st.markdown("#### Visual frame check")
            st.write(
                f"Valid face detections: **{audit.get('valid_face_frames', 0)} "
                f"of {audit.get('sampled_frames', 5)} sampled frames**"
            )
            st.caption(result.get("disclaimer", "Research prototype output."))

            # Display the exact five frames and face crops already used during
            # inference. This section performs no additional video processing.
            st.markdown("#### Visual Frame Check")
            frame_images = audit.get("original_frames_rgb", [])
            face_images = audit.get("face_crops_rgb", [])
            frame_details = audit.get("face_detection", [])

            if frame_images and len(frame_images) == len(face_images) == 5:
                for index, (frame_image, face_image) in enumerate(
                    zip(frame_images, face_images), start=1
                ):
                    detail = frame_details[index - 1] if index - 1 < len(frame_details) else {}
                    detected = detail.get("face_detected", False)
                    fraction = detail.get("sampling_fraction", 0)
                    timestamp = detail.get("timestamp_seconds")
                    st.markdown(
                        f"**Sample {index} — {fraction:.0%} of video**"
                        + (f" | {timestamp:.2f}s" if timestamp is not None else "")
                    )
                    left, right = st.columns(2)
                    with left:
                        st.image(frame_image, caption="Original sampled frame", use_container_width=True)
                    with right:
                        if face_image is not None:
                            st.image(face_image, caption="Detected face crop", use_container_width=True)
                        else:
                            st.info("No face detected in this frame.")
            else:
                st.warning("Frame preview data was not returned by inference.")
        except Exception as exc:
            st.error("Analysis failed.")
            st.exception(exc)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
