# BanglaMERF V4

A research project for multimodal Bangla emotion recognition from video.

> **Deployment status:** Initial repository scaffold. Live inference is not yet implemented. The architecture-specific implementation will be added only after matching the V4 training notebook, model checkpoint, and preprocessing configuration.

## Target emotion labels

- anger
- fear
- joy
- sadness

## Planned inference pipeline

1. Accept a video clip.
2. Extract speech audio and sampled video frames.
3. Obtain text, audio, and visual representations using the V4-compatible preprocessing and encoders.
4. Apply the trained feature scalers and V4 fusion model.
5. Return the predicted emotion and class scores.

## Planned project structure

```text
.
├── app.py
├── model.py
├── encoders.py
├── inference.py
├── preprocessing.py
├── requirements.txt
├── config/
└── artifacts/
```

The final structure and runtime dependencies will be determined from the training notebook and checkpoint.

## Data and security

This is a public repository. Do not commit:
- Original videos, datasets, transcripts, or annotation sheets
- Face crops or private intermediate features
- API keys, access tokens, or other secrets

Large model artifacts should be hosted separately or managed with Git LFS only after checking their size, licensing, and deployment compatibility.

## Current status

- [x] Public GitHub repository created
- [x] Initial project README
- [ ] Verify V4 architecture and checkpoint format
- [ ] Implement preprocessing and modality encoders
- [ ] Implement fusion model and inference
- [ ] Add deployment dependencies and configuration
- [ ] Test locally
- [ ] Deploy to Streamlit Community Cloud
