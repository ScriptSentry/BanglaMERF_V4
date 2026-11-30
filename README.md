# BanglaMERF V4

BanglaMERF V4 is a research project for **four-class multimodal Bangla emotion recognition from video**. The intended system combines text, speech-audio, and facial-visual representations to predict one emotion label for an input clip.

> **Current status:** The Python files listed below are currently empty placeholders. The README describes the project plan and intended architecture; it does not mean that the application or inference pipeline has already been implemented.

## Emotion classes

- `anger`
- `fear`
- `joy`
- `sadness`

## Project structure

This reflects the directory structure currently provided for the project:

```text
BanglaMERF_V4/
│
├── artifacts/
│   └── best_checkpoint/
│
├── feature_reference/
│
├── retinaface_assets/
│
├── .gitignore
├── app.py
├── encoders.py
├── inference.py
├── model.py
├── preprocessing.py
├── README.md
└── requirements.txt
```

The folders contain project artifacts and supporting materials. The root-level files are present but currently empty; their descriptions below state their **planned responsibilities**, not implemented functionality.

## Planned file responsibilities

| Path | Planned responsibility | Current state |
|---|---|---|
| `model.py` | Define the V4 multimodal fusion architecture | Empty placeholder |
| `encoders.py` | Extract text, audio, and visual feature sequences | Empty placeholder |
| `preprocessing.py` | Prepare video, audio, frames, and transcript input | Empty placeholder |
| `inference.py` | Connect preprocessing, encoders, scalers, fusion model, and prediction | Empty placeholder |
| `app.py` | Provide a Streamlit interface for video upload and prediction | Empty placeholder |
| `requirements.txt` | List Python runtime dependencies | Empty placeholder |
| `.gitignore` | Exclude local data, sensitive files, and selected model artifacts from Git | Present; review its rules before adding required deployment artifacts |
| `README.md` | Document the project, architecture, setup, and deployment | Documentation |

### Supporting directories

| Directory | Purpose |
|---|---|
| `artifacts/best_checkpoint/` | Contains the fine-tuned BanglaBERT checkpoint and tokenizer files used by the text branch |
| `feature_reference/` | Holds reference feature embeddings generated during experimentation; these are not, by themselves, encoders for new videos |
| `retinaface_assets/` | Holds face-detection-related assets and outputs; the exact files needed for live inference must be identified |

## V4 model design (from the training notebook)

The V4 training notebook defines a six-direction cross-modal attention architecture. It projects text, audio, and visual features into a shared hidden dimension, applies directional cross-modal attention, pools the resulting modality representations, and passes their combined representation to a four-class classifier.

The notebook's modality inputs are:

- **Text:** fine-tuned BanglaBERT token-level representations (sequence length 128, feature dimension 768), with the CSEBUET normalizer used in the text pipeline.
- **Audio:** WavLM Base Plus temporal representations (feature dimension 768), using 16 kHz audio.
- **Visual:** ResNet-50 frame representations (feature dimension 2048) from five sampled video frames. The training pipeline uses the largest detected face crop; missing-face frames are represented with a zero feature vector and a false frame mask.

The exact selected V4 ablation settings, fusion checkpoint, and saved feature scalers must be checked against the final training artifacts before implementing inference. The training notebook describes the research model; the empty Python files do not yet implement it.

## Intended inference workflow

The planned workflow is:

1. A user uploads a supported video clip through the Streamlit interface.
2. Preprocessing extracts speech audio, transcript input, and five sampled visual frames using a procedure compatible with V4 training.
3. The modality encoders produce the text, audio, and visual feature sequences expected by the fusion model.
4. Saved V4 feature scalers normalize valid feature positions.
5. The V4 fusion model produces class scores for the four emotion labels.
6. The interface displays the predicted class and, if implemented, class probabilities.

**This is a target workflow, not a currently working feature.** It must be implemented and validated against the training notebook and saved checkpoints.

## Data, artifacts, and security

This is a public GitHub repository. Do not commit:

- Original video/audio datasets, transcripts, or annotation sheets
- Private or identifiable participant data
- Face crops or intermediate features unless publication is explicitly authorized and they are necessary
- Credentials, API keys, access tokens, or local environment secrets

The `.gitignore` should prevent accidental commits of private data and unnecessary artifacts. Before deployment, selectively include or securely host only the model files required for inference, after checking their size, necessity, redistribution rights, and privacy implications.

The `feature_reference/` directory is retained for research/development and should not be assumed necessary for live inference. Large model files may need separate hosting or Git LFS; the chosen approach must also work with Streamlit Community Cloud.

## Deployment target

The planned deployment platform is **Streamlit Community Cloud**, using this GitHub repository as the source.

## Development checklist

- [x] Public GitHub repository created
- [x] Project structure documented
- [x] V4 training architecture reviewed
- [ ] Verify the exact contents and sizes of the required model artifacts
- [ ] Implement and verify `model.py`
- [ ] Implement and verify `encoders.py`
- [ ] Implement and verify `preprocessing.py`
- [ ] Implement end-to-end `inference.py`
- [ ] Build the Streamlit interface in `app.py`
- [ ] Add and verify dependencies in `requirements.txt`
- [ ] Test inference against the saved V4 pipeline
- [ ] Deploy to Streamlit Community Cloud

## Research limitations

The V4 notebook records that source-video independence was not verified and temporal synchronization across modalities is not guaranteed. Results should therefore be interpreted as exploratory clip-level evaluation, not evidence of speaker-independent or temporally aligned emotion recognition.
