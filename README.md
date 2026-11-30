# BanglaMERF V4

BanglaMERF V4 is a research project for **four-class multimodal Bangla emotion recognition from video**. The system is designed to combine text, speech-audio, and facial-visual representations to predict one emotion label for an input clip.

## Emotion classes

- `anger`
- `fear`
- `joy`
- `sadness`

## Project structure

The repository follows the current `BanglaMERF_V4` project directory:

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
├── model.py
├── encoders.py
├── preprocessing.py
├── inference.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Component responsibilities

| Path | Responsibility |
|---|---|
| `artifacts/best_checkpoint/` | Fine-tuned BanglaBERT checkpoint and tokenizer files used by the text branch |
| `feature_reference/` | Reference feature embeddings generated during experimentation; these are not, by themselves, encoders for new videos |
| `retinaface_assets/` | Face-detection related assets, crops, manifests, and audit outputs from the visual pipeline; the exact files required for live inference must be identified |
| `model.py` | V4 multimodal fusion architecture |
| `encoders.py` | Text, audio, and visual feature extraction components |
| `preprocessing.py` | Input video/audio/frame and transcript preprocessing |
| `inference.py` | Connects preprocessing, encoders, feature normalization, fusion, and prediction |
| `app.py` | Streamlit user interface for video upload and emotion prediction |
| `requirements.txt` | Python runtime dependencies |

## V4 model design

The V4 training notebook defines a six-direction cross-modal attention architecture. It projects text, audio, and visual features into a shared hidden dimension, applies directional cross-modal attention, pools the resulting modality representations, and passes their combined representation to a four-class classifier.

The notebook's modality inputs are:

- **Text:** fine-tuned BanglaBERT token-level representations (sequence length 128, feature dimension 768), with the CSEBUET normalizer used in the text pipeline.
- **Audio:** WavLM Base Plus temporal representations (feature dimension 768), using 16 kHz audio.
- **Visual:** ResNet-50 frame representations (feature dimension 2048) from five sampled video frames. The training pipeline uses the largest detected face crop; missing-face frames are represented with a zero feature vector and a false frame mask.

The exact selected V4 ablation settings, fusion checkpoint, and saved feature scalers must be read from the final training artifacts before implementing or claiming live inference compatibility.

## Intended inference flow

1. The user uploads a supported video clip through the Streamlit interface.
2. The preprocessing module extracts the speech audio, transcript input, and five sampled visual frames using the V4-compatible procedure.
3. The modality encoders produce the text, audio, and visual feature sequences expected by the fusion model.
4. The saved V4 feature scalers normalize valid feature positions.
5. The V4 fusion model produces class scores for the four emotion labels.
6. The interface displays the predicted class and, where implemented, the class probabilities.

**Important:** The inference flow is the target design. It must be validated against the actual training notebook and checkpoints before the application is described as production-ready.

## Data, artifacts, and security

This is a public GitHub repository. Do not commit:

- Original video/audio datasets, transcripts, or annotation sheets
- Private or identifiable participant data
- Face crops or intermediate features unless their publication is explicitly authorized and necessary
- Credentials, API keys, access tokens, or local environment secrets

The `.gitignore` is intended to prevent accidental commits of local datasets, model weights, feature archives, and private assets. Only add an artifact to the public repository after checking its necessity, size, redistribution rights, and privacy implications.

The `feature_reference/` directory is retained in the project structure for reference and development. It should not be assumed to be needed by the deployed application.

Large model files may need to be hosted separately or managed with Git LFS. The final artifact delivery method must also be compatible with Streamlit Community Cloud.

## Deployment target

The planned deployment platform is **Streamlit Community Cloud**, with the source code maintained in this GitHub repository.

## Development status

- [x] Public GitHub repository created
- [x] Project structure documented
- [x] V4 training architecture reviewed
- [ ] Confirm final fusion checkpoint configuration and scaler files
- [ ] Implement and verify `model.py`
- [ ] Implement and verify `encoders.py`
- [ ] Implement and verify `preprocessing.py`
- [ ] Implement end-to-end `inference.py`
- [ ] Build the Streamlit interface in `app.py`
- [ ] Finalize runtime dependencies in `requirements.txt`
- [ ] Test predictions against the saved V4 pipeline
- [ ] Deploy to Streamlit Community Cloud

## Research limitations

The V4 notebook records that source-video independence was not verified and temporal synchronization across modalities is not guaranteed. Results should therefore be interpreted as exploratory clip-level evaluation, not evidence of speaker-independent or temporally aligned emotion recognition.
