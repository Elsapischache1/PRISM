# PRISM

**A dual-pipeline system for detecting audio and video deepfakes.**

Upload a voice clip or a video and PRISM tells you how likely it is to be synthetic. Speech and faces each go through their own model, and the result comes back as a verdict plus a calibrated probability for each class.

- **Audio:** 334 handcrafted spectral features → 200-tree Random Forest → Platt scaling
- **Video:** MTCNN face crops → EfficientNet-B0 + 2-layer Transformer → temperature scaling
- **Serving:** one FastAPI server, plain HTML/CSS/JS front end, runs on a laptop GPU

## Results

| Model | Test set | Accuracy | ROC-AUC | Notes |
|---|---|---|---|---|
| Audio | FoR-norm test, 4,634 clips | 76.82% | 0.870 | Real recall 0.887, fake recall 0.655 |
| Video (faces) | 60,000 unseen images, 140k Real and Fake Faces | 99.79% | 1.000 | 0 false positives, 129 missed fakes |

Latency on an RTX 3050 laptop: about **4.8 s** for a 6-second video (GPU) and **2.3 s** for an audio clip (CPU, warm).

**How to read these numbers.** The audio model was tested on real recordings from many speakers and speech generators, so 0.870 AUC is the honest baseline. The face model was trained and tested on clean StyleGAN stills from one generator. It has learnt that generator's fingerprint very well, but it has **not** been evaluated on manipulated video such as face-swaps in compressed footage.

![Audio evaluation](backend/audio_deepfake/plots/evaluation.png)

## How it works

```
                 ┌─ /predict/audio ─► first 4 s @16 kHz ─► 334 features ─► Random Forest ─► Platt scaling ─► P(fake)
browser ─► FastAPI
                 └─ /predict/video ─► ~5 fps, ≤50 frames ─► MTCNN faces ─► windows of 4 ─► EfficientNet-B0
                                                                            + Transformer ─► temperature scaling ─► mean P(fake)
```

**Audio.** Mean and standard deviation over time of MFCC (40), delta-MFCC (40), chroma (12), spectral contrast (7), a 64-band mel spectrogram, roll-off, bandwidth, zero-crossing rate and RMS energy, for 334 values in all. The forest is kept shallow on purpose (depth 12, ≥8 samples per leaf) so it can't memorise clips, and five-fold sigmoid calibration turns its vote fractions into probabilities.

**Video.** Each 224×224 face goes through an ImageNet-initialised EfficientNet-B0 (1280-d → 256-d). Four faces plus a `[CLS]` token pass through two Transformer encoder blocks (8 heads). Training: AdamW, mixed precision, 3 epochs with a frozen backbone, then full fine-tuning. Temperature scaling (T = 1.3151) is fitted on the validation set.

> **Limitation:** the training data are still images, so each training "sequence" is one image plus three random images of the same class. The Transformer therefore learns to judge a set of faces together. It does **not** learn temporal cues such as flicker or lip motion.

## Repository layout

```
backend/
  api.py                    FastAPI gateway: /predict/audio, /predict/video, /health
  audio_deepfake/           step1–5: dataset check, features, training, evaluation, prediction
  video_deepfake/           model/, step3–6: training, calibration, evaluation, prediction
prism_deepfake_homepage.html   front end (calls http://localhost:8000)
prism-video-backend/        earlier EfficientNet-B4 prototype on Celeb-DF v2 (not used by the app)
```

## Run it

```bash
pip install -r requirements.txt
cd backend
uvicorn api:app --host 0.0.0.0 --port 8000
```

Then open `prism_deepfake_homepage.html` in a browser.

- The audio model (`backend/audio_deepfake/model/audio_deepfake_model.joblib`) is included in the repo.
- To retrain or re-evaluate the audio model, download FoR-norm and run `audio_deepfake/step1` to `step4` in order. `step2` rebuilds the feature files, which are not stored in the repo.
- The video checkpoint (`backend/video_deepfake/model/checkpoints/calibrated_model.pth`) is **not** in the repo. Train it with `video_deepfake/step3_train.py` and `step4_calibrate.py`. Without it, `/predict/video` returns HTTP 503.

## Datasets

- **FoR-norm**: Fake-or-Real speech dataset, normalised version (Reimao & Tzerpos, 2019).
- **140k Real and Fake Faces** (Kaggle, xhlulu): FFHQ photographs and StyleGAN faces.

## Status and next steps

| Feature | Status |
|---|---|
| Audio and video verdicts with calibrated probabilities | Working |
| Combined audio-video verdict; audio track of uploaded videos | Not yet |
| Video benchmarks (e.g. FaceForensics++) | Not yet |
| Whisper / wav2vec 2.0 audio embeddings | Planned (front-end labels only) |

## Team

Elsa Bency · Manosh S · Rohan Luckose · Ruhani Raman
Guide: Prof. Bhagyashree Kulkarni, Dept. of CSE (Data Science), Dayananda Sagar College of Engineering, Bengaluru

A paper describing this work is in preparation.

## License

MIT
