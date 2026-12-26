<div align="center">

![DeepFake-Detection-rPPG — Biometric Video Forensics](docs/screens/readme-hero.svg)

<br/>

<sub>Physiological deepfake video detector that extracts facial blood volume pulse (BVP) signals via GPU CHROM rPPG, computes 12 temporal/frequency/fractal/spatial descriptors, and classifies sequences with a Bidirectional LSTM — paired with a Flask web interface, Jupyter research notebook, and standalone telemetry widget.</sub>

<br/><br/>

<p align="center">
  <a href="https://github.com/darshan-gowdaa/DeepFake-Detection-rPPG/stargazers">
    <img src="https://shieldcn.dev/github/stars/darshan-gowdaa/DeepFake-Detection-rPPG.svg?mode=dark&radius=999&font=geist&split=true&height=28&fontSize=12&labelColor=0F172A&labelTextColor=F8FAFC&color=06B6D4&valueColor=083344&logo=github&logoColor=67E8F9" alt="Stars"/>
  </a>
  <a href="https://github.com/darshan-gowdaa/DeepFake-Detection-rPPG/network/members">
    <img src="https://shieldcn.dev/github/forks/darshan-gowdaa/DeepFake-Detection-rPPG.svg?mode=dark&radius=999&font=geist&split=true&height=28&fontSize=12&labelColor=0F172A&labelTextColor=F8FAFC&color=10B981&valueColor=052E16&logo=git&logoColor=6EE7B7" alt="Forks"/>
  </a>
  <a href="requirements.txt">
    <img src="https://shieldcn.dev/badge/Python-3.10%2B-0EA5E9.svg?mode=dark&radius=999&font=geist&split=true&height=28&fontSize=12&labelColor=0F172A&labelTextColor=F8FAFC&color=0EA5E9&valueColor=082F49&logo=python&logoColor=7DD3FC" alt="Python 3.10+"/>
  </a>
  <a href="requirements.txt">
    <img src="https://shieldcn.dev/badge/TensorFlow-2.18.0-F97316.svg?mode=dark&radius=999&font=geist&split=true&height=28&fontSize=12&labelColor=0F172A&labelTextColor=F8FAFC&color=F97316&valueColor=FFFFFF&logo=tensorflow&logoColor=FDBA74" alt="TensorFlow 2.18.0"/>
  </a>
  <a href="requirements.txt">
    <img src="https://shieldcn.dev/badge/PyTorch-2.14.1-F43F5E.svg?mode=dark&radius=999&font=geist&split=true&height=28&fontSize=12&labelColor=0F172A&labelTextColor=F8FAFC&color=F43F5E&valueColor=FFFFFF&logo=pytorch&logoColor=FDA4AF" alt="PyTorch 2.14.1"/>
  </a>
  <a href="requirements.txt">
    <img src="https://shieldcn.dev/badge/OpenCV-4.11-14B8A6.svg?mode=dark&radius=999&font=geist&split=true&height=28&fontSize=12&labelColor=0F172A&labelTextColor=F8FAFC&color=14B8A6&valueColor=042F2E&logo=opencv&logoColor=5EEAD4" alt="OpenCV 4.11"/>
  </a>
  <a href="requirements.txt">
    <img src="https://shieldcn.dev/badge/Flask-3.1.0-38BDF8.svg?mode=dark&radius=999&font=geist&split=true&height=28&fontSize=12&labelColor=0F172A&labelTextColor=F8FAFC&color=38BDF8&valueColor=082F49&logo=flask&logoColor=BAE6FD" alt="Flask 3.1.0"/>
  </a>
  <a href="requirements.txt">
    <img src="https://shieldcn.dev/badge/CUDA-12.x%20(CuPy%2013.3)-10B981.svg?mode=dark&radius=999&font=geist&split=true&height=28&fontSize=12&labelColor=0F172A&labelTextColor=F8FAFC&color=10B981&valueColor=052E16&logo=nvidia&logoColor=6EE7B7" alt="CUDA 12.x / CuPy 13.3"/>
  </a>
</p>

<br/>

**[Quick start](#getting-started)** · **[Run the web app](#usage)** · **[Inspect notebook results](#recorded-notebook-evaluation)**

<sub>[Overview](#overview) · [Pipeline & architecture](#pipeline--architecture) · [Physiological features](#12-dimensional-physiological-features) · [Screenshots](#screenshots--outputs) · [Repository structure](#repository-structure) · [Getting started](#getting-started) · [Usage](#usage) · [Evaluation](#recorded-notebook-evaluation) · [Limitations](#notes--limitations) · [Maintainer](#maintainer)</sub>

</div>

---

## Overview

Generative video manipulation alters facial pixels frame by frame, which often breaks subtle cardiac-driven optical changes in human skin. This repository uses **remote photoplethysmography (rPPG)** via `pyVHR` and GPU-accelerated `cupy_CHROM` to extract blood volume pulse (BVP) signals from tracked facial patches, summarizes each 6-second window with **12 physiological features**, and feeds normalized 10-window sequences into a **TensorFlow/Keras Bidirectional LSTM** (`models/bilstm_v2.keras`).

| Component | Implementation |
| :--- | :--- |
| Skin & ROI tracking | `pyVHR` + MediaPipe landmarks across forehead, bilateral cheeks, and nose (`80 px` square patches, `SkinExtractionConvexHull('GPU')`) |
| BVP extraction | `cupy_CHROM` on CUDA device `0` over `6 s` windows (`1 s` stride), bandpass filtered to `0.75–4.0 Hz` (`order=6`) |
| Feature engineering | 10 intra-patch descriptors (`PATCH_STRIDE=5`) + 2 vectorized inter-patch Pearson correlation metrics (`FeatureEngine`) |
| Sequence classifier | Keras `Sequential`: `BiLSTM(48, return_sequences=True)` → `Dropout(0.35)` → `BiLSTM(24)` → `Dropout(0.30)` → `Dense(16, relu)` → `Dense(1, sigmoid)` (`67,301` total params, `22,433` trainable) |
| Normalization & padding | `StandardScaler` (`models/scaler_v2.pkl`) with periodic tiling (`padding_mode: "tile"`) when fewer than `10` windows exist |
| Interfaces | Flask API & dashboard (`app.py`, `templates/frontend.html`), Jupyter notebook (`deepfake_detection_rppg.ipynb`), standalone widget (`widget.py`, `templates/modern_widget.html`) |

---

## Pipeline & Architecture

<div align="center">
  <img src="static/pyvhr.png" alt="pyVHR rPPG extraction architecture comparing deep learning and traditional ROI patch methods" width="100%" />
  <br/>
  <sub>rPPG signal extraction workflow diagram from <code>static/pyvhr.png</code> (ROI selection, patch RGB averaging, CHROM projection, and post-filtering).</sub>
</div>

<br/>

```mermaid
flowchart LR
  V["Video (MP4/AVI)"] --> C["Frame cap (250–300 frames)"]
  C --> R["pyVHR ROI tracking (6 facial regions)"]
  R --> W["Windowing (6 s, RGB filter 0–230)"]
  W --> B["GPU cupy_CHROM + BP filter (0.75–4.0 Hz)"]
  B --> F["FeatureEngine (12D descriptors / window)"]
  F --> S["StandardScaler + tiled padding (10×12)"]
  S --> M["Bi-LSTM (models/bilstm_v2.keras)"]
  M --> O["JSON verdict (REAL / FAKE + score)"]
```

| Stage | Module | Key Parameters |
| :--- | :--- | :--- |
| Frame capping | `final_rppg.VideoProcessor._cap_video` | `MAX_FRAMES=300` default (`250` in `app.py` / `train_model.py`, `200` in notebook verification) |
| Windowing & filtering | `final_rppg.VideoProcessor.process` | `WSIZE=6`, `RGB_LOW_TH=0`, `RGB_HIGH_TH=240` (skin) / `230` (windowed), `BPfilter(order=6, 0.75–4.0 Hz)` |
| Feature extraction | `final_rppg.FeatureEngine.create_features` | `PATCH_STRIDE=5`, Welch PSD `nperseg=min(64, len(sig))`, `fs=30` |
| Inference | `app._predict_video` | `SEQ_LEN=10`, `N_FEATURES=12`, `decision_threshold=0.5` (`models/model_config.json`) |

---

## 12-Dimensional Physiological Features

Exact column order from `FeatureEngine.COLUMNS` and `models/model_config.json`:

| # | Feature | Scope | Domain | Source |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `ZCR` | Intra-patch | Time | Zero-crossing rate (`np.diff(np.sign(sig))`) |
| 2 | `Mobility` | Intra-patch | Time | `antropy.hjorth_params` |
| 3 | `Complexity` | Intra-patch | Time | `antropy.hjorth_params` |
| 4 | `SpectralEntropy` | Intra-patch | Frequency | Shannon entropy of Welch PSD |
| 5 | `ApproxEntropy` | Intra-patch | Non-linear | `antropy.app_entropy` |
| 6 | `PetrosianFD` | Intra-patch | Fractal | `antropy.petrosian_fd` |
| 7 | `HiguchiFD` | Intra-patch | Fractal | `antropy.higuchi_fd` |
| 8 | `KatzFD` | Intra-patch | Fractal | `antropy.katz_fd` |
| 9 | `DFA` | Intra-patch | Non-linear | `nolds.dfa` (detrended fluctuation analysis) |
| 10 | `SVDAvg` | Intra-patch | Decomposition | Mean singular value of reshaped pulse vector |
| 11 | `CorrMean` | Inter-patch | Spatial | Mean upper-triangular Pearson correlation across ROIs |
| 12 | `CorrStd` | Inter-patch | Spatial | Std of upper-triangular Pearson correlation across ROIs |

---

## Screenshots & Outputs

Real captures rendered directly from the committed templates in headless Chromium, plus real matplotlib outputs saved inside `deepfake_detection_rppg.ipynb`.

### Telemetry Widget (`templates/modern_widget.html`)

<div align="center">
  <img src="docs/screens/telemetry-widget.png" alt="rPPG Physiological Authenticity Engine dark glassmorphism upload widget" width="90%" />
  <br/>
  <sub>Standalone telemetry widget loaded by <code>widget.py</code> (dark slate canvas, pipeline step tracking, emerald ready status).</sub>
</div>

### Flask Web Dashboard (`templates/frontend.html`)

| Hero View (1280 × 800) | Video Upload Panel (1280 × 800) |
| :---: | :---: |
| <img src="docs/screens/dashboard-desktop.png" alt="Flask dashboard hero screen in dark matrix cyan theme" width="100%" /> | <img src="docs/screens/dashboard-scan.png" alt="Flask dashboard Neural Media Scan video upload tab" width="100%" /> |
| **Landing view** served at `GET /` by `app.py` | **Video scan tab** calling `POST /predict` |

### Notebook Signal & Verification Plots (`deepfake_detection_rppg.ipynb`)

| Extracted BVP Waveforms (Real vs Fake) | Statistical Feature Distributions |
| :---: | :---: |
| <img src="docs/screens/bvp-waveforms.png" alt="Comparative cheek and forehead BVP waveforms for real vs synthetic video" width="100%" /> | <img src="docs/screens/feature-distributions.png" alt="Histograms comparing six physiological features across real and fake windows" width="100%" /> |
| **Cell 10 output** — Window 0 cheek & forehead ROI BVP | **Cell 12 output** — 59 cached windows (`datasets/all_features.csv`) |

<div align="center">
  <img src="docs/screens/verification-dashboard.png" alt="8-video verification bar chart and sigmoid score distribution vs 0.5 threshold" width="96%" />
  <br/>
  <sub><strong>Cell 18 output</strong> — Recorded predictions and sigmoid scores vs the <code>0.5</code> decision boundary on the 8-video notebook set.</sub>
</div>

---

## Repository Structure

```text
DeepFake-Detection-rPPG/
├── app.py                              # Flask server (GET /, POST /predict) on port 5000
├── final_rppg.py                       # VideoProcessor (GPU CHROM rPPG) & 12D FeatureEngine
├── train_model.py                      # Bi-LSTM training, jitter augmentation & GroupShuffleSplit eval
├── widget.py                           # Loader for templates/modern_widget.html (Jupyter / HTML)
├── ask_feature/                        # Convenience package re-exporting VideoProcessor & FeatureEngine
│   ├── __init__.py
│   └── final_rppg.py
├── deepfake_detection_rppg.ipynb       # Executable research notebook with saved signal plots
├── requirements.txt                    # Primary pinned pip dependencies (CUDA 12 stack)
├── environment.yml                     # Legacy Conda environment snapshot (Python 3.9 / CUDA 11.3)
├── datasets/
│   ├── all_features.csv                # 59 extracted windows (19 REAL, 40 FAKE) across 13 videos
│   └── fast_features.csv               # 32 subsampled windows (9 REAL, 23 FAKE)
├── models/
│   ├── bilstm_v2.keras                 # Primary trained Bi-LSTM model
│   ├── bi-lstm_97_2.keras              # Baseline model checkpoint fallback
│   ├── scaler_v2.pkl                   # Primary fitted StandardScaler
│   ├── scaler7.pkl                     # Baseline scaler fallback
│   └── model_config.json               # seq_len, n_features, feature_cols, decision_threshold
├── templates/
│   ├── frontend.html                   # Flask main dashboard UI
│   ├── modern_widget.html              # Self-contained dark glassmorphism telemetry widget
│   └── result.html                     # Empty placeholder (0 bytes)
├── static/
│   ├── pyvhr.png                       # pyVHR rPPG pipeline diagram
│   ├── model/                          # Sample manipulated clips (068, 090, 156, Sample_2) & style.css
│   └── upload/                         # Upload directory + committed sample_1.mp4 & Sample_2.mp4
├── test_videos/
│   ├── untrained_real_subject_1.mp4
│   ├── untrained_deepfake_face2face.mp4
│   └── untrained_deepfake_faceswap.mp4
└── docs/screens/                       # README vector cover, real UI captures & notebook plots
```

---

## Getting Started

### Prerequisites

- **Python 3.10+** for the `requirements.txt` stack (note `environment.yml` is an older Python `3.9.21` / CUDA `11.3` Conda export)
- **NVIDIA GPU with CUDA 12.x** drivers for `cupy-cuda12x==13.3.0` and `SkinExtractionConvexHull('GPU')`
- **FFmpeg** available on `PATH` for video decoding

### Installation

```bash
git clone https://github.com/darshan-gowdaa/DeepFake-Detection-rPPG.git
cd DeepFake-Detection-rPPG

python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows PowerShell

pip install -r requirements.txt
```

> [!NOTE]
> The active inference and training code (`app.py`, `train_model.py`, `final_rppg.py`) runs on **TensorFlow 2.18.0 / Keras 3.7.0**, **CuPy 13.3.0**, **pyVHR 2.0**, **MediaPipe 0.10.20**, and **OpenCV 4.11.0.86**. `torch==2.14.1` and `torchvision==0.29.2` are pinned in `requirements.txt` alongside the ecosystem stack.

---

## Usage

### 1. Run the Flask web app

```bash
python app.py
```

Open `http://127.0.0.1:5000`, switch to the **VIDEO** tab, and upload an MP4/MOV/AVI clip. The server accepts multipart uploads on `POST /predict`:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -F "video=@test_videos/untrained_real_subject_1.mp4"
```

Response schema (`app.py`):

```json
{
  "label": "REAL",
  "confidence": 99.98,
  "score": 0.0002,
  "threshold": 0.5
}
```

*(Example values formatted from notebook Cell 16 output for `sample_1.mp4`; returns HTTP `422` if no valid rPPG signal can be extracted, or `400` if the upload is missing/empty.)*

### 2. Retrain the Bi-LSTM model

```bash
python train_model.py
```

`train_model.py` runs `extract_all_features(force=True)` over the paths defined in `LABELED_VIDEOS` (skipping missing files), builds jitter-augmented 10-window sequences, trains with `GroupShuffleSplit(test_size=0.25, random_state=42)` and class weighting, and writes `models/bilstm_v2.keras`, `models/scaler_v2.pkl`, and `models/model_config.json`.

### 3. Launch the research notebook or inspect widget HTML

```bash
jupyter notebook deepfake_detection_rppg.ipynb
python widget.py    # prints modern_widget.html byte length
```

---

## Recorded Notebook Evaluation

Results recorded directly in `deepfake_detection_rppg.ipynb` (Cell 16 stdout, `models/bilstm_v2.keras`, `max_frames=200`, `decision_threshold=0.5`):

| Video | Ground Truth | Predicted | Sigmoid Score | Confidence |
| :--- | :---: | :---: | :---: | :---: |
| `sample_1.mp4` | REAL | REAL | `0.0002` | `100.0%` |
| `Sample_2.mp4` | FAKE | FAKE | `0.9999` | `100.0%` |
| `id0_0003.mp4` | REAL | REAL | `0.0001` | `100.0%` |
| `id0_0004.mp4` | REAL | REAL | `0.0001` | `100.0%` |
| `068.mp4` | FAKE | FAKE | `0.9999` | `100.0%` |
| `090.mp4` | FAKE | FAKE | `0.9998` | `100.0%` |
| `042.mp4` | FAKE | FAKE | `0.9999` | `100.0%` |
| `059.mp4` | FAKE | FAKE | `0.9999` | `100.0%` |

> [!WARNING]
> **In-sample caveat:** Every filename in the table above is also listed in `LABELED_VIDEOS` inside `train_model.py`, so the `8/8` (`100.0%`) result reflects in-sample notebook verification rather than out-of-distribution generalization. The three untrained clips under `test_videos/` (`untrained_real_subject_1.mp4`, `untrained_deepfake_face2face.mp4`, `untrained_deepfake_faceswap.mp4`) have no recorded evaluation output committed in this repository.

---

## Notes & Limitations

- **Video only:** The Flask backend (`POST /predict`) only implements video rPPG inference. The **IMAGE** tab inside `templates/frontend.html` is a stub that shows an alert.
- **Template copy vs backend:** Static marketing copy inside `templates/frontend.html` mentions CNN/Transformer/VAE and placeholder metrics (`97.2%`, `4.7M+`), which reflect prototype UI text rather than code in `app.py` / `train_model.py`.
- **Widget offline fallback:** When `templates/modern_widget.html` cannot reach `POST /predict` (e.g., standalone notebook preview), its JS generates random placeholder verdict values instead of throwing an error.
- **GPU requirement:** `final_rppg.py` hard-codes `choose_cuda_device(0)`, `SkinExtractionConvexHull('GPU')`, and `device_type='cuda'` with `cupy_CHROM`, so running inference requires an NVIDIA CUDA-capable GPU.
- **Dataset clips:** Only a subset of videos referenced in `train_model.py`'s `LABELED_VIDEOS` are checked into `static/upload/` and `static/model/`; `datasets/all_features.csv` caches all 59 extracted windows.
- **Environment exports:** `requirements.txt` and `environment.yml` diverge (`torch==2.14.1` / CUDA 12 vs `torch==1.9.1` / Python 3.9 / CUDA 11.3). Prefer `requirements.txt` unless reproducing the older Conda environment.

---

## Maintainer

**Darshan Gowda G S** · Department of Computer Science, Christ University  
GitHub: [@darshan-gowdaa](https://github.com/darshan-gowdaa) · Website: [darshan-gowdaa.tech](https://www.darshan-gowdaa.tech/)

## License

No `LICENSE` file is currently included in this repository. All rights remain reserved by the author unless a license is added.
