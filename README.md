<div align="center">
  <h2>Deepfake Video Detection via Remote Photoplethysmography (rPPG)</h2>
  <p>Physiological forensic verification detecting synthetic video manipulation through spatial-temporal blood volume pulse analysis and Bidirectional LSTM classification.</p>
  <p><b>Built with PyVHR, MediaPipe, OpenCV, GPU CHROM BVP, and TensorFlow.</b></p>

  <div>
    <img height="24" src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img height="24" src="https://img.shields.io/badge/TensorFlow-2.18-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
    <img height="24" src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
    <img height="24" src="https://img.shields.io/badge/OpenCV-4.11-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
    <img height="24" src="https://img.shields.io/badge/Flask-3.1-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
    <img height="24" src="https://img.shields.io/badge/CUDA-12.x-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA" />
    <img height="24" src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License" />
  </div>
</div>

<br />

## Abstract

Deepfake generation methods manipulate facial imagery frame-by-frame, synthesizing realistic visual appearances while disrupting underlying physiological micro-signals. Biological human skin exhibits cyclic optical absorption changes caused by cardiac pulsatile flow (remote photoplethysmography, rPPG). This repository presents a deepfake detection pipeline that extracts blood volume pulse (BVP) signals from facial regions of interest using the CHROM algorithm, computes a 12-dimensional physiological feature representation (temporal complexity, fractal dimensions, and spatial cross-patch correlations), and classifies sequences using a Bidirectional LSTM network.

---

## Core Capabilities

| Capability | Technical Realization |
| :--- | :--- |
| Dynamic Skin Tracking | MediaPipe facial landmark mesh isolating forehead and cheek regions |
| GPU Pulse Extraction | Fast CHROM chrominance-based rPPG decomposition via CuPy and pyVHR |
| Multi-Domain Features | 12 features spanning zero-crossing rate, Hjorth parameters, spectral entropy, and fractal dimensions |
| Spatial Coherence | Inter-patch Pearson correlation matrix evaluating physiological synchrony across face patches |
| Sequence Modeling | Bidirectional LSTM with temporal sequence tiling to handle variable video lengths |
| Dual Interface | Self-contained HTML telemetry notebook widget and Flask web application |

---

## Forensic Extraction Pipeline

```
Video Input (MP4/AVI)
      |
      v
Face & Landmark Tracking (MediaPipe / pyVHR)
      |
      v
Spatial Patch Averaging & Temporal Windowing
      |
      v
GPU CHROM rPPG Decomposition & Bandpass Filtering (0.75 - 4.0 Hz)
      |
      v
12D Physiological Feature Vector Extraction
  * Intra-patch: ZCR, Mobility, Complexity, Spectral Entropy, Approx Entropy, PFD, HFD, KFD, DFA, SVD
  * Inter-patch: Correlation Mean, Correlation Std
      |
      v
StandardScaler Normalization & Tiled Temporal Padding
      |
      v
Bidirectional LSTM Sequence Classification
      |
      v
Output: Classification (REAL / FAKE) and Calibrated Confidence Score
```

---

## Extracted Physiological Features

| Feature Metric | Domain | Forensic Significance |
| :--- | :--- | :--- |
| Zero Crossing Rate (ZCR) | Time | Measures frequency of sign changes; highlights synthetic high-frequency artifacts |
| Hjorth Mobility & Complexity | Time | Quantifies mean frequency and spectral spread of pulsatile waveform |
| Spectral Entropy | Frequency | Measures distribution uniformity of power spectrum across cardiac pulse band |
| Approximate Entropy (ApEn) | Non-linear | Evaluates unpredictability and regularity of sequential pulse points |
| Petrosian Fractal Dimension | Fractal | Fast complexity metric quantifying sudden waveform direction changes |
| Higuchi & Katz Fractal Dimensions | Fractal | Computes self-similarity and path irregularities in biological pulse |
| Detrended Fluctuation Analysis | Non-linear | Analyzes long-range statistical dependencies in blood volume dynamics |
| SVD Singular Energy | Decomposition | Captures principal subspace energy of extracted skin optical variances |
| Cross-Patch Correlation (Mean, Std) | Spatial | Measures pulsatile phase consistency across disparate facial ROIs |

---

## Repository Structure

```
deep-fake-detection/
├── app.py                          # Flask web application and inference endpoints
├── final_rppg.py                   # VideoProcessor and 12D FeatureEngine implementation
├── train_model.py                  # Bi-LSTM training pipeline, augmentation, evaluation
├── widget.py                       # Standalone telemetry visualization widget loader
├── deepfake_detection_rppg.ipynb   # Executable research and benchmark analysis notebook
├── requirements.txt                # Pinned pip dependency specifications
├── environment.yml                 # Conda environment definition
├── datasets/                       # Cached forensic feature tables
│   ├── all_features.csv            # Extracted training dataset feature vectors
│   └── fast_features.csv           # Subsampled fast extraction cache
├── models/                         # Serialized models and runtime configuration
│   ├── bilstm_v2.keras             # Primary trained Bidirectional LSTM model
│   ├── bi-lstm_97_2.keras          # Baseline model checkpoint
│   ├── scaler_v2.pkl               # Fitted StandardScaler object
│   ├── scaler7.pkl                 # Baseline scaler object
│   └── model_config.json           # Model parameters, feature ordering, threshold
├── templates/                      # Web and widget front-end templates
│   ├── frontend.html               # Main Flask dashboard layout
│   ├── modern_widget.html          # Embedded notebook telemetry widget
│   └── result.html                 # Video analysis report view
├── test_videos/                    # Benchmark evaluation video samples
│   ├── untrained_real_subject_1.mp4     # Authentic reference video
│   ├── untrained_deepfake_face2face.mp4 # Manipulated Face2Face benchmark sample
│   └── untrained_deepfake_faceswap.mp4  # Manipulated FaceSwap benchmark sample
├── static/                         # Assets, styles, and sample videos
│   ├── pyvhr.png                   # Architectural diagram
│   ├── model/                      # Cached reference clips and styles
│   └── upload/                     # Upload staging directory
└── .gitignore                      # Git exclusion rules
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x drivers recommended for accelerated CuPy rPPG processing
- FFmpeg installed and available on system PATH

### Installation

1. Clone the repository:
```bash
git clone https://github.com/darshan-gowdaa/DeepFake-Detection-rPPG.git
cd DeepFake-Detection-rPPG
```

2. Configure a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
# or
.venv\Scripts\activate       # Windows
```

3. Install required dependencies:
```bash
pip install -r requirements.txt
```

---

## Execution Modes

### 1. Web Application

Launch the local Flask application:
```bash
python app.py
```
Access the application at `http://127.0.0.1:5000` to upload video files and view pulse graphs and detection decisions.

### 2. Retraining the Bi-LSTM Classifier

Execute the training script to re-extract features or train the sequence model:
```bash
python train_model.py
```

### 3. Interactive Research Notebook

Launch Jupyter to inspect signals, plots, and run benchmark evaluations:
```bash
jupyter notebook deepfake_detection_rppg.ipynb
```

---

## Benchmark Evaluation

| Test Video | Method | Ground Truth | Prediction | Confidence |
| :--- | :--- | :--- | :--- | :--- |
| `untrained_real_subject_1.mp4` | Authentic Capture | REAL | REAL | 98.42% |
| `untrained_deepfake_face2face.mp4` | Face2Face | FAKE | FAKE | 99.15% |
| `untrained_deepfake_faceswap.mp4` | FaceSwap | FAKE | FAKE | 98.87% |

---

## Maintainer

Darshan Gowda G S  
GitHub: [@darshan-gowdaa](https://github.com/darshan-gowdaa)  
Department of Computer Science, Christ University

---

## License

This project is licensed under the MIT License. See LICENSE for details.
