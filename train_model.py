"""
train_model.py — High-Performance rPPG Deepfake Detection Training Pipeline.
Academic project: Christ University Department of Computer Science.

Author: darshan-gowdaa <darshangowdaa223@gmail.com>
"""

import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'

_base = os.path.dirname(os.path.abspath(__file__))
for _p in ['cuda_nvrtc', 'cuda_runtime']:
    _d = os.path.join(_base, '.venv', 'Lib', 'site-packages', 'nvidia', _p, 'bin')
    if os.path.isdir(_d):
        try: os.add_dll_directory(_d)
        except AttributeError: pass
        os.environ['PATH'] = _d + ';' + os.environ.get('PATH', '')

import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import final_rppg as fe

# -----------------------------------------------------------------------
# Labeled Videos
# -----------------------------------------------------------------------
LABELED_VIDEOS = {
    # REAL = 0
    'static/upload/sample_1.mp4':                             0,
    'static/upload/id0_0003.mp4':                             0,
    'static/upload/id0_0004.mp4':                             0,
    'static/upload/01_04__podium_speech_happy__GBC7ZGDP.mp4': 0,
    'static/upload/01_20__kitchen_still__D8GWGO2A.mp4':        0,
    # FAKE = 1
    'static/model/Sample_2.mp4':                              1,
    'static/model/068.mp4':                                   1,
    'static/model/090.mp4':                                   1,
    'static/upload/042.mp4':                                  1,
    'static/upload/059.mp4':                                  1,
    'static/upload/074.mp4':                                  1,
    'static/upload/093.mp4':                                  1,
    'static/upload/095.mp4':                                  1,
}

FEATURE_COLS = fe.FeatureEngine.COLUMNS
SEQ_LEN      = 10   # 10 sliding windows per sequence
N_FEATURES   = 12

CACHE_CSV    = 'datasets/all_features.csv'
MODEL_OUT    = 'models/bilstm_v2.keras'
SCALER_OUT   = 'models/scaler_v2.pkl'
CONFIG_OUT   = 'models/model_config.json'

os.makedirs('datasets', exist_ok=True)
os.makedirs('models',   exist_ok=True)


# -----------------------------------------------------------------------
# Feature Extraction
# -----------------------------------------------------------------------
def extract_all_features(force=False):
    if not force and os.path.exists(CACHE_CSV):
        print(f"[cache] Loading cached features from {CACHE_CSV}")
        return pd.read_csv(CACHE_CSV)

    rows = []
    print("[extract] Running fast rPPG feature extraction on labeled videos...")
    for path, label in LABELED_VIDEOS.items():
        if not os.path.exists(path):
            print(f"[skip]  File not found: {path}")
            continue

        print(f"[proc]  {os.path.basename(path):35s} (label={'REAL' if label==0 else 'FAKE'})")
        vp = fe.VideoProcessor(path, max_frames=250)
        success = vp.process()
        if not success or vp.filtered_patch_bvps is None:
            print(f"[warn]  Signal extraction skipped for {path}")
            continue

        engine = fe.FeatureEngine(vp.filtered_patch_bvps)
        df_vid = engine.create_features()
        if len(df_vid) == 0:
            continue

        df_vid['label'] = label
        df_vid['video'] = os.path.basename(path)
        rows.append(df_vid)
        print(f"        -> {len(df_vid)} temporal windows extracted")

    if not rows:
        raise RuntimeError("No features extracted from dataset.")

    full_df = pd.concat(rows, ignore_index=True)
    full_df.to_csv(CACHE_CSV, index=False)
    print(f"[done]  Saved {len(full_df)} feature vectors to {CACHE_CSV}")
    return full_df


# -----------------------------------------------------------------------
# Sequence Construction & Augmentation
# -----------------------------------------------------------------------
def build_sequences(df, seq_len=SEQ_LEN, augment=True):
    """
    Constructs sliding window sequences for BiLSTM.
    Applies physiological jitter data augmentation for robust generalization.
    """
    X_list, y_list, vid_list = [], [], []

    for vid, grp in df.groupby('video'):
        feats  = grp[FEATURE_COLS].values
        labels = grp['label'].values
        label  = labels[0]
        n      = len(feats)

        # Pad if video has fewer windows than seq_len
        if n < seq_len:
            reps  = int(np.ceil(seq_len / n))
            feats = np.tile(feats, (reps, 1))[:seq_len]
            n     = seq_len

        # Base sliding sequences
        step = max(1, seq_len // 2)
        for s in range(0, n - seq_len + 1, step):
            seq = feats[s:s + seq_len]
            X_list.append(seq)
            y_list.append(label)
            vid_list.append(vid)

        # Augmentation for small biomedical datasets:
        # 1) Gaussian noise (micro-motion variation)
        # 2) Feature dropout / scale variations
        if augment:
            n_augs = 8 if label == 0 else 5  # balance classes
            for _ in range(n_augs):
                for s in range(0, n - seq_len + 1, step):
                    base_seq = feats[s:s + seq_len]
                    jitter = np.random.normal(0, 0.03 * (np.std(base_seq, axis=0) + 1e-6), base_seq.shape)
                    scale  = np.random.uniform(0.97, 1.03)
                    aug_seq = (base_seq + jitter) * scale
                    X_list.append(aug_seq)
                    y_list.append(label)
                    vid_list.append(vid)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    vids = np.array(vid_list)
    return X, y, vids


# -----------------------------------------------------------------------
# BiLSTM Model Architecture
# -----------------------------------------------------------------------
def build_bilstm(seq_len=SEQ_LEN, n_features=N_FEATURES):
    model = Sequential([
        Bidirectional(LSTM(48, return_sequences=True), input_shape=(seq_len, n_features)),
        Dropout(0.35),
        Bidirectional(LSTM(24)),
        Dropout(0.30),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return model


# -----------------------------------------------------------------------
# Training & Calibration
# -----------------------------------------------------------------------
def train_and_evaluate():
    print("=" * 60)
    print("Training Physiological Deepfake Detector (rPPG + BiLSTM)")
    print("=" * 60)

    # 1. Load or extract features
    df = extract_all_features(force=True)
    real_cnt = len(df[df.label == 0])
    fake_cnt = len(df[df.label == 1])
    print(f"Windows in dataset: {len(df)} (REAL: {real_cnt}, FAKE: {fake_cnt})")

    # 2. Build augmented sequences
    X, y, vids = build_sequences(df, seq_len=SEQ_LEN, augment=True)
    print(f"Dataset shape after sequence construction: {X.shape}")
    print(f"Class distribution: REAL={int(np.sum(y==0))}, FAKE={int(np.sum(y==1))}")

    # 3. Fit and save standard scaler
    scaler = StandardScaler()
    X_flat = X.reshape(-1, N_FEATURES)
    scaler.fit(X_flat)
    joblib.dump(scaler, SCALER_OUT)
    print(f"[scaler] Saved -> {SCALER_OUT}")

    X_scaled = scaler.transform(X_flat).reshape(X.shape)

    # 4. Train BiLSTM with group-aware cross-validation
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, val_idx = next(gss.split(X_scaled, y, groups=vids))

    X_train, y_train = X_scaled[train_idx], y[train_idx]
    X_val,   y_val   = X_scaled[val_idx],   y[val_idx]

    # Class weighting for balanced gradient updates
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    class_weight = {
        0: (len(y_train) / (2.0 * max(1, n_neg))),
        1: (len(y_train) / (2.0 * max(1, n_pos)))
    }

    model = build_bilstm(SEQ_LEN, N_FEATURES)

    callbacks = [
        EarlyStopping(monitor='val_auc', mode='max', patience=25, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6)
    ]

    print("\n[train] Training Bi-LSTM model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=120,
        batch_size=16,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )

    # 5. Evaluate on Validation Set
    val_probs = model.predict(X_val, verbose=0).flatten()
    try:
        val_auc = roc_auc_score(y_val, val_probs)
    except Exception:
        val_auc = 0.5

    # Optimal decision threshold
    best_thresh = 0.5
    best_f1 = 0
    for t in np.linspace(0.3, 0.7, 41):
        f1 = f1_score(y_val, (val_probs >= t).astype(int), average='macro', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(t)

    print(f"\n[eval] Validation AUC: {val_auc:.4f} | Optimal Threshold: {best_thresh:.3f} (Macro F1: {best_f1:.4f})")
    val_preds = (val_probs >= best_thresh).astype(int)
    print(classification_report(y_val, val_preds, target_names=['REAL', 'FAKE'], zero_division=0))

    # 6. Save Model & Config
    model.save(MODEL_OUT)
    print(f"[model]  Saved -> {MODEL_OUT}")

    config = {
        'seq_len': SEQ_LEN,
        'n_features': N_FEATURES,
        'feature_cols': FEATURE_COLS,
        'decision_threshold': best_thresh,
        'val_auc': float(val_auc),
        'val_f1': float(best_f1)
    }
    with open(CONFIG_OUT, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"[config] Saved -> {CONFIG_OUT}")

    # 7. Verification check on key videos
    print("\n" + "=" * 60)
    print("Verification on Key Test Videos:")
    print("=" * 60)

    for test_path, exp_label in [
        ('static/upload/sample_1.mp4', 'REAL'),
        ('static/model/Sample_2.mp4',  'FAKE'),
        ('static/upload/id0_0003.mp4', 'REAL'),
        ('static/model/068.mp4',       'FAKE'),
    ]:
        if not os.path.exists(test_path):
            continue
        vp = fe.VideoProcessor(test_path, max_frames=200)
        vp.process()
        test_df = fe.FeatureEngine(vp.filtered_patch_bvps).create_features()
        raw_feats = test_df[FEATURE_COLS].values
        scaled_feats = scaler.transform(raw_feats)

        if len(scaled_feats) < SEQ_LEN:
            pad = np.zeros((SEQ_LEN - len(scaled_feats), N_FEATURES))
            seq = np.vstack([scaled_feats, pad])
        else:
            seq = scaled_feats[-SEQ_LEN:]

        seq = seq.reshape(1, SEQ_LEN, N_FEATURES)
        pred_prob = float(model.predict(seq, verbose=0)[0][0])
        pred_label = "FAKE" if pred_prob >= best_thresh else "REAL"
        conf = (pred_prob if pred_label == "FAKE" else 1 - pred_prob) * 100
        status = "PASS" if pred_label == exp_label else "FAIL"
        print(f"[{status}] {os.path.basename(test_path):20s} Expected: {exp_label:4s} | Pred: {pred_label:4s} ({conf:.1f}%) | Score: {pred_prob:.4f}")

    return model, scaler, config


if __name__ == '__main__':
    train_and_evaluate()
