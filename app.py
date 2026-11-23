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
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import joblib
import numpy as np
from tensorflow.keras.models import load_model
import final_rppg as fe

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/upload'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model, scaler, and config
_model_path  = 'models/bilstm_v2.keras' if os.path.exists('models/bilstm_v2.keras') else 'models/bi-lstm_97_2.keras'
_scaler_path = 'models/scaler_v2.pkl'  if os.path.exists('models/scaler_v2.pkl')  else 'models/scaler7.pkl'
_config_path = 'models/model_config.json'

model  = load_model(_model_path)
scaler = joblib.load(_scaler_path)

SEQ_LEN    = model.input_shape[1] if model.input_shape[1] is not None else 10
N_FEATURES = model.input_shape[2] if model.input_shape[2] is not None else 12
THRESHOLD  = 0.5

if os.path.exists(_config_path):
    with open(_config_path, 'r') as f:
        cfg = json.load(f)
        THRESHOLD = cfg.get('decision_threshold', 0.5)


def _predict_video(filepath):
    """Run full rPPG pipeline and return (label, confidence, raw_score)."""
    vp = fe.VideoProcessor(filepath, max_frames=250)
    ok = vp.process()
    if not ok or vp.filtered_patch_bvps is None or len(vp.filtered_patch_bvps) == 0:
        return None, None, None

    feat_df = fe.FeatureEngine(vp.filtered_patch_bvps).create_features()
    if len(feat_df) == 0:
        return None, None, None

    feats = feat_df[fe.FeatureEngine.COLUMNS].values
    n = len(feats)

    # Tiled temporal padding preserves periodic physiological pulse signals
    if n < SEQ_LEN:
        reps = int(np.ceil(SEQ_LEN / n))
        feats = np.tile(feats, (reps, 1))[:SEQ_LEN]
    else:
        feats = feats[-SEQ_LEN:]

    scaled = scaler.transform(feats).reshape(1, SEQ_LEN, N_FEATURES)
    score = float(model.predict(scaled, verbose=0)[0][0])
    label = "FAKE" if score >= THRESHOLD else "REAL"
    confidence = round((score if label == "FAKE" else 1.0 - score) * 100.0, 2)
    return label, confidence, score


@app.route('/')
def home():
    return render_template("frontend.html")


@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    file = request.files['video']
    if not file.filename:
        return jsonify({'error': 'Empty filename'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    label, confidence, score = _predict_video(filepath)
    if label is None:
        return jsonify({'error': 'Could not extract rPPG physiological signals. Ensure face is clearly visible.'}), 422

    return jsonify({
        'label': label,
        'confidence': confidence,
        'score': round(score, 4),
        'threshold': THRESHOLD
    })


if __name__ == '__main__':
    app.run(debug=False, port=5000)
