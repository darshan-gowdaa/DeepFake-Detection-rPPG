import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

_cuda_dir = os.path.join(os.path.dirname(__file__), '.venv', 'Lib', 'site-packages', 'nvidia', 'cuda_runtime')
if os.path.isdir(_cuda_dir) and 'CUDA_PATH' not in os.environ:
    os.environ['CUDA_PATH'] = _cuda_dir

for d in [
    os.path.join(os.path.dirname(__file__), '.venv', 'Lib', 'site-packages', 'nvidia', p, 'bin')
    for p in ['cuda_nvrtc', 'cuda_runtime']
]:
    if os.path.isdir(d):
        try:
            os.add_dll_directory(d)
        except AttributeError:
            pass
        os.environ['PATH'] = d + ';' + os.environ['PATH']

from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import joblib
try:
    from ask_feature import final_rppg as fe
except ImportError:
    import final_rppg as fe
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/upload'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

model = load_model('models/bi-lstm_97_2.keras')
scaler = joblib.load('models/scaler7.pkl')
max_length = 59  # as per your model

@app.route('/')
def home():
    return render_template("frontend.html")

@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['video']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Extract features using your rPPG-based pipeline
    bvp = fe.VideoProcessor(filepath)
    success = bvp.process()
    if not success or bvp.filtered_patch_bvps is None:
        return jsonify({'error': 'Failed to extract rPPG physiological signals from video'}), 422
    se = fe.FeatureEngine(bvp.filtered_patch_bvps)
    be = se.create_features()
    feature = np.array(be)
    max_length = 59
    padded = pad_sequences([feature], maxlen=max_length, padding='post', dtype='float32')
    reshaped = padded.reshape(-1, 12)
    scaled = scaler.transform(reshaped).reshape(1, max_length, 12)

    # Predict
    prediction = model.predict(scaled)[0][0]
    label = "FAKE" if prediction > 0.5 else "REAL"
    confidence = round(prediction * 100 if label == "FAKE" else (1 - prediction) * 100, 2)

    return jsonify({'label': label, 'confidence': confidence})

if __name__ == '__main__':
    app.run(debug=True)
