import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

# Ensure CUDA runtime and NVRTC DLLs are discovered on Windows if available in venv
_cuda_runtime_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.venv', 'Lib', 'site-packages', 'nvidia', 'cuda_runtime')
if os.path.isdir(_cuda_runtime_dir) and 'CUDA_PATH' not in os.environ:
    os.environ['CUDA_PATH'] = _cuda_runtime_dir

for _d in [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '.venv', 'Lib', 'site-packages', 'nvidia', _p, 'bin')
    for _p in ['cuda_nvrtc', 'cuda_runtime']
]:
    if os.path.isdir(_d):
        try:
            os.add_dll_directory(_d)
        except AttributeError:
            pass
        os.environ['PATH'] = _d + ';' + os.environ.get('PATH', '')

import pyVHR as vhr
import numpy as np
from pyVHR.BVP import *
import matplotlib.pyplot as plt
from scipy.signal import welch
import pandas as pd
import antropy as ant
import nolds
import cv2

# -----------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------
MAX_FRAMES   = 300   # Cap video at 300 frames (~10s @ 30fps) for fast inference
WSIZE        = 6     # Window size in seconds (6s gives responsive multi-window analysis)
PATCH_STRIDE = 5     # Stride to subsample facial patches for sub-second feature extraction


class VideoProcessor:
    """Processes face videos to extract BVP signals via rPPG (CHROM method)."""

    def __init__(self, video_path, max_frames=MAX_FRAMES):
        self.video_path = video_path
        self.max_frames = max_frames
        self.fps = None
        self.filtered_patch_bvps = None   # shape: (windows, patches, time_points)
        self.windowed_patch_sig  = None
        self.filtered_windowed_patch_sig = None

    def _cap_video(self):
        """Write a temporary file capped at max_frames if video is longer."""
        cap = cv2.VideoCapture(self.video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if total <= self.max_frames or total <= 0:
            return self.video_path

        tmp_path = self.video_path + '_capped_tmp.mp4'
        cap = cv2.VideoCapture(self.video_path)
        fps_orig = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(tmp_path, fourcc, fps_orig, (w, h))
        count = 0
        while count < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
            count += 1
        cap.release()
        out.release()
        return tmp_path

    def process(self):
        """Full rPPG processing pipeline. Returns True on success."""
        tmp_path = None
        try:
            proc_path = self._cap_video()
            if proc_path != self.video_path:
                tmp_path = proc_path

            self.fps = vhr.extraction.get_fps(proc_path)
            if self.fps is None or self.fps <= 0:
                self.fps = 30.0

            sig_extract = vhr.extraction.SignalProcessing()
            sig_extract.choose_cuda_device(0)
            sig_extract.set_skin_extractor(vhr.extraction.SkinExtractionConvexHull('GPU'))
            vhr.extraction.SkinProcessingParams.RGB_LOW_TH  = 0
            vhr.extraction.SkinProcessingParams.RGB_HIGH_TH = 240

            landmarks = (
                vhr.extraction.MagicLandmarks.cheek_left_top
                + vhr.extraction.MagicLandmarks.forehead_center
                + vhr.extraction.MagicLandmarks.forehoead_right
                + vhr.extraction.MagicLandmarks.cheek_right_top
                + vhr.extraction.MagicLandmarks.forehead_left
                + vhr.extraction.MagicLandmarks.nose
            )
            sig_extract.set_landmarks(landmarks)
            sig_extract.set_square_patches_side(80.0)

            patch_sig = sig_extract.extract_patches(proc_path, "squares", "mean")

            self.windowed_patch_sig, _timeES = vhr.extraction.sig_windowing(
                patch_sig, WSIZE, 1, self.fps
            )

            self.filtered_windowed_patch_sig = vhr.BVP.apply_filter(
                self.windowed_patch_sig, vhr.BVP.rgb_filter_th,
                params={'RGB_LOW_TH': 0, 'RGB_HIGH_TH': 230}
            )

            patch_bvps = RGB_sig_to_BVP(
                self.filtered_windowed_patch_sig, self.fps,
                device_type='cuda', method=cupy_CHROM
            )

            self.filtered_patch_bvps = vhr.BVP.apply_filter(
                patch_bvps, BPfilter,
                params={'order': 6, 'minHz': 0.75, 'maxHz': 4.0, 'fps': self.fps}
            )
            self.filtered_patch_bvps = np.asarray(self.filtered_patch_bvps)
            return True

        except Exception as e:
            print(f"Error processing {os.path.basename(self.video_path)}: {e}")
            return False
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    def video_visualize(self):
        return vhr.plot.display_video(self.video_path)

    def visualize_windowed_signal(self):
        w = np.random.randint(0, len(self.windowed_patch_sig))
        vhr.plot.visualize_windowed_sig(self.windowed_patch_sig, w)

    def visualize_filtered_windowed_sig(self):
        w = np.random.randint(0, len(self.filtered_windowed_patch_sig))
        vhr.plot.visualize_windowed_sig(self.filtered_windowed_patch_sig, w)

    def visualize_bvps(self):
        w = np.random.randint(0, len(self.filtered_patch_bvps))
        vhr.plot.visualize_BVPs(self.filtered_patch_bvps, w)


# -----------------------------------------------------------------------
class FeatureEngine:
    """Extracts 12 highly discriminative physiological features per window."""

    COLUMNS = [
        'ZCR', 'Mobility', 'Complexity', 'SpectralEntropy',
        'ApproxEntropy', 'PetrosianFD', 'HiguchiFD', 'KatzFD',
        'DFA', 'SVDAvg',
        'CorrMean', 'CorrStd',
    ]

    def __init__(self, bvp_data):
        """
        Args:
            bvp_data: np.ndarray shape (windows, patches, time_points)
        """
        self.bvp = np.asarray(bvp_data)
        self.feature_df = None

    def create_features(self):
        """Extract features; returns DataFrame with COLUMNS."""
        features = []
        for window in self.bvp:
            intra = self._get_intra_features(window)   # 10 values
            inter = self._get_inter_features(window)   # 2 values
            features.append(np.concatenate([intra, inter]))

        self.feature_df = pd.DataFrame(features, columns=self.COLUMNS)
        return self.feature_df

    def _get_intra_features(self, window):
        """10 intra-patch features averaged over spatial samples across face."""
        # Subsample patches across facial ROIs for high-speed calculation (~0.3s)
        patches = window[::PATCH_STRIDE]
        feats = []
        for patch in patches:
            sig = np.asarray(patch, dtype=np.float64).flatten()

            # Zero-crossing rate
            zcr = len(np.where(np.diff(np.sign(sig)))[0]) / max(len(sig), 1)

            # Hjorth parameters
            mobility, complexity = ant.hjorth_params(sig)

            # Spectral entropy (Welch PSD)
            nperseg_val = min(64, len(sig))
            _, psd = welch(sig, fs=30, nperseg=nperseg_val)
            psd_norm = psd / (psd.sum() + 1e-12)
            spectral_ent = -np.sum(psd_norm * np.log2(psd_norm + 1e-10))

            # Approximate entropy (O(n) fast physiological complexity)
            app_ent = ant.app_entropy(sig)

            # Fractal dimensions
            p_fd    = ant.petrosian_fd(sig)
            higuchi = ant.higuchi_fd(sig)
            katz    = ant.katz_fd(sig)

            # DFA (long-range correlation)
            dfa_val = nolds.dfa(sig)

            # SVD-based pulse energy
            _, s, _ = np.linalg.svd(sig.reshape(-1, 1), full_matrices=False)
            svd_avg = float(np.mean(s))

            feats.append([zcr, mobility, complexity, spectral_ent, app_ent,
                          p_fd, higuchi, katz, dfa_val, svd_avg])

        return np.mean(feats, axis=0)

    def _get_inter_features(self, window):
        """2 inter-patch spatial correlation features (vectorized BLAS, 0.001s)."""
        # Pearson cross-correlation across all facial patches
        corr = np.corrcoef(window)
        tri = np.triu_indices(corr.shape[0], k=1)
        corr_vals = corr[tri]
        # Clean any NaN values if zero variance in a patch
        corr_vals = corr_vals[~np.isnan(corr_vals)]
        if len(corr_vals) == 0:
            return [0.0, 0.0]
        return [float(np.mean(corr_vals)), float(np.std(corr_vals))]

    def save_features(self, filename):
        if self.feature_df is not None:
            self.feature_df.to_csv(filename, index=False)
        else:
            raise ValueError("Run create_features() first")
