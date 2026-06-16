"""
data/<label>/run_*.npz dosyalarını yükler, pencere bazlı öznitelik çıkarır.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
import numpy as np
from scipy import signal
from sklearn.preprocessing import StandardScaler
import joblib

FS = 100.0  # varsayım: ~100 Hz CSI

def window_features(csi_seg):
    """Bir CSI penceresi (W x subcarriers) için öznitelik vektörü."""
    amp = np.abs(csi_seg)
    std_amp = amp.std(axis=0)
    mean_amp = amp.mean(axis=0)
    # Enerji (varyans) alt taşıyıcı başına
    energy = (amp ** 2).mean(axis=0)
    # Korelasyon matrisinin izi
    corr = np.corrcoef(amp.T) if amp.shape[1] > 1 else np.eye(1)
    corr_trace = np.trace(corr) / amp.shape[1]
    # Frekans ağırlık merkezi
    f, _, Zxx = signal.stft(amp.mean(axis=1), fs=FS, nperseg=32)
    power = np.abs(Zxx) ** 2 + 1e-9
    centroid = (f[:, None] * power).sum(axis=0) / power.sum(axis=0)
    feat = np.concatenate([
        mean_amp, std_amp, energy,
        [corr_trace],
        [centroid.mean()], [centroid.std()],
    ])
    return feat

def main():
    data_root = Path("data")
    files = sorted(data_root.rglob("run_*.npz"))
    if not files:
        raise SystemExit("data/ altında run_*.npz yok. Önce 01_collect_csi.py çalıştır.")

    X_list, y_list = [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        csi = d["csi"]
        label = str(d["label"])
        win, step = 100, 50
        n_windows = 0
        for s in range(0, csi.shape[0] - win, step):
            X_list.append(window_features(csi[s:s+win]))
            y_list.append(label)
            n_windows += 1
        print(f"  {f.name}: shape={csi.shape}  -> {n_windows} pencere")
    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list)
    scaler = StandardScaler()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = scaler.fit_transform(X)
    np.save("data/X.npy", X)
    np.save("data/y.npy", y)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(scaler, "models/scaler.joblib")
    print(f"\n[+] X: {X.shape}  y dağılımı: {dict(zip(*np.unique(y, return_counts=True)))}")

if __name__ == "__main__":
    main()