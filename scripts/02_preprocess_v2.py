"""
Geliştirilmiş ön işleme:
- Kayıt-bazlı train/test split (sızıntıyı önler)
- Zenginleştirilmiş öznitelikler (faz, varyans, spektral, korelasyon)
- Sağlam normalizasyon (NaN/Inf koruması)
- Veri artırma (augmentation) ile efektif set büyütme
"""
from pathlib import Path
import numpy as np
from scipy import signal
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib

FS = 100.0


def window_features(csi_seg):
    """128 alt taşıyıcı × 50 paket penceresi → öznitelik vektörü."""
    csi_seg = np.nan_to_num(csi_seg, nan=0.0, posinf=0.0, neginf=0.0)
    amp = np.abs(csi_seg)
    # Genlik istatistikleri (her alt taşıyıcı için)
    mean_amp = amp.mean(axis=0)
    std_amp = amp.std(axis=0)
    max_amp = amp.max(axis=0)
    energy = (amp ** 2).mean(axis=0)

    # Faz istatistikleri
    phase = np.unwrap(np.angle(csi_seg + 1e-9), axis=0)
    phase_diff = np.diff(phase, axis=0)
    std_phase_diff = phase_diff.std(axis=0)
    mean_phase_diff = phase_diff.mean(axis=0)

    # Frekans domain (STFT)
    f, t, Zxx = signal.stft(amp.mean(axis=1), fs=FS, nperseg=32)
    power = np.abs(Zxx) ** 2 + 1e-9
    centroid = (f[:, None] * power).sum(axis=0) / power.sum(axis=0)
    bandwidth = np.sqrt(((f[:, None] - centroid.mean()) ** 2 * power).sum(axis=0) / power.sum(axis=0))
    spec_entropy = -(power * np.log(power + 1e-9)).sum(axis=0)

    # Korelasyon matrisinin öz değerleri (128x128'in ilk 8 öz değeri)
    if amp.shape[1] > 1:
        try:
            corr = np.corrcoef(amp.T)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            eigvals = np.linalg.eigvalsh(corr)
            eigvals = np.sort(eigvals)[::-1][:8]
        except Exception:
            eigvals = np.zeros(8)
    else:
        eigvals = np.zeros(8)

    feat = np.concatenate([
        mean_amp, std_amp, max_amp, energy,
        std_phase_diff, mean_phase_diff,
        [centroid.mean()], [centroid.std()], [bandwidth.mean()], [spec_entropy.mean()],
        eigvals,
    ])
    return feat


def augment_window(feat, n_augment=2):
    """Basit veri artırma: küçük gürültü + ölçekleme."""
    augmented = [feat]
    rng = np.random.default_rng()
    for _ in range(n_augment):
        # Gürültü ekle
        noise_feat = feat + rng.normal(0, 0.05, size=feat.shape)
        augmented.append(noise_feat)
        # Ölçekleme
        scale = rng.uniform(0.9, 1.1)
        augmented.append(feat * scale)
    return augmented


def main():
    data_root = Path("data")
    files = sorted(data_root.rglob("run_*.npz"))
    if not files:
        raise SystemExit("data/ altında run_*.npz yok.")

    # 1) Tüm pencereleri ve kaynak dosyaları topla
    X_list, y_list, file_ids = [], [], []
    for fid, f in enumerate(files):
        d = np.load(f, allow_pickle=True)
        csi = d["csi"]
        label = str(d["label"])
        win, step = 50, 25
        n_windows = 0
        for s in range(0, csi.shape[0] - win, step):
            X_list.append(window_features(csi[s:s + win]))
            y_list.append(label)
            file_ids.append(fid)
            n_windows += 1
        print(f"  {f.name}: shape={csi.shape}  -> {n_windows} pencere")
    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list)
    file_ids = np.array(file_ids)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"\n[+] Ham öznitelik: {X.shape}")

    # 2) Veri artırma (sadece TRAIN setine uygulanır, aşağıda)
    # 3) RobustScaler (outlier'a dayanıklı)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"[+] Ölçeklenmiş: {X_scaled.shape}  (RobustScaler)")
    print(f"[+] Sınıf dağılımı: {dict(zip(*np.unique(y, return_counts=True)))}")

    # 4) Kayıt-bazlı train/test split
    rng = np.random.default_rng(42)
    unique_files = np.unique(file_ids)
    rng.shuffle(unique_files)
    split = int(0.75 * len(unique_files))
    train_files = set(unique_files[:split])
    test_files = set(unique_files[split:])

    train_mask = np.array([fid in train_files for fid in file_ids])
    test_mask = ~train_mask

    X_train_raw = X[train_mask]
    X_test_raw = X[test_mask]
    y_train = y[train_mask]
    y_test = y[test_mask]
    print(f"\n[+] Train pencereleri: {len(y_train)}  Test pencereleri: {len(y_test)}")
    print(f"    Train dosyaları: {len(train_files)}  Test dosyaları: {len(test_files)}")
    print(f"    Train dağılım: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"    Test dağılım:  {dict(zip(*np.unique(y_test, return_counts=True)))}")

    # 5) Veri artırma (sadece train)
    X_train_aug, y_train_aug = [], []
    for x, lbl in zip(X_train_raw, y_train):
        for aug in augment_window(x, n_augment=2):
            X_train_aug.append(aug)
            y_train_aug.append(lbl)
    X_train_aug = np.vstack(X_train_aug).astype(np.float32)
    y_train_aug = np.array(y_train_aug)
    X_train_aug = np.nan_to_num(X_train_aug, nan=0.0, posinf=0.0, neginf=0.0)

    # 6) Scaler'ı SADECE train'e fit et
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_aug)
    X_test_scaled = scaler.transform(X_test_raw)
    X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    # 7) Kaydet
    Path("models").mkdir(exist_ok=True)
    np.save("data/X_train.npy", X_train_scaled)
    np.save("data/X_test.npy", X_test_scaled)
    np.save("data/y_train.npy", y_train_aug)
    np.save("data/y_test.npy", y_test)
    joblib.dump(scaler, "models/scaler.joblib")
    print(f"\n[+] X_train: {X_train_scaled.shape}  X_test: {X_test_scaled.shape}")
    print("[+] Scaler -> models/scaler.joblib")


if __name__ == "__main__":
    main()