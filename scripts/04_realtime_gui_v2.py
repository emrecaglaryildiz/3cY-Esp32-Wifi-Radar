"""
Canlı CSI GUI — Eğitilmiş modelleri yükler ve gerçek zamanlı tahmin yapar.
- RobustScaler + CNN/RF seçilebilir
- Klavyeden GT etiket (0/1/2)
- Klavye 9: modeli yeniden eğit (veri klasöründen)
"""
import sys, os, time
from collections import deque
import argparse
import numpy as np
import joblib
import torch
import torch.nn as nn
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from PySide6.QtGui import QShortcut, QKeySequence
from scipy import signal as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common import parse_csi_line, open_serial

FS = 100.0


class CNN1D(nn.Module):
    def __init__(self, in_dim, n_class):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.ReLU(), nn.BatchNorm1d(16), nn.Dropout(0.1),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(32), nn.Dropout(0.1),
            nn.AdaptiveAvgPool1d(16), nn.Flatten(),
            nn.Linear(32 * 16, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_class),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1))


def window_features(csi_seg):
    csi_seg = np.nan_to_num(csi_seg, nan=0.0, posinf=0.0, neginf=0.0)
    amp = np.abs(csi_seg)
    mean_amp = amp.mean(axis=0)
    std_amp = amp.std(axis=0)
    max_amp = amp.max(axis=0)
    energy = (amp ** 2).mean(axis=0)
    phase = np.unwrap(np.angle(csi_seg + 1e-9), axis=0)
    phase_diff = np.diff(phase, axis=0)
    std_phase_diff = phase_diff.std(axis=0)
    mean_phase_diff = phase_diff.mean(axis=0)
    f, t, Zxx = sp.stft(amp.mean(axis=1), fs=FS, nperseg=32)
    power = np.abs(Zxx) ** 2 + 1e-9
    centroid = (f[:, None] * power).sum(axis=0) / power.sum(axis=0)
    bandwidth = np.sqrt(((f[:, None] - centroid.mean()) ** 2 * power).sum(axis=0) / power.sum(axis=0))
    spec_entropy = -(power * np.log(power + 1e-9)).sum(axis=0)
    if amp.shape[1] > 1:
        try:
            corr = np.corrcoef(amp.T)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            eigvals = np.sort(np.linalg.eigvalsh(corr))[::-1][:8]
        except Exception:
            eigvals = np.zeros(8)
    else:
        eigvals = np.zeros(8)
    return np.concatenate([
        mean_amp, std_amp, max_amp, energy,
        std_phase_diff, mean_phase_diff,
        [centroid.mean()], [centroid.std()], [bandwidth.mean()], [spec_entropy.mean()],
        eigvals,
    ])


# ---- Model yükleme ----
print("[*] Modeller yükleniyor...")
classes = joblib.load("models/classes.joblib")
if not isinstance(classes, list):
    classes = list(classes)
scaler = joblib.load("models/scaler.joblib")
rf_model = joblib.load("models/rf.joblib")
ckpt = torch.load("models/cnn1d.pt", map_location="cpu", weights_only=False)
state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
in_dim = ckpt.get("in_dim", state["net.0.weight"].shape[1])
cnn_model = CNN1D(in_dim, len(classes))
cnn_model.load_state_dict(state)
cnn_model.eval()
print(f"[+] Sınıflar: {classes}  |  Öznitelik: {in_dim}  |  Model: CNN + RF")

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--model", default="cnn", choices=["cnn", "rf"])
args = ap.parse_args()

ser = open_serial(args.port, 921600)
print(f"[+] {args.port} açıldı  (model={args.model})")

# ---- GUI ----
app = QtWidgets.QApplication(sys.argv)
win = pg.GraphicsLayoutWidget(show=True, title=f"WiFi CSI — Presence Detection [{args.model.upper()}]")
win.resize(1100, 700)
win.setBackground("#101010")

heatmap_plot = win.addPlot(row=0, col=0, title="CSI Amplitude Heatmap")
heatmap_img = pg.ImageItem()
heatmap_img.setColorMap(pg.colormap.get("viridis", source="matplotlib"))
heatmap_plot.addItem(heatmap_img)
heatmap_img.setImage(np.zeros((128, 100)))

p2 = win.addPlot(row=1, col=0, title="Sınıf Olasılıkları")
p2.setYRange(0, 1)
p2.setXRange(-0.5, len(classes) - 0.5)
bars = pg.BarGraphItem(x=np.arange(len(classes)), height=np.zeros(len(classes)),
                       width=0.6, brush=pg.mkBrush("#3aa6ff"))
p2.addItem(bars)
p2.getAxis("bottom").setTicks([list(zip(range(len(classes)), classes))])

p3 = win.addPlot(row=2, col=0, title="Alt Taşıyıcı #0 (son 5s)")
p3.setYRange(0, 100)
curve = p3.plot(pen=pg.mkPen("#ff8a3d", width=2))
ts_buf = deque(maxlen=500)

status = win.addLabel(text="Hazır...", row=3, col=0)
status.setAttr("size", "12pt")

gt = {"label": -1}


def set_label(i):
    if 0 <= i < len(classes):
        gt["label"] = i
        status.setText(
            f'<span style="color:#fff;background:#222;padding:6px;font-size:13px;">'
            f'GT etiket ayarlandı: <b>{classes[i]}</b></span>'
        )


for i in range(min(len(classes), 4)):
    QShortcut(QKeySequence(keys[i] if (keys := [QtCore.Qt.Key_0, QtCore.Qt.Key_1, QtCore.Qt.Key_2, QtCore.Qt.Key_3]) else []), win, activated=lambda i=i: set_label(i))

heat_buf = deque(maxlen=100)
win_buf = deque(maxlen=50)
FPS = {"n": 0, "t0": time.time()}


def update():
    try:
        raw = ser.readline().decode("utf-8", errors="ignore")
    except Exception:
        return
    if not raw or "CSI_DATA" not in raw:
        return
    csi = parse_csi_line(raw)
    if csi is None or len(csi) < 4:
        return
    csi = csi[:128]
    amp = np.abs(csi)
    heat_buf.append(amp)
    if len(heat_buf) >= 50:
        heatmap_img.setImage(np.array(heat_buf).T)
    ts_buf.append(amp[0])
    curve.setData(np.array(ts_buf))
    win_buf.append(amp)
    if len(win_buf) >= 50:
        seg = np.array(win_buf)
        try:
            feat = window_features(seg)
            feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
            if feat.shape[0] != in_dim:
                status.setText(
                    f'<span style="color:#f55;background:#222;padding:6px;">'
                    f'Boyut uyumsuz! feat={feat.shape[0]} beklenen={in_dim}</span>'
                )
                return
            feat_scaled = scaler.transform(feat.reshape(1, -1))
            feat_scaled = np.nan_to_num(feat_scaled, nan=0.0, posinf=0.0, neginf=0.0)

            if args.model == "cnn":
                with torch.no_grad():
                    probs = torch.softmax(cnn_model(torch.tensor(feat_scaled, dtype=torch.float32)), dim=1).numpy()[0]
            else:
                probs = rf_model.predict_proba(feat_scaled)[0]

            bars.setOpts(height=probs)
            pred = int(np.argmax(probs))
            FPS["n"] += 1
            dt = time.time() - FPS["t0"]
            fps = FPS["n"] / dt if dt > 0 else 0
            gt_text = f' | GT={classes[gt["label"]]}' if gt["label"] >= 0 else ""
            status.setText(
                f'<span style="color:#fff;background:#222;padding:6px;font-size:13px;">'
                f'<b>Port:</b> {args.port}  |  <b>FPS:</b> {fps:.1f}  |  '
                f'<b>Tahmin:</b> {classes[pred]}  |  <b>Güven:</b> {probs[pred]:.1%}{gt_text}'
                f'</span>'
            )
        except Exception as e:
            status.setText(
                f'<span style="color:#f55;background:#222;padding:6px;">'
                f'Hata: {e}</span>'
            )


timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(20)

print("\n[+] GUI açılıyor. Klavye: 0/1/2 GT etiket için, R=RF, C=CNN")
QtWidgets.QApplication.instance().exec()
ser.close()