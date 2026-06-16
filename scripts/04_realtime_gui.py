"""
WiFi CSI — Canlı Tahmin GUI (PySide6 uyumlu, kararlı versiyon)
Kullanım: python scripts/04_realtime_gui.py --port COM3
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
from PySide6.QtGui import QShortcut, QKeySequence    # <-- PySide6 doğru import
from scipy import signal as sp

# Proje kökünü path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common import parse_csi_line, open_serial


# ==================== Model ====================
class CNN1D(nn.Module):
    def __init__(self, in_dim, n_class):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
            nn.AdaptiveAvgPool1d(32), nn.Flatten(),
            nn.Linear(64 * 32, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_class),
        )
    def forward(self, x):
        return self.net(x.unsqueeze(1))


def load_models():
    classes_raw = joblib.load("models/classes.joblib")
    classes = classes_raw if isinstance(classes_raw, list) else list(classes_raw)
    scaler = joblib.load("models/scaler.joblib")
    ckpt = torch.load("models/cnn1d.pt", map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
        in_dim = ckpt.get("in_dim", state["net.0.weight"].shape[1])
    else:
        state = ckpt
        in_dim = state["net.0.weight"].shape[1]

    model = CNN1D(in_dim=in_dim, n_class=len(classes))
    model.load_state_dict(state)
    model.eval()
    return classes, scaler, model, in_dim


# ==================== Port ====================
ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--baud", type=int, default=921600)
args = ap.parse_args()

print("[*] Modeller yükleniyor...")
classes, scaler, model, in_dim = load_models()
print(f"[+] Sınıflar: {classes}  |  Öznitelik boyutu: {in_dim}")

ser = open_serial(args.port, args.baud)
print(f"[+] {args.port} açıldı")


# ==================== GUI ====================
app = QtWidgets.QApplication(sys.argv)
win = pg.GraphicsLayoutWidget(show=True, title="WiFi CSI — Presence Detection (PoC)")
win.resize(1100, 700)
win.setBackground("#101010")

# ---- Heatmap ----
heatmap_plot = win.addPlot(row=0, col=0, title="CSI Amplitude Heatmap (128 subcarrier × time)")
heatmap_img = pg.ImageItem()
heatmap_img.setColorMap(pg.colormap.get("viridis", source="matplotlib"))
heatmap_plot.addItem(heatmap_img)
heatmap_img.setImage(np.zeros((128, 100)))

# ---- Sınıf olasılık çubukları ----
p2 = win.addPlot(row=1, col=0, title="Sınıf Olasılıkları")
p2.setYRange(0, 1)
p2.setXRange(-0.5, len(classes) - 0.5)
bars = pg.BarGraphItem(x=np.arange(len(classes)), height=np.zeros(len(classes)),
                       width=0.6, brush=pg.mkBrush("#3aa6ff"))
p2.addItem(bars)
p2.getAxis("bottom").setTicks([list(zip(range(len(classes)), classes))])

# ---- Zaman serisi ----
p3 = win.addPlot(row=2, col=0, title="Alt Taşıyıcı #0 (son 5s)")
p3.setYRange(0, 100)
curve = p3.plot(pen=pg.mkPen("#ff8a3d", width=2))
ts_buf = deque(maxlen=500)

# ---- Durum çubuğu (LabelItem - setStyleSheet YOK, HTML kullan) ----
status = win.addLabel(text="Hazır...", row=3, col=0)
status.setAttr("size", "12pt")
status.setText(
    '<span style="color:#fff;background:#222;padding:6px;font-size:13px;">'
    'Hazır...  Klavye: 0/1 GT etiket için'
    '</span>'
)

# ---- Klavye kısayolları (PySide6 QShortcut) ----
gt = {"label": -1}
def set_label(i):
    gt["label"] = i
    status.setText(
        f'<span style="color:#fff;background:#222;padding:6px;font-size:13px;">'
        f'GT etiket ayarlandı: <b>{classes[i]}</b>'
        f'</span>'
    )

keys = [QtCore.Qt.Key_0, QtCore.Qt.Key_1, QtCore.Qt.Key_2, QtCore.Qt.Key_3]
for i in range(len(classes)):
    QShortcut(QKeySequence(keys[i]), win, activated=lambda i=i: set_label(i))


# ==================== Veri Tamponları ====================
heat_buf = deque(maxlen=100)
win_buf = deque(maxlen=100)
FPS = {"n": 0, "t0": time.time()}


# ==================== Update Loop ====================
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

    # Heatmap güncelle
    heat_buf.append(amp)
    if len(heat_buf) >= 50:
        heatmap_img.setImage(np.array(heat_buf).T)

    # Zaman serisi
    ts_buf.append(amp[0])
    curve.setData(np.array(ts_buf))

    # Sınıf tahmini
    win_buf.append(amp)
    if len(win_buf) >= 50:
        seg = np.array(win_buf)
        f, _, Zxx = sp.stft(seg.mean(axis=1), fs=100.0, nperseg=32)
        power = np.abs(Zxx) ** 2 + 1e-9
        centroid = (f[:, None] * power).sum(axis=0) / power.sum(axis=0)

        try:
            if seg.shape[1] > 1:
                corr = np.corrcoef(seg.T)
                corr_trace = np.trace(corr) / seg.shape[1]
            else:
                corr_trace = 0.0
        except Exception:
            corr_trace = 0.0

        feat = np.concatenate([
            seg.mean(axis=0), seg.std(axis=0), (seg ** 2).mean(axis=0),
            [corr_trace], [centroid.mean()], [centroid.std()],
        ]).astype(np.float32)
        feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

        if feat.shape[0] != in_dim:
            status.setText(
                f'<span style="color:#f55;background:#222;padding:6px;font-size:13px;">'
                f'Boyut uyumsuz! feat={feat.shape[0]} beklenen={in_dim}</span>'
            )
            return

        feat_scaled = scaler.transform(feat.reshape(1, -1))
        with torch.no_grad():
            probs = torch.softmax(model(torch.tensor(feat_scaled, dtype=torch.float32)), dim=1).numpy()[0]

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


timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(20)

print("\n[+] GUI açılıyor. Klavyeden 0/1 ile ground-truth etiket atayabilirsin.")
print("[+] Çıkmak için pencereyi kapat.")
QtWidgets.QApplication.instance().exec()
ser.close()