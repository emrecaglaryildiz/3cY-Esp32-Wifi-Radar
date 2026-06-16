"""
3 sınıflı (empty / one / two) eğitim. RandomForest + 1D-CNN.
"""
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

X = np.load("data/X.npy")
y_raw = np.load("data/y.npy", allow_pickle=True)
classes = sorted(set(y_raw.tolist()))
y = np.array([classes.index(v) for v in y_raw], dtype=np.int64)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# ---- Random Forest ----
rf = RandomForestClassifier(n_estimators=300, max_depth=14, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
print("\n[Random Forest]")
print(classification_report(y_test, pred_rf, target_names=classes))
joblib.dump(rf, "models/rf.joblib")

# ---- 1D-CNN ----
device = "cuda" if torch.cuda.is_available() else "cpu"
class CNN1D(nn.Module):
    def __init__(self, in_dim, n_class):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
            nn.AdaptiveAvgPool1d(32), nn.Flatten(),
            nn.Linear(64*32, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_class),
        )
    def forward(self, x): return self.net(x.unsqueeze(1))

model = CNN1D(X.shape[1], len(classes)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()
loader = DataLoader(
    TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
    batch_size=64, shuffle=True,
)
for epoch in range(25):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward(); opt.step()
        total += loss.item() * xb.size(0)
    print(f"epoch {epoch+1:02d}  loss={total/len(X_train):.4f}")
model.eval()
with torch.no_grad():
    pred_cnn = model(torch.tensor(X_test).to(device)).argmax(1).cpu().numpy()
print("\n[1D-CNN]")
print(classification_report(y_test, pred_cnn, target_names=classes))

torch.save({"state_dict": model.state_dict(), "in_dim": X.shape[1], "classes": classes},
           "models/cnn1d.pt")
joblib.dump(classes, "models/classes.joblib")
print("\n[+] Modeller kaydedildi: models/")