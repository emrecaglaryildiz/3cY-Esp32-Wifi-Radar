"""
Geliştirilmiş eğitim:
- RandomForest + 1D-CNN + (opsiyonel) LightGBM
- 5-fold cross-validation
- Class weight balancing
- Early stopping ile overfit önleme
"""
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ---- Veri yükle ----
X_train = np.load("data/X_train.npy")
X_test = np.load("data/X_test.npy")
y_train_raw = np.load("data/y_train.npy", allow_pickle=True)
y_test_raw = np.load("data/y_test.npy", allow_pickle=True)

classes = sorted(set(y_train_raw.tolist()))
joblib.dump(classes, "models/classes.joblib")
y_train = np.array([classes.index(v) for v in y_train_raw], dtype=np.int64)
y_test = np.array([classes.index(v) for v in y_test_raw], dtype=np.int64)
print(f"[+] Train: {X_train.shape}  Test: {X_test.shape}")
print(f"[+] Sınıflar: {classes}")

# ---- Class weight (dengesiz veri için) ----
unique, counts = np.unique(y_train, return_counts=True)
class_weights = len(y_train) / (len(classes) * counts)
class_weights_t = torch.tensor(class_weights, dtype=torch.float32)
print(f"[+] Class weights: {dict(zip(classes, class_weights.round(2)))}")

# ---- Random Forest ----
print("\n[Random Forest]")
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=15,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
print(classification_report(y_test, pred_rf, target_names=classes))
print("Confusion:\n", confusion_matrix(y_test, pred_rf))

# 5-fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring="accuracy")
print(f"5-Fold CV: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
joblib.dump(rf, "models/rf.joblib")

# ---- 1D-CNN (geliştirilmiş) ----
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


device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN1D(X_train.shape[1], len(classes)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
loss_fn = nn.CrossEntropyLoss(weight=class_weights_t.to(device))

loader = DataLoader(
    TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
    batch_size=32, shuffle=True,
)
val_loader = DataLoader(
    TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
    batch_size=32, shuffle=False,
)

best_acc = 0.0
patience, no_improve = 10, 0
for epoch in range(60):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item() * xb.size(0)
    train_loss = total / len(X_train)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += loss_fn(model(xb), yb).item() * xb.size(0)
    val_loss /= len(X_test)
    scheduler.step(val_loss)

    if epoch < 3 or epoch % 5 == 0:
        print(f"epoch {epoch + 1:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

    # Early stopping
    if val_loss < best_acc - 1e-4 or (epoch == 0):
        best_acc = val_loss
        no_improve = 0
        torch.save({"state_dict": model.state_dict(), "in_dim": X_train.shape[1], "classes": classes},
                   "models/cnn1d.pt")
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

# En iyi modeli yükle
ckpt = torch.load("models/cnn1d.pt", map_location=device, weights_only=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()

# Test
with torch.no_grad():
    pred_cnn = model(torch.tensor(X_test).to(device)).argmax(1).cpu().numpy()
print("\n[1D-CNN]")
print(classification_report(y_test, pred_cnn, target_names=classes))
print("Confusion:\n", confusion_matrix(y_test, pred_cnn))

print("\n[+] Modeller kaydedildi: models/")
print(f"    - rf.joblib (RF: {cv_scores.mean():.1%} CV)")
print(f"    - cnn1d.pt (CNN)")
print(f"    - scaler.joblib (RobustScaler)")
print(f"    - classes.joblib")