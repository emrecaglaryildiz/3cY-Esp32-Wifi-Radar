# Adım 1 — Donanım doğrulama
python scripts/00_smoke_test.py --port COM3 --seconds 10

# Adım 2 — Veri toplama (her etiket için 3-5 tekrar önerilir)
python scripts/01_collect_csi.py --port COM3 --label empty --duration 30
python scripts/01_collect_csi.py --port COM3 --label one_person --duration 30
python scripts/01_collect_csi.py --port COM3 --label two_persons --duration 30

# Adım 3 — Ön işleme
python scripts/02_preprocess.py

# Adım 4 — Eğitim
python scripts/03_train.py

# Adım 5 — Canlı GUI
python scripts/04_realtime_gui.py --port COM3



------------------


#v2 scriptlerde:

# 1) Ön işleme (yeni)
python scripts/02_preprocess_v2.py

# 2) Eğitim (yeni)
python scripts/03_train_v2.py

# 3) Canlı GUI
python scripts/04_realtime_gui_v2.py --port COM3 --model cnn
# veya RF ile:
python scripts/04_realtime_gui_v2.py --port COM3 --model rf
