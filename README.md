#Proje Yapısı

esp-radar-emrey/
├── venv/                        # Python sanal ortam
├── data/
│   ├── empty/                   # Boş oda CSI kayıtları (.npz)
│   ├── one_person/              # 1 kişi varlığı kayıtları
│   └── two_persons/             # 2 kişi varlığı kayıtları
├── models/
│   ├── cnn1d.pt                 # PyTorch model (1D-CNN)
│   ├── rf.joblib                # RandomForest model
│   ├── scaler.joblib            # RobustScaler (öznitelik normalizasyonu)
│   └── classes.joblib           # Sınıf etiketleri
├── scripts/
│   ├── common.py                # CSI parser + seri port
│   ├── 00_smoke_test.py         # Donanım doğrulama
│   ├── 01_collect_csi.py        # Etiketli veri toplama
│   ├── 02_preprocess.py         # Öznitelik çıkarma
│   ├── 03_train.py              # RF + CNN eğitimi
│   └── 04_realtime_gui.py       # PySide6 canlı GUI
├── firmware/
│   └── app_main.c               # ESP32 CSI firmware (değiştirilmiş)
├── requirements.txt
└── README.md
