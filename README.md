<img width="819" height="542" alt="image" src="https://github.com/user-attachments/assets/6ea4132d-2aa7-4062-8c29-24d7752f646f" />


# 📡 ESP32 WiFi CSI — Human Presence Detection (PoC)

> **Yazar:** Emre Yıldız — Senior IT Specialist  
> **Alan:** IoT, Network Systems, Wireless Security  
> **Proje Türü:** Wireless Sensing (WiFi CSI) — Beamforming Information tabanlı

WiFi sinyallerinin vücut tarafından yansıtılması / bozulması ilkesini kullanarak ortamda insan varlığını tespit eden Proof-of-Concept. ESP32-DevKitC V1 üzerinde çalışan `esp-csi` firmware'i, router'ın yayınladığı paketlerin **Channel State Information (CSI)** verisini toplar; Python tarafında bu veri işlenir ve makine öğrenmesi modelleri ile sınıflandırılır.

---

## 🗂️ Proje Klasör Yapısı

```text
esp-radar-emrey/
│
├── venv/                          # Python sanal ortam
│
├── data/                          # Toplanan ham CSI verileri
│   ├── empty/                     # Boş oda CSI kayıtları
│   │   └── run_<tarih>_<saat>.npz
│   ├── one_person/                # 1 kişi varlığında CSI kayıtları
│   │   └── run_<tarih>_<saat>.npz
│   └── two_persons/               # 2 kişi varlığında CSI kayıtları
│       └── run_<tarih>_<saat>.npz
│
├── models/                        # Eğitilmiş makine öğrenmesi modelleri
│   ├── cnn1d.pt                   # PyTorch 1D-CNN modeli
│   ├── rf.joblib                  # RandomForest modeli
│   ├── scaler.joblib              # Öznitelik normalleştirme scaler'ı
│   └── classes.joblib             # Sınıf etiketleri listesi
│
├── scripts/                       # Python boru hattı
│   ├── common.py                  # CSI parser + seri port yardımcıları
│   ├── 00_smoke_test.py           # Donanım/seri port doğrulama
│   ├── 01_collect_csi.py          # Etiketli CSI veri toplama
│   ├── 02_preprocess.py           # Öznitelik çıkarma + temizleme
│   ├── 03_train.py                # Model eğitimi (RF + 1D-CNN)
│   └── 04_realtime_gui.py         # Canlı tahmin GUI'si (PySide6)
│
├── firmware/                      # ESP32 firmware kaynak kodu
│   └── app_main.c                 # csi_recv örneğinin düzenlenmiş hali
│
├── requirements.txt               # Python bağımlılıkları
└── README.md                      # Bu dosya
