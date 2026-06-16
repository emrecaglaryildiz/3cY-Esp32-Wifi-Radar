# 📡 ESP32 WiFi CSI — Human Presence Detection (PoC)

> **Yazar:** Emre Yıldız — Senior IT Specialist  
> **Alan:** IoT, Network Systems, Wireless Security  
> **Proje Türü:** Wireless Sensing (WiFi CSI) — Beamforming Information tabanlı

WiFi sinyallerinin vücut tarafından yansıtılması / bozulması ilkesini kullanarak, **ortamda insan varlığını tespit eden** bir Proof-of-Concept. ESP32-DevKitC V1, üzerinde çalışan `esp-csi` firmware'i ile router'ın yayınladığı paketlerin **Channel State Information (CSI)** verisini toplar; Python tarafında bu veri işlenir ve makine öğrenmesi modelleri ile sınıflandırılır.

---

## 🗂️ Proje Klasör Yapısı
esp-radar-emrey/
│
├── venv/ # Python sanal ortam (sanal kütüphane deposu)
│
├── data/ # Toplanan ham CSI verileri ve işlenmiş setler
│ ├── empty/ # Boş oda CSI kayıtları
│ │ └── run_<tarih><saat>.npz
│ ├── one_person/ # 1 kişi varlığında CSI kayıtları
│ │ └── run<tarih><saat>.npz
│ └── two_persons/ # 2 kişi varlığında CSI kayıtları
│ └── run<tarih>_<saat>.npz
│
├── models/ # Eğitilmiş makine öğrenmesi modelleri
│ ├── cnn1d.pt # PyTorch 1D-CNN modeli
│ ├── rf.joblib # RandomForest modeli
│ ├── scaler.joblib # Öznitelik normalleştirme scaler'ı
│ └── classes.joblib # Sınıf etiketleri listesi
│
├── scripts/ # Python boru hattı scriptleri
│ ├── common.py # CSI parser + seri port yardımcıları
│ ├── 00_smoke_test.py # Donanım/seri port hızlı doğrulama
│ ├── 01_collect_csi.py # Etiketli CSI verisi toplama
│ ├── 02_preprocess.py # Öznitelik çıkarma + veri temizleme
│ ├── 03_train.py # Model eğitimi (RF + 1D-CNN)
│ └── 04_realtime_gui.py # Canlı tahmin GUI'si (PySide6)
│
├── firmware/ # ESP32 firmware dosyaları
│ └── app_main.c # Değiştirilmiş csi_recv/main/app_main.c
│
├── requirements.txt # Python bağımlılıkları

---

