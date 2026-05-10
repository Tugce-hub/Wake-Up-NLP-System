# Mimari Tasarım ve Akış Şeması
## Hey Pakize - Wake Word Detection Projesi

Bu doküman, projeyi uçtan uca açıklayan teknik mimariyi ve veri akışını özetler.

---

## 1. Dizin ve Ortam Yapısı

**Soru: `.venv` nerede olmalı?**
Şu anki konumu (`WakeUpProject/.venv`) **doğru bir yaklaşımdır**. Python projelerinde sanal ortam (`.venv` veya `venv`) genellikle projenin en üst kök dizininde durur, kaynak kodların bulunduğu klasörün (`hey_pakize/`) **dışında** (yanında) yer alır.

Bu sayede:
1. `hey_pakize/` dizini sadece **kaynak kodları** ve **proje verilerini** barındırır (temiz kalır).
2. GitHub gibi versiyon kontrol sistemlerine aktarırken `.venv`'i ve `.DS_Store` gibi Mac sistem dosyalarını `.gitignore` içine eklemek daha güvenli ve okunaklı olur.

**Temizlenmiş Proje Ağacı:**
```text
WakeUpProject/
├── .venv/                      # Python sanal ortamı (Doğru konum)
└── hey_pakize/                 # Kaynak kodlar ve veriler
    ├── data/                   # Ham ses verileri (positive/negative)
    ├── augmented/              # Veri artırımı (augmentation) çıktıları
    ├── features/               # Çıkarılan öznitelikler (features_mfcc39.csv)
    ├── models/                 # Eğitilmiş SVM modeli ve Scaler (pkl)
    ├── notebooks/              # Eğitim scriptleri (03_full_pipeline.py, 04_train_svm.py)
    ├── reports/                # Eğitim ve hata analiz raporları
    ├── voice/                  # Yanıt ses dosyası (buyrun_dinliyorum.wav)
    ├── realtime_detector.py    # Terminal tabanlı canlı test
    └── gui.py                  # CustomTkinter masaüstü arayüzü
```

*(Not: Streamlit için yazılan `app.py` ve sistemin oluşturduğu gizli `.DS_Store` çöp dosyaları temizlenmiştir).*

---

## 2. Eğitim (Training) Akış Şeması

```mermaid
graph TD
    A[Ham Ses Verisi] -->|librosa.load| B[Zaman Uzayı Sinyali 16kHz]
    B -->|VAD - top_db=20| C[Konuşma Başlangıç Hizalaması]
    C -->|Augmentation| D[Kayıt Çoğaltma]
    
    subgraph Augmentation [Veri Artırımı - 7 Varyasyon]
    D1[Orijinal] 
    D2[White Noise %2, %5]
    D3[Pitch Shift ±2]
    D4[Time Stretch 0.9, 1.1]
    D --> D1 & D2 & D3 & D4
    end
    
    D1 & D2 & D3 & D4 --> E[Pad/Crop 2.0 Saniye]
    
    E -->|librosa.feature| F[39-Boyutlu Özellik Çıkarımı]
    
    subgraph Feature Extraction [STFT Tabanlı MFCC]
    F1[13 MFCC]
    F2[13 Delta]
    F3[13 Delta-Delta]
    F --> F1 & F2 & F3
    end
    
    F1 & F2 & F3 -->|Zaman ekseni = 87 Frame| G[Matris: 39 x 87]
    G -->|Flatten| H[1D Vektör: 3393 Özellik]
    H -->|CSV Export| I[features_mfcc39.csv]
    
    I -->|Standartlaştırma| J[StandardScaler Fit]
    J -->|Eğitim| K[SVM RBF Kernel]
    K --> L[svm_model.pkl & scaler.pkl]
```

---

## 3. Gerçek Zamanlı Çıkarım (Inference) Akışı

Masaüstü uygulaması (`gui.py`) veya terminal kodu çalıştırıldığında sistem şu akışı izler:

```mermaid
graph TD
    A[Mikrofon - sounddevice] -->|Background Thread| B[RingBuffer 32000 Örnek]
    B -->|Her 500ms'de bir| C[AudioQueue]
    
    C -->|Main Thread| D{Sessizlik Kontrolü}
    D -->|RMS < 0.005| E[Gürültü/Sessizlik: Atla]
    D -->|RMS >= 0.005| F[VAD + Pad/Crop]
    
    F --> G[Özellik Çıkarımı - 3393 Boyut]
    G --> H[Scaler Transform]
    H --> I[SVM Tahmini: predict_proba]
    
    I --> J{P_Wake > 0.85}
    J -->|Hayır| K[Dinlemeye Devam Et]
    J -->|Evet| L[Wake Word Tetiklendi]
    
    L --> M[Arayüzü Güncelle & Yeşil Animasyon]
    M --> N[afplay: buyrun_dinliyorum.wav]
    N -->|2.5 Sn Cooldown| K
```

---

## 4. Mimari Tasarım Detayları

Sistem **"Gömülü Sistemlere Uygun Yaklaşım"** (Embedded-friendly) prensibiyle tasarlanmıştır. Bu yüzden derin öğrenme (CNN/RNN) yerine, hesaplama maliyeti çok daha düşük olan **SVM (Destek Vektör Makineleri)** tercih edilmiştir.

### 4.1. Veri Hazırlama ve Özellik Çıkarımı (Feature Engineering)
Derin öğrenme modelleri genellikle ham spektrogramları (Zaman x Frekans görüntüsü) alıp sınıflandırmayı kendi içinde öğrenir. SVM gibi sığ (shallow) modeller ise güçlü ve ayırt edici özelliklere (features) ihtiyaç duyar.

Bu sistemde şu özellikler seçilmiştir:
* **Audio Window:** 2 saniye (16 kHz = 32.000 örnek).
* **MFCC (13 adet):** İnsan sesinin spektral zarfını (tınısını) tanımlar.
* **Delta (13 adet):** MFCC'lerin birinci türevi. Zamana bağlı frekans değişimlerini (konuşma hızını, geçişleri) temsil eder.
* **Delta-Delta (13 adet):** MFCC'lerin ikinci türevi. Hızlanma/yavaşlama gibi dinamikleri yakalar.
* **Toplam 39 Kanal:** Klasik konuşma tanıma (ASR) sistemlerinin altın standardıdır.

**Zaman Ortalaması Yok (No Time-Pooling):** Çoğu basit sınıflandırıcı tüm zaman boyunca özelliklerin ortalamasını alarak (mean) boyut düşürür. Bu proje zaman serisi bütünlüğünü korumak adına ortalama almaz; `[39 özellik x 87 stft çerçevesi]` matrisini direkt düzleştirerek (flatten) `3393` boyutlu tek bir vektör elde eder. Bu işlem modelin "Hey Pakize" kelimesinin **fonetik sırasını ve ritmini** ezberlemesini sağlar.

### 4.2. Asenkron (Threaded) Çıkarım Mimarisi
Canlı mikrofon ölçümünde sesin aralıksız kaydedilmesi kritik önem taşır:
1. **Thread 1 (C/C++ Audio API - sd.InputStream):** Yalnızca mikrofon tamponunu (buffer) okuyup bellek içi RingBuffer'a (kuyruğa) iter. İşi hesaplama yapmak değildir, sadece veri toplar. 
2. **Thread 2 (Inference Loop):** `gui.py` içerisindeki bu döngü (loop), her 500 ms'de bir kuyruktaki son 2 saniyeyi analiz eder (Sliding window). Arayüzü (GUI) kilitlemez.
3. **Thread 3 (UI / CustomTkinter):** Ekrandaki animasyonları akıcı olarak saniyede 60 kare hızında çizer.

### 4.3. Neden Streamlit Yerine Masaüstü GUI?
Streamlit sunucu-istemci (client-server) mimarisine sahip standart tarayıcı uygulamaları üretir. Tarayıcıların güvenlik kısıtlamaları mikrofon erişimi için sürekli WebRTC paketleri göndermeyi gereksiz karmaşıklaştırır. `customtkinter` (veya `pygame` vb) kullanan saf masaüstü (desktop) uygulamaları **donanım ses kartına sıfır gecikme (zero latency) ile doğrudan** bağlanır.
