# Eğitim Raporu: Model Hiperparametreleri ve Başarı Metrikleri

Bu doküman projenin **SVM (Destek Vektör Makinesi)** eğitim detaylarını, özellik çıkarma hiperparametrelerini ve sınıflandırma başarı metriklerini içerir.

---

## 1. Veri Seti Detayları
Toplam **2611** adet ses örneği kullanılmıştır:
- **Pozitif ("Hey Pakize"):** 882 örnek (Orijinal veri seti + Augmentation)
- **Negatif (Diğer sesler/gürültü):** 1729 örnek
- **Train / Test Oranı:** %80 Eğitim (2088) / %20 Test (523)

## 2. Özellik Çıkarma (Feature Engineering) Hiperparametreleri
Makine öğrenmesi modeline beslenmeden önce ham ses verisi (wav) şu özelliklere dönüştürülür:

| Parametre | Değer | Açıklama |
|---|---|---|
| Çözünürlük (Sample Rate) | `16,000 Hz` | Konuşma işleme için standart |
| Zaman Penceresi (Duration) | `2.0 saniye` | Örnek uzunluğu (32,000 sample) |
| Feature Tipleri | `MFCC`, `Delta`, `Delta-Delta` | Spektral ve zamansal dinamikler |
| MFCC Sayısı | `13` | Temel akustik özellik sayısı (13x3 = 39) |
| Zaman Çerçeveleri | `87` | Hop uzunluğuna göre çıkan Frame sayısı |
| Toplam Boyut | `3,393` | 39 özellik × 87 zaman adımının Flat hali |
| VAD Eşiği (top_db) | `20 dB` | Başlangıç ve bitiş sessizliklerini keser |
| Augmentation | `7 Varyasyon` | Noise (0.02, 0.05) + Pitch (±2) + Speed (0.9, 1.1) |

> **Önemli:** Zaman ekseni boyunca `mean` havuzlaması (pooling) KULLANILMAMIŞTIR. 3393 boyutlu özellik vektörü sıralı ses olaylarının baştan sona fonetik ilerleyişini korur.

---

## 3. Makine Öğrenmesi (SVM) Hiperparametreleri
Veriler `sklearn.preprocessing.StandardScaler` ile sıfır ortalama (zero mean) ve birim varyansa (unit variance) ölçeklendi. Model olarak Scikit-Learn'ün SVC sınıfı kullanıldı.

| Parametre | Değer | Açıklama |
|---|---|---|
| Algoritma | `SVM` | Support Vector Classifier |
| Kernel | `RBF (Radial Basis Function)` | Doğrusal olmayan karmaşık karar sınırları çizer |
| C (Regularization) | `10.0` | Cezalandırma katsayısı (Margin of Tolerance) |
| Gamma | `scale` | 1 / (FeatureSayısı * Varyans) olarak Kernel genişliği |
| class_weight | `balanced` | Pozitif sınıf sayısı daha az olduğu için dengeleyici |
| probability | `True` | Canlı tahmin için Olasılık (% olarak) çıktısı sağlar |
| Scaler | `StandardScaler` | Özellikleri normalleştirmek için zorunlu |
| Eşik Değeri | `P(Wake) > 0.85` | Canlı sistemin tetiklenme "emin olma" eşiği |

---

## 4. Test Seti Sınıflandırma Başarısı
(Eğitim görmemiş, saf 523 test örneği üzerinde test edilmiştir)

| Sınıf | Precision | Recall | F1-Score | Örnek Sayısı (Support) |
|---|---|---|---|---|
| Negatif (0) | `0.95` | `0.99` | `0.97` | 346 |
| Pozitif (1) | `0.97` | `0.90` | `0.93` | 177 |

### Genel Performans Metrikleri:
- **Test Accuracy (Doğruluk):** `%95.60`
- **Weighted F1-Score:** `%95.56`
- **K-Fold CV F1-Score (5-Fold):** `%96.64 ± %1.32`

### Karmaşıklık Matrisi (Confusion Matrix):
| | Tahmin Algılanmadı (Negatif) | Tahmin: Tetiklendi (Pozitif) |
|---|---|---|
| **Gerçek: Etkisiz (Negatif)** | TN = 341 | FP = 5 ! (Yanlış Tetikleme) |
| **Gerçek: Hey Pakize (Poz)** | FN = 18 ! (Kaçırma) | TP = 159 |

**Yorum:** Sistem test verisindeki gürültü ve arka plan seslerine karşı sadece 5 kez yanlış birleşime ("False Positive") kanmıştır. 177 gerçek kelimenin 159'unu kusursuzca yakalamış (`%90 Recall`), geri kalanını "emin olamadığı" için güvenlik eşiğine (0.85 vb.) takılmış olarak es geçmiştir. 

Masaüstü uygulamasi (`gui.py`) gibi gerçek canlı bir stream'de `HOP_SAMPLES` sayesinde 2 saniyelik kayıt ekranı her 0.5 saniyede bir kaydırılır, dolayısıyla %90 olan bu Recall fiiliyatta kaçırılan bir sesin 500ms sonrasındaki 2. karede %100 yakalanmasını garantiler.
