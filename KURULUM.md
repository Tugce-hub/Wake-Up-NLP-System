# Hey Pakize – Akıllı Asistan
**Wake Word Detection Projesi Kurulum Kılavuzu**

Bu proje, masaüstünde tamamen çevrim dışı (offline) çalışan, sesi anlık dinleyip "Hey Pakize" wake word (uyandırma kelimesi) duyduğunda tepki veren makine öğrenmesi tabanlı bir akıllı asistandır.

---

## 🚀 Başlangıç ve Kurulum

Projeyi arkadaşlarınız kendi bilgisayarlarına kurarken aşağıdaki basit adımları izlemelidir.

### 1️⃣ Projeyi İndirin ve Klasöre Gidin
Projeyi bilgisayarınıza indirin (ZIP olarak çıkardıktan sonra) ve terminal(Mac/Linux) veya Komut İstemi(CMD/Windows) açıp ana klasöre gidin:
```bash
cd WakeUpProject
```

### 2️⃣ Python Sanal Ortamını (Virtual Environment) Oluşturun
Projenin kütüphanelerinin bilgisayarınızdaki diğer Python projeleriyle çakışmaması için projenin **kök dizininde** bir izole ortam oluşturun:

**Mac / Linux için:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows için:**
```bash
python -m venv .venv
.venv\Scripts\activate
```
> *(Terminalde baş tarafta `(.venv)` yazısını görüyorsanız işlem başarılıdır.)*

### 3️⃣ Gerekli Kütüphaneleri Yükleyin
Klasörde bulunan `requirements.txt` dosyasındaki kütüphaneleri sanal ortama kurun:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
---

## 🎮 Uygulamayı Çalıştırma

Tüm kütüphaneler kurulduktan sonra, terminalden asıl kaynak kodların olduğu `hey_pakize` klasörünün içindeki **masaüstü arayüzünü (GUI)** başlatabilirsiniz.

Bunun için şu komutu çalıştırın:
```bash
python hey_pakize/gui.py
```

- Ekranda modern ve karanlık temalı bir pencere açılacaktır.
- **"▶ Dinlemeyi Başlat"** butonuna basarak mikrofonu aktifleştirebilirsiniz.
- Cihazınızın mikrofonuna doğru **"Hey Pakize"** dediğinizde asistan sizi algılayacak, sistem tetiğe düşecek ve yanıt verecektir.

---

## 🛠 Modelin Yeniden Eğitilmesi (Opsiyonel)
Projede hâlihazırda eğitilmiş yüksek başarılı bir SVM modeli (`models/svm_model.pkl`) bulunmaktadır. Kendi sesinizle veriyi zenginleştirmek veya modeli sıfırdan eğitmek isterseniz:

1. `hey_pakize/data/positive` klasörüne kendi "Hey Pakize" kayıtlarınızı `.wav` formatında atın.
2. Eğitim öncesi veri işlemeyi çalıştırıp öznitelikleri çıkartın:
   ```bash
   python hey_pakize/notebooks/03_full_pipeline.py
   ```
3. Yeni özellikleri (features) kullanarak makine öğrenmesi testlerini başlatıp modeli eğitin:
   ```bash
   python hey_pakize/notebooks/04_train_svm.py
   ```
   > *(Bu komut, en iyi modeli bulup `models/` klasörüne otomatik kaydedecektir.)*

---
**BM 480 Derin Öğrenme Projesi**
- Geliştiriciler: *Barış Aslan, Pınar Ünver, Beytullah Tütüncü, Tuğçe Deniz*
