<div align="center">

# 🎙️ In-Vehicle Wake-Word Detection System
**"Hey Pakize" - Doğal Dil İşleme Tabanlı Akıllı Asistan Altyapısı**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-95.6%25-success?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)

</div>

---

## 📖 Proje Özeti
Bu proje, araç içi asistan sistemleri ve otonom araçlar için özel olarak geliştirilmiş **Doğal Dil İşleme (NLP)** tabanlı bir uyandırma kelimesi (wake-word) tespit sistemidir. Sistem, ortam gürültüsünün yoğun olduğu araç içi senaryolarda *"Hey Pakize"* komutunu yüksek hassasiyetle tanıyarak ana asistanı aktif hale getirmek üzere optimize edilmiştir.

---

## 🧠 Sistem Mimarisi ve Metodoloji

Sistem, ham ses verisinden model tahminine kadar uçtan uca bir veri hattı (pipeline) üzerinde çalışır:

| Aşama | Açıklama | Kullanılan Teknik / Algoritma |
| :--- | :--- | :--- |
| **1. Ön İşleme** | Ham ses verilerinin normalize edilmesi, gürültü filtreleme ve sessizliklerin kesilmesi. | Sinyal İşleme (`Librosa`) |
| **2. Öznitelik Çıkarımı** | İnsan işitme sistemine benzer frekans modellemesi yapılması. | **MFCC** (39 Farklı Öznitelik) |
| **3. Sınıflandırma** | Çıkarılan öznitelikler üzerinden yüksek doğruluklu komut tespiti. | **SVM** (Support Vector Machine) |

---

## 🚀 Stratejik Mühendislik Çıktıları

- 🎯 **Kritik Doğruluk Oranı:** Geliştirilen SVM modeli, test verileri üzerinde **%95.6** doğruluk (accuracy) oranına ulaşmıştır.
- ⚡ **Düşük Gecikme (Low-Latency):** Model, araç içi gömülü sistemlerde gerçek zamanlı ses akışını anlık işleyebilecek kadar hafif ve verimli kurgulanmıştır.
- 📊 **Büyük Veri İşleme Kapasitesi:** 54 MB'ı aşan karmaşık öznitelik dosyaları bellek optimizasyonu ile işlenmiş ve modelin genelleme yeteneği maksimize edilmiştir.

---

## 🛠️ Teknoloji Yığını (Tech Stack)

* **Programlama Dili:** `Python`
* **Makine Öğrenmesi:** `Scikit-learn`, `Pandas`, `NumPy`
* **Sinyal & Ses İşleme:** `Librosa`

---

## 🔒 Veri Gizliliği Notu

> **⚠️ Önemli Bilgilendirme:**
> Modelin eğitiminde kullanılan ve veri artırma (*data augmentation*) teknikleriyle genişletilen özel ses veri seti, veri gizliliği ve güvenlik politikaları gereği bu açık kaynaklı depoya dahil edilmemiştir (`data/` ve `augmented/` dizinleri gizlenmiştir). Modelin mimarisi ve çalışma mantığı kodlar üzerinden incelenebilir.
