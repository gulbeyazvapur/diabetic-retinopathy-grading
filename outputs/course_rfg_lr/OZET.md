# RETFound-Green ikinci pilot: ViT'e uygun öğrenme oranı (tohum 42)

6 Aralık 2026 · Betik: `scripts/course_rfg_lr.py` · İlk koşu: `outputs/course_rfg/`

## Kurulum

**Yapılan değişiklik:** Yalnızca optimizer değiştirildi. Değişiklik eğitimden önce kaydedildi (`PREREGISTRATION.json`, 6 Aralık 2026 13:33).

- **Öğrenme oranları:** Omurga 1e-5, sınıflandırıcı başlık 1e-4. AdamW kullanıldı, iki grupta da ağırlık bozunumu 1e-2.
- **Isınma:** İlk epoch boyunca (219 adım) öğrenme oranı sıfıra yakın bir değerden hedef değere doğrusal olarak artırıldı.

**Sabit kalanlar:**

- Eğitim listesi (3.500) ve doğrulama listeleri.
- 392 px önbellek ve normalizasyon (0,5).
- Focal γ = 2, batch 16, en çok 30 epoch.
- Plato: doğrulama MAE'si, 0,5 çarpan, sabır 2.
- Erken durdurma: doğrulama kaybı, sabır 5.
- Ağırlık seçimi: eski 180 görüntülük doğrulamada en düşük MAE.
- Veri artırma ve AMP.

Ayar dosyası ilk koşununkiyle yalnızca çıktı klasöründe farklı. Optimizer değişikliği betik içinde yapıldığı için ayar dosyasında görünmüyor.

**Eğitim öncesi kontrol** (`sanity_minibatch.json`): Sabit bir mini batch (16 eğitim görüntüsü, artırmasız) üzerinde 30 adım çalıştırıldı.

- Kayıp 1,131'den 0,002'ye düştü; sonsuz ya da tanımsız (NaN) değer çıkmadı.
- Göreli ağırlık değişimi: omurgada %0,11, başlıkta %3,2. Yani her iki kısım da güncelleniyor.
- Isınmadan sonra öğrenme oranları hedef değerlere ulaştı (1e-5 / 1e-4).

**Eğitim:** Model 7 epoch çalıştı ve epoch 1 seçildi. Eski doğrulamada MAE 0,244, QWK 0,811; ResNet50 referansında MAE 0,406. Bu değerler, seçimin yapıldığı kümeden geldiği için iyimser.

## Karşılaştırma: genişletilmiş doğrulama kümesi (val2)

Küme 380 görüntüden oluşuyor: 251 evre 0, 78 evre 1 ve 51 evre 2–4 görüntüsü.

- **Eşik:** Her model için ayrı belirlendi: val2'nin evre 0 gözlerinde yanlış alarm %10 olacak şekilde. Bu yüzden eşikli satırlarda yanlış alarm, tanım gereği 25/251.
- **Kaynak:** `comparison_val2.csv`; karışıklık matrisleri `confusion_val2.json` dosyasında.

| Model | Karar kuralı | Evre 1 doğru (/78) | Evre 0 yanlış alarm (/251) | Evre 2–4 → 0–1 (/51) | Evre 1 → 2+ | Macro-F1 | AUC 1–0 |
|---|---|---|---|---|---|---|---|
| ResNet50 (ince ayar) | En yüksek skor | 7 | 15 | 10 | 18 | 0,470 | 0,663 |
| ResNet50 (ince ayar) | Doğrulama eşiği | 12 | 25 | 10 | 18 | 0,480 | 0,663 |
| RETFound-Green 1. koşu (lr 1e-4) | En yüksek skor | 0 | 0 | **51** | 0 | 0,159 | 0,530 |
| RETFound-Green 1. koşu (lr 1e-4) | Doğrulama eşiği | 13 | 25 | **51** | 0 | 0,197 | 0,530 |
| RETFound-Green dondurulmuş + doğrusal sınıflandırıcı | En yüksek skor | 18 | 33 | 11 | 18 | 0,440 | 0,611 |
| RETFound-Green dondurulmuş + doğrusal sınıflandırıcı | Doğrulama eşiği | 16 | 25 | 11 | 18 | 0,441 | 0,611 |
| **RETFound-Green 2. koşu** | En yüksek skor | 2 | 2 | 13 | 7 | 0,558 | 0,605 |
| **RETFound-Green 2. koşu** | **Doğrulama eşiği** | **18** | 25 | 13 | 7 | **0,602** | 0,605 |

**Sorun eğitimde mi, karar kuralında mı?**

Bir not: Doğrulama eşiği yalnızca en yüksek skoru 0 ya da 1 olan görüntülerde 0 ile 1 arasında karar verir. Bu yüzden evre 2–4 → 0–1 sayısı iki kuralda tanım gereği aynıdır. İleri evrelerdeki hata tamamen modelden, yani eğitimden gelir.

- **1. koşu:** 51 ileri evre görüntüsünün 51'i her iki kuralda da 0–1'e indiriliyor. Model hiç evre 2 ve üzeri tahmin etmiyor. **Sorun eğitimde.**
- **2. koşu, ileri evreler:** 51 görüntünün 13'ü her iki kuralda 0–1'e iniyor; ResNet50'de bu sayı 10. Sorun büyük ölçüde giderildi; kalan fark küçük.
- **2. koşu, evre 1:** En yüksek skor kuralında 78 evre 1 görüntüsünün yalnızca 2'si doğru tahmin ediliyor. Doğrulama eşiğiyle bu sayı 18'e çıkıyor. Model evre 1'i sıralayabiliyor, ama en yüksek skor kuralı neredeyse her zaman evre 0'ı seçiyor. **Evre 1'deki sorun karar kuralında (kalibrasyonda) yoğunlaşıyor.**

**Seçimde kullanılmamış alt küme:** val2'nin 100 yeni hastası, yani 200 görüntü (123 evre 0, 66 evre 1, 11 evre 2). Bu hastalar ağırlık seçiminde kullanılmadı, ama eşik bu hastaları da içeren val2'de belirlendi. Kaynak: `comparison_val2_subsets.csv`.

| Model (doğrulama eşiği) | Evre 1 doğru (/66) | Evre 0 yanlış alarm (/123) | Evre 2 → 0–1 (/11) | Macro-F1 |
|---|---|---|---|---|
| ResNet50 | 11 | 6 | 4 | 0,278 |
| RETFound-Green 1. koşu | 8 | 10 | 11 | 0,186 |
| RETFound-Green dondurulmuş + doğrusal | 16 | 11 | 3 | 0,288 |
| RETFound-Green 2. koşu | 16 | 14 | 6 | 0,302 |

## Yorum

- **Öğrenme oranı sorunu çözdü.** Düşük omurga öğrenme oranı ve ısınma ile RETFound-Green öğrendi. Genişletilmiş doğrulamada macro-F1 ResNet50'den yüksek (0,602'ye karşı 0,480). Aynı yanlış alarmda 78 evre 1 görüntüsünün 18'ini yakalıyor (ResNet50: 12). Evre 1 → 2+ hatası daha az (7'ye karşı 18).
- **Bedelleri ve sınırlar:**
  - Evre 2–4 → 0–1 hatası biraz daha fazla (13'e karşı 10).
  - Evre 1–0 AUC'si ResNet50'den düşük (0,605'e karşı 0,663).
  - Seçimde kullanılmamış alt kümede evre 1 kazancı (16'ya karşı 11), daha yüksek yanlış alarmla geliyor (14'e karşı 6).
- **Bu bir ön bulgu, kesin sonuç değil:**
  - Tek tohum kullanıldı.
  - Eşik ve değerlendirme aynı doğrulama kümesinde yapıldı; yani "aynı yanlış alarm" tanım gereği sağlandı.
  - Doğrulama kümesinin 180 görüntüsü ağırlık seçiminde kullanıldı.
- **Çakışma riski açık:** RETFound-Green'in ön eğitim verisindeki AIROGS görüntüleri EyePACS tarama programından geliyor. Kaggle EyePACS görüntüleriyle olası görüntü çakışması **denetlenmedi**; AIROGS indirilmedi. Bu yüzden EyePACS'teki bütün RETFound-Green sonuçları bu riskle birlikte okunmalı.
- **Korunan veri:** Kullanılmamış APTOS görüntüleri açılmadı.

## Dosyalar

Bütün dosyalar `outputs/course_rfg_lr/` altında.

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `sanity_minibatch.json` | Değişiklik kaydı; mini batch kontrolü |
| `runs/rfglr_s42/` | `train_log.txt`, `runs/R-FL/` (`best.pt`, `history.csv`, `loss_curves.png`, `DONE.json`) |
| `predictions/`, `thresholds.json` | Dört modelin val2 tahminleri; eşikler |
| `comparison_val2.csv`, `comparison_val2_subsets.csv`, `confusion_val2.json` | Karşılaştırma tabloları ve karışıklık matrisleri |
