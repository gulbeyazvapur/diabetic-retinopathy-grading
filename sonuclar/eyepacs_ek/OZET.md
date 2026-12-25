# EyePACS ek değerlendirmesi (dengeli, 1.000 görüntü): tek açılış sonucu

9 Aralık 2026 · Betik: `scripts/eyepacs_test_extra.py` · Ayrıntı: `sonuc.json`, `LOCK.json`, `FROZEN.json`

> **Terim notu (Güray Hoca geri bildirimi):** RETFound-Green ön eğitimindeki AIROGS görüntülerinin bu kümeyle örtüşmesi dışlanamadığı için bu sonuca "test" değil, **"EyePACS ek değerlendirmesi"** denir. Ayrıntı: `outputs/DEGERLENDIRME_KAYDI.md`.

## Küme

- **Kaynak ve etiketler:** Kaggle "Diabetic Retinopathy Detection" (2015) test bölümü. Etiketler `retinopathy_solution.csv` dosyasından alındı.
- **Bileşim:** Her evrede 200 farklı hasta, her hastadan tek görüntü; toplam 1.000 görüntü.
- **Hasta çakışması:** Hiçbir hasta, eğitim bölümünde ya da proje listelerinde yer almıyor.
- **Seçim sırası:** Tahminlerden önce sabitlendi (`SECIM_SIRASI.csv`, SHA `effb2fef…`, tohum 2038).
  - Her evre için 200 asıl ve 100 yedek hasta.
  - Elenen hastanın yerine aynı evrenin yedek listesindeki sıradaki hasta geçti.
- **Elenenler:** Toplam 112 görüntü (`elenen.csv`).
  - 4 kalite.
  - 106 açılmış veriyle kopya:
    - 105'i yalnızca pHash ≤ 2 kuralıyla elendi; NCC değerleri 0,15–0,74.
    - 1'i NCC 0,94 ile elendi.
    - Kural ihtiyatlı ve tahminden önce, etiketten bağımsız uygulandı.
  - 2 test içinde farklı hastalar arasında kopya.
- **Kullanılan yedek:** evre 0: 18, evre 1: 13, evre 2: 15, evre 3: 11, evre 4: 8.
- **Kilit:** Liste `LOCK.json` dosyasında kilitli (SHA `107f8201…`, 02:43:30). Her görüntünün SHA-256 değeri kayıtlı.
- **Parça indirme:** Yedi test.zip parçasının hepsi indirildi. Seçilen 1.500 görüntü CRC ve boyut kontrolüyle doğrulandı. Parçalar işlendikten sonra silindi.

## Model ve kural (değerlendirmeden önce `FROZEN.json` dosyasına yazıldı)

- **Model:** APTOS'ta ince ayarlı RETFound-Green, tohum 42 (SHA `bf4829fa…`).
- **Ön işleme:** 392 px.
- **Karar kuralı:** Eşik 0,12896, önceden sabit. Argmax 0 ya da 1 ise s = p1/(p0+p1) hesaplanır; s ≥ eşik ise evre 1, değilse evre 0. Argmax 2–4 ise değişmez.
- **Açılış:** Değerlendirme bir kez yapıldı (02:46).

## Sonuç

| Evre | Doğru / toplam | Recall (%95 GA) | Tahmin sayısı | Precision (%95 GA) |
|---|---|---|---|---|
| 0 | 118 / 200 | 0,590 (0,521–0,656) | 278 | 0,424 (0,368–0,483) |
| 1 | 98 / 200 | 0,490 (0,422–0,559) | 375 | 0,261 (0,219–0,308) |
| 2 | 44 / 200 | 0,220 (0,168–0,282) | 236 | 0,186 (0,142–0,241) |
| 3 | 16 / 200 | 0,080 (0,050–0,126) | 45 | 0,356 (0,232–0,502) |
| 4 | 62 / 200 | 0,310 (0,250–0,377) | 66 | 0,939 (0,854–0,976) |

- **Doğruluk:** 0,338.
- **QWK:** 0,581 (%95 GA 0,543–0,615; 2.000 bootstrap, tohum 2026).
- **Cohen kappa (ağırlıksız):** 0,173.

**Karışıklık matrisi** (satır: gerçek, sütun: tahmin)

| | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| **0** | 118 | 80 | 2 | 0 | 0 |
| **1** | 101 | 98 | 0 | 1 | 0 |
| **2** | 50 | 105 | 44 | 1 | 0 |
| **3** | 4 | 57 | 119 | 16 | 4 |
| **4** | 5 | 35 | 71 | 27 | 62 |

**Hedefle karşılaştırma:** Hiçbir evre %80 recall hedefine ulaşmadı. Hataların büyük bölümü bir ya da iki evre aşağı kayma:
- Evre 2'nin 105'i evre 1 olarak tahmin edildi.
- Evre 3'ün 119'u evre 2 olarak tahmin edildi.
- Evre 4'ün 71'i evre 2'ye, 27'si evre 3'e düştü.

Model, EyePACS görüntülerinde evreyi sistematik olarak olduğundan düşük tahmin ediyor.

**Karşılaştırma: APTOS 940 kilitli testi** (aynı model ve kural):
- Doğruluk 0,787, QWK 0,885, kappa 0,680.
- İki test farklı kaynaklardan ve farklı evre karışımlarından oluşuyor; doğrudan eşdeğer değil.

## Sınırlılıklar

- **Precision:** Bu test her evreden %20 içeren dengeli bir karışım. Buradaki precision değerleri doğal yaygınlıktaki (EyePACS'ta evre 0 yaklaşık %74) precision değildir.
- **Ön eğitimle olası örtüşme:**
  - RETFound-Green ön eğitim verisinde EyePACS kaynaklı AIROGS alt kümesi var. AIROGS görüntülerinin 2015 Kaggle testiyle örtüşüp örtüşmediği doğrulanamadı; AIROGS indirilmedi.
  - Etiketler ön eğitimde kullanılmadığı için örtüşme varsa etkisi büyük olasılıkla sınırlı olur ve sonucu iyimser yöne iter.
- **Kopya kuralı:** pHash ≤ 2 kuralı bu küme için çok ihtiyatlı çalıştı. Elenen görüntüler, yedeklerle aynı evrenin rastgele sırasından değiştirildi.
- **Etiket kaynağı:** Etiketler Kaggle forum ekinden alındı; resmi yarışma sayfasında yer almıyor.
