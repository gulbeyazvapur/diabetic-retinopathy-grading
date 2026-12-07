# Evre 3–4 için ağırlıklı örnekleme denemesi (tohum 42): mevcut model korundu

6 Aralık 2026 · Betik: `scripts/course_aptos_ft_w34.py`

## Kurulum

**Referans:** APTOS'a ince ayarlı model, `outputs/course_aptos_ft/` klasöründe. Dosyaları değiştirilmedi. SHA-256 özetleri eğitimden önce kaydedildi ve karşılaştırmadan önce yeniden doğrulandı.

**Tek değişiklik:** Eğitimde evre 3 ve 4 görüntülerinin örnekleme ağırlığı 1,5'e çıkarıldı; evre 0–2'nin ağırlığı 1 kaldı.

- Örnekleme yöntemi: `WeightedRandomSampler`, iadeli, epoch başına 1.058 örnek.
- Evre 3–4'ün eğitimdeki beklenen payı %12,5'ten %17,6'ya çıktı.
- Referans eğitim iadesiz karıştırma kullanmıştı; bu fark kaydedildi.

**Referansla aynı kalanlar:**

- Başlangıç ağırlıkları: RETFound-Green 2. koşu
- Eğitim kümesi (1.058) ve doğrulama kümesi (352)
- Tohum 42
- Öğrenme oranları ve ısınma
- Focal kayıp, 392 px
- Erken durdurma ve epoch seçimi

**Eğitim:** 9 epoch çalıştı; epoch 5 seçildi.

**Karar kuralı** `PREREGISTRATION.json` dosyasına eğitimden önce kaydedildi.

- **Değerlendirme:** Yalnızca APTOS doğrulama kümesi, en yüksek skor kuralı.
- **Açılmış 940 test görüntüsü kullanılmadı.**

## Doğrulama karşılaştırması (352 görüntü, en yüksek skor)

| | Mevcut (referans) | Evre 3–4 ×1,5 | Fark |
|---|---|---|---|
| Evre 0 doğru | 183/183 (%100) | 183/183 (%100) | 0 |
| Evre 1 doğru | 21/34 (%61,8) | 18/34 (%52,9) | −3 |
| Evre 2 doğru | 81/91 (%89,0) | 81/91 (%89,0) | 0 |
| Evre 3 doğru | 11/17 (%64,7) | 5/17 (%29,4) | **−6** |
| Evre 4 doğru | 13/27 (%48,1) | 18/27 (%66,7) | +5 |
| **Genel doğruluk** | 309/352 (%87,8) | 305/352 (%86,6) | −4 |
| Evre 2 → 3 | 5 | 2 | −3 |
| Evre 2 → 4 | 2 | 4 | +2 |
| **Evre 2 → 3 veya 4** | 7 | 6 | −1 |

## Karar: mevcut model korunur

Önceden kaydedilen şartlardan üçü de sağlanmadı:

1. **Evre 3–4 şartı sağlanmadı.** Evre 4 iyileşti (+5), ama evre 3 düştü (−6).
2. **Evre 0–2 şartı sağlanmadı.** Evre 1 düştü (−3).
3. **Genel doğruluk şartı sağlanmadı.** Genel doğruluk düştü (−4).

İki model 352 doğrulama görüntüsünün 21'inde farklı tahmin verdi. Yeni model bunların 8'inde doğru, 12'sinde yanlış tahmine geçti; kalan 1 görüntüde iki model de yanlış. Farklar küçük sayılara dayanıyor: evre 3'te 17, evre 4'te 27 görüntü var. Bu yüzden tek tohumla güvenilir bir iyileşme ya da kötüleşme iddiası kurulamaz.

Aday dosyası (`CANDIDATE.json`) oluşturulmadı. Yeni modelin ağırlıkları yalnızca kayıt için saklandı: `runs/aptosft_w34_s42/runs/R-FL/best.pt`.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json` | Referans özetleri, tek değişiklik, karar kuralı |
| `TRAIN_SETUP.json` | Örnekleyici ayrıntıları |
| `runs/aptosft_w34_s42/` | Eğitim kaydı ve ağırlıklar |
| `predictions/val_*.csv` | İki modelin doğrulama tahminleri. Referansın tahminleri önceki dosyayla birebir aynı çıktı. |
| `comparison_val.csv`, `DECISION.json` | Tablo, karışıklık matrisleri, karar |

## Ek analiz: hata geçişleri (kayıtlı doğrulama tahminlerinden; yeni eğitim yok)

Karışıklık matrisleri `DECISION.json` ile birebir doğrulandı.

| Hata (352 doğrulama) | Referans | Evre 3–4 ×1,5 |
|---|---|---|
| Evre 3 → 2 (/17) | 5 | 7 |
| Evre 3 → 4 (/17) | 1 | 5 |
| Evre 4 → 2 (/27) | 4 | 4 |
| Evre 4 → 3 (/27) | 9 | 4 |

- **Referansın doğru bilip yeni modelin kaçırdıkları:**
  - **Evre 3:** 6 görüntü. 4'ü evre 4'e, 2'si evre 2'ye gitti.
  - **Evre 1:** 3 görüntü. Üçü de evre 2'ye gitti.
  - Ters yönde örnek yok: yeni model, referansın kaçırdığı hiçbir evre 3 ya da evre 1 görüntüsünü doğru bulmadı.
- **Yeni modelin kazandıkları:** 6 evre 4 görüntüsünü doğru buldu. Referans bunların 5'ini evre 3, 1'ini evre 2 tahmin etmişti.
- **Tahmin dağılımı** (gerçek dağılım: 17 evre 3, 27 evre 4):
  - Evre 3 tahmini 25'ten 11'e düştü.
  - Evre 4 tahmini 16'dan 27'ye çıktı.
  - Yani ağırlıklandırma 3/4 ayrımını öğretmedi; sınırı evre 4 tarafına kaydırdı.
- **Kayıplar küçük marjlı:**
  - Kaçırılan evre 3 görüntülerinde referansın p3 değeri 0,41–0,60 arasındaydı.
  - Kaçırılan evre 1 görüntülerinde referansın p1 değeri 0,57–0,63 arasındaydı.
- **Epoch'tan epoch'a oynaklık büyük:** Referans eğitimin `history.csv` kaydında evre 3 recall'u ardışık epoch'larda 0,06 ile 0,82, evre 4 recall'u 0,30 ile 0,78 arasında gidip geliyor. Evre 0 recall'u her epoch'ta 0,98–1,00. Evre 2 recall'u çoğu epoch'ta 0,87–0,92; yalnızca epoch 3'te 0,68'e, epoch 7'de 0,75'e düşüyor. 17 ve 27 görüntüyle ölçülen ±5–6'lık farklar büyük ölçüde bu oynaklığın içinde.

## Önerilen tek sonraki deney: ağırlık ortalaması (EMA) ile aynı tarif

**Gerekçe:** Bulgular, 3/4 ayrımındaki sorunun bir örnekleme dengesizliği değil, epoch'tan epoch'a oynaklık olduğunu gösteriyor:

- Ağırlıklandırma, 3/4 sınırını yalnızca bir tarafa kaydırdı.
- Değişen tahminlerin marjları küçük.
- Epoch seçimi, 17 evre 3 ve 27 evre 4 görüntüsü üzerinde, büyük ölçüde rastlantıya bağlı.

**Deney:**

- **Model:** Referansla aynı tarif. Aynı başlangıç ağırlıkları, aynı eğitim ve doğrulama listeleri, tohum 42, iadesiz karıştırma, örnekleme ağırlığı yok.
- **Tek değişiklik:** Eğitim boyunca ağırlıkların üstel hareketli ortalaması (EMA) tutulur. Doğrulama ve epoch seçimi EMA ağırlıklarıyla yapılır.
  - EMA katsayısı eğitimden önce sabitlenir; önerilen değer 0,999. Doğrulama sonucuna göre değiştirilmez.
- **Beklenti:** Ortalama alınmış ağırlıklar, ardışık epoch'lar arasındaki sert 3/4 salınımlarını yumuşatır.

**Evre 0–2'deki başarıyı korumak için:**

1. **Veri dağılımına ve kayba dokunulmaz.** Evre 0–2'nin eğitimde görülme sıklığı ve kayıp ağırlıkları referansla birebir aynı kalır. EMA yalnızca ağırlıkların ortalamasını alır; hiçbir sınıfı öne çıkarmaz.
2. **Aynı karar kuralı eğitimden önce kaydedilir:**
   - Evre 0, 1 ve 2 doğru sayıları ile genel doğruluk düşmez.
   - Evre 3 ya da 4 iyileşir, diğeri düşmez.
3. **Değerlendirme yalnızca doğrulama kümesinde, en yüksek skor kuralıyla yapılır.** Açılmış 940 görüntülük test seçimde kullanılmaz.
4. **Karar için ek kayıt:** Her epoch'ta hem EMA'lı hem EMA'sız doğrulama tahminleri kaydedilir. Böylece kazancın EMA'dan mı yoksa epoch seçiminden mi geldiği ayrılabilir. Ek eğitim gerekmez.

**Sınırlılık:** Doğrulamada evre 3 için 17, evre 1 için 34 görüntü var. Tek tohumla birkaç görüntülük bir fark kesin sayılmamalı. Sonuç olumlu çıkarsa bir sonraki adım, aynı karşılaştırmanın 43 ve 44 tohumlarıyla tekrarlanması olur.
