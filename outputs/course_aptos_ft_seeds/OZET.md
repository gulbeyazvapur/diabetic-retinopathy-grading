# Orijinal APTOS ince ayar tarifi: tohum tekrarları

6 Aralık 2026 · Betik: `scripts/course_aptos_ft_seeds.py`

## Kurulum

Dört koşu aynı tarifle eğitildi: EMA yok, ağırlıklı örnekleme yok; başlangıç ağırlıkları, bölmeler ve ayarlar aynı.

- **Tohum 42 (referans):** `course_aptos_ft`. Dosyaları değiştirilmedi.
- **Tohum 42 tekrarı:** `course_aptos_ft_ema` koşusunun normal ağırlıkları. O koşuda EMA yalnızca ayrı bir kopya tuttu, eğitimi etkilemedi.
- **Tohum 43 ve 44:** Bu klasörde.

**Değerlendirme:** APTOS doğrulama kümesinin 352 görüntüsü, en yüksek skor kuralı. 940 görüntülük test kullanılmadı.

## Sonuç

| | 42 (referans) | 42 tekrarı | 43 | 44 | Aralık | Std |
|---|---|---|---|---|---|---|
| Evre 0 | 183/183 (%100) | 183/183 (%100) | 183/183 (%100) | 183/183 (%100) | 0 | 0 |
| **Evre 1** | 21/34 (%61,8) | 22/34 (%64,7) | 23/34 (%67,6) | 17/34 (%50,0) | **6** | 2,6 |
| Evre 2 | 81/91 (%89,0) | 71/91 (%78,0) | 80/91 (%87,9) | 79/91 (%86,8) | 10 | 4,6 |
| **Evre 3** | 11/17 (%64,7) | 12/17 (%70,6) | 8/17 (%47,1) | 8/17 (%47,1) | **4** | 2,1 |
| **Evre 4** | 13/27 (%48,1) | 15/27 (%55,6) | 18/27 (%66,7) | 20/27 (%74,1) | **7** | 3,1 |
| Genel | 309/352 (%87,8) | 303/352 (%86,1) | 312/352 (%88,6) | 307/352 (%87,2) | 9 | 3,8 |
| Seçilen epoch | 8 | 7 | 8 | 10 | | |

## Koşudan koşuya değişen görüntüler

| Evre | Dört koşuda da doğru | Koşuya göre değişen | Hiçbirinde doğru değil |
|---|---|---|---|
| 1 (34) | 17 | 7 | 10 |
| 3 (17) | 7 | 5 | 5 |
| 4 (27) | 11 | **10** | 6 |

- **Tahmini farklı görüntüler:** Koşu çiftleri arasında 21–30 görüntünün tahmini farklı. Her çiftin ayrıntısı `pairwise_val.csv` dosyasında.
- **Evre 4:** Referans, diğer üç koşunun doğru bildiği 5–7 evre 4 görüntüsünü kaçırıyor. Referansın evre 4 recall'u (%48) dört koşunun en düşüğü.
- **Evre 3:** Tersine, referans ve 42 tekrarı evre 3'te 43 ve 44'ten 3–4 görüntü önde.

## Sonuç

Aynı tarif yalnızca tohum değişince şu kadar oynuyor:

- Evre 1'de 6 görüntü (17,6 puan).
- Evre 3'te 4 görüntü (23,5 puan).
- Evre 4'te 7 görüntü (25,9 puan).
- Evre 2'de 10 görüntü.

Ağırlıklı örnekleme ve EMA denemelerinde görülen farklar (evre 3'te −4 ile −6, evre 4'te +4 ile +5) bu aralığın içinde.

Referans model korunuyor. Bu ölçüm, sonraki deneylerin koruma paylarını belirlemek için kullanılıyor (`outputs/plan_recall80/KABUL.md`).
