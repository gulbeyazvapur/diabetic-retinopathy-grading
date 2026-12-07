# Referans + 512 px: evre 0/1 karar katmanı

7 Aralık 2026 · Betik: `scripts/ref_512_layer.py` · Kayıt: `PREREGISTRATION.json` (denemeden önce), `FROZEN.json` (değerlendirmeden önce)

**Ne yapıldı:**
- Ağırlıklar sabit tutuldu; yalnızca çıkarım yapıldı. Referans `bf4829fa…`, 512 pilotu (tohum 42, adım 335) `50be297a…`. İkisinin SHA-256 değeri önce ve sonra doğrulandı.
- Referansın evre 2–4 tahminleri aynen korundu.
- 940 görüntülük APTOS testi ve DeepDRiD açılmadı.

## Ayar kümesi

**Kaynak:** Diskteki 7.000 EyePACS görüntüsünden, iki modelin geçmişinde hiç kullanılmamış hastalar:
- 1.470 hasta, 2.940 görüntü.
- Dışlanan kümeler: ince ayar öncesi modelin eğitim, doğrulama ve test bölmeleri; `val2`; yeni eğitim havuzu; yeni doğrulama kümesi.

**Bölme:** Hasta bazında, hastanın en yüksek evresine göre tabakalı, tohum 2036.

| Yarı | Evre 0 / 1 / 2 / 3 / 4 | Kullanım |
|---|---|---|
| AYAR | 610 / 497 / 231 / 67 / 63 | Karar katmanını kurmak ve eşikleri seçmek |
| SAKLI | 606 / 502 / 231 / 72 / 61 | Temiz karşılaştırma |

**Sınırlar:**
- Bu küme evre 1 bakımından zenginleştirilmiş. Bu yüzden precision, doğal EyePACS evre oranlarına ağırlıklanarak da verildi ("doğal precision"). Ham değer ayrıca var.
- Bu görüntüler bu iki modelle ilgisi olmayan başka deneylerde kullanılmış olabilir.
- RETFound-Green ön eğitimi ile EyePACS arasındaki olası örtüşme hâlâ açık soru.

**APTOS için temiz küme yok.** APTOS doğrulama (352) ve EyePACS yeni doğrulama (427) iki modelin seçiminde kullanıldı; burada yalnızca keşifsel olarak raporlandı.

## Kurallar (iki kaynakta ortak; parametreler yalnızca EyePACS AYAR yarısında belirlendi)

Üç kuralda da referansın evre 2–4 tahmini aynen kalır. Fark yalnızca referansın 0 ya da 1 dediği görüntülerde:

| Kural | Referans 0/1 dediyse karar |
|---|---|
| Referans | Referansın kendi en yüksek skorlu tahmini |
| Tek eşik | s = p1 / (p0 + p1) [512] > t ise evre 1, değilse evre 0 |
| Karar katmanı | Lojistik regresyon (girdiler: logit s ve q = p2 + p3 + p4 [512]) > u ise evre 1, değilse evre 0 |

**Karar katmanının katsayıları:** logit s için +0,237, q için −1,258, sabit +0,093.

**Eşik seçim kısıtları (denemeden önce kaydedildi):**
- Evre 0 doğru oranı ≥ referansın AYAR'daki oranı − 6/138.
- **Evre 1 precision'ı (doğal orana ağırlıklı) ≥ 0,30.** Doğal EyePACS'ta evre 1 oranı yaklaşık %7; 0,30 bunun yaklaşık 4 katı.
- APTOS'ta mevcut 0,74 precision sınırı da geçerli.

**Donmuş sonuç:**
- **Tek eşik:** İki kısıtı birlikte sağlayan eşik **yok**.
- **Karar katmanı:** u = 0,50.

## Karşılaştırma (aynı görüntüler)

| Küme | Kural | Evre 1 doğru / toplam | Precision (ham / doğal) | Evre 0 → 1 | Gerçek evre 2–4 → 1 | Evre 0 doğru |
|---|---|---|---|---|---|---|
| **EyePACS SAKLI (temiz)** | Referans | 44/502 | 0,28 / 0,06 | 39 | 75 | 556/606 |
| | Tek eşik | uygun eşik yok | | | | |
| | Karar katmanı | **4/502** | 0,67 / **0,19** (< 0,30) | 2 | 0 | 593/606 |
| EyePACS yeni doğrulama (keşifsel) | Referans | 3/61 | 0,05 | 16 | 41 | 122/138 |
| | Karar katmanı | 1/61 | 1,00 (1 tahmin) | 0 | 0 | 138/138 |
| APTOS doğrulama (keşifsel) | Referans | 21/34 | 0,84 | 0 | 4 | 183/183 |
| | Karar katmanı | 19/34 | 0,91 | 0 | 2 | 183/183 |

Gerçek evre 2–4 görüntülerinin doğru sayısı hiçbir kuralda değişmiyor. Bu tasarım gereği: kural yalnızca referansın zaten yanlış dediği evre 2–4 görüntülerini 0 ile 1 arasında taşıyor.

### Ek (keşifsel): precision sınırı kaldırılsaydı

Eşikler yine AYAR yarısında, yalnızca evre 0 kısıtıyla seçildi: t = 0,41, u = 0,42. Bu bölüm karar için kullanılmaz.

| Küme | Kural | Evre 1 doğru | Precision (ham / doğal) | Evre 0 → 1 | Evre 2–4 → 1 | Evre 0 doğru |
|---|---|---|---|---|---|---|
| EyePACS SAKLI | Tek eşik | 138/502 | 0,41 / 0,10 | 74 | 126 | 521/606 |
| EyePACS SAKLI | Karar katmanı | 77/502 | 0,44 / 0,10 | 67 | 30 | 528/606 |
| EyePACS yeni doğrulama | Tek eşik | 19/61 | 0,20 | 14 | 61 | 124/138 |
| EyePACS yeni doğrulama | Karar katmanı | 6/61 | 0,23 | 7 | 13 | 131/138 |
| APTOS doğrulama | Tek eşik | 22/34 | 0,73 (< 0,74) | 4 | 4 | **179/183** (< 181) |
| APTOS doğrulama | Karar katmanı | 22/34 | 0,35 | **37** | 4 | **146/183** |

## Sonuç: doğrulanmış kazanım yok, referans korunur

- **Önceden kaydedilen kısıtlar altında:**
  - Tek eşik kuralı uygulanamıyor; uygun eşik yok.
  - Karar katmanı precision'ı yükseltiyor ama evre 1 yakalamayı neredeyse sıfıra indiriyor (temiz kümede 4/502, referans 44/502).
  - Karar katmanının temiz kümedeki doğal precision'ı (0,19) da 0,30 sınırının altında kalıyor.
- **Precision sınırı kaldırılırsa:**
  - EyePACS'ta evre 1 yakalama artıyor (tek eşikte 44'ten 138'e). Bedeli daha fazla evre 0 → 1 ve evre 2–4 → 1 hatası. Doğal precision yalnızca 0,06'dan 0,10'a çıkıyor.
  - Ortak kural APTOS'ta korumaları bozuyor. Karar katmanının q girdisi APTOS'a iyi taşınmıyor: 37 gerçek evre 0 görüntüsü evre 1 deniyor.
- **Asıl sınırlayıcı etken:** Doğal EyePACS oranlarında evre 1 nadir (yaklaşık %7). 512 skorunun evre 0–1 ayrımı da orta düzeyde (AUC yaklaşık 0,66). Bu ikisi birlikteyken anlamlı bir precision sınırı, evre 1 recall'unu düşük tutmaya zorluyor.
