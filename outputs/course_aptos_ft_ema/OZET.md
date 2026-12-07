# EMA (0,99) denemesi, tohum 42: mevcut model kullanılmaya devam

6 Aralık 2026 · Betik: `scripts/course_aptos_ft_ema.py`

## Kurulum

**Referans:** `outputs/course_aptos_ft`. Referans dosyalarına dokunulmadı; SHA-256 özetleri karşılaştırmadan önce yeniden doğrulandı.

**Tek değişiklik:** Eğitim boyunca ağırlıkların EMA'sı tutuldu.

- Katsayı 0,99; EMA her optimizer adımından sonra güncellendi.
- Kayıp, erken durdurma ve epoch seçimi referanstaki gibi normal ağırlıklarla yapıldı. EMA eğitimi etkilemedi.

**Eğitim:** 11 epoch çalıştı (referansta da 11); seçilen epoch 7 (referansta 8).

**Karar kuralı** `PREREGISTRATION.json` dosyasında eğitimden önce kaydedildi. Değerlendirme kümesi: APTOS doğrulama (352), en yüksek skor. 940 görüntülük test kullanılmadı.

## Normal ağırlıklar referansı yeniden üretmedi

- **İlk epoch'lar neredeyse aynı:** Epoch 0–3'te eğitim ve doğrulama kayıpları referansla neredeyse aynı (en büyük fark yaklaşık 0,003).
- **Ayrışma epoch 4'te başladı:** Eğitim kaybı 0,1856 yerine 0,1759 oldu. Seçilen epoch 8 yerine 7 oldu.
- **Doğrulamada 21 görüntünün tahmini farklı.** Olasılıklardaki en büyük fark 0,48.
- **Olası neden: GPU'daki deterministik olmayan işlem.** Eğitim çıktısındaki uyarıya göre dikkat katmanının geri yayılımı deterministik değil. EMA eğitimin ağırlıklarını değiştirmez ve rastgele sayı üretmez. Bu yüzden fark büyük olasılıkla bu işlemden geliyor. Aynı tohumla tekrarlanan eğitimler birebir aynı sonucu vermiyor.
- **Önemli sonuç:** Aynı tarif ve aynı tohumla yalnızca bu tekrarlama bile evre 2'de 10, evre 1–4'te birer-ikişer görüntülük oynamaya yol açtı. Bu oynama, son iki denemede aranan etkilerle aynı büyüklükte.

## Karşılaştırma (352 doğrulama görüntüsü, en yüksek skor)

| | Referans (ep 8) | Normal (ep 7) | EMA (ep 7) | EMA − normal | EMA − referans |
|---|---|---|---|---|---|
| Evre 0 doğru | 183/183 (%100) | 183/183 (%100) | 183/183 (%100) | 0 | 0 |
| Evre 1 doğru | 21/34 (%61,8) | 22/34 (%64,7) | 16/34 (%47,1) | **−6** | −5 |
| Evre 2 doğru | 81/91 (%89,0) | 71/91 (%78,0) | 80/91 (%87,9) | +9 | −1 |
| Evre 3 doğru | 11/17 (%64,7) | 12/17 (%70,6) | 7/17 (%41,2) | **−5** | −4 |
| Evre 4 doğru | 13/27 (%48,1) | 15/27 (%55,6) | 17/27 (%63,0) | +2 | +4 |
| **Genel doğruluk** | 309/352 (%87,8) | 303/352 (%86,1) | 303/352 (%86,1) | 0 | −6 |

## Karar: mevcut (referans) model kullanılmaya devam

- **Normal ağırlıklara karşı:**
  - Evre 3 düştü (−5) ve evre 1 düştü (−6).
  - Evre 3–4 şartı ve evre 0–2 şartı sağlanmadı.
  - Genel doğruluk eşit kaldı.
- **Referansa karşı:** Normal ağırlıklar referansı yeniden üretmediği için bu şartın da sağlanması gerekiyordu. Üç şartın hiçbiri sağlanmadı.

EMA, aynı epoch'un normal ağırlıklarına göre 30 görüntüde farklı tahmin verdi: 12'si yeni doğru, 12'si yeni yanlış, 6'sında ikisi de yanlış. EMA ağırlıkları aday olarak kaydedilmedi (`CANDIDATE.json` yok).

## Not

Evre 1, 3 ve 4 doğrulama sayıları (34, 17, 27) ile tek koşunun deterministik olmayan oynamasına bakılırsa, tek tohumlu tek karşılaştırmalar bu evrelerde gerçek bir iyileşmeyi ayırt edemiyor. Bir sonraki değişiklik, aynı tarifin birkaç tekrarıyla ölçülen bir taban değişkenliğe karşı değerlendirilmeli.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `TRAIN_SETUP.json` | Kayıt ve kurulum |
| `runs/aptosft_ema_s42/runs/R-FL/` | Normal ağırlıklar ve eğitim kaydı |
| `runs/aptosft_ema_s42/ema_epochs/` | Her epoch'un EMA ağırlıkları |
| `predictions/val_{referans,normal,ema}.csv` | Doğrulama tahminleri |
| `comparison_val.csv`, `DECISION.json` | Tablo, karışıklık matrisleri, yeniden üretim kontrolü, karar |
