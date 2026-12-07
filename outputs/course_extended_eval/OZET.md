# İleri evre odaklı ek değerlendirme (EyePACS)

Bu bölüm, ana pilot sonuçlarının (EyePACS iç testi ve APTOS dış testi; `outputs/pilot1200`) **yerine geçmez**.
Pilot iç testinde evre 3 yalnızca 6, evre 4 yalnızca 4 görüntüyle temsil ediliyordu. Bu ek değerlendirme, bu iki evreyi daha çok hastada incelemek için yapıldı.

## Yöntem

**Yeni hastalar:** Modellerin eğitim, doğrulama ve iç test bölümlerinde hiç yer almamış **250 yeni EyePACS hastası (500 göz görüntüsü)** değerlendirmeye eklendi.

**Seçim kuralı** (tahminlerden önce `PREREGISTRATION.json` ve `LOCK.json` dosyalarına kaydedildi):

- Hastalar, iki gözündeki en yüksek evreye göre beş tabakaya ayrıldı.
- Her tabakadan eşit sayıda, 50 hasta seçildi (sabit tohum 2026). Bu tasarım bilinçli olarak ileri evreleri zenginleştirir.
- Her göz kendi etiketiyle değerlendirildi.
- Pilotla aynı kalite ve kopya kuralları uygulandı:
  - 1 hasta görüntü kalitesi nedeniyle değiştirildi.
  - 5 hasta pilot görüntülerine benzerlik (pHash) nedeniyle temkinli olarak değiştirildi.
  - Değiştirilen her hastanın yerine aynı tabakadaki sıradaki yedek hasta alındı.

**Modeller:** Mevcut ResNet50 + CE ve ResNet50 + CORAL ağırlıkları değiştirilmeden kullanıldı; yeniden eğitim yapılmadı.

**Evre dağılımı (göz):**

| Evre | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Görüntü | 141 | 83 | 115 | 84 | 77 |
| Hasta | 91 | 60 | 84 | 56 | 50 |

## Evre başına doğru tahmin ve recall

Değerlerin yanında Wilson %95 güven aralığı verilmiştir.

| Evre | Görüntü (hasta) | CE doğru | CE recall | CORAL doğru | CORAL recall |
|---|---|---|---|---|---|
| 0 | 141 (91) | 123 | 0,87 [0,81–0,92] | 138 | 0,98 [0,94–0,99] |
| 1 | 83 (60) | 1 | 0,01 [0,00–0,07] | 2 | 0,02 [0,01–0,08] |
| 2 | 115 (84) | 42 | 0,37 [0,28–0,46] | 8 | 0,07 [0,04–0,13] |
| 3 | 84 (56) | 14 | 0,17 [0,10–0,26] | 9 | 0,11 [0,06–0,19] |
| 4 | 77 (50) | 16 | 0,21 [0,13–0,31] | 37 | 0,48 [0,37–0,59] |

**CORAL − CE farkı** (hasta birimli eşleştirilmiş bootstrap, 2.000 tekrar):

| Ölçüt | Fark | %95 GA | Yorum |
|---|---|---|---|
| Evre 4 recall | +0,27 | [0,16, 0,39] | CORAL lehine |
| Evre 2 recall | −0,30 | [−0,40, −0,21] | CE lehine |
| Evre 0 recall | +0,11 | [0,05, 0,17] | CORAL lehine |
| Evre 3 recall | −0,06 | [−0,18, 0,06] | anlamlı değil |
| MAE | +0,06 | [−0,02, 0,15] | anlamlı değil |
| ≥2 evre hata | +0,01 | [−0,03, 0,05] | anlamlı değil |

## Kısa yorum

1. **Önceki pilot iç testine göre çok daha sağlam bir tablo var.** Evre 3 için 56 farklı hastadan 84 göz, evre 4 için 50 farklı hastadan 77 göz değerlendirildi.
2. **İki model de ileri evreleri tanımakta zorlanıyor.**
   - CE, evre 3'ün yalnızca %17'sini, evre 4'ün yalnızca %21'ini doğru buldu.
   - CORAL evre 4'te belirgin şekilde daha iyi (%48).
   - CORAL, evre 2'yi neredeyse hiç tanımıyor (%7). Evre 2 gözlerin bir kısmını evre 4'e kaydırıyor; APTOS dış testinde görülen eğilimin aynısı.
3. **Önemli bir güvenlik bulgusu** (karışıklık matrislerinden betimsel; önceden kaydedilmiş ölçütlerden biri değil): evre 3–4 gözlerin önemli bir kısmı "hastalık yok" (evre 0) olarak tahmin edildi. Bu oran CE'de 43/161 (%27), CORAL'da 53/161 (%33).
4. **Evre 1 iki modelde de tanınmıyor** (%1–2).
5. **Genel ölçütlerde fark yok.** MAE ve ≥2 evre hata oranında iki model arasında anlamlı fark bulunmadı.

## Sınırlılıklar

- Küme bilinçli olarak dengelenmiştir. Bu yüzden doğruluk, QWK ve MAE gibi dağılıma bağlı ölçütler pilot iç test veya APTOS sonuçlarıyla karşılaştırılmamalıdır. Bu küme için anlamlı olan, evre başına recall değerleridir.
- Modeller yalnızca 840 görüntüyle eğitilmiş bir pilot modeldir. Evre 3 için 22, evre 4 için 18 eğitim görüntüsü vardı.
- Kopya kuralı temkinli çalıştı. Değiştirilen 5 hastanın görüntüleri büyük olasılıkla gerçek kopya değildi (NCC 0,45–0,65).

## Dosyalar

| Dosya | İçerik |
|---|---|
| `per_grade_recall.csv` | evre başına doğru, toplam, recall |
| `ce_vs_coral_extended_patient_bootstrap.csv` | CORAL − CE farkları ve güven aralıkları |
| `metrics_extended.csv` | tüm metrikler |
| `confusion_R-CE.csv`, `confusion_R-CORAL.csv`, `confusion_extended.png` | karışıklık matrisleri |
| `predictions/` | görüntü başına tahminler |
| `selection.csv`, `manifest.csv` | seçilen hastalar ve görüntüler |
| `PREREGISTRATION.json`, `LOCK.json` | tahminden önce kaydedilen kural ve liste |
| `excluded_patients.csv`, `dedup_vs_pilot/` | dışlanan hastalar ve kopya taraması |

Yeniden üretmek için:

```powershell
python scripts/course_extended_eval.py select --per-stratum 50
python scripts/course_extended_eval.py extract
python scripts/course_extended_eval.py prepare
python scripts/course_extended_eval.py lock
python scripts/course_extended_eval.py evaluate
```
