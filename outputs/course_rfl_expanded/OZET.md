# Ek deney: genişletilmiş eğitim kümesiyle ResNet50 + Focal Loss (R-FL)

3 Aralık 2026 · Yapılandırma: `configs/course_rfl_expanded.yaml` · Betik: `scripts/course_rfl_expanded.py`

Bu deney, 12 ana deneyden ayrı bir ek deneydir. Ana deneylerin dosyaları (`outputs/course_full_matrix/`) değiştirilmemiştir.

## Amaç

Eğitim kümesine az temsil edilen evrelerden (1, 3, 4) yeni hastalar eklemenin, bu evrelerin doğru tanınma oranını (recall) artırıp artırmadığını ölçmek.

## Yöntem

Seçim kuralı model tahminlerine bakılmadan kaydedildi (`PREREGISTRATION.json`). Liste eğitimden önce kilitlendi (`LOCK.json`).

**Yeni eğitim hastaları:**

- **Hasta havuzu:** İki gözü de bulunan EyePACS hastaları.
- **Hariç tutulanlar:** Pilotun eğitim, doğrulama ve iç test hastaları (600), pilotta dışlanan hastalar (4), Ek A hastaları (250) ve Ek A'da dışlanan hastalar (6).
- **Kota:** Hastanın en yüksek evresine göre evre 1'den 84, evre 3'ten 83, evre 4'ten 83 hasta; toplam 250 hasta, 500 görüntü. Sıralama sabit tohumla yapıldı (2027).
- **Değiştirilen hastalar:** 7 hasta, aynı tabakadan sıradaki yedek hastayla değiştirildi.
  - 3 hasta, pilotla aynı kalite kuralına takıldı.
  - 4 hasta, pilotla aynı kopya kuralına takıldı. Eşleştikleri görüntülerin 3'ü eğitimde, 1'i Ek A'daydı. Benzerlik düşük (NCC 0,44–0,56), yani eşleşmeler büyük olasılıkla yanlış pozitifti.
  - Ayrıca yeni görüntüler APTOS'un 498 görüntüsüyle de tarandı; eşleşme çıkmadı.
- **Arşiv:** Arşivden yalnızca seçilen 500 görüntü çıkarıldı. Arşiv parçaları değiştirilmedi.

**Sabit tutulanlar:**

- 840 eski eğitim görüntüsü
- Doğrulama kümesi (90 hasta / 180 görüntü)
- İç test (90 hasta / 180 görüntü)
- APTOS dış testi (498 görüntü)
- Ek A (500 görüntü)

**Eğitim:** Eski R-FL ile aynı ayarlar kullanıldı; `config_resolved.yaml` dosyaları karşılaştırıldı ve yalnızca çıktı klasörü farklı.

- ImageNet başlangıç ağırlıkları: `resnet50-11ad3fa6.pth` (SHA-256 `11ad3fa6…`)
- Tohum 42, batch 16
- Erken durdurma: doğrulama kaybı 5 epoch iyileşmezse
- Checkpoint seçimi: en düşük doğrulama MAE

Model 12 epoch çalıştı ve epoch 8 seçildi. Seçilen checkpoint'in doğrulama MAE'si 0,461; eski R-FL'de 0,439'du.

**Eğitim kümesi, önce ve sonra** (`split_counts_before_after.json`):

| | Evre 0 | Evre 1 | Evre 2 | Evre 3 | Evre 4 | Toplam |
|---|---|---|---|---|---|---|
| Eski eğitim: görüntü (hasta) | 621 (330) | 55 (44) | 124 (77) | 22 (14) | 18 (11) | 840 (420) |
| Eklenen: görüntü (hasta) | 58 (58) | 114 (85) | 46 (46) | 154 (96) | 128 (83) | 500 (250) |
| Yeni eğitim: görüntü (hasta) | 679 (388) | 169 (129) | 170 (123) | 176 (110) | 146 (94) | 1.340 (670) |

Parantez içindeki sayılar, o evreden en az bir gözü olan hasta sayısıdır.

## Sonuçlar: aynı örneklerde eski ve yeni R-FL

**Evre başına doğru tahmin, toplam örnek ve recall farkı** (`per_grade_comparison.csv`):

| Küme | Evre | Örnek | Eski doğru | Yeni doğru | Recall: eski → yeni | Fark |
|---|---|---|---|---|---|---|
| İç test (180) | 0 | 131 | 123 | 113 | 0,939 → 0,863 | −0,076 |
| | 1 | 11 | 0 | 0 | 0,000 → 0,000 | 0 |
| | 2 | 28 | 5 | 1 | 0,179 → 0,036 | −0,143 |
| | 3 | 6 | 3 | 6 | 0,500 → 1,000 | +0,500 |
| | 4 | 4 | 1 | 4 | 0,250 → 1,000 | +0,750 |
| APTOS (498) | 0 | 245 | 234 | 223 | 0,955 → 0,910 | −0,045 |
| | 1 | 51 | 0 | 3 | 0,000 → 0,059 | +0,059 |
| | 2 | 136 | 100 | 37 | 0,735 → 0,272 | **−0,463** |
| | 3 | 26 | 7 | 21 | 0,269 → 0,808 | **+0,538** |
| | 4 | 40 | 11 | 11 | 0,275 → 0,275 | 0 |
| Ek A (500) | 0 | 141 | 126 | 126 | 0,894 → 0,894 | 0 |
| | 1 | 83 | 4 | 15 | 0,048 → 0,181 | **+0,133** |
| | 2 | 115 | 32 | 14 | 0,278 → 0,122 | **−0,157** |
| | 3 | 84 | 19 | 39 | 0,226 → 0,464 | **+0,238** |
| | 4 | 77 | 17 | 41 | 0,221 → 0,532 | **+0,312** |

**Genel ölçütler** (`summary_metrics.csv`). Farklar eşleştirilmiş bootstrap ile hesaplandı (2.000 tekrar; iç test ve Ek A'da hasta birimiyle, APTOS'ta görüntü birimiyle). ✓ işareti, %95 güven aralığının 0'ı içermediğini gösterir.

| Küme | Ölçüt | Eski | Yeni | Fark [%95 GA] |
|---|---|---|---|---|
| İç test | Doğruluk | 0,733 | 0,689 | −0,044 [−0,111; 0,022] |
| | Macro-F1 | 0,387 | 0,465 | +0,078 [−0,071; 0,228] |
| | MAE | 0,444 | 0,478 | +0,033 [−0,078; 0,144] |
| | ≥2 evre sapma | 0,167 | 0,150 | −0,017 [−0,061; 0,022] |
| APTOS | Doğruluk | 0,707 | 0,592 | **−0,114** [−0,157; −0,072] ✓ |
| | Macro-F1 | 0,429 | 0,382 | −0,047 [−0,109; 0,015] |
| | MAE | 0,420 | 0,544 | **+0,124** [0,056; 0,197] ✓ (kötüleşme) |
| | ≥2 evre sapma | 0,114 | 0,108 | −0,006 [−0,040; 0,028] |
| Ek A | Doğruluk | 0,396 | 0,470 | **+0,074** [0,024; 0,120] ✓ |
| | Macro-F1 | 0,313 | 0,419 | **+0,106** [0,046; 0,165] ✓ |
| | MAE | 1,076 | 0,876 | **−0,200** [−0,298; −0,100] ✓ (iyileşme) |
| | ≥2 evre sapma | 0,334 | 0,262 | **−0,072** [−0,110; −0,032] ✓ (iyileşme) |

## Yorum

1. **Hedef evreler (1, 3, 4) çoğunlukla iyileşti.**
   - Ek A'da (250 hasta) evre 1, 3 ve 4 recall'u anlamlı olarak arttı: +0,13, +0,24, +0,31.
   - APTOS'ta evre 3 recall'u arttı (+0,54); evre 4 değişmedi; evre 1 çok az arttı (anlamlı değil).
   - İç testte evre 3 ve 4 artmış görünüyor (3/6 → 6/6, 1/4 → 4/4). Ancak bunlar 6 ve 4 görüntü (3 ve 2 hasta), yorumlanamaz.
   - İç testte evre 1 hiç tanınmadı (0/11), eklenen evre 1 örneklerine rağmen.
2. **Bedeli evre 2 ve evre 0'da ödendi.** Üç kümede de kötüleşen evreler bunlar:
   - **Evre 2:**
     - APTOS'ta 100/136 doğrudan 37/136'ya düştü. Gerçek evre 2 görüntülerinin 75'i evre 3 tahmin edildi; eski modelde bu sayı 10'du.
     - Ek A'da 32/115'ten 14/115'e düştü.
     - İç testte 5/28'den 1/28'e düştü.
   - **Evre 0:**
     - İç testte 123/131'den 113/131'e düştü; 14 görüntü evre 1 tahmin edildi (eski modelde 3).
     - APTOS'ta 234/245'ten 223/245'e düştü.
3. **Genel tablo kümeye göre farklı.**
   - **Ek A'da** (ileri evrelerin bilinçli olarak zenginleştirildiği küme) genel ölçütlerin hepsi anlamlı olarak iyileşti.
   - **APTOS'ta** doğruluk ve MAE anlamlı olarak kötüleşti. Bunun nedeni, en kalabalık ikinci sınıf olan evre 2'nin evre 3'e kayması.
   - **İç testte** genel ölçütlerde anlamlı fark yok.
4. **Olası açıklama (test edilmedi):** Eklenen örneklerin seçimi, eğitim kümesindeki evre dağılımını değiştirdi. Evre 3 ve 4 örnekleri yaklaşık 8 kat arttı, evre 2 ise yalnızca %37 arttı. Bu değişiklik, modeli evre 2–3 sınırında daha yüksek evre tahmin etmeye itmiş olabilir.

**Not:** APTOS ve Ek A daha önce raporlanmış test kümeleridir. Buradaki sonuçlar, aynı örnekler üzerinde eski ve yeni modelin karşılaştırmasıdır; bağımsız yeni bir doğrulama değildir. Model seçimi yine yalnızca 180 görüntülük doğrulama kümesiyle yapıldı.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `LOCK.json` | Seçim kuralı, kilitli manifest, ImageNet ağırlık özeti |
| `new_train_selection.csv`, `manifests/new_train_images.csv` | Eklenen 500 görüntü |
| `excluded_patients.csv`, `image_check.csv`, `dedup_vs_existing/`, `dedup_vs_aptos/` | Kalite ve kopya kontrolü |
| `manifests/eyepacs_manifest.csv` | 1.340 eğitim / 180 doğrulama / 180 iç test |
| `split_counts_before_after.json` | Eğitimden önce ve sonra evre başına görüntü ve hasta sayıları |
| `runs/R-FL/` | Yeni model: `best.pt`, `history.csv`, `loss_curves.png`, `DONE.json` |
| `FROZEN.json` | Değerlendirmeden önce dondurulan eski ve yeni ağırlık özetleri |
| `predictions/` | Eski ve yeni modelin üç kümedeki tahminleri |
| `per_grade_comparison.csv`, `summary_metrics.csv`, `paired_bootstrap_new_minus_old.csv`, `confusion_R-FL_*.csv` | Karşılaştırma tabloları |
