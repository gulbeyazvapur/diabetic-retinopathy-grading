# Ek deney 2: evre 2 ve evre 1 örnekleriyle genişletilmiş R-FL

3 Aralık 2026 · Yapılandırma: `configs/course_rfl_stage12.yaml` · Betik: `scripts/course_rfl_stage12.py`

Bu deney, 12 ana deneyden ve ilk ek deneyden (`outputs/course_rfl_expanded/`) ayrıdır. Önceki deneylerin dosyaları değiştirilmemiştir.

## Amaç

1.340 görüntüyle eğitilen R-FL, APTOS'ta evre 3'ü daha iyi tanıdı (7/26 → 21/26). Ancak gerçek evre 2 görüntülerini daha sık evre 3 olarak tahmin etti (10 → 75). Bu deneyde eğitime evre 2 ve evre 1 örnekleri eklendi. Ölçülen üç şey:

- Evre 2'nin doğru tanınma oranı toparlanıyor mu?
- Evre 3'teki kazanım korunuyor mu?
- Evre 1 nasıl değişiyor?

## Kısa yanıt

Hücrelerde doğru tahmin / örnek sayısı var. Sıra: 840 → 1.340 → yeni (1.740 görüntü).

| Soru | Doğrulama (180) | İç test (180) | APTOS (498) | Ek A (500) |
|---|---|---|---|---|
| **Evre 2 toparlandı mı?** | 12 → 6 → **13** / 30 | 5 → 1 → **8** / 28 | 100 → 37 → **34** / 136 | 32 → 14 → **61** / 115 |
| Gerçek evre 2 → tahmin evre 3 | 4 → 9 → 7 | 2 → 3 → 2 | 10 → 75 → **77** | 8 → 20 → 12 |
| **Evre 3 kazanımı korundu mu?** | 2 → 5 → 4 / 6 | 3 → 6 → 4 / 6 | 7 → 21 → **19** / 26 | 19 → 39 → **31** / 84 |
| **Evre 1 ne kadar değişti?** | 0 → 2 → 0 / 12 | 0 → 0 → 2 / 11 | 0 → 3 → 0 / 51 | 4 → 15 → **4** / 83 |
| Bedel: evre 0 | 115 → 115 → 103 / 128 | 123 → 113 → 102 / 131 | 234 → 223 → 197 / 245 | 126 → 126 → 109 / 141 |

- **Evre 2:**
  - Ek A'da belirgin biçimde toparlandı: 14/115'ten 61/115'e çıktı; bu fark anlamlı.
  - İç testte de anlamlı arttı (1/28 → 8/28), ama yalnızca 16 hastada ölçüldü.
  - APTOS'ta toparlanmadı: 34/136 doğru. Gerçek evre 2 görüntülerinin 77'si hâlâ evre 3 tahmin ediliyor.
- **Evre 3:** Kazanımın çoğu korundu. APTOS'ta 21/26'dan 19/26'ya, Ek A'da 39/84'ten 31/84'e indi. Bu düşüşler anlamlı değil. 840 modeline göre artış iki kümede de anlamlı olarak sürüyor.
- **Evre 1:** 1.340 modelindeki küçük kazanım kayboldu. Ek A'da 15/83'ten 4/83'e düştü (anlamlı); APTOS'ta 3/51'den 0/51'e indi. İç testteki 0/11 → 2/11 artışı çok az örneğe dayanıyor.
- **Bedel:** Evre 0 recall'u dört kümede de düştü. Sağlıklı gözlerin bir kısmı artık evre 2 tahmin ediliyor; örneğin APTOS'ta 11'den 36'ya, iç testte 2'den 22'ye çıktı.

## Yöntem

Seçim kuralı, tohum ve seçim listesi eğitimden önce kaydedildi (`PREREGISTRATION.json`). Model tahminleri kullanılmadı. Manifest eğitimden önce kilitlendi (`LOCK.json`, 3 Aralık 2026 23:28).

**Seçim:**

- **Havuz:** İki gözü de bulunan EyePACS hastaları.
- **Hariç tutulanlar** (toplam 1.117 hasta):
  - Pilotun eğitim, doğrulama ve iç test hastaları (600) ile pilotta dışlananlar (4)
  - Ek A hastaları (250) ile Ek A'da dışlananlar (6)
  - İlk ek deneyde eklenen 250 hasta ile orada dışlanan 7 hasta
- **Tabakalar** gerçek göz etiketleriyle tanımlandı ve öncelik sırasıyla dolduruldu:
  1. İki gözü de evre 2 olan 120 hasta (240 evre 2 görüntüsü). Havuzda 1.892 aday vardı.
  2. İki gözü de evre 1 olan 80 hasta (160 evre 1 görüntüsü). Havuzda 528 aday vardı.

  İki gözü aynı evrede olan hastalar seçildiği için bu deneyde evre 0, 3 ve 4'ten görüntü eklenmedi. İki göz birlikte eğitime girdi.
- **Sıra:** Tabaka içinde sıralı hasta ID'leri, sabit tohumla (2028) karıştırıldı.
- **Değiştirilen hastalar:** 15 hasta, aynı tabakadan sıradaki yedek hastayla değiştirildi (`excluded_patients.csv`).
  - 4 hasta kalite kuralına takıldı.
  - 11 hasta kopya kuralına takıldı. Bu hastaların görüntülerinde toplam 13 eşleşme bulundu: 7'si eğitim, 3'ü Ek A, 2'si doğrulama görüntüsüyle, 1'i bir APTOS görüntüsüyle. Eşleşmelerin hepsi pHash ≤ 2 kuralından geldi ve benzerlik düşüktü (NCC 0,24–0,61). Bu nedenle eşleşmelerin çoğu büyük olasılıkla yanlış pozitifti; kural yine de önceki deneylerdeki gibi uygulandı.
  - Son taramada mevcut 2.200 EyePACS görüntüsüyle ve 498 APTOS görüntüsüyle eşleşme kalmadı.
- **Arşiv:** Arşivden yalnızca seçilen 400 görüntü çıkarıldı (yaklaşık 0,42 GiB). Arşiv parçaları değiştirilmedi.

**Eğitim kümeleri** (`split_counts_before_after.json`). Parantez içindeki sayılar, o evreden en az bir gözü olan hasta sayısıdır.

| | Evre 0 | Evre 1 | Evre 2 | Evre 3 | Evre 4 | Toplam |
|---|---|---|---|---|---|---|
| 840 (pilot) | 621 (330) | 55 (44) | 124 (77) | 22 (14) | 18 (11) | 840 (420) |
| 1.340 (ilk ek deney) | 679 (388) | 169 (129) | 170 (123) | 176 (110) | 146 (94) | 1.340 (670) |
| Bu deneyde eklenen | 0 | 160 (80) | 240 (120) | 0 | 0 | 400 (200) |
| **Yeni eğitim** | 679 (388) | 329 (209) | 410 (243) | 176 (110) | 146 (94) | **1.740 (870)** |

Aşağıdaki kümeler sabit tutuldu; kilit adımında özet değerleri karşılaştırılarak doğrulandı:

- 1.340 eski eğitim görüntüsü
- Doğrulama kümesi (90 hasta / 180 görüntü)
- İç test (90 hasta / 180 görüntü)
- APTOS dış testi (498 görüntü)
- Ek A (500 görüntü)

**Eğitim:** Önceki R-FL modelleriyle aynı ayarlar kullanıldı. `config_resolved.yaml` dosyaları karşılaştırıldı ve yalnızca çıktı klasörü farklı.

- ImageNet başlangıç ağırlıkları: `resnet50-11ad3fa6.pth` (SHA-256 `11ad3fa6…`)
- Tohum 42, aynı ön işleme, batch 16
- Focal Loss, γ = 2
- Erken durdurma: doğrulama kaybı 5 epoch iyileşmezse
- Checkpoint seçimi: en düşük doğrulama MAE; eşitlikte QWK

Model 8 epoch çalıştı. Epoch 0 ile epoch 4'ün doğrulama MAE'si aynıydı (0,483); QWK'si daha yüksek olan epoch 4 seçildi. Seçim ölçütü olan doğrulama MAE'si üç modelde sırasıyla 0,439, 0,461 ve 0,483. Yani yeni model, kendi seçim ölçütünde üç model arasında en zayıf olanı.

## Evre başına sonuçlar

Tablo `per_grade_comparison.csv` dosyasından alındı. Hücrelerde doğru tahmin sayısı ve parantez içinde recall var.

| Küme | Evre | Örnek | 840 | 1.340 | Yeni |
|---|---|---|---|---|---|
| Doğrulama | 0 | 128 | 115 (0,898) | 115 (0,898) | 103 (0,805) |
| | 1 | 12 | 0 (0,000) | 2 (0,167) | 0 (0,000) |
| | 2 | 30 | 12 (0,400) | 6 (0,200) | 13 (0,433) |
| | 3 | 6 | 2 (0,333) | 5 (0,833) | 4 (0,667) |
| | 4 | 4 | 2 (0,500) | 2 (0,500) | 3 (0,750) |
| İç test | 0 | 131 | 123 (0,939) | 113 (0,863) | 102 (0,779) |
| | 1 | 11 | 0 (0,000) | 0 (0,000) | 2 (0,182) |
| | 2 | 28 | 5 (0,179) | 1 (0,036) | 8 (0,286) |
| | 3 | 6 | 3 (0,500) | 6 (1,000) | 4 (0,667) |
| | 4 | 4 | 1 (0,250) | 4 (1,000) | 4 (1,000) |
| APTOS | 0 | 245 | 234 (0,955) | 223 (0,910) | 197 (0,804) |
| | 1 | 51 | 0 (0,000) | 3 (0,059) | 0 (0,000) |
| | 2 | 136 | 100 (0,735) | 37 (0,272) | 34 (0,250) |
| | 3 | 26 | 7 (0,269) | 21 (0,808) | 19 (0,731) |
| | 4 | 40 | 11 (0,275) | 11 (0,275) | 14 (0,350) |
| Ek A | 0 | 141 | 126 (0,894) | 126 (0,894) | 109 (0,773) |
| | 1 | 83 | 4 (0,048) | 15 (0,181) | 4 (0,048) |
| | 2 | 115 | 32 (0,278) | 14 (0,122) | 61 (0,530) |
| | 3 | 84 | 19 (0,226) | 39 (0,464) | 31 (0,369) |
| | 4 | 77 | 17 (0,221) | 41 (0,532) | 39 (0,506) |

Yeni ve 1.340 modeli arasındaki anlamlı recall farkları (eşleştirilmiş bootstrap, %95 güven aralığı 0'ı içermiyor):

- Evre 2: doğrulamada +0,233, iç testte +0,250, Ek A'da +0,409
- Evre 0: doğrulamada −0,094, APTOS'ta −0,106, Ek A'da −0,121
- Evre 1: Ek A'da −0,133

Gerçek evre 2'nin tahmin dağılımı aşağıda; tüm karışıklık matrisleri `confusion_matrices.csv` dosyasında. Her hücrede sırasıyla tahmin edilen evre 0 / 1 / 2 / 3 / 4 sayıları var.

| Küme | 840 | 1.340 | Yeni |
|---|---|---|---|
| Doğrulama (30) | 12 / 1 / 12 / 4 / 1 | 13 / 1 / 6 / 9 / 1 | 6 / 3 / 13 / 7 / 1 |
| İç test (28) | 21 / 0 / 5 / 2 / 0 | 20 / 2 / 1 / 3 / 2 | 13 / 2 / 8 / 2 / 3 |
| APTOS (136) | 11 / 0 / 100 / 10 / 15 | 6 / 3 / 37 / 75 / 15 | 4 / 0 / 34 / 77 / 21 |
| Ek A (115) | 73 / 1 / 32 / 8 / 1 | 66 / 4 / 14 / 20 / 11 | 33 / 1 / 61 / 12 / 8 |

## Genel ölçütler

Tablo `summary_metrics.csv` dosyasından alındı; değerler 840 → 1.340 → yeni sırasıyla verildi. Bootstrap farkları `paired_bootstrap.csv` dosyasında: 2.000 tekrar, APTOS'ta görüntü birimiyle, diğer kümelerde hasta birimiyle. ✓ işareti, yeni ile 1.340 arasındaki farkın %95 güven aralığının 0'ı içermediğini gösterir.

| Küme | Doğruluk | Macro-F1 | MAE | ≥2 evre sapma |
|---|---|---|---|---|
| Doğrulama | 0,728 → 0,722 → 0,683 | 0,409 → 0,439 → 0,461 | 0,439 → 0,461 → 0,483 | 0,144 → 0,128 → 0,144 |
| İç test | 0,733 → 0,689 → 0,667 | 0,387 → 0,465 → 0,499 | 0,444 → 0,478 → 0,567 | 0,167 → 0,150 → 0,222 ✓ (kötüleşme) |
| APTOS | 0,707 → 0,592 → 0,530 ✓ (kötüleşme) | 0,429 → 0,382 → 0,344 | 0,420 → 0,544 → 0,647 ✓ (kötüleşme) | 0,114 → 0,108 → 0,163 ✓ (kötüleşme) |
| Ek A | 0,396 → 0,470 → 0,488 | 0,313 → 0,419 → 0,432 | 1,076 → 0,876 → 0,794 | 0,334 → 0,262 → 0,218 ✓ (iyileşme) |

Yeni model 840 modeliyle karşılaştırıldığında:

- APTOS'ta dört ölçütte de anlamlı olarak daha kötü.
- Ek A'da dört ölçütte de anlamlı olarak daha iyi.
- Doğrulama ve iç testte genel ölçütlerdeki farklar anlamlı değil.

## Yorum

1. **Evre 2 kümeye göre farklı davrandı.** EyePACS kümelerinde (doğrulama, iç test, Ek A) evre 2 toparlandı; Ek A'daki artış büyük ve anlamlı. APTOS'ta ise toparlanmadı ve evre 2 → 3 karışıklığı sürdü (75 → 77). Bu nedenle evre 2 → 3 kayması yalnızca eğitimdeki evre 2 azlığıyla açıklanamıyor. APTOS'taki görüntü ve etiketleme farkı (alan kayması) da rol oynuyor olabilir. Bu bir hipotezdir; test edilmedi.
2. **Evre 3 kazanımı büyük ölçüde korundu**, ama 1.340 modelinin seviyesinin biraz altında kaldı. Düşüşler anlamlı değil.
3. **Evre 1 iyileşmedi.** 160 yeni evre 1 görüntüsüne rağmen evre 1 recall'u 840 modelinin seviyesine döndü. Gerçek evre 1 görüntülerinin çoğu hâlâ evre 0 ya da evre 2 tahmin ediliyor.
4. **Bedeli evre 0 ödedi.** Sağlıklı gözlerin evre 2 tahmin edilmesi arttı. APTOS'taki genel kötüleşmenin ve iç testteki ≥2 evre sapma artışının ana nedeni bu.

**Sınırlılıklar:**

- **Küçük örnek sayıları:** Doğrulama ve iç testte evre 1, 3 ve 4 için yalnızca 11–12, 6 ve 4 görüntü var (8, 3 ve 2 hasta). Bu evrelerdeki farklar 1–3 görüntüye dayanıyor; bunlardan sonuç çıkarılamaz. Evre 3 ve 4 yorumları için APTOS ve Ek A daha bilgilendiricidir.
- **Daha önce kullanılmış kümeler:** Doğrulama kümesi her üç modelin seçiminde kullanıldı. İç test, APTOS ve Ek A daha önce raporlandı ve önceki iki ek deney bu sonuçlara bakılarak tasarlandı. Buradaki sonuçlar, aynı örnekler üzerinde üç modelin karşılaştırmasıdır; bağımsız yeni bir doğrulama değildir.
- **Ayar değişikliği yapılmadı:** Test sonuçlarına göre hiçbir ayar değiştirilmedi. Model seçimi yalnızca doğrulama kümesiyle yapıldı.
- **Tek eğitim:** Her model tek tohumla bir kez eğitildi. Farkların bir kısmı eğitimin rastlantısal değişkenliğinden gelebilir.

## Dosyalar

Bütün dosyalar `outputs/course_rfl_stage12/` altında.

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `LOCK.json` | Seçim kuralı, tohum, beş evrenin yeni görüntü sayıları, kilitli manifest, ağırlık özetleri |
| `new_train_selection.csv`, `manifests/new_train_images.csv` | Eklenen 400 görüntü |
| `excluded_patients.csv`, `image_check.csv`, `dedup_vs_existing/`, `dedup_vs_aptos/` | Kalite ve kopya kontrolü |
| `manifests/eyepacs_manifest.csv` | 1.740 eğitim / 180 doğrulama / 180 iç test |
| `split_counts_before_after.json` | 840, 1.340 ve yeni eğitim kümelerinde evre başına görüntü ve hasta sayıları |
| `train_log.txt`, `runs/R-FL/` | Eğitim günlüğü; yeni model (`best.pt`, `history.csv`, `loss_curves.png`, `DONE.json`, `config_resolved.yaml`) |
| `FROZEN.json` | Değerlendirmeden önce dondurulan üç ağırlığın özetleri |
| `predictions/` | Üç modelin dört kümedeki tahminleri |
| `per_grade_comparison.csv`, `summary_metrics.csv`, `confusion_matrices.csv`, `paired_bootstrap.csv`, `evaluation_checks.json` | Karşılaştırma tabloları ve tutarlılık kontrolü |
