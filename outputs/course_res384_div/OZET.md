# Ek deney: daha çeşitli evre 1 verisiyle R-FL 384×384

5 Aralık 2026 · Betik: `scripts/course_res384_div.py` · Yapılandırma: `configs/course_res384.yaml` (komut satırından `img_size=384`, `seed`, çıktı klasörü verildi)

## Sonuç: iyileşme yok

**Eşit yanlış alarmda:** Evre 0 yanlış alarm oranı benzer tutulduğunda yeni model, 205 gerçek evre 1 görüntüsünden mevcut 384 modelinden **daha fazla yakalamıyor**:
- Eşik doğrulama kümesinde sabitlendiğinde 33,3'e karşı 35,3 (−2,0).
- Eşik karşılaştırma kümesinde tam aynı yanlış alarmda keşifsel olarak ayarlandığında 32,3'e karşı 39,0 (−6,7).

**Evre 2 hatası:** Aynı koşulda gerçek evre 2'nin evre 1 tahmin edilmesi arttı: 101 görüntüde 11,0'dan 15,7'ye (+4,7).

**Ayırma gücü:** Evre 0–1 AUC'si değişmedi: 0,594'ten 0,578'e (fark −0,016, %95 GA [−0,054; 0,025]).

**Eşiksiz (en olası evre) tahminde:** Yeni model evre 1'i çok daha sık yakalıyor (20,7'den 56,7'ye). Ama yanlış alarm aynı oranda arttı (21,3'ten 55'e) ve evre 2 → 1 hatası da arttı (8,7'den 20,7'ye). Bu, modelin evre 1'i daha iyi ayırt etmesinden değil, eğitimdeki evre 1 oranının yükselmesiyle karar noktasının kaymasından kaynaklanıyor.

## Veri

Seçim kuralı, tohum (2031) ve liste eğitimden önce kaydedildi (`PREREGISTRATION.json`). Model tahminleri kullanılmadı. Liste 5 Aralık 2026 21:44'te kilitlendi (`LOCK.json`).

**Seçim:**

- **Hasta seçimi:** En az bir gözü evre 1 olan 250 yeni hasta seçildi (500 görüntü). Kotalar, EyePACS'in tamamındaki göz çifti oranına göre belirlendi (842 : 600 : 393):

  | Göz çifti | Hasta |
  |---|---|
  | Bir göz 0, diğeri 1 | 115 |
  | İki göz de 1 | 82 |
  | Bir göz 1, diğeri 2 | 53 |

- **Eklenen görüntüler:**
  - Evre 0: 115, evre 1: 332, evre 2: 53, evre 3–4: 0.
  - Evre 1 görüntüleri **250 farklı hastadan** geldi.
- **Bütünlük:** İki göz birlikte eğitime girdi.

**Kontroller:**

- **Değiştirilen hastalar:** 11 hasta yedek hastayla değiştirildi (`excluded_patients.csv`): 1'i kalite kuralı, 10'u kopya kuralı nedeniyle.
- **Kopya taraması:** Son taramada mevcut EyePACS görüntüleriyle (eğitim, doğrulama, iç test, 600 görüntülük karşılaştırma kümesi, Ek A) ve APTOS 498 ile eşleşme kalmadı.
- **Çakışma:** Yeni hastaların doğrulama, iç test, karşılaştırma kümesi, Ek A ve eski eğitim kümesiyle hasta ve görüntü çakışması sıfır.

**Eğitim kümesi:** 1.740 görüntüden 2.240 görüntüye çıktı. Hücrelerde görüntü sayısı ve parantez içinde hasta sayısı var.

| Eğitim | Evre 0 | Evre 1 | Evre 2 | Evre 3 | Evre 4 |
|---|---|---|---|---|---|
| Önce (1.740) | 679 (388) | 329 (209) | 410 (243) | 176 (110) | 146 (94) |
| Sonra (2.240) | 794 (503) | 661 (459) | 463 (296) | 176 (110) | 146 (94) |

**Eğitim ayarları:** Mevcut 384 modeliyle aynı ön işleme protokolü ve aynı ayarlar kullanıldı: aynı ImageNet ağırlıkları, ResNet50 + Focal (γ = 2), batch 16, tohum 42/43/44, aynı erken durdurma kuralı. Ağırlıklar, mevcut 180 görüntülük doğrulama kümesinde en düşük MAE'ye göre seçildi. Aynı tohumlu eski ve yeni koşuların `config_resolved.yaml` dosyaları yalnızca çıktı klasöründe farklı.

## Karşılaştırma kümesi (300 hasta, 600 görüntü; 294 evre 0, 205 evre 1, 101 evre 2)

Bu küme önceki analizde incelenmişti, ancak bu deneyde hiçbir ayar onun sonuçlarına göre seçilmedi. Eşikli satırlardaki eşik her model için ayrı belirlendi: eski doğrulama kümesinin 128 evre 0 görüntüsünde, yanlış alarm %10 olacak şekilde.

| Tohum | Model | AUC 1–0 | **Eşik (doğrulamada %10 yanlış alarm):** gerçekleşen yanlış alarm | Yakalanan evre 1 (/205) | Gerçek 2 → 1 (/101) | Evre 1 precision | **En olası evre:** yakalanan evre 1 | Gerçek 0 → 1 (/294) | Gerçek 2 → 1 | Doğruluk | Macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | Mevcut 384 | 0,586 | %14,3 | 38 | 10 | 0,422 | 20 | 19 | 9 | 0,527 | 0,257 |
| 42 | Yeni | 0,568 | %10,2 | 28 | 21 | 0,354 | 41 | 48 | 25 | 0,495 | 0,256 |
| 43 | Mevcut 384 | 0,570 | %9,5 | 34 | 15 | 0,442 | 38 | 40 | 16 | 0,508 | 0,261 |
| 43 | Yeni | 0,585 | %8,2 | 29 | 9 | 0,468 | 61 | 53 | 12 | 0,552 | 0,312 |
| 44 | Mevcut 384 | 0,625 | %6,8 | 34 | 8 | 0,548 | 4 | 5 | 1 | 0,513 | 0,223 |
| 44 | Yeni | 0,580 | %13,3 | 43 | 17 | 0,434 | 68 | 64 | 25 | 0,525 | 0,282 |
| **Ort.** | **Mevcut 384** | **0,594** | %10,2 | **35,3** | **11,0** | 0,471 | 20,7 | 21,3 | 8,7 | 0,516 | 0,247 |
| **Ort.** | **Yeni** | **0,578** | %10,5 | **33,3** | **15,7** | 0,419 | 56,7 | 55,0 | 20,7 | 0,524 | 0,283 |

Precision ve doğruluk, evre 1 açısından zenginleştirilmiş bu kümeye özgüdür (görüntülerin %34'ü evre 1; EyePACS'te yaklaşık %7). Ham değerler doğal dağılıma genellenemez. Macro-F1 ve doğruluk değerleri, en olası evre tahminine aittir.

**Yeni − mevcut farkları** (3 tohum ortalaması, hasta bazlı %95 güven aralığı; kaynak `bootstrap_new_minus_current_dev.csv`):

| Ölçüt | Fark | %95 GA |
|---|---|---|
| AUC 1–0 | −0,016 | [−0,054; 0,025] |
| Evre 1 recall (eşikle) | −0,010 | [−0,054; 0,037] |
| Gerçek 2 → 1 oranı (eşikle) | +0,046 | [−0,012; 0,103] |
| Macro-F1 (eşikle) | 0,000 | [−0,019; 0,020] |
| Evre 1 recall (en olası evre) | +0,176 | [0,132; 0,221] |
| Yanlış alarm 0 → 1 (en olası evre) | +0,115 | [0,085; 0,147] |
| Gerçek 2 → 1 oranı (en olası evre) | +0,119 | [0,067; 0,176] |
| Macro-F1 (en olası evre) | +0,036 | [0,018; 0,056] |

**Tam eşit yanlış alarmda (keşifsel):** Eşik, karşılaştırma kümesinde her modelin yanlış alarmı tam %9,9 (29/294) olacak şekilde ayarlandı:

| Model | Yakalanan evre 1 (s42 / s43 / s44 / ort.) | Gerçek 2 → 1 (ort.) |
|---|---|---|
| Mevcut 384 | 26 / 35 / 56 / **39,0** | 12,0 |
| Yeni | 28 / 34 / 35 / **32,3** | 14,3 |

## Daha önce kullanılmış kümeler (keşifsel; 3 tohum ortalaması)

| Küme | AUC 1–0 (mevcut → yeni) | Evre 1 recall, en olası evre | Gerçek 0 → 1 oranı, en olası evre | Macro-F1 |
|---|---|---|---|---|
| Doğrulama (180; 12 evre 1; seçimde kullanıldı) | 0,598 → 0,784 | 0,03 → 0,47 | %6,5 → %16,4 | 0,478 → 0,519 |
| İç test (180; 11 evre 1) | 0,583 → 0,660 | 0,18 → 0,39 | %8,4 → %18,6 | 0,551 → 0,515 |
| Ek A (500; 83 evre 1) | 0,659 → 0,616 | 0,18 → 0,29 | %5,7 → %17,5 | 0,489 → 0,456 |
| APTOS (498; 51 evre 1) | 0,760 → 0,758 | 0,01 → 0,05 | **%7,6 → %40,7** | 0,393 → 0,322 |

- **Küçük kümeler:** Doğrulama ve iç testteki AUC artışları yalnızca 11–12 evre 1 görüntüsüne dayanıyor.
- **Ek A:** Evre 1 görüntüsü en fazla olan bu kümede AUC düştü.
- **APTOS:** Yeni model gerçek evre 0 görüntülerinin %41'ini evre 1 tahmin ediyor. Bu, alan kayması altında karar noktasının ne kadar kaydığını gösteriyor.

## Eğitim eğrileri: daha fazla epoch gerekçesi var mı?

| Tohum | Çalışan epoch | En düşük doğrulama kaybı (epoch) | Seçilen epoch | Eğitim kaybı (ilk → son) |
|---|---|---|---|---|
| 42 | 10 | 4 (0,365) | 4 | 0,745 → 0,126 |
| 43 | 8 | 2 (0,397) | 2 | 0,733 → 0,160 |
| 44 | 7 | 1 (0,427) | 1 | 0,735 → 0,224 |

**Gerekçe yok.**

- **Aşırı öğrenme var, yetersiz öğrenme yok.** Eğitim kaybı her epoch düzenli olarak düşüyor. Doğrulama kaybı ise en iyi değerine epoch 1–4'te ulaşıyor, sonrasında yükselip dalgalanıyor (örneğin tohum 42'de epoch 7'de 0,887). Modelin eğitim verisine fazla uyduğunun işareti bu.
- **Erken durdurma zaten fazladan şans tanıdı.** Kural, en iyi epoch'tan sonra 5 epoch daha bekledi ve bu sürede doğrulama kaybı ya da doğrulama MAE'si bir daha iyileşmedi.
- **Öğrenme oranı düşürüldü, yine iyileşme olmadı.** Plato sırasında öğrenme oranı yarıya indirildi (sabır 2), ama bu da bir iyileşme getirmedi.
- **Doğrulamadaki evre 1 recall'u yorumlanamaz.** Değer epoch'tan epoch'a 0,08 ile 0,75 arasında sıçrıyor, çünkü yalnızca 12 görüntüye dayanıyor. Bu, eğitimin sürdürülmesi için bir sinyal sayılamaz.
- **Daha uzun eğitimin olası etkisi:** Daha fazla epoch, eğitim verisine uyumu artırır. Ama evre 0–1 ayrımı karşılaştırma kümesinde değişmedi (AUC yaklaşık 0,58–0,59). Bu tabloda daha uzun eğitimin bu ayrımı iyileştirmesini beklemek için bir dayanak yok.

## Dosyalar

Bütün dosyalar `outputs/course_res384_div/` altında; önbellek `C:\dr_data\processed\course_res384_div\384\` altında.

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `LOCK.json`, `split_counts_before_after.json` | Seçim kuralı, tohum, eklenen görüntü ve hasta sayıları, çakışma kontrolleri |
| `new_train_selection.csv`, `excluded_patients.csv`, `image_check.csv`, `dedup_vs_existing/`, `dedup_vs_aptos/` | Seçim, kalite ve kopya kontrolü |
| `manifests/` | 2.240 eğitim / 180 doğrulama / 180 iç test |
| `runs/r384div_s{42,43,44}/` | `train_log.txt`, `runs/R-FL/` (`best.pt`, `history.csv`, `loss_curves.png`, `DONE.json`) |
| `FROZEN.json`, `predictions/` | Ağırlık özetleri; 5 kümedeki tahminler |
| `metrics_per_seed.csv`, `metrics_mean_over_seeds.csv`, `bootstrap_new_minus_current_dev.csv` | Sonuç tabloları |

Önceki deneylerin dosyaları ve mevcut 384 ağırlıkları değişmedi; ağırlıkların özetleri değerlendirmeden önce kontrol edildi.
