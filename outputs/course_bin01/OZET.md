# Deney: evre 0–1 ikili sınıflandırma (384×384 ResNet50) ve beş evreli 384 modelle karşılaştırma

5 Aralık 2026 · Betik: `scripts/course_bin01.py`

## Sonuç: ikili model iyileşme getirmedi

Ana karşılaştırma, ayrı tutulan 200 hastalık test grubunda yapıldı (133 evre 1, 246 evre 0 gözü). Bu grup eğitimden önce kilitlendi ve yalnızca bir kez açıldı.

- **Ana sonuç (yaklaşık %10 yanlış alarm):** İkili model 133 gerçek evre 1 görüntüsünden ortalama **17,0**, beş evreli model **23,7** görüntü yakaladı.
  - Fark −6,7 görüntü; hasta bazlı %95 GA [−13,9; +0,3].
  - İkili model üç tohumun üçünde de daha az yakaladı.
- **Ayırma gücü (AUC 1–0):** İkili 0,561, beş evreli 0,584. Fark −0,023; %95 GA [−0,069; 0,024].
- **Ön kayıtlı karar:** "Tutarlı iyileşme" koşulu sağlanmadı. Bu nedenle beş evreli modele evre 0–1 yardımcı eğitim hedefi ekleme deneyini **önermiyorum**.

## Kurulum

Kurallar, tohum (2032) ve listeler eğitimden önce kaydedildi (`PREREGISTRATION.json`). Listeler 5 Aralık 2026 22:42'de kilitlendi (`LOCK.json`).

**Bölümler:** Aynı hastanın iki gözü her zaman aynı bölümde.

| Bölüm | İçerik | Görüntü | Hasta | Evre 0 | Evre 1 | Evre 2–4 |
|---|---|---|---|---|---|---|
| Eğitim | Mevcut 1.740 görüntülük eğitim listesindeki evre 0/1 gözleri (yeni görüntü yok) | 1.008 | 519 | 679 | 329 | (kullanılmadı) |
| Doğrulama | Eski 180 görüntülük doğrulama kümesi + arşivden 100 kullanılmamış hasta | 380 | 190 | 251 | **78** | 51 |
| Test (nihai) | Arşivden 200 kullanılmamış hasta | 400 | 200 | 246 | **133** | 21 |

- **Hasta seçimi:** Doğrulama ve testteki yeni hastalar göz çiftine göre tabakalı seçildi. Yeni doğrulama hastaları 23 / 16 / 11 / 50, test hastaları 46 / 33 / 21 / 100 (0-1 / 1-1 / 1-2 / iki gözü 0).
- **Değiştirilen hastalar:** 25 hasta yedek hastayla değiştirildi: 2'si kalite, 23'ü kopya kuralı nedeniyle.
- **Çakışma kontrolü:** Kopya taraması mevcut EyePACS kümelerine, APTOS'a ve yeni doğrulama ile test grupları arasına karşı yapıldı. Bütün hasta ve görüntü çakışma kontrolleri sıfır.
- **Görüntü kaynağı:** Görüntüler diskteki arşivden çıkarıldı; yeni indirme yapılmadı.

**İkili model:**

- **Mimari ve kayıp:** ResNet50 (aynı ImageNet ağırlıkları) + 2 çıkışlı sınıflandırıcı; Focal Loss (γ = 2).
- **Ayarlar:** Beş evreli koşuyla aynı: AdamW 1e-4, batch 16, aynı ön işleme ve veri artırma, AMP.
- **Erken durdurma:** Doğrulama kaybı 5 epoch iyileşmezse.
- **Checkpoint seçimi:** En yüksek doğrulama AUC'si.

**Beş evreli model:** `course_res384` r384_s42/43/44. Ağırlıkları yalnızca okundu; değerlendirmeden önce ağırlık özetleri dondurma kaydıyla karşılaştırıldı.

**Skor ve eşik:**

- **Skorlar:** İkili modelde p1, beş evreli modelde p1/(p0+p1).
- **Eşik:** Her model için ayrı belirlendi: doğrulamadaki 251 evre 0 gözünde yanlış alarm %10 olacak şekilde.

## Sonuçlar (tohum bazında ve ortalama)

Kaynak: `results_per_seed.csv`. Hücrelerde gerçek evre 1 gözlerinden yakalanan sayı, parantez içinde gerçekleşen yanlış alarm oranı var.

| Küme | Tohum | İkili: yakalanan | Beş evreli: yakalanan | Fark | AUC ikili / beş |
|---|---|---|---|---|---|
| **Test (133 evre 1)** | 42 | 16 (%6,1) | 26 (%11,0) | −10 | 0,573 / 0,611 |
| | 43 | 16 (%11,4) | 20 (%10,2) | −4 | 0,560 / 0,539 |
| | 44 | 19 (%10,6) | 25 (%9,8) | −6 | 0,548 / 0,602 |
| | **Ort.** | **17,0** (%9,3) | **23,7** (%10,3) | **−6,7** [−13,9; +0,3] | **0,561 / 0,584** |
| Doğrulama (78 evre 1; eşik burada belirlendi) | Ort. | 12,0 (%10,0) | 12,0 (%10,0) | 0 | 0,619 / 0,590 |
| 600 görüntülük küme (205 evre 1; keşifsel) | 42 | 21 (%4,8) | 36 (%11,6) | −15 | 0,559 / 0,586 |
| | 43 | 37 (%11,6) | 39 (%10,9) | −2 | 0,572 / 0,570 |
| | 44 | 37 (%10,9) | 51 (%9,9) | −14 | 0,591 / 0,625 |
| | **Ort.** | **31,7** (%9,1) | **42,0** (%10,8) | **−10,3** [−18,9; −2,5] | 0,574 / 0,594 |

Hasta bazlı bootstrap sonuçları (2.000 tekrar) `bootstrap_binary_minus_fiveclass.csv` dosyasında.

**Notlar:**

- **Yanlış alarm oranları:** Eşikler doğrulamada sabitlendiği için gerçekleşen yanlış alarm oranları %10'un çevresinde değişiyor. İkili modelin tohum 42'si testte daha temkinli (%6,1). Bu tohum hariç tutulsa bile ikili model, beş evreli modelden daha az evre 1 yakalıyor.
- **Doğrulamadaki AUC üstünlüğü testte tekrarlanmadı.** İkili model doğrulamada daha yüksek AUC'ye sahip (0,619'a karşı 0,590). Ancak checkpoint bu kümede AUC'ye göre seçildiği için bu üstünlük iyimser bir tahmin.
- **Evre 2 bilgisi:** Testteki 21 evre 2 gözünden 7–8'i, beş evreli modelin aynı eşiğiyle "evre 1" sayılıyor. İkili model evre 2 görmediği için bu karşılaştırma yapılamaz.

## Eğitim eğrileri

| Tohum | Epoch | En düşük doğrulama kaybı | Seçilen (en yüksek doğrulama AUC'si) |
|---|---|---|---|
| 42 | 6 | epoch 0 | epoch 4 (0,641) |
| 43 | 6 | epoch 0 | epoch 1 (0,612) |
| 44 | 8 | epoch 2 | epoch 5 (0,604) |

- **Aşırı öğrenme:** Eğitim kaybı düzenli düşüyor (yaklaşık 0,16'dan 0,07–0,09'a). Doğrulama kaybı ise ilk 1–3 epoch'tan sonra yükseliyor.
- **Doğrulama AUC'si:** Epoch'lar boyunca 0,52 ile 0,64 arasında dalgalanıyor ve belirgin bir öğrenme eğilimi göstermiyor.
- **Daha uzun eğitim:** Bu tabloda daha uzun eğitimin bu ayrımı iyileştireceğine dair bir işaret yok.

## Yorum

- **Görevi daraltmak işe yaramadı.** Model yalnızca evre 0–1 ayrımına odaklandığında da EyePACS'te bu ayrımı daha iyi yapamadı. Ayrıca beş evreli modelin diğer evrelerden öğrendiği sıralı bilgiyi kaybetti.
- **Önceki deneylerle birlikte değerlendirme:** Önceki üç deney de bu ayrımı belirgin biçimde iyileştirmedi: 224 → 384 çözünürlük, eğitimdeki evre 1 görüntülerini iki katına çıkarmak ve daha çeşitli evre 1 hastaları. Bütün denemelerde EyePACS evre 0–1 AUC'si 0,55–0,62 aralığında kaldı. Bu tablo, sınırın modelden çok veride olduğunu düşündürüyor: etiket gürültüsü ya da görüntülerdeki bilgi. Bu bir hipotezdir; test edilmedi.
- **Test grubu artık kullanılmış durumda:** 200 hastalık test grubu bu karşılaştırmada bir kez açıldı. Bundan sonraki model seçimleri için yeni bir nihai test grubu gerekecek. Arşivde kullanılmamış hasta yeterli; APTOS'un kullanılmamış görüntüleri de duruyor.

## Dosyalar

Bütün dosyalar `outputs/course_bin01/` altında; önbellek `C:\dr_data\processed\course_bin01\384\` altında.

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `LOCK.json`, `split_counts.json`, `DECISION.json` | Kurallar, sayılar, çakışma kontrolleri, eşikler, karar |
| `new_selection.csv`, `excluded_patients.csv`, `image_check.csv`, `dedup_*` | Yeni doğrulama ve test hastaları, kalite ve kopya kontrolleri |
| `manifests/bin01_manifest.csv` | Eğitim, doğrulama ve test bölümleri |
| `runs/bin_s{42,43,44}/` | `best.pt`, `history.csv`, `DONE.json`, `config_effective.json`, `train_log.txt` |
| `predictions/`, `FROZEN.json` | İkili ve beş evreli modelin skorları; ikili ağırlık özetleri |
| `results_per_seed.csv`, `results_mean.csv`, `bootstrap_binary_minus_fiveclass.csv` | Sonuç tabloları |
