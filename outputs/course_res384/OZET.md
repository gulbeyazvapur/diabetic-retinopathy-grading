# Çözünürlük deneyi: 224×224 ve 384×384 (R-FL, 3 tohum)

4 Aralık 2026 · Yapılandırma: `configs/course_res384.yaml` · Betik: `scripts/course_res384.py`

## Sonuç

Ön kayıtlı karar kuralına göre sonuç **belirsiz**.

- **Evre 1–0 AUC'si arttı.** 384, evre 1'i evre 0'dan biraz daha iyi ayırıyor ve bu artış üç tohumda da görülüyor. Ortalama AUC 0,551'den 0,594'e çıktı; fark +0,043, %95 güven aralığı [0,003; 0,081].
- **Ama hedefe ulaşılmadı.** Ortalama AUC 0,594 ile 0,65 hedefinin altında kaldı.
- **384 evre 1'i daha sık yakalamıyor; tersine daha temkinli.**
  - Evre 1 recall'u 0,172'den 0,101'e düştü (anlamlı).
  - Gerçek evre 0'ın evre 1 tahmin edilmesi de azaldı: tohum başına ortalama 38'den 21,3'e. Oran 0,129'dan 0,073'e indi (anlamlı).
  - Evre 1 precision'ı değişmedi (0,433 → 0,407; anlamlı değil).
  - Yani 384 yanlış alarmı artırmıyor, azaltıyor. Bunu evre 1 recall'undan vazgeçerek yapıyor.

## Yöntem

**Eğitim:** 1.740 görüntülük eğitim listesi (`course_rfl_stage12`) ve ResNet50 + Focal Loss (γ = 2) kullanıldı.

- Ayarlar pilot1200 ile aynı: aynı ImageNet ağırlıkları, AdamW 1e-4, batch 16, yatay çevirme + 15° döndürme ve doğrulama kaybına göre erken durdurma (sabır 5).
- Ağırlıklar, mevcut 180 görüntülük doğrulama kümesinde en düşük MAE'ye göre seçildi.
- Tohumlar 42, 43, 44.
- Aynı tohumlu 224 ve 384 koşularının `config_resolved.yaml` dosyaları yalnızca `data.img_size` ve çıktı klasöründe farklı.
- Dosyada görünen `cache_size: 256` değeri bu deneyde kullanılmadı; önbellek, koşu manifestlerinden okundu.

**Ön işleme:** İki çözünürlükte aynı protokol kullanıldı.

- Orijinal görüntü tam çözünürlükte okundu, siyah kenarlar kırpıldı, kare dolgu yapıldı ve INTER_AREA ile tek adımda S×S boyutuna küçültüldü.
- Önbellek boyutu girdi boyutuna eşit olduğu için DataLoader'daki yeniden boyutlandırma görüntüyü değiştirmiyor; bu sayısal olarak doğrulandı.
- Önceki 224, tohum 42 modeli bu protokole uymuyordu: 256 px ara önbellek, ikinci bir küçültme ve büyük dosyalarda yarım çözünürlükte okuma kullanıyordu. Bu yüzden kullanılmadı; 224'ün üç tohumu da yeniden eğitildi.

**Karşılaştırma kümesi** (`dev_selection.csv`):

- **Seçim:** 300 hasta, 600 görüntü. Hasta havuzu, daha önce hiçbir kümede kullanılmamış ya da dışlanmamış EyePACS hastaları. Seçim, hastanın en yüksek evresine göre tabakalı ve sabit tohumla (2029) yapıldı.
  - En yüksek evresi 1 olan 140 hasta
  - En yüksek evresi 0 olan 100 hasta
  - En yüksek evresi 2 olan 60 hasta
- **Görüntü sayıları:** Evre 0: 294, evre 1: 205, evre 2: 101.
- **Değiştirilen hastalar:** 14 hasta (2'si kalite, 12'si kopya kuralı nedeniyle) aynı tabakadan yedekle değiştirildi.
- **Kilit:** Liste eğitimden önce kilitlendi (`LOCK.json`, 4 Aralık 2026 00:05).
- **Çakışma kontrolü:** Eğitim, doğrulama, iç test, Ek A ve APTOS ile hasta ve görüntü çakışması sıfır.

**Önemli not:** Bu küme evre 1 açısından zenginleştirildi. Gerçek evre 1 oranı %34; EyePACS'te bu oran yaklaşık %7. Bu yüzden doğruluk ve ham precision bu örneklem bağlamında yorumlanmalı. Tabaka ağırlıklı precision, kümenin EyePACS'teki en yüksek evresi 0, 1 ve 2 olan hastaların oranına göre yeniden ağırlıklandırılmasıyla hesaplandı.

**Ana ölçüt:** Gerçek evre 0 ve evre 1 görüntülerinde, p1/(p0+p1) skoruyla hesaplanan AUC.

**Güven aralıkları:** Hasta bazlı eşleştirilmiş bootstrap (2.000 tekrar). Ortalama farkta, her tekrarda üç tohumun ortalaması alındı.

## Karşılaştırma kümesi: tohum bazında sonuçlar

Kaynak: `metrics_per_seed.csv`.

| Çözünürlük | Tohum | AUC 1–0 | Evre 1 recall | Evre 1 precision (ham / ağırlıklı) | Evre 1 tahmini (doğru / toplam) | Gerçek 0 → tahmin 1 (/294) | Macro-F1 | ≥2 evre sapma | Doğruluk |
|---|---|---|---|---|---|---|---|---|---|
| 224 | 42 | 0,535 | 0,127 | 0,347 / 0,059 | 26 / 75 | 43 | 0,232 | 0,143 | 0,477 |
| 224 | 43 | 0,538 | 0,195 | 0,471 / 0,098 | 40 / 85 | 36 | 0,264 | 0,137 | 0,508 |
| 224 | 44 | 0,579 | 0,195 | 0,482 / 0,116 | 40 / 83 | 35 | 0,259 | 0,138 | 0,515 |
| **224 ortalama** | | **0,551** | **0,172** | **0,433 / 0,091** | 35,3 / 81,0 | **38,0** | 0,252 | 0,139 | 0,500 |
| 384 | 42 | 0,586 | 0,098 | 0,417 / 0,163 | 20 / 48 | 19 | 0,257 | 0,103 | 0,527 |
| 384 | 43 | 0,570 | 0,185 | 0,404 / 0,114 | 38 / 94 | 40 | 0,261 | 0,118 | 0,508 |
| 384 | 44 | 0,625 | 0,020 | 0,400 / 0,119 | 4 / 10 | 5 | 0,223 | 0,127 | 0,513 |
| **384 ortalama** | | **0,594** | **0,101** | **0,407 / 0,132** | 20,7 / 50,7 | **21,3** | 0,247 | 0,116 | 0,516 |

Evre 1 için 205, evre 0 için 294 görüntü var.

## 384 − 224 farkları

Kaynak: `bootstrap_384_minus_224_dev.csv`. %95 güven aralıkları hasta bazında hesaplandı.

| Ölçüt | Fark (3 tohum ortalaması) | %95 GA | Tohum 42 | Tohum 43 | Tohum 44 |
|---|---|---|---|---|---|
| **AUC 1–0 (ana ölçüt)** | **+0,043** | **[0,003; 0,081]** | +0,051 | +0,031 | +0,046 |
| Evre 1 recall | −0,072 | [−0,113; −0,028] | −0,029 | −0,010 | −0,176 |
| Evre 1 precision (ham) | −0,026 | [−0,157; 0,107] | +0,070 | −0,066 | −0,082 |
| Gerçek 0 → tahmin 1 oranı | −0,057 | [−0,083; −0,030] | −0,082 | +0,014 | −0,102 |
| Macro-F1 | −0,005 | [−0,028; 0,018] | +0,025 | −0,003 | −0,036 |
| ≥2 evre sapma | −0,023 | [−0,042; −0,006] | −0,040 | −0,018 | −0,012 |
| Doğruluk | +0,016 | [−0,009; 0,041] | +0,050 | 0,000 | −0,002 |

Tohum bazındaki AUC farklarının güven aralıklarının üçü de 0'ı içeriyor. Yönün üç tohumda da aynı olması ve ortalamanın güven aralığının 0'ı dışarıda bırakması, artışın gerçek ama küçük olduğunu gösteriyor.

## Gerçek evre 1 görüntüleri nereye gidiyor?

Kaynak: `confusion_dev.csv`. Her hücrede, toplam 205 gerçek evre 1 görüntüsünün sırasıyla tahmin edilen evre 0 / 1 / 2 / 3 / 4 sayıları var.

| Tohum | 224 | 384 |
|---|---|---|
| 42 | 161 / 26 / 15 / 1 / 2 | 167 / 20 / 16 / 0 / 2 |
| 43 | 137 / 40 / 27 / 0 / 1 | 153 / 38 / 12 / 0 / 2 |
| 44 | 146 / 40 / 15 / 1 / 3 | 184 / 4 / 15 / 0 / 2 |

İki çözünürlükte de gerçek evre 1 görüntülerinin yaklaşık %70–90'ı evre 0 tahmin ediliyor. 384'ün tohum 44 modeli neredeyse hiç evre 1 demiyor; 600 görüntüde yalnızca 10 kez. Bu, evre 1 karar sınırının tohuma çok bağlı olduğunu gösteriyor.

## Geçmiş karşılaştırma (daha önce kullanılmış kümeler)

Kaynak: `metrics_mean_over_seeds.csv`. Değerler 3 tohumun ortalaması.

| Küme | AUC 1–0: 224 → 384 | Evre 1 recall | Macro-F1 | Doğruluk | ≥2 evre sapma |
|---|---|---|---|---|---|
| Doğrulama (180; seçimde kullanıldı) | 0,610 → 0,598 | 0,250 → 0,028 | 0,509 → 0,478 | 0,676 → 0,730 | 0,139 → 0,094 |
| İç test (180) | 0,512 → 0,584 | 0,152 → 0,182 | 0,497 → 0,551 | 0,633 → 0,724 | 0,150 → 0,119 |
| APTOS (498) | 0,536 → 0,760 | 0,098 → 0,013 | 0,346 → 0,393 | 0,505 → 0,562 | 0,100 → 0,116 |
| Ek A (500) | 0,582 → 0,659 | 0,157 → 0,181 | 0,407 → 0,489 | 0,442 → 0,533 | 0,247 → 0,175 |

Bu kümelerde evre 1 görüntüsü azdır: doğrulamada 12, iç testte 11, APTOS'ta 51, Ek A'da 83. Ayrıca bu kümeler daha önce kullanıldı; bu yüzden sonuçlar yalnızca geçmiş karşılaştırma olarak okunmalı.

- **Genel performans 384'te çoğunlukla daha iyi.** İç test, Ek A ve APTOS'ta doğruluk ve macro-F1 arttı; seçim ölçütü olan doğrulama MAE'si de iyileşti (224'te 0,467–0,506, 384'te 0,356–0,428).
- **APTOS'ta ayırma gücü belirgin arttı** (AUC 0,54 → 0,76). Ama evre 1 tahmini yine neredeyse hiç yapılmıyor (recall 0,013).
- **Yeni karşılaştırma kümesinde artış küçük** (0,55 → 0,59). Bu fark, EyePACS'e özgü bir sınır olduğunu düşündürüyor: etiket gürültüsü ya da görüntü kalitesi. Bu bir hipotezdir; test edilmedi.

## Sonraki tek adım

**Öneri:** Karşılaştırma kümesinden kör uzman derecelendirmesi.

- **Ne yapılacak:** Sabit tohumla 50 "evre 1" ve 50 "evre 0" etiketli görüntü seçilir ve karışık sırayla bir göz hekimine gösterilir. Hekim mevcut etiketleri ve model tahminlerini görmez.
- **Ne ölçülecek:**
  - Uzman ile EyePACS etiketi arasındaki uyum (kappa)
  - 384 modellerinin AUC'si, yalnızca uzmanın da onayladığı görüntülerde
- **Kısıt:** Eğitim etiketleri değiştirilmez.
- **Sonuçların anlamı:**
  - Uyum düşükse, evre 0–1 ayrımının üst sınırını model değil etiketler belirliyor demektir. O durumda çözünürlüğü daha da artırmak (512) ya da dengeli örnekleme beklenen kazancı vermez.
  - Uyum yüksek ve AUC hâlâ düşükse, sıradaki deney aynı protokolle 512×512 olur.
- **Uzman bulunamazsa:** Sıradaki tek eğitim deneyi, aynı protokolle 512×512 ve 3 tohum olmalı.

## Dosyalar

Bütün dosyalar `outputs/course_res384/` altında.

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `LOCK.json` | Karşılaştırma kümesi kuralı, tohumlar, protokol, ana ölçüt, hedef, karar kuralı; çakışma kontrolleri |
| `dev_selection.csv`, `excluded_patients.csv`, `image_check.csv`, `dedup_vs_existing/`, `dedup_vs_aptos/` | Karşılaştırma kümesi ve kontroller |
| `manifests/` | İki çözünürlük için eğitim, doğrulama, iç test, karşılaştırma kümesi, APTOS ve Ek A manifestleri |
| `runs/r{224,384}_s{42,43,44}/` | 6 koşu: `train_log.txt`, `runs/R-FL/` (`best.pt`, `history.csv`, `DONE.json`, `config_resolved.yaml`) |
| `FROZEN.json`, `predictions/` | Dondurulmuş ağırlık özetleri; 6 modelin 5 kümedeki tahminleri |
| `metrics_per_seed.csv`, `metrics_mean_over_seeds.csv`, `bootstrap_384_minus_224_dev.csv`, `confusion_dev.csv`, `DECISION.json` | Sonuç tabloları ve ön kayıtlı karar |

Önbellekler `C:\dr_data\processed\course_res384\{224,384}\` altında. Önceki deneylerin dosyaları değiştirilmedi.
