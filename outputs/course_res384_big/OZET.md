# Veri genişletme deneyi: R-FL 384×384, eğitim 1.740 → 3.500 görüntü

6 Aralık 2026 · Betik: `scripts/course_res384_big.py` · Yapılandırma: `configs/course_res384.yaml`

## Sonuç

Ana ölçütte iyileşme yok. Nihai testte, yaklaşık %10 evre 0 yanlış alarmında yeni model 143 gerçek evre 1 görüntüsünden ortalama **27,3** tanesini yakaladı; referans model **35,3** tanesini yakalamıştı.

- **Fark:** −8,0 görüntü; hasta bazlı %95 GA [−16,3; −0,3].
- **Tohum bazında:** Fark −11, −10 ve −3; yeni model üç tohumda da daha az yakaladı.

Öte yandan yeni model genel tabloda biraz daha iyi, ama nihai testteki farkların hiçbiri anlamlı değil:

- **Ayırma gücü:** AUC 1–0, 0,625'ten 0,642'ye çıktı.
- **Genel beş evreli performans:**
  - Eşiksiz tahminde macro-F1 0,516'dan 0,550'ye çıktı.
  - ≥2 evre sapma 0,131'den 0,099'a, doğruluk 0,578'den 0,595'e değişti. Bu iki ölçüt nokta tahmin; güven aralığı hesaplanmadı.
- **Evre 2 → 1 hatası değişmedi:** 107 görüntüde 8,0'dan 8,3'e.

## Kurulum

**Referans:** `course_res384` r384_s42/43/44 (1.740 görüntü).

- Bu modeller yeni koşulla aynı protokolle eğitilip seçilmişti: aynı ön işleme, Focal γ = 2, en çok 30 epoch, doğrulama kaybına göre erken durdurma (sabır 5).
- Ağırlık seçimi eski 180 görüntülük doğrulama kümesinde, doğrulama MAE'sine göre yapılmıştı. Yeni koşul da aynı kümeyi ve aynı ölçütü kullandı.
- Bu nedenle referans yeniden eğitilmedi. Ayar dosyaları yalnızca çıktı klasöründe farklı.

**Seçim:** Kurallar, tohum (2033) ve listeler eğitimden önce kaydedildi (`PREREGISTRATION.json`). Liste 6 Aralık 2026 00:12'de kilitlendi (`LOCK.json`); 31 çakışma kontrolünün hepsi sıfır.

- **Hasta havuzu:** Daha önce hiçbir kümede kullanılmamış ya da dışlanmamış EyePACS hastaları.
- **Eğitime eklenen:** 880 hasta (1.760 görüntü). Seçim, hastanın en yüksek evresine göre tabakalı yapıldı: evre 0–4 için sırasıyla 280 / 220 / 240 / 70 / 70 hasta. İki gözün aynı evrede olması şartı aranmadı.
- **Nihai test:** Aynı tabakalardan, eğitim seçiminden sonra sıradaki adaylar arasından 300 hasta (600 görüntü): 100 / 100 / 60 / 20 / 20.
- **Değiştirilen hastalar:** 88 hasta aynı tabakadan yedekle değiştirildi; 6'sı kalite, 82'si kopya kuralı nedeniyle. Kopya eşleşmelerinin çoğu pHash ≤ 2 kuralından geliyor ve büyük olasılıkla yanlış pozitif. Kural yine de önceki deneylerdeki gibi uygulandı.
- **Kopya taraması:** Son taramada mevcut bütün EyePACS kümeleriyle, APTOS'la ve yeni eğitim ile nihai test arasında eşleşme kalmadı.

**Evre başına sayılar.** Hücrelerde görüntü sayısı, parantez içinde o evreden en az bir gözü olan hasta sayısı var.

| | Evre 0 | Evre 1 | Evre 2 | Evre 3 | Evre 4 | Toplam |
|---|---|---|---|---|---|---|
| Önceki eğitim | 679 (388) | 329 (209) | 410 (243) | 176 (110) | 146 (94) | 1.740 (870) |
| Eklenen | 761 (481) | 322 (246) | 444 (280) | 117 (81) | 116 (70) | 1.760 (880) |
| **Yeni eğitim** | 1.440 (869) | 651 (455) | 854 (523) | 293 (191) | 262 (164) | **3.500 (1.750)** |
| Nihai test | 280 (180) | 143 (108) | 107 (67) | 38 (24) | 32 (20) | 600 (300) |

**Eğitim:** Model 13 / 11 / 10 epoch çalıştı (tohum 42 / 43 / 44). Seçilen epoch'lar 5 / 8 / 8, seçilen modellerin doğrulama MAE'si 0,406 / 0,339 / 0,350. Referansta bu değerler 0,356 / 0,428 / 0,389'du.

**Eşik ve dondurma:**

- **Karar kuralı:** Modelin en olası evresi 0 ya da 1 ise, tahmin s = p1/(p0+p1) ≥ t olduğunda evre 1, aksi halde evre 0 olur. Modelin en olası evresi 2–4 ise tahmin değişmez.
- **Eşik:** Her model için ayrı belirlendi: genişletilmiş doğrulama kümesinin (`course_bin01`, eski doğrulama + 100 yeni hasta) 251 evre 0 gözünde yanlış alarm %10 olacak şekilde.
- **Dondurma:** Ağırlıklar ve eşikler nihai test tahminlerinden önce kaydedildi (`FROZEN.json`, 6 Aralık 2026 00:46).

## Nihai test (300 hasta; 280 evre 0, 143 evre 1, 107 evre 2)

Kaynak: `results_per_seed.csv`.

| Tohum | Model | Yakalanan evre 1 (/143) | Gerçekleşen yanlış alarm | Evre 1 precision | Gerçek 2 → 1 (/107) | AUC 1–0 | Macro-F1 (eşikle) | Macro-F1 (eşiksiz) | ≥2 evre sapma |
|---|---|---|---|---|---|---|---|---|---|
| 42 | Referans | 38 | %10,0 | 0,507 | 8 | 0,630 | 0,535 | 0,505 | 0,130 |
| 42 | Yeni | 27 | %10,4 | 0,409 | 10 | 0,655 | 0,531 | 0,523 | 0,098 |
| 43 | Referans | 34 | %15,0 | 0,400 | 9 | 0,616 | 0,533 | 0,534 | 0,125 |
| 43 | Yeni | 24 | %9,6 | 0,421 | 6 | 0,635 | 0,578 | 0,578 | 0,095 |
| 44 | Referans | 34 | %10,0 | 0,486 | 7 | 0,629 | 0,541 | 0,508 | 0,137 |
| 44 | Yeni | 31 | %12,9 | 0,397 | 9 | 0,636 | 0,542 | 0,549 | 0,103 |
| **Ort.** | **Referans** | **35,3** | %11,7 | 0,464 | 8,0 | 0,625 | 0,536 | 0,516 | 0,131 |
| **Ort.** | **Yeni** | **27,3** | %11,0 | 0,409 | 8,3 | 0,642 | 0,550 | 0,550 | 0,099 |

**Yeni − referans farkları** (hasta bazlı bootstrap, 2.000 tekrar; kaynak `bootstrap_new_minus_reference.csv`):

| Ölçüt | Ortalama fark [%95 GA] | Tohum 42 | Tohum 43 | Tohum 44 |
|---|---|---|---|---|
| **Yakalanan evre 1** | **−8,0 [−16,3; −0,3]** | −11 [−23; +1] | −10 [−22; +1] | −3 [−16; +10] |
| AUC 1–0 | +0,017 [−0,019; 0,056] | +0,025 | +0,019 | +0,007 |
| Yanlış alarm | −0,007 [−0,039; 0,025] | +0,004 | −0,054 | +0,029 |
| Evre 1 precision | −0,055 [−0,150; 0,036] | −0,098 | +0,021 | −0,088 |
| Gerçek 2 → 1 | +0,3 [−4,3; +5,7] | +2 | −3 | +2 |
| Macro-F1 (eşikle) | +0,014 [−0,027; 0,056] | −0,004 | +0,044 | +0,001 |

**Not:** Eşikler doğrulamada sabitlendiği için gerçekleşen yanlış alarm oranları %9,6 ile %15,0 arasında değişiyor. Referansın tohum 43 modeli testte %15 yanlış alarm veriyor ve bu, onun evre 1 sayısını yükseltiyor. Diğer iki tohumda yanlış alarm oranları yakın (yaklaşık %10–13), yine de yeni model daha az evre 1 yakaladı.

## Daha önce incelenen kümeler (keşifsel; 3 tohum ortalaması, aynı dondurulmuş eşikler)

| Küme | AUC 1–0: referans → yeni | Yakalanan evre 1: referans → yeni [%95 GA] | Gerçek 2 → 1 | Macro-F1 (eşikle) |
|---|---|---|---|---|
| 600 görüntülük küme (205 evre 1) | 0,594 → **0,647** [+0,015; +0,094] | 39,0 → 40,0 (+1,0 [−9,3; +10,7]) | 12,3 → 15,3 | 0,272 → 0,299 |
| `course_bin01` testi (133 evre 1; bir kez kullanılmış) | 0,584 → 0,617 | 17,7 → 27,7 (**+10,0** [+3,7; +16,7]) | 3,3 → 4,7 | 0,237 → 0,267 |
| İç test (11 evre 1) | 0,584 → 0,564 | 3,0 → 1,3 | 5,3 → 4,0 | 0,549 → 0,538 |
| Ek A (83 evre 1) | 0,659 → 0,687 | 22,0 → 19,0 | 7,0 → 3,7 | 0,508 → 0,516 |
| APTOS (51 evre 1) | 0,760 → **0,925** | 1,0 → 1,7 | 0,0 → 0,3 | 0,385 → 0,412 |

APTOS'ta evre 0 yanlış alarmı %14,8'den %3,1'e indi.

## Yorum

1. **Ön kayıtlı ana ölçüt iyileşmedi.** Nihai testte, aynı yanlış alarm hedefinde yeni model daha az evre 1 yakaladı.
2. **Sıralama gücünde küçük ama tutarlı bir eğilim var.** AUC 1–0, beş kümenin dördünde arttı. Bunların biri anlamlı: 600 görüntülük kümede +0,053. APTOS'ta artış büyük. Nihai testteki artış (+0,017) ise anlamlı değil.
3. **Eşik sorunu:** Doğrulamada %10 yanlış alarm için belirlenen eşik, yeni modelde testte daha az evre 1 yakalatıyor. Yani daha iyi sıralama, sabit eşikte daha fazla yakalamaya dönüşmüyor. Eşiğin belirlendiği 251 evre 0 gözü bu dönüşüm için kaba kalıyor olabilir. Bu bir hipotezdir; test edilmedi.
4. **Genel beş evreli performans biraz iyileşti, ama anlamlı değil.** Eşiksiz macro-F1 0,516'dan 0,550'ye çıktı; ≥2 evre sapma da azaldı. Evre 2 → 1 hatası değişmedi.
5. **Bu nihai test artık kullanılmış durumda.** Sonraki model seçimleri için yeni bir nihai test grubu gerekecek.

## Dosyalar

Bütün dosyalar `outputs/course_res384_big/` altında; önbellek `C:\dr_data\processed\course_res384_big\384\` altında.

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `LOCK.json`, `split_counts.json` | Kurallar, sayılar, çakışma kontrolleri |
| `new_selection.csv`, `excluded_patients.csv`, `image_check.csv`, `dedup_*` | Seçim, kalite ve kopya kontrolü |
| `manifests/eyepacs_384.csv`, `manifests/final_test_384.csv` | 3.500 eğitim / 180 doğrulama / 180 iç test; nihai test (600) |
| `runs/r384big_s{42,43,44}/` | `train_log.txt`, `runs/R-FL/` (`best.pt`, `history.csv`, `loss_curves.png`, `DONE.json`) |
| `FROZEN.json` | Test öncesi dondurulan ağırlık özetleri ve eşikler |
| `predictions/`, `results_per_seed.csv`, `results_mean.csv`, `bootstrap_new_minus_reference.csv`, `evaluate_log.txt` | Tahminler ve sonuç tabloları |
