# İki aşamalı karar kuralı: 3.500 görüntülük R-FL 384×384 modeller

6 Aralık 2026 · Betik: `scripts/course_twostage.py` · Modeller: `course_res384_big` (yeni modeller, tohum 42/43/44). Bu analizde eğitim yapılmadı.

## Kurallar

**Mevcut kural:**
- Modelin en olası evresi 0 ya da 1 ise, s = p1/(p0+p1) ≥ t olduğunda tahmin 1, değilse 0 olur.
- En olası evre 2, 3 ya da 4 ise tahmin değişmez.

**İki aşamalı kural:**
1. h = p2+p3+p4 ≥ 0,5 ise tahmin, 2, 3 ve 4 arasında olasılığı en yüksek evre olur.
2. Aksi halde, s ≥ t ise tahmin 1, değilse 0 olur.

**Eşikler:**
- **Birinci aşama:** 0,5'e önceden sabitlendi.
- **İkinci aşama (t):** Her kural ve her tohum için ayrı belirlendi: genişletilmiş doğrulama kümesinin (val2, `course_bin01`) 251 evre 0 gözünde, son tahminlerde yanlış alarm %10 olacak şekilde.
- **Dondurma:** Bütün eşikler karşılaştırmadan önce kaydedildi (`TWOSTAGE_FROZEN.json`).
- **Değerler:**

  | Tohum | Mevcut kural | İki aşamalı kural |
  |---|---|---|
  | 42 | 0,449 | 0,456 |
  | 43 | 0,533 | 0,533 |
  | 44 | 0,554 | 0,554 |

**Karşılaştırma kümeleri:** Hepsi daha önce açılmış kümeler. Eşikler bu kümelerin hiçbirine bakılarak belirlenmedi.

## APTOS'a özel eşik denenmedi

Diskteki kullanılmamış APTOS görüntüleri 574; bunların yalnızca 59'u evre 1. Bu görüntülerden ayrı bir eşik belirleme kümesi ve ayrı bir test kümesi kurmak hem yetersiz örnekle olurdu, hem de nihai APTOS değerlendirmesi için ayrılan rezervi tüketirdi. Yeni APTOS indirmemesi kararı da hâlâ geçerli. Bu nedenle APTOS yalnızca mevcut 498 görüntüyle keşifsel olarak raporlandı.

## Sonuç: iki kural pratikte aynı

### Nihai test (`course_res384_big`, 300 hasta; daha önce bir kez açılmıştı)

Kümede 280 evre 0, 143 evre 1, 107 evre 2 ve 70 evre 3–4 görüntüsü var.

| Tohum | Kural | Doğru evre 1 | Gerçek 0 → 1 | Gerçek 2 → 1 | Evre 3–4 → 0–1 | Evre 1 precision | Macro-F1 |
|---|---|---|---|---|---|---|---|
| 42 | Mevcut | 27 | 29 (%10,4) | 10 | 0 | 0,409 | 0,531 |
| 42 | İki aşama | 30 | 32 (%11,4) | 12 | 1 | 0,400 | 0,533 |
| 43 | Mevcut | 24 | 27 (%9,6) | 6 | 0 | 0,421 | 0,578 |
| 43 | İki aşama | 27 | 28 (%10,0) | 6 | 0 | 0,443 | 0,585 |
| 44 | Mevcut | 31 | 36 (%12,9) | 9 | 3 | 0,397 | 0,542 |
| 44 | İki aşama | 32 | 37 (%13,2) | 11 | 3 | 0,390 | 0,543 |
| **Ort.** | **Mevcut** | **27,3** | 30,7 | 8,3 | 1,0 | 0,409 | 0,550 |
| **Ort.** | **İki aşama** | **29,7** | 32,3 | 9,7 | 1,3 | 0,411 | 0,553 |

**İki aşama − mevcut** (hasta bazlı bootstrap, 2.000 tekrar):

| Ölçüt | Fark | %95 GA |
|---|---|---|
| Doğru evre 1 | **+2,3** | [+0,7; +4,7] |
| Gerçek 0 → 1 | +1,7 | [−0,7; +4,3] |
| Gerçek 2 → 1 | +1,3 | [+0,3; +2,7] |
| Evre 3–4 → 0–1 | +0,3 | [0; +1,0] |
| Macro-F1 | +0,003 | [−0,003; +0,010] |

- **Evre 1 kazancı küçük:** Ortalama 2,3 görüntü (tohum bazında +3, +3, +1).
- **Bedeli:** Yaklaşık 1,7 ek yanlış alarm ve 1,3 ek evre 2 → 1 hatası.
- **Genel performans değişmiyor:** Macro-F1 aynı.

### Diğer kümeler (keşifsel; 3 tohum ortalaması, mevcut → iki aşama)

| Küme | Doğru evre 1 | Gerçek 0 → 1 | Gerçek 2 → 1 | Evre 3–4 → 0–1 | Macro-F1 |
|---|---|---|---|---|---|
| 600 görüntülük küme (205 evre 1) | 40,0 → 41,0 | 21,3 → 22,3 | 15,3 → 16,3 | – | 0,299 → 0,299 |
| `course_bin01` testi (133 evre 1) | 27,7 → 29,0 | 33,7 → 34,3 | 4,7 → 6,0 | – | 0,267 → 0,264 |
| Ek A (83 evre 1, 161 evre 3–4) | 19,0 → 20,0 | 15,3 → 16,3 | 3,7 → 5,3 | 14,0 → 14,7 | 0,516 → 0,515 |
| İç test (11 evre 1) | 1,3 → 1,3 | 13,7 → 14,0 | 4,0 → 4,0 | 0,3 → 0,7 | 0,538 → 0,532 |
| APTOS (51 evre 1, 66 evre 3–4) | 1,7 → 2,0 | 7,7 → 8,0 | 0,3 → 0,7 | 0,3 → 0,3 | 0,412 → 0,414 |

Her tohumun ayrı sonuçları `results_per_seed.csv`, güven aralıkları `bootstrap_twostage_minus_current.csv` dosyasında.

## Kuralın APTOS'ta neden işe yaramadığı

Kaynak: h = p2+p3+p4 dağılımı, 3 tohum birlikte.

| Küme | Gerçek evre | Medyan h | h < 0,5 oranı |
|---|---|---|---|
| APTOS | 0 | 0,15 | %94 |
| APTOS | 1 | **0,94** | **%9** |
| APTOS | 2 | 0,99 | %1 |
| Nihai test (EyePACS) | 0 | 0,07 | %95 |
| Nihai test (EyePACS) | 1 | 0,11 | %88 |
| Nihai test (EyePACS) | 2 | 0,64 | %42 |

- **APTOS:** Model, gerçek evre 1 görüntülerinin çoğuna "evre 2 ve üzeri" için yüksek olasılık veriyor (medyan 0,94). Bu görüntülerin yalnızca %9'u düşük evre grubuna giriyor. İkinci aşamadaki eşik onları hiç görmediği için kural değişikliği APTOS'ta sonuç vermiyor.
- **EyePACS:** Gerçek evre 1 görüntülerinin %88'i zaten düşük evre grubunda. Bu yüzden iki aşamalı kural, mevcut kuraldan pek farklı karar vermiyor.

**Birinci aşama eşiği yükseltilirse (keşifsel; kaynak `tau_h_sensitivity_exploratory.csv`).** Her eşikte ikinci aşama eşiği yeniden yalnızca val2'de belirlendi. Değerler 3 tohum ortalaması.

| Birinci aşama eşiği | 0,5 | 0,6 | 0,7 | 0,8 | 0,9 |
|---|---|---|---|---|---|
| APTOS: doğru evre 1 (/51) | 2,0 | 2,3 | 3,3 | 4,3 | 7,3 |
| APTOS: gerçek 2 → 1 | 0,7 | 1,0 | 2,0 | 3,0 | 6,3 |
| APTOS: evre 3–4 → 0–1 | 0,3 | 1,0 | 1,0 | 1,7 | 5,0 |
| Nihai test: doğru evre 1 (/143) | 29,7 | 32,3 | 33,3 | 33,7 | 34,0 |
| Nihai test: doğru evre 2 (/107) | 54,7 | 48,7 | 40,0 | 31,3 | 21,3 |
| Nihai test: evre 3–4 → 0–1 | 1,3 | 1,7 | 4,0 | 6,0 | 9,3 |
| Nihai test: macro-F1 | 0,553 | 0,552 | 0,543 | 0,524 | 0,501 |

Eşiği yükseltmek birkaç evre 1 daha yakalatıyor, ama bunun bedeli çok yüksek:
- Evre 2 → 1 hataları ve evre 3–4'ün 0–1'e indirilmesi aynı ölçüde artıyor.
- Nihai testte doğru evre 2 sayısı yarıdan fazla düşüyor (54,7'den 21,3'e).

## Yorum

- **Sorunun kaynağı karar kuralı değil.** Model, APTOS'taki evre 1 görüntülerini güvenle evre 2 ve üzeri olarak görüyor. Bu bir alan kayması sorunu.
- **Eşikle düzeltilemez.** Karar kuralını değiştirmek, evre 1 kazancını evre 2–4 hatalarıyla takas etmekten öteye gitmiyor.
- **EyePACS'te iki aşamalı kural gereksiz.** Kazanç tohum başına 1–3 evre 1 görüntüsü; aynı ölçüde ek yanlış alarm ve evre 2 → 1 hatası geliyor.
