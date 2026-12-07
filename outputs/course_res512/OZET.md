# 392 px ve 512 px: tohum 42 pilotu — durduruldu

7 Aralık 2026 · Betik: `scripts/course_res512.py` · Ön kayıt: `PREREGISTRATION.json` (eğitimden önce)

**Kurulum:**
- **Başlangıç:** İnce ayar öncesi RETFound-Green (SHA `6db1a159…`). Mevcut APTOS referansına dokunulmadı.
- **İki koşulda aynı:**
  - Listeler: APTOS eğitim 1.058, EyePACS eğitim havuzu 8.310.
  - Her batch 8 APTOS + 8 EyePACS; 670 adım, değerlendirme her 67 adımda.
  - Focal γ = 2, AdamW, artırma, AMP, en yüksek skor kuralı ve seçim kuralı.
- **Bellek:** Mikro-batch 16, birikim 1. 512 px'te tepe bellek 4,4 GB, bu yüzden birikim gerekmedi.
- **Önbellek:** İki çözünürlük de orijinal dosyalardan tek adımda üretildi. Aynı 10.147 görüntünün hepsi doğrulandı (`cache_verify.json`).
- **512'de model girişi:** Görüntü sağ ve alt kenardan 6 px siyahla (normalize değer −1) 518'e tamamlanıyor; ızgara 37 × 37. 392'de aynı model sınıfı eski modelle birebir aynı çıktıyı veriyor (fark 0).
- **Süre:** 392 px 574 s, 512 px 1.015 s.
- **Seçilen adım:** İkisinde de 335. Ölçüt 0,294 (392) ve 0,311 (512).

## Pilot kararı: durulur

| Şart (önceden kayıtlı) | 512 | Sonuç |
|---|---|---|
| EyePACS evre 1 doğru: 512 > 392 | 2 > 0 | Evet |
| İki kaynağın evre 1 recall ortalaması: 512 > 392 | 0,311 > 0,294 | Evet |
| APTOS evre 0 ≥ 181/183 | 180 | **Hayır** |
| **APTOS evre 2 ≥ 76/91** | **65** | **Hayır** |
| EyePACS evre 0 ≥ 116/138 | 110 | **Hayır** |
| EyePACS evre 2 ≥ 13/96 | 64 | Evet |
| Precision ≥ referans − 0,10 (her kaynak, her evre) | APTOS evre 1 (0,56 < 0,74), APTOS evre 4 (0,58 < 0,71), EyePACS evre 4 (0,75 < 0,77) | **Hayır** |

Bilgi için: 392 kontrolü de aynı korumaların çoğunu geçemiyor. APTOS evre 2'de 67, APTOS evre 0'da 178, EyePACS evre 0'da 103 doğru. Yani bu başlangıç ve 670 adımlık bütçe, iki çözünürlükte de referansın APTOS düzeyine ulaşmıyor.

## Birincil sonuç: beş sınıflı en yüksek skor tahmini (doğru / toplam, recall, precision)

| Kaynak | Evre | 392 | 512 |
|---|---|---|---|
| APTOS | 0 | 178/183 · 0,97 · 0,99 | 180/183 · 0,98 · 1,00 |
| APTOS | 1 | 20/34 · 0,59 · 0,61 | 20/34 · 0,59 · 0,56 |
| APTOS | 2 | 67/91 · 0,74 · 0,75 | 65/91 · 0,71 · 0,77 |
| APTOS | 3 | 6/17 · 0,35 · 0,30 | 7/17 · 0,41 · 0,37 |
| APTOS | 4 | 17/27 · 0,63 · 0,55 | 19/27 · 0,70 · 0,58 |
| EyePACS | 0 | 103/138 · 0,75 · 0,61 | 110/138 · 0,80 · 0,65 |
| EyePACS | 1 | **0/61** · 0 · 0 | **2/61** · 0,03 · 0,20 |
| EyePACS | 2 | 63/96 · 0,66 · 0,36 | 64/96 · 0,67 · 0,39 |
| EyePACS | 3 | 26/65 · 0,40 · 0,72 | 22/65 · 0,34 · 0,73 |
| EyePACS | 4 | 38/67 · 0,57 · 0,83 | 42/67 · 0,63 · 0,75 |

## Ek analizler (seçimde kullanılmadı)

**Evre 1 kazanımı ve yanlış alarm:**
- 512, EyePACS'ta 2 evre 1 görüntüsünü daha buldu. Buna karşılık EyePACS'ta gerçek evre 0 olup evre 1 denen görüntüler 0'dan 3'e çıktı.
- Toplam EyePACS evre 0 yanlış alarmı ise azaldı: 35'ten 28'e.
- APTOS'ta evre 0 → 1 hatası değişmedi (3 ve 3). APTOS'ta toplam evre 0 yanlış alarmı 5'ten 3'e indi.

**EyePACS evre 0–1 AUC (1 − p0):** 392'de 0,584, 512'de 0,661. Tek tohum olduğu için güven aralığı verilmedi.

**Eşit evre 0 yanlış alarmda yakalanan evre 1 (/61; keşifsel, eşik seçilmedi):**

| Yanlış alarm | %5 | %10 | %20 | %30 |
|---|---|---|---|---|
| 392 | 3 | 6 | 18 | 27 |
| 512 | 11 | 18 | 25 | 32 |

**Evre 3–4 değişimi (512 ile 392 farkı):**
- APTOS evre 3: +1. APTOS evre 4: +2.
- EyePACS evre 3: −4. EyePACS evre 4: +4.
- EyePACS 4 → 2 hatası 23'ten 18'e indi. EyePACS 3 → 2 hatası değişmedi (34 ve 33).

## Yorum

- **Seyreltilmiş evre 1 sinyali:** 512'de evre 0–1 sıralaması tek tohumda daha iyi görünüyor. Ama en yüksek skor kuralında bu, 61 görüntünün yalnızca 2'sine yansıyor. EyePACS evre 1 görüntülerinin büyük kısmı hâlâ evre 0'a (36) ya da evre 2'ye gidiyor.
- **Asıl engel APTOS koruması:** Pilotu durduran şart çözünürlük değil, APTOS evre 2 ve evre 0 korumaları. İnce ayar öncesi ağırlıklardan başlayınca, 670 adımda (yaklaşık 5 APTOS epoch'u) iki çözünürlük de referansın APTOS düzeyine ulaşmıyor.
- **Gürültü:** Tek tohum var. Önceki deneylerde ölçüt aynı koşu içinde 0,00–0,40 arasında oynuyordu. Buradaki farklar bu gürültüyle ayırt edilemez.
