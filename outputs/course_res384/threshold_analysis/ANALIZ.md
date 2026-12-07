# Aynı yanlış alarm oranında 224 ve 384 (keşifsel analiz)

5 Aralık 2026 · Betik: `scripts/course_res384_threshold.py`

Bu analizde yeni eğitim yapılmadı. Yalnızca 6 modelin (224 ve 384 çözünürlük, tohum 42/43/44) kaydedilmiş sınıf olasılıkları kullanıldı. Bu olasılıklardan aşağıdaki skor hesaplandı:

**Skor:** s = p1 / (p0 + p1)

**Yanlış alarm (FA):** Gerçek evre 0 görüntülerinin evre 1 tahmin edilme oranı.

**Bu analizin sınırı:** Karşılaştırma kümesi (300 hasta, 600 görüntü; 294 evre 0, 205 evre 1, 101 evre 2) burada analiz için kullanıldı. Bu nedenle A ve B bölümlerindeki sonuçlar keşifseldir. Eşik, aynı kümede belirlenip yine aynı kümede ölçüldü.

## A. Evre 0–1 ayrımı: aynı FA'da kaç evre 1 yakalanıyor?

Kaynak: `A_binary_*.csv`. Bu bölümde yalnızca gerçek evre 0 ve evre 1 görüntüleri kullanıldı. Her model için eşik, hedef FA'yı aşmayacak şekilde seçildi. Hücrelerde, 205 gerçek evre 1 görüntüsünden yakalanan sayı var.

| FA hedefi | 224 (s42 / s43 / s44) | 384 (s42 / s43 / s44) | Ortalama 224 → 384 | Ek yakalanan [%95 GA] |
|---|---|---|---|---|
| %5 | 13 / 19 / 17 | 22 / 15 / 33 | 16,3 → 23,3 | **+7,0** [−4,9; +17,4] |
| %10 | 21 / 36 / 38 | 34 / 36 / 54 | 31,7 → 41,3 | **+9,7** [−4,1; +23,6] |
| %15 | 27 / 44 / 52 | 45 / 43 / 79 | 41,0 → 55,7 | **+14,7** [0,0; +26,9] |
| %20 | 42 / 56 / 62 | 51 / 48 / 89 | 53,3 → 62,7 | **+9,3** [−2,7; +24,6] |
| %30 | 61 / 80 / 88 | 84 / 65 / 104 | 76,3 → 84,3 | **+8,0** [−5,1; +25,4] |

Güven aralıkları hasta bazlı bootstrap ile hesaplandı (2.000 tekrar); her örneklemde eşik yeniden belirlendi.

- **Fark küçük ve kararsız.** Aynı FA'da 384, 205 evre 1 görüntüsünden ortalama 7–15 tanesini daha fazla yakalıyor. Bu, recall'da 3–7 puanlık artış demek. Güven aralıklarının hepsi 0'ı içeriyor ya da sınırında.
- **Tohumlar çelişiyor.** Kazancın çoğu tohum 44'ten geliyor. Tohum 43'te 384, 224'ten iyi değil.
- **Mutlak düzey düşük.** %10 FA'da bile iki çözünürlük de gerçek evre 1'lerin yalnızca %15–20'sini yakalıyor.

## B. Beş evreli kural: evre 2–4 evre 1'e çekiliyor mu?

Kaynak: `B_five_class_rule_dev_per_seed.csv`.

**Kural:** Modelin en olası evresi 0 ya da 1 ise, tahmin s ≥ t olduğunda 1, aksi halde 0 olur. Modelin en olası evresi 2–4 ise tahmin değişmez. Bu yüzden bir evre 2–4 görüntüsü ancak model onu zaten evre 0 ya da 1'e yakın görüyorsa evre 1'e çekilebilir.

Değerler 3 tohumun ortalaması:

| Kural | Çözünürlük | Yakalanan evre 1 (/205) | Gerçek 0 → 1 (/294) | Gerçek 2 → 1 (/101) | Evre 1 precision (ham) | Macro-F1 | ≥2 evre sapma |
|---|---|---|---|---|---|---|---|
| En olası evre (mevcut) | 224 | 35,3 | 38,0 | 7,7 | 0,433 | 0,252 | 0,139 |
| En olası evre (mevcut) | 384 | 20,7 | 21,3 | 8,7 | 0,407 | 0,247 | 0,116 |
| FA %5 | 224 / 384 | 17,0 / 21,0 | 14 / 14 | 3,3 / 8,3 | 0,49 / 0,48 | 0,236 / 0,253 | 0,147 / 0,117 |
| FA %10 | 224 / 384 | 30,3 / **39,0** | 29 / 29 | 6,7 / **12,0** | 0,45 / 0,48 | 0,249 / 0,272 | 0,141 / 0,111 |
| FA %15 | 224 / 384 | 40,0 / 51,0 | 44 / 44 | 8,7 / 14,0 | 0,43 / 0,46 | 0,255 / 0,279 | 0,138 / 0,107 |
| FA %20 | 224 / 384 | 51,7 / 58,3 | 58 / 58 | 11,7 / 16,7 | 0,42 / 0,43 | 0,262 / 0,280 | 0,133 / 0,103 |

- **Evre 2 daha sık evre 1'e çekiliyor.** Aynı FA'da 384, gerçek evre 2 görüntülerini 224'e göre daha sık evre 1'e çekiyor: %10 FA'da 101 görüntünün 12'si (224'te 6,7). Bu, yakalanan her yaklaşık 1,6 ek evre 1 görüntüsüne karşılık 1 ek evre 2 hatası demek.
- **≥2 evre sapma artmıyor.** Evre 2 → 1 hatası tek evre sapmadır, bu yüzden ≥2 sapma oranı 384'te yine daha düşük.
- **Evre 3–4 için bu kümede veri yok.** Karşılaştırma kümesinde evre 3–4 görüntüsü bulunmuyor. Daha önce kullanılmış Ek A'da (84 evre 3, 77 evre 4) %10 FA eşiğinde 384, 161 görüntünün ortalama 3'ünü evre 1'e çekiyor (224'te 6,3). Bu dışlama, kuralın yalnızca en olası evresi 0 ya da 1 olan görüntülere dokunmasının sonucu.
- **Mevcut 384 modeline göre:** Eşiği %10 FA'ya taşımak, 205 evre 1 görüntüsünden 20,7 yerine 39 tanesini yakalatıyor (+18,3). Bunun bedeli, 294 evre 0 görüntüsünde 7,7 ek yanlış alarm ve 101 evre 2 görüntüsünde 3,3 ek evre 2 → 1 hatası.

## C. Ayrı veride sabitlenen eşik

Kaynak: `C_threshold_from_val_applied.csv`.

**Yöntem:**
- FA'yı belirlemek için yalnızca evre 0 görüntüleri gerekiyor. Bu yüzden eşik, eski 180 görüntülük doğrulama kümesindeki 128 evre 0 görüntüsünde, her model için ayrı belirlendi.
- Belirlenen eşik karşılaştırma kümesine yalnızca bir kez uygulandı.
- Hedef %10 FA için eşikler: 224'te 0,501 / 0,538 / 0,535, 384'te 0,428 / 0,538 / 0,415 (tohum 42 / 43 / 44).

**Karşılaştırma kümesinde sonuç** (3 tohum ortalaması):

| Çözünürlük | Gerçekleşen FA | Yakalanan evre 1 (/205) | Gerçek 2 → 1 (/101) |
|---|---|---|---|
| 224 | %9,4 | 25,0 | 5,3 |
| 384 | %10,2 | 35,3 | 11,0 |

- **384, yaklaşık aynı FA'da 10,3 evre 1 daha yakalıyor.**
- **Eşik başka veriye iyi taşınmıyor.**
  - Tohum bazında gerçekleşen FA %6,5 ile %14,6 arasında değişti; 128 görüntüyle belirlenen eşik kaba kalıyor.
  - APTOS'ta (daha önce kullanılmış küme) aynı eşik FA'yı %12'ye çıkarıyor ve evre 1 recall'unu artırmıyor (0,02). Alan farkı olan veride eşik işe yaramıyor.

**Bir eşik önerilecek olursa:** Eşik, eski doğrulamadan daha büyük ve ayrı bir doğrulama verisinde belirlenmeli ve nihai testten önce sabitlenmeli. 600 görüntülük karşılaştırma kümesi bu amaçla kullanılmamalı; bu kümedeki sonuçlar keşifseldir.

**Doğal dağılımdaki bedel:** EyePACS'te gözlerin yaklaşık %73'ü evre 0, %7'si evre 1. Mevcut 384 kuralından %10 FA eşiğine geçmek, 1.000 göz başına yaklaşık 21 ek yanlış alarm ve yaklaşık 5 ek doğru evre 1 tahmini getirir. Bu kaba bir hesaptır: karşılaştırma kümesindeki oranlar doğal dağılıma uygulandı.

## D. Kör uzman incelemesi (yapılabilirse)

Hazırlanan dosyalar `threshold_analysis/` altında:

- **`expert_form.csv`:** Uzmana verilecek form. 100 satır (U001–U100), yalnızca kör numara var; etiket ve model tahmini yok. Uzman her görüntü için evreyi (0–4) ve görüntü kalitesinin yeterli olup olmadığını yazar.
- **`expert_key_GIZLI.csv`:** Kör numaraları görüntülere ve veri seti etiketlerine bağlayan anahtar. Uzmana verilmez.
  - Seçim sabit tohumla (2030) yapıldı: karşılaştırma kümesinden 50 "evre 1" ve 50 "evre 0" etiketli görüntü, hasta başına en fazla bir göz, karışık sıra.
  - Uzmana gösterilecek görüntüler ayrıca kör numarayla adlandırılmalı (bu adım henüz yapılmadı).

**Uzman formu doldurulunca** `python scripts/course_res384_threshold.py expert` komutu çalıştırılır:

- **Etiket uyumu:** Uzman ile veri seti arasında tam uyum, Cohen kappa, karesel ağırlıklı kappa ve çapraz tablo.
- **Model performansı:** 6 modelin AUC, recall, precision, macro-F1 ve ≥2 evre sapma değerleri, hem veri seti etiketine hem uzman etiketine göre. Uzmanın derecelendirdiği bütün görüntüler, uzmanın veri setiyle anlaşmadığı örnekler dahil, hesaba katılır.
- **Veri setine dokunulmaz:** Eğitim etiketleri değiştirilmez.

## Öneri: önce etiketleri incelemek

**Gerekçe:**

- **Çözünürlük kazancı küçük ve kararsız.** Aynı yanlış alarm oranında 384, 224'e göre 205 evre 1 görüntüsünden yalnızca 7–15 tanesini daha fazla yakalıyor. Eşik ayrı veride belirlendiğinde fark +10,3. Güven aralıkları 0'ı içeriyor ve bir tohumda kazanç hiç yok. 512 piksele çıkmak benzer büyüklükte bir adım getirse bile, %10 FA'da recall ancak %20'lerin ortasına ulaşır.
- **Karar kuralını iyileştirmek kötü bir takas.** 384'te +18 evre 1 yakalamak, 294 evre 0 görüntüsünde yaklaşık 8 ek yanlış alarm ve 101 evre 2 görüntüsünde 3 ek evre 2 → 1 hatası demek. Doğal dağılımda bu, her ek doğru evre 1 tahminine karşılık yaklaşık 4 ek yanlış alarm anlamına geliyor. Ayrıca eşik APTOS'a taşınmıyor.
- **AUC hedefin çok altında.** Hem 224 hem 384 için AUC yaklaşık 0,55–0,59. Bu kadar düşük AUC, etiketlerin evre 0 ile evre 1'i güvenilir biçimde ayırıp ayırmadığı sorusunu öne çıkarıyor. Bunu yalnızca kör uzman incelemesi gösterebilir, ve bu inceleme yeni eğitim gerektirmiyor.
- **Uzman sonucuna göre yol:**
  - Uyum düşükse, ne eşik ne çözünürlük evre 0–1 ayrımını anlamlı biçimde iyileştirebilir. O durumda sıradaki iş, etiket kalitesinin ele alınması olur.
  - Uyum yüksek ve uzmanın onayladığı görüntülerde AUC hâlâ düşükse, 512×512 deneyi gerekçelenmiş olur.
