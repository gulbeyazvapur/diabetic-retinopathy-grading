# KEŞİFSEL: İnce ayarlı model, en yüksek skor kuralı ve eşikli kural (kilitli APTOS testi)

6 Aralık 2026

**Bu karşılaştırma keşifseldir.**

- **Kural önceden belirlenmedi.** En yüksek skor kuralı, test açılmadan önce `FROZEN.json` dosyasında ana kural olarak belirlenmedi.
- **Test önceden açılmıştı.** Bu karşılaştırma test açıldıktan sonra yapıldı.
- **Sonuç, ana sonucun yerine geçmez.** Bu sonuçlara göre hiçbir ayar ya da kural değiştirilmedi. Ana sonuç `../OZET.md` dosyasındaki 3. koşul olarak kalıyor.
- **Ne yeni eğitim ne yeni tahmin yapıldı.** Hesaplamalar mevcut `predictions/test_ince_ayarli.csv` dosyasından yapıldı.

**Karşılaştırılan kurallar:**

- **Eşikli kural (sabitlenmiş, eşik 0,1290):** En yüksek skorlu evre 0 ya da 1 ise, s = p1/(p0+p1) ≥ 0,1290 olduğunda tahmin evre 1, aksi halde evre 0. En yüksek skorlu evre 2–4 ise tahmin değişmez.
- **En yüksek skor kuralı:** Tahmin, en yüksek skoru alan evredir.

| | Eşikli kural (sabitlenmiş) | En yüksek skor (keşifsel) |
|---|---|---|
| Evre 0 doğru | 430/489 | 476/489 |
| Evre 1 doğru | 55/91 | 54/91 |
| Evre 2 doğru | 204/242 | 204/242 |
| Evre 3 doğru | 19/45 | 19/45 |
| Evre 4 doğru | 32/73 | 32/73 |
| **Genel doğruluk** | 740/940 (0,787) | 785/940 (0,835) |
| Evre 0 → 1 yanlış alarm | 58/489 (%11,9) | 12/489 (%2,5) |
| **Evre 2 → 0 / → 1** | 0 / 20 | 0 / 20 |
| **Evre 3 → 0 / → 1** | 0 / 0 | 0 / 0 |
| **Evre 4 → 0 / → 1** | 0 / 2 | 1 / 1 |
| Evre 2–4 → 0–1 toplam | 22 | 22 |

**İki kural 48 görüntüde farklı tahmin verdi:**

- 46 gerçek evre 0 görüntüsü. En yüksek skor kuralı bunlara 0 diyor, eşikli kural 1.
- 1 gerçek evre 1 görüntüsü. Eşikli kural doğru buluyor.
- 1 gerçek evre 4 görüntüsü. Bu görüntü 0–1 hatası olarak kalıyor; iki kural yalnızca hatanın 0 mı 1 mi olduğunda ayrılıyor.

**Farklar** (en yüksek skor − eşikli; görüntü bazlı eşleştirilmiş bootstrap, 2.000 tekrar, tohum 2026; `argmax_vs_threshold_bootstrap.csv`):

- Evre 1 doğru: −1 [−3; 0]
- Evre 0 → 1 yanlış alarm: −46 [−60; −34]
- Genel doğruluk: +0,048 [+0,035; +0,063]

**İleri evre hataları iki kuralda aynı.** Eşik yalnızca en yüksek skorlu evresi 0 ya da 1 olan görüntülerde 0 ile 1 arasında seçim yapar. Bu yüzden evre 2–4 görüntülerinin 0–1'e indirilme sayısı iki kuralda tanım gereği aynıdır; kural yalnızca bu hataların 0 mı 1 mi olduğunu değiştirebilir. Evre 2–4 → 0–1 hatalarını azaltmak karar kuralıyla değil, ancak modelle mümkün.

**Doğrulamaya göre bir öneri:** En yüksek skor kuralı, bir sonraki bağımsız değerlendirmeden önce ana kural olarak kaydedilebilir. Bu sonuç o değerlendirmenin yerini tutmaz.
