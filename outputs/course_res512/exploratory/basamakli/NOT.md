# KEŞİFSEL: referans + 512 px skoru, basamaklı evre 0/1 kararı

7 Aralık 2026 · Betik: `scripts/ref_512_cascade.py` · **Eşik seçilmedi.** Yeni eğitim yok. 940 APTOS testi ve DeepDRiD açılmadı.

## Kural

1. Referans (APTOS ince ayarlı, `bf4829fa…`) evre 2, 3 ya da 4 dediyse tahmin aynen kalır.
2. Referans evre 0 ya da 1 dediyse 512 pilotunun (tohum 42, adım 335) skoruna bakılır: s = p1 / (p0 + p1).
   - s > t ise tahmin evre 1, değilse evre 0.
3. **Karşılaştırma koşulu:** Aynı kural, referansın kendi skoruyla da uygulandı. t = 0,5 referansın kendisini verir. Bu karşılaştırma, katkının 512'den mi yoksa yalnızca eşiği kaydırmaktan mı geldiğini ayırır.

**Eşleştirme:** Olasılıklar görüntü adıyla eşleştirildi. APTOS'ta 352, EyePACS'ta 427 görüntü; etiketler iki dosyada birebir aynı.

## Kuralın erişebildiği görüntüler

| | APTOS | EyePACS |
|---|---|---|
| Referansın 0 ya da 1 dediği | 209 | 300 |
| Bunların gerçek evreleri (0 / 1 / 2 / 3 / 4) | 183 / 22 / 3 / 0 / 1 | 138 / 60 / 75 / 14 / 13 |
| Kuralın erişemediği gerçek evre 1 (referans 2–4 dedi) | 12 / 34 | 1 / 61 |
| Bu alt kümede 0–1 AUC: 512 skoru / referans skoru | 0,9998 / 1,000 | **0,662 / 0,512** |

## Evre 0 koruma sınırı içinde en fazla evre 1

Bu bölüm iyimser bir üst sınırdır. Eşik, değerlendirmenin yapıldığı doğrulama kümesinde tarandı. Ayrıca 512'nin checkpoint'i de bu kümelerle seçilmişti. Koruma sınırları: APTOS evre 0 ≥ 181/183, EyePACS evre 0 ≥ 116/138.

| Kaynak | Skor | Referans: e1 doğru · prec · e0 | Koruma içinde en fazla e1 | Ek e1 | O noktada prec · e0 | Eşik aralığı |
|---|---|---|---|---|---|---|
| APTOS | 512 | 21/34 · 0,84 · 183 | 22 | +1 | 0,79 · 181 | 0,51–0,62 |
| APTOS | referans | 21/34 · 0,84 · 183 | 22 | +1 | 0,81 · 182 | 0,29–0,38 |
| EyePACS | 512 | 3/61 · 0,05 · 122 | **24** | **+21** | 0,20 · 118 | yalnızca 0,34 |
| EyePACS | referans | 3/61 · 0,05 · 122 | 5 | +2 | 0,06 · 116 | 0,35–0,41 |

**EyePACS, 512 skoru, seçili eşikler:**

| t | e0 doğru | e1 doğru | e1 tahmin | e1 prec | Gerçek 0 → 1 | Gerçek 2–4 → 1 |
|---|---|---|---|---|---|---|
| 0,34 | 118 | 24 | 120 | 0,20 | 20 | 76 |
| 0,40 | **122** (referansla aynı) | **20** | 100 | 0,20 | **16** (referansla aynı) | 64 |
| 0,50 | 131 | 11 | 70 | 0,16 | 7 | 52 |
| 0,60 | 135 | 6 | 48 | 0,13 | 3 | 39 |

Bütün eşikler `esik_taramasi.csv` dosyasında.

## İki kaynakta aynı eşik

İki koruma sınırı birlikte yalnızca t ≥ 0,51 iken sağlanıyor. Bu durumda:
- EyePACS evre 1: en fazla 10/61, precision 0,15.
- APTOS evre 1: 22/34, precision 0,79.

512 skorunun ölçeği iki kaynakta farklı. EyePACS'ta işe yarayan eşik bölgesi (0,34–0,45) APTOS'un evre 0 sınırını bozuyor: APTOS evre 0 doğrusu 173–180 arasına düşüyor.

## Yorum

- **EyePACS'taki katkı 512'den geliyor.** Referansın evre 0 düzeyi korunduğunda (t = 0,40: e0 122, gerçek 0 → 1 hatası 16, ikisi de referansla aynı) evre 1 doğru sayısı 3'ten 20'ye çıkıyor. Referansın kendi skoruyla eşik kaydırmak en fazla 5'e ulaşıyor.
- **APTOS'ta katkı yok.** Referans erişilebilir 22 evre 1'in 21'ini zaten buluyor. Kalan 12 evre 1'i referans 2–4 diyor; bu kural onlara erişemiyor.
- **EyePACS evre 1 precision'ı düşük (yaklaşık 0,20).**
  - Neden: Referansın 0–1 dediği 300 görüntünün 102'si aslında evre 2–4. 512 skoru bunların bir kısmını evre 1'e çeviriyor.
  - Bu görüntüler zaten yanlıştı; evre 2–4 doğru sayısı değişmiyor. Ama evre 1 tahminlerinin çoğu yanlış.
  - EyePACS evre 1 için precision sınırı (referans − 0,10 = −0,05) bu durumu yakalamıyor.
- **Sınırlar:**
  - Tek tohum var.
  - Eşik ve checkpoint aynı doğrulama kümelerinde belirlendi. Bu yüzden sayılar iyimser.
  - Bağımsız veride doğrulanmadı.
