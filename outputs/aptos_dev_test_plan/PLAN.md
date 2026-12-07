# Plan: kullanılmamış APTOS görüntülerinden geliştirme kümesi ve kilitli test kümesi

6 Aralık 2026 · Durum: **yalnızca plan.** İndirme ve eğitim başlatılmadı.

## 1. Kullanılabilir görüntüler

APTOS 2019'un etiketli kısmı yalnızca `train.csv` dosyasındaki 3.662 görüntü. Yarışmanın test görüntülerinin etiketleri yayımlanmadı, bu yüzden kullanılamaz.

Diskteki 1.074 görüntünün hepsi açılmış sayılıyor:

- 498 görüntü dış test olarak kullanıldı.
- 2 görüntü kopya kuralıyla çıkarıldı.
- 574 görüntü rezervdi ve 6 Aralık'ta değerlendirildi.

| | Evre 0 | Evre 1 | Evre 2 | Evre 3 | Evre 4 | Toplam |
|---|---|---|---|---|---|---|
| APTOS `train.csv` | 1.805 | 370 | 999 | 193 | 295 | 3.662 |
| Diskte, açılmış | 506 | 110 | 315 | 55 | 88 | 1.074 |
| **Hiç kullanılmamış (indirilmesi gerekir)** | **1.299** | **260** | **684** | **138** | **207** | **2.588** |

## 2. İndirme gereksinimi

- **Boyut:** Diskteki APTOS dosyalarının evre başına ortalama boyutundan tahmin edildi: evre 0 için 1,66 MB, evre 1 için 2,51 MB, evre 2 için 3,06 MB, evre 3 için 2,96 MB, evre 4 için 3,34 MB. 2.588 görüntünün toplamı **yaklaşık 6,0 GB**. Diskte 95 GB boş alan var.
- **Yöntem:** Daha önce olduğu gibi Kaggle API ile yalnızca listedeki dosyalar indirilir (`force=False`, yarıda kalırsa devam eder).
  - Kaggle daha önce hız sınırı (429) uyguladı. Bu yüzden indirme 1–2 saat sürebilir; beklemeli yeniden deneme gerekir.
  - Alternatif: Bütün `train_images.zip` dosyası (yaklaşık 8–9 GB) indirilir ve yalnızca listedeki dosyalar çıkarılır.
- **İndirme sonrası kontroller:**
  - Dosyanın PNG olarak açılabildiği ve boyutunun doğru olduğu kontrol edilir.
  - Daha önce kullanılan kalite kuralı uygulanır: kısa kenar ≥ 256 px, fundus alanı ≥ %10, fundus std ≥ 5.
  - Dosya adı ile `train.csv` etiketinin eşleştiği kontrol edilir.
- **Gerekli izin:** Kaggle kimlik bilgileri kullanılacağı için indirme için onayınız gerekiyor.

## 3. Kopya kontrolü (bölmeden ve teste bakmadan önce)

**Kural öncekilerle aynı.** İki görüntü şu durumlardan birinde kopya sayılır:

- Dosya baytları aynıysa (MD5)
- İmza-pHash Hamming ≤ 2 ise
- Hamming ≤ 12 ve yüksek geçiren NCC ≥ 0,90 ise

**Adımlar:**

1. **Açılmış verilerle karşılaştırma.** Yeni görüntüler ↔ diskteki 1.074 açılmış APTOS görüntüsü ve diskteki bütün EyePACS görüntüleri (7.000). EyePACS görüntüleri; eğitim, doğrulama ve bütün eski test kümelerini kapsıyor. Eşleşen yeni görüntü çıkarılır.
2. **Yeni görüntülerin kendi içinde karşılaştırma.** Aynı kural uygulanır ve eşleşen görüntüler kopya kümelerinde toplanır.
   - Bir kopya kümesi bölmede tek birim sayılır: bütün üyeleri ya geliştirme kümesine ya da teste gider. Böylece aynı görüntü ya da aynı çekimin kopyası iki kümeye bölünmez.
   - Kümenin içinde yalnızca bir görüntü tutulur.
   - Etiketleri çelişen kopya kümeleri tamamen çıkarılır. Rezervde bu tür örnekler görüldü (örneğin 3 ve 4, 2 ve 1).
3. **Kayıt.** Çıkarılan her görüntünün gerekçesi, Hamming uzaklığı ve NCC değeri kaydedilir. Bilinen bir sınırlama: pHash ≤ 2 kuralı EyePACS'te düşük NCC'li, büyük olasılıkla yanlış pozitif eşleşmeler üretti. Kural tutarlılık için değiştirilmez; sonuçlar raporlanır.
4. **Hasta ayrımı doğrulanamaz.** APTOS'ta hasta kimliği yok. Aynı hastanın iki gözü farklı kümelere düşebilir. Kopya kümeleri yalnızca aynı ya da çok benzer görüntüleri yakalıyor. Bu sınırlılık raporda açık tutulacak.

**Beklenen kayıp:** Rezervde bu kontrol görüntülerin %3,7'sini çıkardı (574'ten 21). APTOS'un kendi içinde kopyalar bilindiği için bu kez yaklaşık %5–8 kayıp bekleniyor.

## 4. Bölme önerisi (tahmini sayılar)

**Yöntem:** Kopya kümeleri birim olarak alınır ve evreye göre tabakalı bölünür. Sabit tohum kullanılır ve bölme, herhangi bir tahmin alınmadan yapılır. Oranlar: ince ayar eğitimi %45, doğrulama %15, kilitli test %40.

Aşağıdaki sayılar %5 kopya kaybı varsayımıyla hesaplandı. Kayıp %8 olursa her hücre yaklaşık %3 daha az olur.

| Küme | Evre 0 | **Evre 1** | **Evre 2** | Evre 3 | Evre 4 | Toplam |
|---|---|---|---|---|---|---|
| Kopya kontrolünden sonra (tahmini) | ~1.234 | **~247** | **~650** | ~131 | ~197 | ~2.459 |
| İnce ayar eğitimi (%45) | ~555 | **~111** | ~292 | ~59 | ~89 | ~1.106 |
| Doğrulama (%15): ağırlık seçimi ve eşik | ~185 | **~37** | ~98 | ~20 | ~30 | ~370 |
| **Kilitli test (%40)** | ~494 | **~99** | **~260** | ~52 | ~79 | ~984 |

**Evre 1 ve 2 için yeterlilik:**

- **Kilitli testte evre 1 (~99 görüntü):** Bir modelin evre 1 recall'u yaklaşık ±0,09 hassasiyetle ölçülür (p ≈ 0,3 için %95 GA). Rezervdeki 57 görüntüde bu yaklaşık ±0,12'ydi. İki model aynı görüntülerde eşleştirilmiş olarak karşılaştırılacağı için farkın güven aralığı daha dar olur. Bu sayı yeterli, ama bol değil.
- **Kilitli testte evre 2 (~260 görüntü):** Yeterli.
- **Doğrulamada evre 1 (~37 görüntü):** Az. Ancak doğrulamanın iki işi var ve ikisi de evre 1 sayısına bağlı değil:
  - Eşik, yalnızca evre 0 görüntüleriyle belirlenir (~185 görüntü; yanlış alarm %10 için yeterli).
  - Ağırlık seçimi beş evrenin toplam MAE'siyle yapılır.
- **İnce ayar eğitiminde evre 1 (~111 görüntü):** Az. Bu yüzden ince ayar, EyePACS'te eğitilmiş RETFound-Green ağırlıklarından başlayacak ve yalnızca APTOS'a uyarlama olarak düşünülmeli.
- **Alternatif bölme (%40 / %15 / %45):** Testte evre 1 yaklaşık 111 olur, ama ince ayar verisi azalır.

## 5. Sonraki adım (plan onaylanırsa)

1. **Bölme ve kilit.** İndirme, kalite ve kopya kontrolü yapılır, ardından bölme. Test listesi ve özet değeri kilitlenir. Bu adımda hiçbir tahmin alınmaz.
2. **İnce ayar.** RETFound-Green 2. koşunun (EyePACS) ağırlıklarından başlanır ve APTOS ince ayar eğitim kümesinde tohum 42 ile ince ayar yapılır. Ayarlar 2. koşuyla aynı: omurga lr 1e-5, başlık lr 1e-4, ısınma, Focal Loss, 392 px. Ağırlık seçimi ve eşik APTOS doğrulama kümesinde yapılır.
3. **Testten önce sabitleme.** İki sürümün ağırlıkları, eşikleri ve ön işleme kaydedilir:
   - İnce ayar öncesi: 2. koşu ağırlıkları. Eşik iki şekilde verilir: EyePACS'te belirlenmiş eşik ve APTOS doğrulamasında belirlenmiş eşik. Böylece eşik uyarlamasının etkisi ince ayarın etkisinden ayrılır.
   - İnce ayar sonrası: APTOS doğrulamasında seçilen ağırlık ve eşik.
4. **Tek değerlendirme.** Kilitli test yalnızca bir kez açılır. Raporlanacaklar:
   - Evre başına doğru sayısı / toplam
   - Evre 1 recall ve precision
   - Evre 0 → 1 yanlış alarm
   - Evre 2 → 0–1 ve evre 3–4 → 0–1 hataları
   - Macro-F1
   - Karışıklık matrisleri
   - Eşleştirilmiş, görüntü bazlı bootstrap güven aralıkları

**Sınırlılık:** Bu test, EyePACS'ten bağımsız bir genelleme ölçüsü değil, APTOS'a uyarlanmış bir deney olarak raporlanacak. İnce ayar ve test aynı veri kaynağından geliyor.
