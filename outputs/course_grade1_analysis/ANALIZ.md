# Evre 1 analizi ve ilk deney önerisi

3 Aralık 2026 · Betikler: `scripts/course_grade1_analysis.py`, `scripts/course_grade1_figures.py`

Bu analizde eğitim yapılmadı, etiket değiştirilmedi ve yeni veri indirilmedi. Yalnızca mevcut tahmin dosyaları, manifestler ve diskteki görüntüler okundu.

## 1. Hata nerede?

### Gerçek evre 1 görüntüleri hangi evreye tahmin ediliyor?

Kaynak: `grade1_confusion.csv`. Aşağıdaki tabloda 12 ana deney kayıp fonksiyonuna göre toplandı; her satır 3 omurganın (ResNet50, DenseNet121, EfficientNet-B0) toplamı.

| Kayıp | Küme | Gerçek evre 1 | → 0 | → 1 | → 2 | → 3 | → 4 | Evre 1 precision |
|---|---|---|---|---|---|---|---|---|
| CE | APTOS | 153 | 59 | **2** | 91 | 1 | 0 | 2/15 |
| WCE | APTOS | 153 | 64 | **10** | 65 | 7 | 7 | 10/48 |
| Focal | APTOS | 153 | 76 | **3** | 72 | 2 | 0 | 3/19 |
| CORAL | APTOS | 153 | 100 | **8** | 11 | 7 | 27 | 8/41 |
| CE | İç test | 33 | 30 | **0** | 3 | 0 | 0 | 0/9 |
| WCE | İç test | 33 | 27 | **1** | 4 | 1 | 0 | 1/40 |
| Focal | İç test | 33 | 31 | **0** | 1 | 1 | 0 | 0/15 |
| CORAL | İç test | 33 | 32 | **0** | 1 | 0 | 0 | 0/9 |

Üç R-FL modeli için aynı dağılım (840 / 1.340 / 1.740 görüntüyle eğitilmiş):

| Küme (gerçek evre 1) | 840 | 1.340 | 1.740 |
|---|---|---|---|
| Doğrulama (12) | 9 / 0 / 3 / 0 / 0 | 9 / 2 / 0 / 1 / 0 | 8 / 0 / 4 / 0 / 0 |
| İç test (11) | 10 / 0 / 0 / 1 / 0 | 9 / 0 / 1 / 0 / 1 | 6 / 2 / 2 / 0 / 1 |
| APTOS (51) | 22 / 0 / 29 / 0 / 0 | 21 / 3 / 13 / 7 / 7 | 12 / 0 / 24 / 9 / 6 |
| Ek A (83) | 74 / 4 / 5 / 0 / 0 | 60 / 15 / 4 / 4 / 0 | 61 / 4 / 17 / 1 / 0 |

Hücrelerdeki sayılar sırasıyla tahmin edilen evre 0 / 1 / 2 / 3 / 4.

- **EyePACS'te** (doğrulama, iç test, Ek A) gerçek evre 1'in büyük çoğunluğu evre 0 tahmin ediliyor.
- **APTOS'ta** hatalar evre 0 ile evre 2 arasında bölünüyor. Model evre 1'i "atlıyor".

Kayıp fonksiyonları arasında belirgin bir fark yok. Evre 1'e 3 kat ağırlık veren WCE bile APTOS'ta 153 görüntünün yalnızca 10'unu buluyor; evre 1 dediği 48 görüntünün de yalnızca 10'u doğru.

### Evre 1 ikinci sırada mı geliyor?

Kaynak: `grade1_rank.csv`, `grade1_auc.csv`. Sınıf olasılıkları kaydedilmiş. "Sıra", gerçek evre 1 görüntülerinde evre 1 olasılığının beş sınıf arasında kaçıncı geldiğini gösterir; hücrelerde sırasıyla 1. / 2. / 3. ve sonrası sayıları var.

AUC, evre 1 görüntülerini evre 0 görüntülerinden ayırma gücünü ölçer: 0,5 rastgele tahmin, 1,0 kusursuz ayrım demektir. İki skorla hesaplandı:
- **Evre 1 olasılığı:** modelin evre 1'e verdiği olasılık.
- **Beklenen evre:** beş sınıfın olasılık ağırlıklı ortalaması.

| Model | Küme | Evre 1'in sırası (1. / 2. / 3+) | AUC: evre 1 olasılığı | AUC: beklenen evre |
|---|---|---|---|---|
| R-FL 840 | Ek A (83) | 4 / 39 / 40 | 0,656 | 0,535 |
| R-FL 1.340 | Ek A (83) | 15 / 44 / 24 | 0,569 | 0,544 |
| R-FL 1.740 | Ek A (83) | 4 / 48 / 31 | 0,615 | 0,537 |
| R-FL 1.740 | Doğrulama (12) | 0 / 3 / 9 | 0,434 | 0,627 |
| R-FL 1.740 | İç test (11) | 2 / 6 / 3 | 0,518 | 0,514 |
| R-FL 1.740 | APTOS (51) | 0 / 4 / 47 | 0,164 | 0,865 |

- **Ek A'da evre 1 sıkça ikinci sırada geliyor.** Bu durumda birinci sıradaki sınıf neredeyse her zaman evre 0 (1.340 modelinde 44 görüntünün 44'ünde, 1.740 modelinde 48'in 45'inde).
- **Ancak EyePACS'te iki sınıf birbirinden ayrılamıyor.** Ek A'da, 83 evre 1 görüntüsüyle en güvenilir küme olmasına rağmen, beklenen evre skoruyla AUC yalnızca 0,54. Gerçek evre 1 görüntülerine verilen ortalama evre 1 olasılığı da gerçek evre 0 görüntülerine verilenle neredeyse aynı (örneğin 1.740 modelinde 0,244 ve 0,203).
- **Sonuç:** Sorun yalnızca karar eşiğinin evre 0 lehine kayması değil. Model EyePACS'te evre 1 ile evre 0 arasındaki görsel farkı neredeyse hiç yakalamıyor.
- **APTOS'ta durum farklı.** Beklenen evre skoru evre 1'i evre 0'dan iyi ayırıyor (AUC 0,86–0,88). Ama bu görüntüler evre 1 yerine evre 0 ya da evre 2'ye atanıyor.

### Etiket ve sayım kontrolü

Kaynak: `label_checks.json`.

- **Etiket eşlemesi doğru.** 36 tahmin dosyasının tamamında `y_true` değerleri ham etiket dosyalarıyla birebir aynı: EyePACS'te `trainLabels.csv`'deki `level`, APTOS'ta `train.csv`'deki `diagnosis`. Etiket kayması yok.
- **Recall doğru sayılıyor.** Projenin kendi karışıklık matrisinden hesaplanan evre 1 recall'u, sklearn ile bağımsız olarak hesaplananla bütün dosyalarda aynı.
- **Tahmin kuralı modele göre farklı.** CE, WCE ve Focal modellerinde tahmin, en yüksek olasılıklı sınıf. CORAL'da tahmin, eşik aşımlarının sayılmasıyla bulunuyor; bu nedenle olasılık sıralaması CORAL için yorumlanmadı. Bu beklenen davranış, hata değil.

## 2. Ön işleme ve örnek seçimi

### Çözünürlük

Görsel: `figures/grade1_original_vs_224_vs_384.png`. Fundus fotoğrafı içerir; yalnızca iç inceleme içindir, teslim kopyalarına ve sunuma eklenmemelidir.

Görsel, doğrulama kümesindeki ilk 3 evre 1 görüntüsünü ada göre sıralayıp kullanıyor; görüntüler tahminlere bakılarak seçilmedi.

- **Mevcut zincir:** orijinal görüntü (3 MB'tan büyükse okurken yarıya küçültülüyor) → siyah kenar kırpma → kare dolgu → 256 px önbellek → 224 px model girdisi.
- **Kırpma doğru çalışıyor:** Fundus kareyi dolduruyor, gereksiz siyah alan yok.
- **Asıl kayıp küçültmede:** Fundus genişliğinin %20'si kadar bir merkez bölge orijinalde yaklaşık 460 piksel, 224 girdide 44 piksel, 384 girdide 76 piksel. Orijinaldeki ince doku ve küçük koyu noktalar 224'te bloklara dönüşüyor. 384'te bir kısmı seçilebiliyor.
- **Ölçek tahmini:** 45° fundus alanını yaklaşık 12 mm kabul edersek bir piksel 224 girdide yaklaşık 54 µm'ye, 384 girdide yaklaşık 31 µm'ye karşılık geliyor; orijinalde yaklaşık 5 µm.
- **Neden önemli:** Evre 1'in tek ölçütü mikroanevrizma ve çoğu mikroanevrizma 125 µm'den küçük. Yani 224 girdide bir mikroanevrizma çoğunlukla 1–2 pikselden küçük kalıyor. Hangi noktanın gerçekten mikroanevrizma olduğunu gözle teşhis etmedim; bu uzman değerlendirmesi gerektirir.

### Örnek seçimi ve çeşitlilik

Kaynak: `train_grade1_diversity.csv`.

Eğitimdeki 329 evre 1 görüntüsü, diğer gözün evresine göre:

| Kaynak | Diğer göz 0 | Diğer göz 1 | Diğer göz 2 | Diğer göz 3–4 |
|---|---|---|---|---|
| Pilot (55) | 23 | 22 | 10 | 0 |
| 1. ek deney (114) | 55 | 58 | 0 | 1 |
| 2. ek deney (160) | 0 | **160** | 0 | 0 |
| **Eğitim toplamı (329)** | 78 (%24) | 240 (%73) | 10 (%3) | 1 |
| EyePACS'teki tüm evre 1 gözleri (2.443) | 842 (%34) | 1.200 (%49) | 393 (%16) | 8 |

- **"İki gözü de evre 1" koşulu çeşitliliği daralttı.** EyePACS'teki evre 1 gözlerinin yarısı bu koşulun dışında kalıyor: tek taraflı evre 1 (diğer göz 0) ve diğer gözü evre 2 olanlar. Ayrıca 160 görüntü yalnızca 80 hastadan geliyor ve aynı hastanın iki gözü birbirine çok benziyor.
- **Ancak asıl neden bu değil.** 1. ek deneyde eklenen evre 1 görüntüleri daha çeşitliydi (yaklaşık yarısının diğer gözü evre 0), yine de AUC rastgele düzeyde kaldı. Evre 1 görüntüsü 169'dan 329'a çıkınca recall da artmadı.
- **Kamera farkı görünmüyor.** Orijinal görüntü genişliklerinin ortancası bütün kaynaklarda 3.500–3.900 piksel.

## 3. İlk deney: çözünürlük (224 → 384)

**Neden dengeli örnekleme değil?**

- **Model evre 1'i evre 0'dan ayıramıyor.** EyePACS'te AUC yaklaşık 0,5. Dengeli örnekleme ya da sınıf ağırlığı, modeli daha sık evre 1 demeye iter ama bu görüntüleri daha iyi ayırt etmesini sağlamaz. Bu durumda evre 1 recall'u artarken precision rastgele seviyeye yakın kalır.
- **Mevcut deneyler de bunu gösteriyor:**
  - Evre 1'e 3 kat ağırlık veren WCE, APTOS'ta 153 görüntünün 10'unu yakaladı; 48 evre 1 tahmininin 38'i yanlıştı.
  - Eğitimdeki evre 1 görüntüleri iki katına çıkınca (169 → 329) recall artmadı.
- **Tutarlı açıklama:** Sorun, örneklerin azlığından çok modelin evre 1'in görsel işaretini 224 piksel girdide görememesi.

**Deney tasarımı:** Çözünürlük dışında her şey sabit.

- **Eğitim verisi:** 1.740 görüntülük son liste. Evre 1 görüntüsü en fazla bu listede (329) ve 224 sürümü zaten var.
- **Model ve ayarlar:** ResNet50, Focal Loss (γ = 2), aynı ImageNet ağırlıkları, AdamW 1e-4, batch 16, aynı veri artırma ve aynı erken durdurma kuralı.
- **Checkpoint seçimi:** Mevcut 180 görüntülük doğrulama kümesi ve doğrulama MAE kuralı aynen kalıyor. Böylece seçim süreci de değişmiyor.
- **Tek fark:** Önbellek orijinal görüntülerden 384 px olarak yeniden üretilecek ve model girdisi 384×384 olacak. Kırpma ve dolgu kodu aynı.
- **Tohumlar:** Tek eğitimin rastlantısal değişkenliği yüksek olduğu için her iki çözünürlükte 3 tohum (42, 43, 44) öneriyorum. 224 için tohum 42 modeli zaten var; yani 2 yeni 224 eğitimi ve 3 yeni 384 eğitimi gerekiyor.
- **Kaynak:** 384 girdi, batch 16 ile GPU'da 2,4 GiB tepe bellek kullanıyor (8 GiB'ın içinde). 384 önbelleği diskte yaklaşık 1–1,5 GB yer tutar.

**Ayrı ikinci deney (çözünürlük sonucundan sonra):** Aynı veri ve aynı çözünürlükle yalnızca örneklemeyi dengeli yapmak. Örneğin evre başına eşit beklenen sayıda örnek çeken bir örnekleyici ile.

## 4. Başarı nasıl ölçülecek?

### Yeni karşılaştırma kümesi (EyePACS, daha önce hiç kullanılmamış hastalar)

- **Havuz:** 16.231 kullanılmamış iki gözlü hasta.
  - 1.549'unun en az bir gözü evre 1.
  - En yüksek evresi 1 olan 1.170 hasta var.
- **Hariç tutulanlar:** Pilot, Ek A, iki ek deney ve onlarda dışlanan bütün hastalar. Böylece eğitimle hasta çakışması olmaz.
- **Önerilen boyut ve yapı:** Hasta düzeyinde, sabit tohumla, tabakalı 300 hasta (600 görüntü).

  | Tabaka (hastanın en yüksek evresi) | Hasta | Not |
  |---|---|---|
  | 1 | 140 | İki gözün de evre 1 olması şartı yok; tek taraflı evre 1 de dahil. Yaklaşık 200 evre 1 görüntüsü. |
  | 0 | 100 | |
  | 2 | 60 | Evre 1 ile evre 2 karışıklığını ölçmek için. |

- **Kontroller:** Aynı kalite ve kopya kuralı uygulanır; liste herhangi bir eğitimden önce kilitlenir.
- **Hassasiyet:** Yaklaşık 200 evre 1 görüntüsüyle evre 1 recall'u yaklaşık ±0,07 hassasiyetle ölçülür. Bugün doğrulamada 12, iç testte 11 görüntü var.
- **Precision:** Bu küme evre 1 açısından zenginleştirildiği için precision iki biçimde raporlanmalı:
  - Kümenin kendisinde ham değer
  - Tabaka ağırlıklarıyla EyePACS'in doğal dağılımına göre düzeltilmiş değer (evre 1 gözlerin yaklaşık %7'si)

### Takip edilecek ölçütler

Her deneyde aşağıdaki ölçütler izlenecek:

- **Evre 1 recall:** Gerçek evre 1 görüntülerinin kaçı evre 1 tahmin edildi.
- **Evre 1 precision:** Evre 1 denen görüntülerin kaçı gerçekten evre 1.
- **Evre 1 – evre 0 AUC:** Mekanizma ölçütü.
- **Genel doğruluk, macro-F1 ve ≥2 evre sapma oranı.**

Karşılaştırmalar eşleştirilmiş, hasta birimli bootstrap ile yapılacak (2.000 tekrar). APTOS 498 ve Ek A yalnızca geçmiş karşılaştırma olarak raporlanacak.

### Nihai test (daha önce hiç kullanılmamış)

Nihai test, ilk eğitimden önce kilitlenir ve bütün kararlar verildikten sonra yalnızca bir kez açılır.

1. **EyePACS kapalı test:** Kullanılmamış hastalardan, karşılaştırma kümesinden ayrı 300 hasta. Aynı tabaka yapısı ya da doğal dağılım kullanılabilir.
2. **APTOS kullanılmamış görüntüler:** 3.662 görüntünün 3.164'ü hiç kullanılmadı; bunların 319'u evre 1. Hedef APTOS performansı olduğu için en değerli nihai test bu.
   - 576 tanesi (59'u evre 1) şu an diskte: silme onayı bekleyen 574 liste dışı APTOS dosyası ve seçilen 500 görüntüden kopya kuralıyla çıkarılan 2 görüntü. Nihai testte kullanılacaksa bu dosyalar silinmemeli.
   - Geri kalanların indirilmesi gerekir (tahminen 6 GB civarı). Bunun için ayrıca onayınız gerekiyor.
   - Kullanmadan önce APTOS'un kendi içindeki kopyalar ve mevcut bütün kümelerle kopya kontrolü şart.

## 5. Bu deneyin cevaplayamayacağı şey: etiket gürültüsü

EyePACS etiketleri tek okuyucudan geliyor ve evre 0 ile evre 1 ayrımı okuyucular arasında en çok anlaşmazlık olan sınır. 384 deneyinde de EyePACS'te evre 1 – evre 0 AUC'si 0,55 civarında kalırsa, en olası açıklama çözünürlük değil etiket gürültüsü olur. O zaman küçük bir alt kümenin (örneğin 50 evre 1 ve 50 evre 0 görüntüsü) bir uzman tarafından kör olarak yeniden derecelendirilmesini öneririm. Uzman doğrulaması olmadan hiçbir etiket değiştirilmeyecek.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `grade1_confusion.csv` | Gerçek evre 1 görüntülerinin tahmin dağılımı (15 model, bütün kümeler) |
| `grade1_rank.csv` | Evre 1 olasılığının sırası, evre 1 precision ve recall |
| `grade1_auc.csv` | Evre 1 ↔ 0 ve evre 1 ↔ 2 AUC değerleri |
| `label_checks.json` | Etiket eşlemesi ve recall'un bağımsız yeniden hesabı |
| `train_grade1_diversity.csv` | Eğitimdeki evre 1 gözleri: kaynak, diğer göz evresi, orijinal boyut |
| `pool_grade1.json` | Kullanılmamış EyePACS ve APTOS havuzlarında evre başına sayılar |
| `pixel_scale.csv`, `figures/grade1_original_vs_224_vs_384.png` | Çözünürlük karşılaştırması (görsel fundus içerir; yalnızca iç inceleme) |
