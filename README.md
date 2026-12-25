# Açıklanabilir Derin Öğrenme ile Fundus Görüntülerinden Diyabetik Retinopati Şiddet Derecelendirmesi

TÜBİTAK 2209-A araştırma projesi · Gülbeyaz Vapur, Melike Eker

> Bu yazılım klinik tanı aracı değildir.

## Projenin amacı

Renkli fundus fotoğrafından diyabetik retinopati (DR) evresini (0–4) derin öğrenmeyle belirlemek. Proje iki model ailesini karşılaştırır:

- **12 CNN koşulu:** ResNet50, DenseNet121 ve EfficientNet-B0 omurgaları; her biri CE, ağırlıklı CE, Focal ve CORAL kayıplarıyla eğitildi.
- **Referans model:** RETFound-Green (ViT-S/14). Önce EyePACS'te eğitildi, sonra APTOS'a ince ayar yapıldı. Önceden sabitlenmiş bir karar kuralı kullanır.

**Proje hedefimiz:** Aynı model ve aynı sabit kuralla EyePACS'te ve APTOS'ta, ayrı ayrı, beş evrenin her birinde en az %80 recall. Bu hedefe henüz ulaşılmadı (bkz. [Sonuçlar](#sonuçlar)).

**İncelemeye buradan başlayın:**
1. Bu README: kurulum, demo ve ana sonuç.
2. [`SONUCLAR.md`](SONUCLAR.md): ayrıntılı toplu sonuçlar.
3. [`DEGERLENDIRME_KAYDI.md`](DEGERLENDIRME_KAYDI.md): değerlendirme kuralları ve denetimler.

## Kurulum

Python 3.10–3.13 gerekir. Geliştirme ortamı Python 3.13, PyTorch 2.11 ve timm 1.0.15 idi; tam liste [`ortam/pip_freeze.txt`](ortam/pip_freeze.txt) dosyasında.

```bash
git clone https://github.com/gulbeyazvapur/diabetic-retinopathy-grading.git
cd diabetic-retinopathy-grading
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tahmin CPU'da çalışır; GPU gerekmez.

## Demo

**Gereken model dosyası:** `model/best.pt`. Bu ağırlık depoda **yok** (nedeni [Ağırlıklar](#ağırlıklar) bölümünde).

**1. Ağırlığı yerleştirin.** Size e-postayla gönderilen `Diyabetik_Retinopati_Projesi.zip` dosyasını açın. İçindeki `Diyabetik_Retinopati_Projesi/model/best.pt` dosyasını bu deponun `model/` klasörüne kopyalayın. Dosyanın beklenen yolu `model/best.pt`, beklenen SHA-256 değeri [`model/SHA256SUMS.txt`](model/SHA256SUMS.txt) dosyasında:

```
bf4829fac23a61a6a85db8d781bf75ab12f454fd393b381d44ddcca9434fc8c2  best.pt
```

ZIP'in içinde aynı kod da var. İsterseniz depoyu hiç klonlamadan, ZIP'i açtığınız `Diyabetik_Retinopati_Projesi/` klasöründe aynı komutları çalıştırabilirsiniz.

**2. Kontrol edin (görüntü gerekmez):**

```bash
python tahmin.py --kontrol
```

Bu komut ağırlığın SHA-256 değerini doğrular, modeli CPU'da yükler ve sahte bir girdiyle bir kez çalıştırır.

**3. Tek bir fundus görüntüsüyle tahmin:**

```bash
python tahmin.py ornek_fundus.png
```

`ornek_fundus.png` yerine herhangi bir renkli fundus fotoğrafının yolunu yazın (.png, .jpg veya .jpeg). Veri setlerinin lisansı nedeniyle depoda örnek görüntü yok. Bir klasördeki bütün görüntüler için: `python tahmin.py klasor/ --cikti tahminler.csv`.

**Çıktı örneği ve anlamı:**

```
ornek_fundus.png: evre 1  (argmax 0; olasılıklar 0.664, 0.171, 0.097, 0.006, 0.062)
```

| Alan | Anlamı |
|---|---|
| `evre 1` | Modelin nihai tahmini, 0–4 ölçeğinde: 0 DR yok, 1 hafif, 2 orta, 3 ağır nonproliferatif DR, 4 proliferatif DR. Aşağıdaki sabit kuralla elde edilir |
| `argmax 0` | Kural uygulanmadan önce en yüksek olasılıklı evre |
| `olasılıklar …` | Sırasıyla evre 0, 1, 2, 3, 4 için modelin olasılıkları (p0–p4) |

Örnekte en olası evre 0'dır. Ancak s = 0,171 / (0,664 + 0,171) = 0,205, eşik değerinden (0,129) büyüktür; bu yüzden nihai tahmin evre 1 olur.

### Sabit karar kuralı

[`sonuclar/aptos_940/FROZEN.json`](sonuclar/aptos_940/FROZEN.json) dosyasında, 940 görüntülük test açılmadan önce kaydedildi (06.12.2026, 20:37:33):

- En olası evre 0 veya 1 ise s = p1 / (p0 + p1) hesaplanır. s ≥ **0,12896332** ise evre 1, değilse evre 0.
- En olası evre 2, 3 veya 4 ise o evre aynen kullanılır.
- Eşik yalnızca 352 görüntülük APTOS doğrulama kümesinde, evre 0'da yanlış alarm ≤ %10 ölçütüyle seçildi.

**Ön işleme:** Siyah kenarlar kırpılır, kareye tamamlanır, 392 × 392 piksele küçültülür ve (x − 0,5) / 0,5 ile normalize edilir ([`src/drgrade/preprocess.py`](src/drgrade/preprocess.py)). Model sınıfı [`scripts/course_rfg.py`](scripts/course_rfg.py), ince ayar ve değerlendirme [`scripts/course_aptos_ft.py`](scripts/course_aptos_ft.py) dosyasında.

## Ağırlıklar

| | Dosya | Kaynak / sürüm | SHA-256 |
|---|---|---|---|
| Başlangıç ağırlığı (depoda yok) | `retfoundgreen_statedict.pth` | GitHub `justinengelmann/RETFound_Green`, sürüm v0.1 (29.03.2024) | `431de5dbc1bebbb32f60e2c0bcf8daa4f8bcbf06f7cb1e1dc97ec589713942e1` |
| Referans model (depoda yok, danışmana gönderilen ZIP'te) | `model/best.pt` | Bu projede üretildi | `bf4829fac23a61a6a85db8d781bf75ab12f454fd393b381d44ddcca9434fc8c2` |

**Referans ağırlık neden depoda yok:**
- Başlangıç ağırlığı "Justin's Custom Non-Commercial Research Licence" ile dağıtılıyor. Bu lisans yalnızca ticari olmayan araştırmaya izin veriyor ve türetilmiş çalışmaların dağıtımına koşullar bağlıyor.
- İnce ayarlı ağırlığın herkese açık bir depoda dağıtılabileceği lisansta açıkça yazmıyor. Eğitim verilerinin (EyePACS, APTOS) yarışma koşulları da ayrıca geçerli.
- Yeniden dağıtım izni doğrulanmadığı için ağırlık depoya konmadı.

**Mimari:** timm `vit_small_patch14_reg4_dinov2`, 392 piksel girdi, 784 parça, toplam 21.834.629 parametre.

**Referans model nasıl elde edildi:**
1. EyePACS'ten 3.500 görüntüyle bütün katmanlar eğitildi. Model, 180 görüntülük doğrulama kümesinde en düşük MAE'ye göre seçildi.
2. APTOS eğitim kümesindeki 1.058 görüntüyle ince ayar yapıldı. Model, 352 görüntülük APTOS doğrulama kümesinde seçildi.

## Sonuçlar

Bütün sayılar toplu sonuçlardır; ayrıntı [`SONUCLAR.md`](SONUCLAR.md) dosyasında.

### İki ayrı test

| Test | Model | Karar kuralı | Sonuç |
|---|---|---|---|
| **498 görüntülük CNN dış testi** (APTOS 2019) | 12 CNN koşulu; her koşul tek koşu, tohum 42 | Eşik yok: argmax; CORAL'da sabit 0,5 kuralı | Doğruluk 287–352/498; en yüksek R-FL (ResNet50 + Focal), 352/498. QWK 0,596–0,792 |
| **940 görüntülük APTOS testi** (APTOS'a uyarlama sonrası) | APTOS'a ince ayarlı RETFound-Green (`bf4829fa…`) | Sabit eşik 0,12896332 | **740/940 (%78,7), QWK 0,8851** |

İki test arasında ortak görüntü yok. Kopya taraması ve sınırları için bkz. [`SONUCLAR.md`](SONUCLAR.md) §1.

### Ana sonuç: 940 görüntülük APTOS testi, sabit eşik

| Evre | Doğru / toplam | Recall |
|---|---|---|
| 0 | 430/489 | %87,9 |
| 1 | 55/91 | %60,4 |
| 2 | 204/242 | %84,3 |
| **3** | **19/45** | **%42,2** |
| **4** | **32/73** | **%43,8** |
| **Toplam** | **740/940 (%78,7)** | **QWK 0,8851** |

- Genel doğruluk, evre 3 ve 4'teki düşük recall'u gizliyor. Bu iki satır tablodan çıkarılmaz.
- Eşik kullanmadan argmax ile alınan sonuç (785/940, QWK 0,9002) **yalnızca keşifseldir**; ana sonuç değildir.

### EyePACS ek değerlendirmesi (1.000 görüntü)

Aynı model ve aynı sabit kural kullanıldı: **338/1.000, QWK 0,581.** Evre başına doğru sayıları: 118, 98, 44, 16 ve 62 (her evrede 200 görüntü). RETFound-Green'in ön eğitim verisiyle örtüşme dışlanamadığı için bu sonuç bağımsız test değil, "ek değerlendirme" olarak sunulur.

**%80 hedefi:** Yalnızca APTOS'ta evre 0 ve evre 2'de karşılanıyor; EyePACS'te hiçbir evrede karşılanmıyor.

## Depo düzeni

```
README.md  SONUCLAR.md  DEGERLENDIRME_KAYDI.md  tahmin.py
model/                 SHA256SUMS.txt  (best.pt buraya kopyalanır; depoda yok)
sonuclar/aptos_940/    FROZEN.json, LOCK.json, results.csv, confusion_matrices.json, bootstrap.csv
sonuclar/cnn_498/      12 CNN koşulunun toplu metrikleri, karışıklık matrisleri, kopya taraması raporu
sonuclar/eyepacs_ek/   EyePACS ek değerlendirmesi özeti
src/drgrade/           kaynak kod (ön işleme, veri, modeller, metrikler)
scripts/               eğitim, değerlendirme ve analiz betikleri
configs/  tests/  requirements.txt  pyproject.toml  ortam/pip_freeze.txt
outputs/               önceki sürümden kalan deney özetleri (Markdown; bazıları güncel değil)
```

**Depoda olmayanlar:**
- Fundus görüntüleri ve önbellekler.
- Görüntü veya hasta kimliği içeren listeler, görüntü bazlı tahminler.
- Hekim inceleme seti.
- Model ağırlıkları.
- `.env` dosyaları ve erişim anahtarları.

Eğitim ve test betikleri ham veriye ve görüntü listelerine ihtiyaç duyar; bu yüzden depodan doğrudan yeniden çalıştırılamaz. Depodan çalışan kısım, `model/best.pt` yerleştirildikten sonra `tahmin.py` ile tahmindir.
