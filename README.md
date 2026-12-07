# Açıklanabilir Derin Öğrenme ile Fundus Görüntülerinden DR Şiddet Derecelendirmesi

TÜBİTAK 2209-A projesinin araştırma yazılımı. EyePACS/Kaggle 2015 üzerinde **hasta bazlı**
%70/%15/%15 bölme, APTOS 2019 ile **kilitli dış test**, 3 CNN × 4 öğrenme stratejisi
(**12 koşul**), iç/dış değerlendirme, eşleştirilmiş bootstrap ve Grad-CAM.

> Bu yazılım klinik tanı aracı değildir. Grad-CAM çıktıları keşifsel görsel açıklamadır.

## Ana hedef (güncellendi 2026-12-06)

**Beş evrenin (0–4) her birinde recall ≥ %80.**

- **Nerede ölçülür:** Daha önce kullanılmamış bir testte. Bu test mümkünse hasta bazında ayrılır.
- **Ne raporlanır:** Her evre için doğru/toplam, recall, %95 güven aralığı ve precision.
- **Model seçimi:** Doğrulamada en düşük evre recall'una göre yapılır.

Ayrıntılı plan: `outputs/plan_recall80/PLAN.md`.

Referans model: APTOS'a ince ayarlı RETFound-Green, tohum 42 (`outputs/course_aptos_ft`). Bu model değiştirilmez.

## Güncel durum (2026-12-07)

| İş | Durum | Rapor |
|---|---|---|
| Kod: veri hazırlama, sızıntı denetimi, kopya taraması, eğitim, değerlendirme, rapor, Grad-CAM | ✅ yazıldı | `src/`, `scripts/` |
| Sentetik veriyle ilk akış kontrolleri | ✅ yapıldı. Sentetik görüntüler yalnızca kodun uçtan uca çalıştığını doğrulamak için kullanıldı; bilimsel sonuç değildir. | `outputs/synthetic/metrics/REPORT.md` |
| Gerçek veri (EyePACS 2015, APTOS 2019) | ✅ yerelde indirildi ve kullanıldı. Ham veri bu depoda yok (aşağıya bakın). | — |
| Pilot: ResNet50 CE ve CORAL | ✅ tamamlandı | `outputs/pilot1200/metrics/REPORT.md` |
| **Ana deney: 12 koşul** (ResNet50, DenseNet121, EfficientNet-B0 × CE, WCE, Focal, CORAL) | ✅ **12/12 tamamlandı.** EyePACS alt kümesi: 600 hasta, 1.200 görüntü, hasta bazlı bölme (840/180/180 görüntü). APTOS dış testi: 500 görüntü seçildi, kopya taramasından sonra 498 kaldı. Her koşul için iç ve dış test metrikleri, CE–CORAL bootstrap karşılaştırmaları. | `outputs/course_full_matrix/metrics/REPORT.md` |

### Ana 12 deneyden sonraki ek deneyler

Bunlar ana 12 koşulun parçası değildir. Ayrı ayrı planlandı ve raporlandı.

| Grup | Konu | Rapor klasörleri (`outputs/`) |
|---|---|---|
| ResNet50 ek deneyleri | İleri evre odaklı ek değerlendirme; genişletilmiş eğitim kümeleri; 224 ↔ 384 px çözünürlük; evre 1 çeşitliliği; ağırlık seçim ölçütü; yardımcı ikili hedef; evre 0–1 ikili model; iki aşamalı karar kuralı; evre 1 analizi | `course_extended_eval`, `course_rfl_expanded`, `course_rfl_stage12`, `course_res384*`, `course_aux`, `course_bin01`, `course_twostage`, `course_grade1_analysis` |
| **RETFound-Green deneyleri** | Fundusta önceden eğitilmiş ViT (RETFound-Green) ile EyePACS pilotları; APTOS'a ince ayar ve bunun EMA, ağırlıklı örnekleme ve tohum tekrarı varyantları; iki kaynaklı (APTOS + EyePACS) eğitim; EyePACS evre 0–1 hata incelemesi; 392 ↔ 512 px pilotu; referans + 512 px karar katmanı; yüksek çözünürlüklü bölge pilotu | `course_rfg`, `course_rfg_lr`, `course_aptos_ft*`, `course_mix`, `eyepacs_g01`, `course_res512`, `ref_512_layer`, `region_pilot` |

- **Referans model:** APTOS'a ince ayarlı RETFound-Green, tohum 42. Kilitli APTOS testinde (940 görüntü, tek açılış), **önceden sabitlenen eşikli kuralla** değerlendirildi:
  - **Kural:** APTOS doğrulama kümesinden belirlenen eşik (0,1290). Eşik, test açılmadan önce `FROZEN.json` dosyasına kaydedildi.
  - **Sonuç:** evre 1'de 55/91 doğru (%60,4); genel doğruluk %78,7.
  - **En yüksek skor kuralı** bu testte önceden belirlenmemişti; sonuçları yalnızca keşifsel olarak raporlandı.
  - Ayrıntı: `outputs/course_aptos_ft/OZET.md`.
- **Sonraki denemeler:** Referanstan sonraki adayların hiçbiri önceden kaydedilen kabul ölçütlerini geçemedi; referans korunuyor. Ayrıntılar ilgili `OZET.md` dosyalarında.
- **Ana hedef henüz sağlanmadı:** Her evrede recall ≥ %80 hedefine ulaşılmadı. EyePACS yeni doğrulama kümesinde (427 görüntü) en zayıf evre evre 1: referans 61 görüntünün 3'ünü doğru buluyor (`outputs/eyepacs_g01/OZET.md`).
- **Bağımsız testler:** DeepDRiD ve bazı kilitli test kümeleri ilerideki değerlendirme için kapalı tutuluyor.

### Bu depoda neler yok

Bu depo paylaşım için hazırlanmış temiz bir kopyadır. İçinde yalnızca kaynak kod, yapılandırmalar ve toplu deney özetleri (`outputs/**/*.md`) var. Şunlar bilerek eklenmedi:

- **Ham veri ve arşivler:** EyePACS ve APTOS görüntüleri ile etiket dosyaları. Yarışma lisansları görüntülerin yeniden dağıtımına izin vermez. Veri, Kaggle'dan ayrıca indirilmelidir.
- **Kayıtlar:** Manifestler, bölme listeleri, hasta ve görüntü kimlikleri, görüntü bazlı tahminler.
- **Görseller:** Fundus görselleri, Grad-CAM görüntüleri ve figürler.
- **Model ve önbellek dosyaları:** Model ağırlıkları, önbellekler, ara çıktılar (CSV/JSON).

Özetlerde geçen bu tür dosya adları yereldeki çıktılara işaret eder ve bu depoda bulunmaz.

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate
# CUDA'lı PyTorch: https://pytorch.org/get-started/locally/ (örn. CUDA 12.x wheel)
pip install -r requirements.txt
python -m pytest -q tests          # torch varsa test_torch.py da çalışır (12 model/CAM testi)
python scripts/check_env.py        # → outputs/real/env/environment_check.json
```

ImageNet ağırlıkları ilk kullanımda torchvision tarafından indirilir (`TORCH_HOME` ile
önbelleklenebilir).

## Veri

```bash
# ~/.kaggle/kaggle.json gerekli; her iki yarışmanın kuralları Kaggle'da kabul edilmeli
bash scripts/download_data.sh
```

Beklenen düzen:

```
data/raw/eyepacs/trainLabels.csv        # image, level   (35.126 satır)
data/raw/eyepacs/train/<id>_<left|right>.jpeg
data/raw/aptos/train.csv                # id_code, diagnosis (3.662 satır)
data/raw/aptos/train_images/<id_code>.png
```

Gerekli veri setleri: Kaggle **Diabetic Retinopathy Detection (2015)** — yalnızca etiketli
`train` bölümü; **APTOS 2019 Blindness Detection** — yalnızca etiketli `train` bölümü.
EyePACS arşivi ~35 GB'tır; ayıklama + önbellek için ~90 GB boş disk önerilir.

## Komutlar

| Adım | Komut |
|---|---|
| Ortam kontrolü | `python scripts/check_env.py` |
| Veri hazırlama (ID, bölme, sızıntı, kopya, önbellek) | `python scripts/prepare_data.py --config configs/base.yaml` |
| Kısa uçtan uca kontrol (ResNet50 CE + CORAL) | `python scripts/run_matrix.py --smoke-only` |
| Tek koşul | `python scripts/train.py --backbone resnet50 --loss coral` |
| 12 koşul (önce CE–CORAL çiftleri) | `python scripts/run_matrix.py` |
| Dondur + iç/dış test tahminleri | `python scripts/evaluate.py` |
| Metrikler, CE–CORAL bootstrap, karışıklık matrisleri | `python scripts/report.py` |
| Grad-CAM | `python scripts/gradcam.py` |
| Hepsi (kesintiden sonra tekrar çalıştırılabilir) | `bash scripts/run_all.sh` |
| Sentetik akış doğrulaması | `bash scripts/run_synthetic.sh` |

Yapılandırma değerleri komut satırından ezilebilir: `python scripts/run_matrix.py train.num_workers=4`.

## Yöntem — kodda nasıl uygulandı

### Hasta kimliği ve bölme (`ids.py`, `split.py`)
- Hasta ID = `<sayı>_<left|right>` adının sayısal öneki. Ad biçimi bozuksa, aynı göz iki
  kez varsa, etiket 0–4 dışındaysa, iki gözü bulunan hasta oranı < %90 ise veya görüntü
  dosyası eksikse `PatientIdError` → **gerçek eğitim durur** ve
  `manifests/PATIENT_ID_FAILURE.txt` yazılır (görüntü bazlı B planı yok).
- Bölme hasta düzeyindedir; tabakalama anahtarı hastanın iki gözündeki en yüksek evredir.
  İki aşamalı `train_test_split` (70 / 30 → 15 / 15), `split_seed=42`.
- `verify_split` hasta ve görüntü kesişimlerinin üçü için de 0 olduğunu doğrular; aksi
  halde `LeakageError`. Sonuç: `manifests/leakage_check.json`.
- Manifesto: `manifests/eyepacs_manifest.csv` (image, patient_id, eye, label, split);
  SHA-256 parmak izi `data_prep_report.json` içinde.

### APTOS dış test ve kopya taraması (`dedup.py`)
Tüm fundus görüntüsünün pHash'i dairesel siluete baskın çıkar. İlk sentetik denemede
farklı gözlerin %64'ü “kopya” sayıldı. Bu yüzden imza, **fundusun iç %60'lık bölgesinin
yüksek geçiren dokusundan** (damar/lezyon deseni) çıkarılıyor. Önceden sabit çıkarma kuralı
(`configs/base.yaml → data.dedup`):

1. `exact_md5`: dosya baytları aynı
2. imza-pHash Hamming ≤ 2
3. Hamming ≤ 12 (en yakın 10 aday) **ve** yüksek geçiren NCC ≥ 0.90 (görsel yakınlık)

Çıktılar: `dedup/aptos_removed.csv` (neden, eşleşen EyePACS görüntüsü ve bölümü),
`dedup_report.json` (önce/sonra sınıf sayıları, uzaklık histogramı), `aptos_removed_pairs.png`
(elle inceleme için), `aptos_nearest_neighbour_stats.csv`. EyePACS içinde bölümler arası
yakın kopyalar yalnızca bilgi amaçlı raporlanır (`*_INFO.csv`). Çıkarılan oran > %5 ise
uyarı verilir. Eşikler sentetik ekilmiş kopyalarla doğrulandı (4/4 bulundu, 0 yanlış
pozitif). Gerçek veride contact sheet incelenip eşik **dış test sonuçlarına bakmadan**
sabitlenmelidir.

### Eğitim (`train.py`, `models.py`, `losses.py`)
| Ayar | Değer |
|---|---|
| Girdi | fundus kırp → kare pad → 256 önbellek → 224×224, ImageNet normalizasyonu |
| Artırma | yalnız EyePACS train: yatay çevirme, ±15° döndürme |
| Optimizasyon | AdamW, lr 1e-4, wd 1e-2, ReduceLROnPlateau(0.5, 2) |
| Epoch | en fazla 30, erken durdurma patience 5 |
| Checkpoint seçimi | **val MAE** en düşük; eşitlikte val QWK (önceden sabit, tüm koşullarda aynı) |
| Batch | `auto`: GPU ≥ 12 GB → 32, aksi 16; CUDA OOM'da yarıya inip `last.pt`'den sürer |
| Hassasiyet | CUDA'da AMP; kayıplar fp32 |
| WCE ağırlığı | `N/(K·n_c)`, yalnız EyePACS train → `runs/<koşul>/class_weights.json` |
| Focal | γ = 2, α yok (WCE etkisiyle karışmasın) |
| CORAL | paylaşılan `w` (d→1, biassız) + 4 bias; görevler y>0, y>1, y>2, y>3; λ_k = 1; tahmin = #{σ(logit_k) > 0.5} |

Eğitim kodu yalnızca `train`/`val` satırlarını yükler; `assert_split_usage` bunu doğrular.
Her koşul için `runs/<ID>/` altında: `config_resolved.yaml`, `environment.json` (paket
sürümleri, GPU, git commit), `history.csv`, `best.pt`, `last.pt` (optimizer, scheduler,
scaler, RNG durumları), `DONE.json`.

### Değerlendirme (`evaluate.py`, `metrics.py`, `stats.py`, `report.py`)
- `evaluate.py` önce `frozen/FROZEN.json`'u yazar (her `best.pt` için SHA-256). Dondurmadan
  sonra bir checkpoint değişirse değerlendirmeyi reddeder.
- `predictions/<ID>_{internal,external}.csv`: görüntü, hasta ID, gerçek, tahmin, sınıf
  olasılıkları (CORAL için ayrıca `cum_gt0..3`).
- `metrics/metrics_{internal,external}.csv`: accuracy, macro-F1, QWK, MAE, ≥2 evre hata
  oranı, recall 0–4, destek; `confusion/` CSV'leri ve `figures/confusion/*.png`.
- `metrics/ce_vs_coral_internal.csv`: aynı omurgada CORAL − CE farkı; **hasta** birimli
  eşleştirilmiş bootstrap (2000 tekrar) ile %95 GA. Birincil ölçütler MAE ve ≥2 hata
  oranıdır. Dış test için aynı tablo **görüntü** birimiyle üretilir (APTOS'ta hasta ID yok).
- `internal_vs_external_gap.csv`, `model_ranking_mae_internal_vs_external.csv`, `REPORT.md`.
- Ölçülmeyen koşullar tabloda `not_run` / “çalıştırılmadı” olarak görünür.

### Grad-CAM (`gradcam.py`)
- Hedef katman: ResNet50 `layer4`, DenseNet121 `features.norm5`, EfficientNet-B0 `features.8`.
- Açıklanan sınıf, modelin kendi tahminidir (c). Softmax modellerde skor `logit_c`'dir.
  **CORAL** modellerde c ≥ 1 için skor `logit_{c−1}` (“y ≥ c” eşik skoru), c = 0 için
  `−logit_0`'dır. Eşik bias'ları sabit olduğundan her k için ∂logit_k/∂φ = w'dir. Bu
  nedenle c ≥ 1'de bütün eşikler **aynı haritayı** verir: CORAL haritası paylaşılan sıralı
  skor w·φ(x)'e aittir.
- Seçim kuralı, model güveninden bağımsız ve önceden sabittir. Her omurga, veri kümesi ve
  gerçek evre için görüntüler `sha1(seed:image)` ile sıralanır. Dört ortak sonuç
  kategorisinin (ikisi de doğru / yalnız CE doğru / yalnız CORAL doğru / ikisi de hatalı)
  her birinden ilk n görüntü alınır. CE ve CORAL haritaları **aynı görüntülerde** yan yana
  gösterilir. Bulunmayan kategoriler `*_selection.csv` içinde `available=False` olarak
  kaydedilir.

## Klasör düzeni

```
configs/            base.yaml (gerçek), synthetic.yaml, experiments.yaml (12 koşul)
src/drgrade/        kaynak kod
scripts/            komut satırı araçları
tests/              test_torch.py (torch varsa)
outputs/<deney>/    deney özetleri ve planlar (yalnızca Markdown)
outputs/synthetic/  metrics/REPORT.md — YALNIZCA akış doğrulaması
```

## Bilinen sınırlılıklar
- Kopya taraması döndürülmüş veya aynalanmış kopyaları yakalamaz. Eşik gerçek veride elle
  doğrulanmalıdır.
- Tam determinizm GPU/cuDNN sürümüne bağlıdır (`use_deterministic_algorithms(warn_only=True)`).
- Dış testteki bootstrap GA'ları görüntü birimlidir; aynı hastanın iki gözü varsa GA dar
  çıkabilir.
