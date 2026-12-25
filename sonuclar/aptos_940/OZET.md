# APTOS'a uyarlama: RETFound-Green 2. koşu → APTOS ince ayarı (tohum 42)

6 Aralık 2026 · Betikler: `scripts/course_aptos_ft.py`, `scripts/aptos_archive_fetch.py`

## Veri

**Kaynak:** Daha önce hiç kullanılmamış 2.588 etiketli APTOS görüntüsü.

**İndirme:**
- Dosya dosya indirme Kaggle hız sınırına (429) takıldı; bu yolla 1.634 görüntü indi.
- Kalan 954 görüntü, yarışma arşivinden (`aptos2019-blindness-detection.zip`, 10,22 GB) çıkarıldı.
- Eksik liste, çıkarmadan hemen önce yeniden hesaplandı. Diskteki dosyaların üzerine yazılmadı.
- 2.588/2.588 dosyanın boyutu ve CRC-32 değeri arşivle aynı (`archive_extract_report.json`).
- ZIP saklanıyor: `C:/dr_data/raw/aptos/archive/`.

**Kalite ve kopya kontrolü** (kural öncekilerle aynı: MD5, pHash ≤ 2, ya da Hamming ≤ 12 ve NCC ≥ 0,90): 238 görüntü (%9,2) çıkarıldı. Gerekçeler `removed_images.csv` dosyasında.

- **Kalite:** Kalite kuralına takılan görüntü yok.
- **Önceden açılmış verilerle kopya: 129 görüntü.**
  - 85 görüntü, daha önce açılmış 1.074 APTOS görüntüsüyle eşleşti; 44'ü birebir aynı dosya.
  - 44 görüntü EyePACS ile eşleşti. Hepsi yalnızca pHash ≤ 2 kuralına takıldı ve NCC değerleri düşük; büyük olasılıkla yanlış pozitif.
- **Yeni görüntüler kendi içinde: 109 görüntü.**
  - 49 görüntü, etiketleri çelişen kopya kümelerindeydi; bu kümeler tamamen çıkarıldı.
  - 60 görüntü, kopya kümelerindeki fazla kopyalardı; her kümeden bir görüntü tutuldu.

**Bölme:** Evreye göre tabakalı, tohum 2034. Kayıt `split_counts.json` dosyasında. Test listesi, tahmin alınmadan önce `LOCK.json` dosyasında kilitlendi (20:29).

| Küme | Evre 0 | Evre 1 | Evre 2 | Evre 3 | Evre 4 | Toplam |
|---|---|---|---|---|---|---|
| Kontrollerden sonra | 1.222 | 228 | 606 | 112 | 182 | 2.350 |
| İnce ayar eğitimi (%45) | 550 | 103 | 273 | 50 | 82 | 1.058 |
| Doğrulama (%15) | 183 | 34 | 91 | 17 | 27 | 352 |
| **Kilitli test (%40)** | **489** | **91** | **242** | **45** | **73** | **940** |

## İnce ayar ve sabitleme

**İnce ayar:** RETFound-Green 2. koşunun ağırlıklarından başlandı (SHA-256 `6db1a159…`). Ayarlar 2. koşuyla aynı:
- Omurga öğrenme oranı 1e-5, başlık 1e-4; ilk epoch ısınma (67 adım).
- Focal γ = 2, 392 px, batch 16.
- Erken durdurma: doğrulama kaybı, sabır 5.
- Ağırlık seçimi: APTOS doğrulama kümesinde en düşük MAE.

Eğitim 11 epoch çalıştı; epoch 8 seçildi. Doğrulamada MAE 0,145, QWK 0,938. Bu değerler seçimin yapıldığı kümeden geldiği için iyimser.

**Sabitleme:** `FROZEN.json` dosyasına 20:37:33'te, test tahmini alınmadan önce şunlar kaydedildi:
- İki modelin ağırlık özetleri.
- Test listesinin özeti.
- Eşikler. APTOS eşikleri, doğrulama kümesinin evre 0 görüntülerinde yanlış alarm ≤ %10 olacak şekilde belirlendi.

| Koşul | Model | Eşik |
|---|---|---|
| 1 | Mevcut (2. koşu) | EyePACS eşiği 0,4446 |
| 2 | Mevcut (2. koşu) | APTOS doğrulama eşiği 0,4325 |
| 3 | İnce ayarlı | APTOS doğrulama eşiği 0,1290 |

Test sonucuna göre ne eşik ne ağırlık değiştirildi.

## Sonuç: kilitli test (940 görüntü, tek açılış)

| | 1. Mevcut + EyePACS eşiği | 2. Mevcut + APTOS doğrulama eşiği | 3. İnce ayarlı + APTOS doğrulama eşiği | **3 − 2 (%95 GA)** |
|---|---|---|---|---|
| **Evre 1 doğru (/91)** | 0 | 0 | **55 (%60,4)** | **+55 [+42; +70]** |
| **Evre 0 yanlış alarm (0 → 1, /489)** | 14 (%2,9) | 20 (%4,1) | 58 (%11,9) | **+7,8 puan [+4,5; +11,2]** |
| **Evre 2–4 → 0–1 (/360)** | 4 | 4 | **22** | **+18 [+10; +27]** |
| — Evre 2 → 0–1 (/242) | 3 | 3 | 20 | +17 [+9; +26] |
| — Evre 3–4 → 0–1 (/118) | 1 | 1 | 2 | +1 [0; +3] |
| **Genel doğruluk** | 597/940 (0,635) | 591/940 (0,629) | **740/940 (0,787)** | **+0,159 [+0,120; +0,196]** |
| Macro-F1 | 0,416 | 0,414 | 0,630 | +0,215 [+0,165; +0,262] |
| Evre 1 precision | 0/14 | 0/20 | 55/135 (0,41) | |

Güven aralıkları görüntü bazlı, eşleştirilmiş bootstrap ile hesaplandı (2.000 tekrar, tohum 2026; `bootstrap.csv`).

**Evre başına doğru tahmin:**

| Evre | 1 | 2 | 3 | 3 − 2 |
|---|---|---|---|---|
| 0 (/489) | 451 | 445 | 430 | −15 [−31; +1] |
| 1 (/91) | 0 | 0 | 55 | +55 [+42; +70] |
| 2 (/242) | 79 | 79 | 204 | +125 [+103; +149] |
| 3 (/45) | 32 | 32 | 19 | −13 [−23; −4] |
| 4 (/73) | 35 | 35 | 32 | −3 [−13; +7] |

**Karışıklık matrisleri** (satır gerçek evre, sütun tahmin; hepsi `confusion_matrices.json` dosyasında):

```
2. Mevcut + APTOS eşiği              3. İnce ayarlı + APTOS eşiği
      0    1    2    3    4                0    1    2    3    4
0   445   20   24    0    0          0   430   58    1    0    0
1     6    0   74    6    5          1     1   55   30    1    4
2     2    1   79  147   13          2     0   20  204   16    2
3     0    0    2   32   11          3     0    0   21   19    5
4     0    1   15   22   35          4     0    2   23   16   32
```

## Yorum

- **Eşik uyarlaması tek başına işe yaramadı (2 − 1).** Mevcut model APTOS'taki 91 evre 1 görüntüsünün hiçbirini evre 0 ya da 1 olarak görmüyor; çoğunu evre 2'ye atıyor (74/91). Eşik yalnızca 0 ile 1 arasında karar verdiği için bunu düzeltemez. APTOS eşiği yalnızca yanlış alarmı artırdı (14'ten 20'ye).
- **İnce ayarın ek faydası büyük (3 − 2).**
  - Evre 1: 0'dan 55'e.
  - Evre 2: 79'dan 204'e.
  - Genel doğruluk: 0,629'dan 0,787'ye.
  - Hepsinin güven aralığı 0'ı dışarıda bırakıyor.
- **Bedeller:**
  - **Evre 2–4 → 0–1 hatası 4'ten 22'ye çıktı.** Fark +18 [+10; +27], anlamlı. Neredeyse tamamı evre 2'nin evre 1'e inmesi (20 görüntü). Evre 3–4'te 0–1'e inme 2/118'de kaldı.
  - **Evre 3 doğrusu 32'den 19'a düştü.** Bu görüntüler çoğunlukla evre 2'ye atanıyor (21).
  - **Evre 0 yanlış alarmı %11,9.** Doğrulamada hedeflenen %10'un biraz üstünde.
- **Sabitlenmemiş bir gözlem (karar için kullanılmadı):** İnce ayarlı modelin en yüksek skor kuralı da bu testte hesaplandı. Bu kural 54/91 evre 1 yakalıyor, evre 0 yanlış alarmı 12/489 (%2,5). Yani 0,129 eşiği evre 1'de yalnızca 1 görüntü kazandırıp 46 yanlış alarm ekliyor. Bu kural önceden belirlenmediği için ana sonuç değil; sonraki bir deneyde doğrulama kümesinde önceden kaydedilerek denenebilir. Ayrıntılı keşifsel karşılaştırma: `exploratory/NOT.md`.

## Sınırlılıklar

- **Kaynak içi test:** İnce ayar ve test aynı veri kaynağından (APTOS) geliyor. Sonuç, EyePACS'ten bağımsız bir genelleme ölçüsü değil, APTOS'a uyarlama deneyi.
- **Hasta ayrımı yok:** APTOS'ta hasta kimliği yok. Aynı hastanın iki gözü eğitim ve test kümelerine ayrı ayrı düşmüş olabilir. Kopya kontrolü yalnızca aynı ya da çok benzer görüntüleri yakalıyor. Bu yüzden 3. koşulun sonuçları iyimser olabilir.
- **Tek tohum, tek koşu:** Bootstrap güven aralıkları yalnızca test örnekleminden gelen belirsizliği kapsıyor; eğitimin tohuma bağlı değişkenliğini kapsamıyor.
- **Etiket gürültüsü:** APTOS'ta etiket gürültüsü var. Çelişen etiketli 49 kopya görüntüsü bunun göstergesi.
- **Doğrulama kümesi küçük:** Doğrulamadaki evre 1 sayısı az (34). Eşik yalnızca evre 0 görüntüleriyle belirlendi.
- **AIROGS çakışma riski:** EyePACS ile RETFound-Green ön eğitimi (AIROGS) arasındaki olası çakışma denetlenmedi. Bu test APTOS'ta olduğu için doğrudan etkilenmiyor; ancak başlangıç ağırlıkları EyePACS'te eğitildi.

## Dosyalar

Bütün dosyalar `outputs/course_aptos_ft/` altında.

| Dosya | İçerik |
|---|---|
| `new_aptos_2588.txt`, `archive_extract_report.json`, `download_stdout.txt`, `archive_download_stdout.txt` | İndirme listesi ve doğrulama |
| `quality_check.csv`, `dedup_vs_opened/`, `internal_duplicate_links.csv`, `removed_images.csv` | Kalite ve kopya kontrolü |
| `aptos_split.csv`, `split_counts.json`, `LOCK.json` | Bölme ve kilit |
| `TRAIN_SETUP.json`, `runs/aptosft_s42/` | İnce ayar (`best.pt`, `history.csv`, `loss_curves.png`) |
| `FROZEN.json`, `val_predictions_*.csv` | Testten önce sabitlenen ağırlıklar ve eşikler |
| `predictions/`, `results.csv`, `confusion_matrices.json`, `bootstrap.csv` | Test sonuçları |
