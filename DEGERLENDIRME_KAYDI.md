# Değerlendirme kuralları ve denetim kaydı

9 Aralık 2026. Güray Hoca'nın geri bildirimi bu kayda işlendi. Sonraki deneyler bu kurallarla değerlendirilir.

## 1. Ana değerlendirme kuralı: sabit eşik

**Kural:** En yüksek skorlu evre 0 veya 1 ise s = p1 / (p0 + p1) hesaplanır. s ≥ 0,12896332144737244 ise evre 1, değilse evre 0 tahmin edilir. En yüksek skorlu evre 2, 3 veya 4 ise o tahmin aynen kullanılır.

**Eşiğin kaynağı:** Eşik APTOS doğrulama kümesinde, evre 0'da yanlış alarm ≤ %10 ölçütüyle seçildi. 940 görüntülük test açılmadan önce `outputs/course_aptos_ft/FROZEN.json` dosyasına kaydedildi (20:37:33, koşul `3_ince_ayarli_APTOS_dogrulama_esigi`).

**Kod ile kaydın uyumu:** Doğrulandı.
- `scripts/course_res384_threshold.py` içindeki `five_class` aynı kuralı uyguluyor.
- `scripts/course_aptos_ft.py` içindeki `cmd_evaluate` eşiği FROZEN.json'dan okuyup `five_class` fonksiyonuna veriyor.
- FROZEN.json'daki `threshold_rule` metni de koda uyuyor. Fark bulunmadı.

**Yasak:** Eşik test sonuçlarına bakılarak yeniden seçilmez.

### Ana referans sonucu: APTOS testi, 940 görüntü, sabit eşik

| Evre | Doğru / toplam | Recall |
|---|---|---|
| 0 | 430/489 | %87,9 |
| 1 | 55/91 | %60,4 |
| 2 | 204/242 | %84,3 |
| **3** | **19/45** | **%42,2** |
| **4** | **32/73** | **%43,8** |
| Toplam | **740/940 (%78,7)** | QWK **0,885** |

Genel doğruluk, evre 3 ve 4'teki düşük recall'u gizler. Bu iki satır ana sonuç tablosundan çıkarılmaz.

QWK değeri `confusion_matrices.json` dosyasındaki matristen yeniden hesaplandı: 0,8851.

### Keşifsel sonuç (ana sonuç değildir)

Eşik kuralı uygulanmadan, beş evre arasından doğrudan en yüksek skor seçildiğinde sonuç **785/940 (%83,5), QWK 0,900** olur. Bu matristen yeniden hesaplanan QWK 0,9002'dir. Evre recall'ları: 476/489, 54/91, 204/242, 19/45, 32/73.

## 2. Ağırlıklar

| | Dosya | Kaynak / sürüm | SHA-256 |
|---|---|---|---|
| Başlangıç ağırlığı (RETFound-Green) | `retfoundgreen_statedict.pth` (87.396.676 bayt) | GitHub `justinengelmann/RETFound_Green`, sürüm `v0.1` "Initial release – RETFoundGreen weights", yayın tarihi 29.03.2024 | 431de5db…3942e1 |
| Yerel referans (APTOS'a ince ayarlı) | `outputs/course_aptos_ft/runs/aptosft_s42/runs/R-FL/best.pt` | Bu projede üretildi | bf4829fa…fc8c2 |
| Ara aşama (EyePACS 2. koşu) | `outputs/course_rfg_lr/runs/rfglr_s42/runs/R-FL/best.pt` | Bu projede üretildi | 6db1a159…04dea |

**Başlangıç ağırlığının doğrulaması:**
- Sürüm sayfasındaki dosya adı ve boyutu yerel dosyayla birebir aynı.
- GitHub bu dosya için SHA-256 yayımlamıyor. Bu yüzden özet, yayınla değil, projede ilk indirmede kaydedilen değerle karşılaştırıldı.
- Model mimarisi: timm `vit_small_patch14_reg4_dinov2`, 392 piksel, normalizasyon 0,5.
- Ön eğitim verisi AIROGS, DDR ve ODIR'dir. Bu bilgi proje kodundaki açıklamadan alındı (`scripts/course_rfg.py`). Depo README'sinde ön eğitim verisi listelenmiyor.

## 3. Test satırları (iki ayrı test)

| | 498 görüntülük CNN dış testi | 940 görüntülük RETFound-Green testi (APTOS'a uyarlama sonrası) |
|---|---|---|
| Modeller | 12 CNN koşulu (`course_full_matrix`) | APTOS'a ince ayarlı RETFound-Green (bf4829fa…) |
| Eğitim | EyePACS 2015'ten hasta bazlı 1.200 görüntülük alt küme | 1. aşama: EyePACS 3.500 görüntü (`course_rfg_lr`). 2. aşama: APTOS eğitim kümesi, 1.058 görüntü |
| Model seçimi | EyePACS doğrulama kümesi, 180 görüntü / 90 hasta, en düşük doğrulama MAE | 1. aşama: EyePACS doğrulama, 180 görüntü. 2. aşama: APTOS doğrulama, 352 görüntü, en düşük doğrulama MAE |
| Eşik seçimi | Eşik yok: argmax; CORAL'da sabit 0,5 kuralı. APTOS hiçbir karara katılmadı | APTOS doğrulama, 352 görüntü, evre 0'da yanlış alarm ≤ %10 → 0,1290 |
| Test listesi | APTOS 2019'dan seçilen 500 görüntü; 2'si kopya olduğu için çıkarıldı → 498 | `aptos_split.csv` içindeki test bölümü (940). LOCK.json ve FROZEN.json'daki `test_sha256` ile kilitli |
| Kontrol edilen örtüşme | 498'lik test ile EyePACS eğitimindeki 1.200 görüntü karşılaştırıldı (MD5, pHash ≤ 2, Hamming ≤ 12 ve NCC ≥ 0,90): 2 görüntü çıkarıldı | 2.588 yeni APTOS görüntüsü iki kümeyle karşılaştırıldı: önceden açılmış 1.074 APTOS görüntüsü ve diskteki 7.000 EyePACS görüntüsü. 129 kopya çıkarıldı (85'i APTOS, 44'ü EyePACS eşleşmesi). Yeni görüntüler kendi aralarında da tarandı: 109 kopya veya çelişkili etiket çıkarıldı. 498'lik testle ortak görüntü 0 |
| Kontrolün kapsamı | Yalnızca o 1.200 EyePACS görüntüsü; diğer EyePACS görüntüleri ve ön eğitim verisi taranmadı | Yalnızca yukarıdaki iki küme. RETFound-Green ön eğitim verisi (AIROGS, DDR, ODIR) taranmadı |
| Hasta düzeyi | APTOS'ta hasta kimliği yok; hasta düzeyinde ayrıklık doğrulanamaz | Aynı. Aynı hastanın iki gözü farklı bölümlerde olabilir |

## 4. EyePACS ek değerlendirmesi (1.000 görüntü)

Bu sonuç için "test" yerine **"EyePACS ek değerlendirmesi"** ifadesi kullanılır. Nedeni şu: RETFound-Green'in ön eğitim verisindeki AIROGS, EyePACS tarama programından geliyor. Bu görüntülerin 2015 Kaggle EyePACS testiyle örtüşüp örtüşmediği dışlanamıyor; AIROGS indirilmedi ve taranmadı.

Sonuç: sabit eşikle 338/1.000, QWK 0,581.

## 5. Eski APTOS havuzundan eğitime eklenen 143 görüntü (`rfg_addata` pilotu)

- Ek veri pilotunun 2. aşama eğitimine 143 APTOS görüntüsü eklendi: evre 3'ten 55, evre 4'ten 88.
- Liste: `outputs/rfg_addata/egitim_ekleri.csv` (SHA-256 0f59f16f…).
- Hepsi önceden açılmış 1.074 APTOS havuzundan geliyor. **66'sı 498 görüntülük CNN dış testinde de yer alıyor.**
- 940'lık test, 352'lik doğrulama ve 1.058'lik eğitim kümeleriyle ortak görüntü yok (görüntü adı ve kopya taramasıyla kontrol edildi).
- 1.074 görüntülük eski havuzun tamamı ve 498'lik test, bu pilottan çıkacak yeni aday için **bağımsız test olarak kullanılmaz**. 498 satırındaki CNN sonuçları ise yalnızca CNN modelleri için geçerlidir; bu durumdan etkilenmez.

## 6. Geliştirme hedefi ve sonraki deneyler için kurallar

- **Hedef:** Her evrede recall ≥ %80. Bu bir geliştirme hedefidir. APTOS ve EyePACS ayrı değerlendirilir. İki kaynak da ayrı ayrı sağlamadan "her iki kaynakta başarı" yazılmaz.
- **İddia koşulu:** Hedefe ulaşıldığı iddiası yalnızca daha önce açılmamış bir testte, ağırlıklar ve karar kuralı sabitlendikten sonra yapılan tek bir değerlendirmeyle yapılabilir.
- **Açılmış testler:** Açılmış testler aday veya eşik seçimine katılmaz. Bunlar: APTOS 940, EyePACS ek değerlendirmesi (1.000), 498 ve 1.074 APTOS havuzları.
- **Referans ağırlıkları:** Değiştirilmez. Her deneyden önce ve sonra SHA-256 karşılaştırılır.
- **`rfg_addata` K1 koşulu:** APTOS evre 0 ≥ 181/183 şartı, aynı sabit kuralla 165/183 alan referansın **üzerinde** ek bir kabul şartıdır. Yani aday, bu noktada referanstan daha iyi olmak zorundadır.
- **Ön kayıt değişmez:** K1–K3 sonuç görüldükten sonra değiştirilmez. Tohum 43 ve 44, yalnızca tohum 42'de üç şartın üçü de sağlanırsa çalıştırılır.
- **Raporlama:** Her evre için doğru/toplam, recall, precision ve %80'e ulaşmak için kalan doğru sayısı verilir.

## 7. K3 pilotu, aday 31ff8d07 (tohum 42) — geliştirme sonucu

- **Tür:** Tek tohumlu geliştirme sonucu. Ön kayıtlı P1–P3 şartlarının üçü de sağlandı. Test sonucu değildir; hiçbir test açılmadı.
- **Aday:** 6db1a159… başlangıcından 3.000 adım, son adım ağırlıkları `31ff8d07…`. Ön kayıt: `outputs/aday_kural/pilot_6db1a159/PREREGISTRATION.json`.
- **K3:** Yalnızca 783 görüntülük ayar kümesinde belirlendi ve geliştirme tahminlerinden önce donduruldu (`K3_FROZEN.json`): b = (0; 0,45; 0,55; 0,60; −0,90).
- **Geliştirme kümesinde (EyePACS 1.899, APTOS 352) en düşük recall:** K1 %0,5, K2 (argmax) %23,5, K3 %39,1 (EyePACS evre 2). On hücrenin hepsi %80'e hiçbir kuralda ulaşmadı.
- **APTOS korumaları (evre 0 ≥ 181/183, evre 2 ≥ 76/91):** K3 ile 178 ve 72; sağlanmadı.
- **Sınırlılıklar:** Geliştirme görüntüleri daha önce incelendi. Başlangıç referanstan farklı olduğu için referansla fark yalnızca kurala atfedilmez.
- **Kayıt:** `KARAR_s42.json`, `sonuc_tablosu_s42.csv`, hata analizi `hata_analizi_s42.json`.

## 8. Eğitilebilir 2×2 bölge pilotu (tohum 42) — geçmedi

- **Tür:** Tek tohumlu geliştirme deneyi; test açılmadı. Ön kayıt `outputs/aday_kural/bolge_2x2/PREREGISTRATION.json` (eğitimden önce, 2026-12-13 18:21:22).
- **Kontrol:** `31ff8d07…`. **Aday:** aynı başlangıç (`6db1a159…`), aynı 5.894 eğitim görüntüsü ve batch dizisi; 784 px'ten tam görüntü + dört 392 px kadran, ortak eğitilebilir omurga + dikkatli havuzlama; 3.000 adım; son ağırlık `447b2e47…`. K3 yalnız 783 ayar görüntüsünde donduruldu.
- **Sonuç:** A1 hayır (en düşük recall %34,9, eşik %44,1), A2 evet (EyePACS 0–1 AUC 0,668 → 0,758, fark +0,090, GA [0,063; 0,117]), A3 hayır (APTOS 177/183, 66/91), A4 hayır (düşüş 10,8 yp). Pilot geçmedi; kapanır.
- **Kapsam:** Fark, karoların ve dikkatli havuzlamanın birlikte katkısıdır; ayrı katkılar ayrılamaz.
- **Kayıt:** `KARAR_s42.json`, `sonuc_tablosu_s42.csv`, `dogrulama.json`, `bellek_denemesi.json`.
