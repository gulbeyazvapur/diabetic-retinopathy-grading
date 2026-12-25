# Sonuçlar

Bu dosyadaki bütün sayılar toplu sonuçlardır; görüntü bazlı tahmin içermez. Kaynak dosyalar `sonuclar/` klasöründedir. Kuralların ve denetimlerin ayrıntısı `DEGERLENDIRME_KAYDI.md` dosyasında.

## 1. İki ayrı test

| Test | Model | Eğitim verisi | Model seçim verisi | Eşik seçim verisi | Testle örtüşme denetimi |
|---|---|---|---|---|---|
| **498 görüntülük CNN dış testi** (APTOS 2019) | 12 CNN koşulu: ResNet50, DenseNet121, EfficientNet-B0 × CE, WCE, Focal, CORAL | EyePACS 2015'ten hasta bazlı alt küme: 1.200 görüntü, 600 hasta (840 eğitim / 180 doğrulama / 180 iç test) | EyePACS doğrulama, 180 görüntü / 90 hasta, en düşük doğrulama MAE | **Eşik kullanılmadı.** En olası evre (argmax); CORAL'da önceden sabit 0,5 kuralı. APTOS hiçbir karara katılmadı | 500 APTOS görüntüsü, EyePACS alt kümesinin 1.200 görüntüsüyle tarandı. **2 kopya çıkarıldı → 498** |
| **940 görüntülük RETFound-Green testi** (APTOS'a uyarlama sonrası) | APTOS'a ince ayarlı RETFound-Green (`bf4829fa…`) | 1. aşama: EyePACS 3.500 görüntü. 2. aşama: APTOS eğitim, 1.058 görüntü | 1. aşama: EyePACS doğrulama, 180 görüntü. 2. aşama: APTOS doğrulama, 352 görüntü, en düşük MAE | **APTOS doğrulama, 352 görüntü** (evre 0'da yanlış alarm ≤ %10). Eşik 0,12896332, **testten önce sabitlendi** (`sonuclar/aptos_940/FROZEN.json`) | 2.588 yeni APTOS görüntüsü, önceden açılmış 1.074 APTOS ve diskteki 7.000 EyePACS görüntüsüyle tarandı: 129 kopya çıkarıldı. Yeni görüntüler kendi içinde de tarandı: 109 kopya veya çelişkili etiket çıkarıldı. Bölme bundan sonra yapıldı ve test listesi kilitlendi (`LOCK.json`) |

**İki test arasındaki ortak görüntü: 0.** 940 görüntülük test, 498 görüntülük testi de içeren 1.074 görüntülük açılmış APTOS havuzuyla kopya taramasından geçti.

**Kopya taramasının yöntemi:** Üç ölçüt birlikte kullanıldı:
- Dosyanın birebir aynı olması (MD5).
- Görsel parmak izinin çok yakın olması (pHash Hamming ≤ 2).
- Görsel parmak izinin yakın (pHash ≤ 12) **ve** piksel benzerliğinin yüksek olması (NCC ≥ 0,90).

**Denetimin kapsamı ve sınırları:**
- **Düzey:** Denetim görüntü düzeyinde yapıldı.
- **APTOS'ta hasta kimliği yok:** Aynı hastanın iki gözünün farklı kümelerde olmadığı doğrulanamıyor.
- **CNN tarafının kapsamı:** Yalnızca 1.200 EyePACS görüntüsü tarandı.
- **RETFound-Green tarafının kapsamı:** EyePACS aşamasının 3.500 eğitim ve 180 doğrulama görüntüsü, taranan 7.000 görüntünün içinde.
- **Ön eğitim verisi:** RETFound-Green'in ön eğitim verisi (AIROGS, DDR, ODIR) hiçbir testte taranmadı.

## 2. Ana sonuç: 940 görüntülük APTOS testi, sabit eşik

**Referans model, sabit eşik 0,12896332: 740/940 görüntü doğru (%78,7), QWK 0,8851**

| Evre | Doğru / toplam görüntü | Recall |
|---|---|---|
| 0 | 430/489 | %87,9 |
| 1 | 55/91 | %60,4 |
| 2 | 204/242 | %84,3 |
| **3** | **19/45** | **%42,2** |
| **4** | **32/73** | **%43,8** |
| **Toplam** | **740/940 (%78,7)** | **QWK 0,8851** |

- **Terimler:**
  - **Recall:** O evredeki görüntülerden kaçının doğru bulunduğu.
  - **QWK (quadratic weighted kappa):** Uzak evre hatalarını daha ağır cezalandıran uyum ölçüsü.
- **Genel doğruluğun gizledikleri:** %78,7'lik genel doğruluk, evre 3 ve 4'teki düşük recall'u gizliyor. Bu iki satır ana sonuç tablosundan çıkarılmaz.
- **Kaynak dosyalar:** `sonuclar/aptos_940/results.csv` (3. satır) ve `confusion_matrices.json`. QWK, karışıklık matrisinden yeniden hesaplandı.

### Keşifsel sonuç (ana sonuç değildir)

Eşik kuralı uygulanmadan, en olası evre (argmax) seçildiğinde sonuç **785/940 görüntü (%83,5), QWK 0,9002** çıkıyor.

| Evre | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Doğru / toplam görüntü | 476/489 | 54/91 | 204/242 | 19/45 | 32/73 |

Bu kural testten önce seçilmedi, bu yüzden ana sonuç olarak kullanılmaz (`sonuclar/aptos_940/exploratory_NOT.md`).

## 3. 498 görüntülük CNN dış testi (12 koşul, eşik yok)

| Koşul | Omurga | Kayıp | Doğru / toplam görüntü (%) | QWK | Evre 0 | Evre 1 | Evre 2 | Evre 3 | Evre 4 |
|---|---|---|---|---|---|---|---|---|---|
| R-CE | ResNet50 | CE | 350/498 (70,3) | 0,767 | 224/245 | 0/51 | 113/136 | 8/26 | 5/40 |
| R-WCE | ResNet50 | WCE | 291/498 (58,4) | 0,596 | 182/245 | 2/51 | 99/136 | 6/26 | 2/40 |
| R-FL | ResNet50 | Focal | 352/498 (70,7) | 0,789 | 234/245 | 0/51 | 100/136 | 7/26 | 11/40 |
| R-CORAL | ResNet50 | CORAL | 293/498 (58,8) | 0,731 | 243/245 | 3/51 | 10/136 | 1/26 | 36/40 |
| D-CE | DenseNet121 | CE | 308/498 (61,8) | 0,694 | 189/245 | 2/51 | 97/136 | 10/26 | 10/40 |
| D-WCE | DenseNet121 | WCE | 297/498 (59,6) | 0,698 | 201/245 | 2/51 | 65/136 | 8/26 | 21/40 |
| D-FL | DenseNet121 | Focal | 329/498 (66,1) | 0,739 | 228/245 | 2/51 | 70/136 | 17/26 | 12/40 |
| D-CORAL | DenseNet121 | CORAL | 296/498 (59,4) | 0,744 | 242/245 | 3/51 | 16/136 | 1/26 | 34/40 |
| E-CE | EfficientNet-B0 | CE | 338/498 (67,9) | 0,708 | 238/245 | 0/51 | 93/136 | 3/26 | 4/40 |
| E-WCE | EfficientNet-B0 | WCE | 300/498 (60,2) | 0,753 | 217/245 | 6/51 | 49/136 | 18/26 | 10/40 |
| E-FL | EfficientNet-B0 | Focal | 327/498 (65,7) | 0,792 | 236/245 | 1/51 | 70/136 | 15/26 | 5/40 |
| E-CORAL | EfficientNet-B0 | CORAL | 287/498 (57,6) | 0,693 | 243/245 | 2/51 | 15/136 | 1/26 | 26/40 |

- **Kaynak:** `sonuclar/cnn_498/metrics_external.csv`. İç test (EyePACS, 180 görüntü) için `metrics_internal.csv` ve `REPORT.md` dosyalarına bakın.
- **498 görüntülük testin sonraki kullanımı:** Bu testteki 66 görüntü, sonraki bir geliştirme denemesinde (`rfg_addata`) eğitime girdi. Bu durum yukarıdaki CNN sonuçlarını ve 940 görüntülük referans sonucunu etkilemiyor. Ancak 498 görüntülük test, o denemeden çıkan yeni adaylar için bağımsız test sayılmıyor.

## 4. EyePACS ek değerlendirmesi (1.000 görüntü)

**Kapsam:**
- Küme, Kaggle 2015 EyePACS test bölümünden alındı: her evreden 200 hasta, her hastadan tek görüntü.
- Hiçbir hasta, EyePACS eğitim bölümünde ya da proje listelerinde yer almıyor.
- Aynı referans model ve aynı sabit eşik kullanıldı.

**Neden "test" değil:**
- RETFound-Green'in ön eğitim verisindeki AIROGS görüntüleri, EyePACS tarama programından geliyor.
- AIROGS indirilmedi ve taranmadı; bu yüzden örtüşme dışlanamıyor.
- Bu nedenle sonuç bağımsız dış test olarak değil, **"EyePACS ek değerlendirmesi"** olarak sunuluyor.

**Sonuç:** 338/1.000 doğru, QWK 0,581.

| Evre | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Doğru / toplam | 118/200 | 98/200 | 44/200 | 16/200 | 62/200 |

Kaynak: `sonuclar/eyepacs_ek/OZET.md`, `sonuc.json`.

## 5. Proje hedefimiz ve mevcut durum

Kendi koyduğumuz proje hedefi, EyePACS ve APTOS'ta ayrı ayrı beş evrenin her birinde en az %80 recall. Referans modelin mevcut sonuçlarıyla:

| Evre | APTOS testi (940 görüntü) | ≥ %80 | EyePACS ek değerlendirmesi (1.000) | ≥ %80 |
|---|---|---|---|---|
| 0 | 430/489 (%87,9) | evet | 118/200 (%59,0) | hayır |
| 1 | 55/91 (%60,4) | hayır | 98/200 (%49,0) | hayır |
| 2 | 204/242 (%84,3) | evet | 44/200 (%22,0) | hayır |
| 3 | 19/45 (%42,2) | hayır | 16/200 (%8,0) | hayır |
| 4 | 32/73 (%43,8) | hayır | 62/200 (%31,0) | hayır |

Hedef yalnızca APTOS'ta evre 0 ve evre 2'de karşılanıyor. Sonraki geliştirme denemeleri `DEGERLENDIRME_KAYDI.md` dosyasında kayıtlı. Bunlar daha önce incelenmiş geliştirme kümelerinde ölçüldü ve test sonucu değildir.
