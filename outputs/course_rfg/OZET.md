# Fundusta önceden eğitilmiş ağırlıklar: araştırma ve RETFound-Green pilotu (tohum 42)

6 Aralık 2026 · Betikler: `scripts/course_rfg.py`, `scripts/course_rfg_probe.py`

Yardımcı hedef deneyi mevcut sonuçlarla kapatıldı (`outputs/course_aux/OZET.md`).

## 1. Aday modeller ve veri çakışması

| Model | Ön eğitim verisi | EyePACS / APTOS kullanımı | 8 GB GPU | Değerlendirme | Sonuç |
|---|---|---|---|---|---|
| **FLAIR** (ResNet-50 + metin kodlayıcı) | 37–38 açık veri seti, yaklaşık 288 bin görüntü | **EyePACS ve APTOS ön eğitimde, etiketleriyle** (metin açıklaması olarak) | Uygun | Değerlendirme verimize etiketli sızıntı | **Elendi** |
| **RETFound-MEH** (ViT-L, 304M) | 904.170 görüntü: %90,2 Moorfields MEH-MIDAS, **%9,8 Kaggle EyePACS** | Kaggle EyePACS ön eğitimde (etiketsiz MAE). EyePACS değerlendirme görüntülerimiz büyük olasılıkla bu verinin içinde. | Ağır; küçük batch ve ek bellek önlemleri gerekir | Çakışma neredeyse kesin | **Elendi** |
| **RETFound-DINOv2** (ViT-L) | Moorfields/AlzEye kaynaklı 904 bin görüntü (ikincil kaynaklara göre) | Resmî model kartını doğrulayamadım | Ağır | Doğrulanamadı | Seçilmedi |
| **RETFound-Green** (ViT-S/14 reg4, 21,8M) | 75.000 açık görüntü: AIROGS alt kümesi (53.327) + DDR + ODIR | Kaggle EyePACS ve APTOS yok (repo kodu ve görüntü listesi). EyePACS veya APTOS ile ince ayar da yok. | **2,65 GiB** (392 px, batch 16) | **Kısmen denetlenebilir** (aşağıda) | **Seçildi** |

**RETFound-Green'deki çakışma riski:** AIROGS görüntüleri, bir diyabetik retinopati tarama programı için toplanmış EyePACS görüntüleri ("Rotterdam EyePACS AIROGS"). Kaggle 2015 EyePACS görüntüleri de aynı kuruluştan geliyor.

- **Ne biliniyor:** RETFound-Green'in kullandığı AIROGS görüntülerinin listesi yayımlanmış (`imgs_airogs_select.npy`, 53.327 dosya adı, `TRAINxxxxxx.jpg` biçiminde).
- **Ne doğrulanamadı:** AIROGS dosya adları Kaggle adlarıyla eşleşmiyor. Bu yüzden ortak görüntü olup olmadığı yalnızca görüntü benzerliğiyle (pHash ve NCC) denetlenebilir.
- **Denetimin bedeli:** AIROGS eğitim kümesinin indirilmesi gerekir (Zenodo, yaklaşık 55 GB). **Bu denetim yapılmadı.**
- **Sonuç:** EyePACS kümelerindeki sonuçlar bu çakışma açısından doğrulanmamıştır. APTOS için ön eğitimde çakışma beklenmiyor; DDR ve ODIR Çin'den, APTOS Hindistan'dan.

**Diğer notlar:**

- **Lisans:** RETFound-Green ağırlıkları yalnızca ticari olmayan araştırma lisansıyla kullanılabiliyor.
- **Ağırlık dosyası:** GitHub sürüm dosyası `retfoundgreen_statedict.pth`, SHA-256 `431de5db…`. Dosya güvenli modda yüklendi (`weights_only=True`); bütün anahtarlar eşleşti.
- **Görüntü listesi:** Yayımlanan `.npy` listeleri pickle biçiminde. Güvenlik nedeniyle yüklenmedi; dosya adları ham bayttan okundu.

## 2. Pilot: ResNet50 referansıyla aynı ayarlarda ince ayar

**Kurulum:** Ayarlar ResNet50 referansıyla aynı tutuldu: 3.500 görüntülük liste, Focal γ = 2, AdamW 1e-4 / 1e-2, plato, batch 16, erken durdurma, veri artırma ve eski 180 görüntülük doğrulamada MAE'ye göre ağırlık seçimi. Modelin gerektirdiği üç fark vardı:

- Girdi 392×392. Önbellek orijinallerden aynı protokolle tek adımda üretildi.
- Normalizasyon 0,5/0,5.
- Ortalama havuzlama + Linear(384, 5).

**Teknik not:** İlk denemede Windows disk belleği hatası (WinError 1455) nedeniyle veri yükleyici süreçleri başlamadı. Aynı ayarlarla tekrarlanan deneme sorunsuz tamamlandı.

**Sonuç: model öğrenemedi.** Eğitim kaybı 11 epoch'ta yalnızca 0,91'den 0,83'e indi; ResNet50'de bu düşüş 0,75'ten 0,06'ya. Doğrulamada QWK 0 civarında kaldı ve model çoğu epoch'ta her görüntüye evre 0 dedi.

Genişletilmiş doğrulama kümesi (val2; 251 evre 0, 78 evre 1, 51 evre 2–4) sonuçları:

| Model | Kural | AUC 1–0 | Evre 1 doğru (recall) | Yanlış alarm | Evre 2–4 → 0–1 | Macro-F1 |
|---|---|---|---|---|---|---|
| ResNet50 (referans) | En olası evre | 0,663 | 7 (0,090) | %6,0 | 10 / 51 | 0,470 |
| ResNet50 (referans) | Eşik (val2 %10) | 0,663 | 12 (0,154) | %10,0 | 10 / 51 | 0,480 |
| RETFound-Green | En olası evre | 0,530 | 0 (0) | %0 | **51 / 51** | 0,159 |
| RETFound-Green | Eşik (val2 %10) | 0,530 | 13 (0,167) | %10,0 | **51 / 51** | 0,197 |

Daha önce açılmış kümelerde (keşifsel) tablo aynı. RETFound-Green bütün evre 2–4 görüntülerini 0–1'e indiriyor; macro-F1 0,15–0,16 (`results.csv`).

Bu sonuç ince ayar sürecinin başarısız olduğunu gösteriyor; modelin önceden eğitilmiş özelliklerinin kalitesi hakkında bilgi vermiyor.

## 3. Tanı: dondurulmuş özellikler üzerinde doğrusal sınıflandırıcı

Ağın ağırlıkları değiştirilmedi; yalnızca üstüne doğrusal bir sınıflandırıcı (lojistik regresyon) eğitildi. Bu bir ince ayar değil. Eğitim 3.500 görüntüyle yapıldı, değerlendirme val2'de (`linear_probe_diagnostic.json`).

| Dondurulmuş özellikler | Macro-F1 | QWK | AUC 1–0 | Evre ≥2 AUC |
|---|---|---|---|---|
| ImageNet ResNet50 | 0,316 | 0,256 | 0,514 | 0,775 |
| **RETFound-Green** | **0,440** | **0,537** | **0,611** | **0,874** |

RETFound-Green'in özellikleri, ImageNet ResNet50 özelliklerinden belirgin biçimde daha bilgilendirici. Bu nedenle pilotun başarısızlığının en olası nedeni ince ayar ayarları: ViT için yüksek öğrenme oranı (1e-4) ve ısınma (warmup) olmaması. Bu bir çıkarımdır; ayrıca test edilmedi.

Karşılaştırma için: ince ayarlı ResNet50'nin val2'deki AUC 1–0 değeri 0,663. Dondurulmuş RETFound-Green özellikleri tek başına bunun altında (0,611).

## 4. Sonraki adım için karar gereken konular

1. **ViT'e uygun ince ayar:** Tek değişiklik optimizer ayarı olur; örneğin omurga için öğrenme oranı 1e-5, sınıflandırıcı başlık için 1e-4 ve 1 epoch ısınma. Bu, "aynı ayarlar" koşulundan sapma demek. Eğitimden önce kaydedilmeli.
2. **AIROGS çakışma denetimi:** RETFound-Green sonuçlarını EyePACS'te nihai olarak değerlendirmeden önce yapılmalı. Yaklaşık 55 GB indirme gerektiriyor. Diskte yer var (yaklaşık 92 GB boş).

## Kaynaklar

- RETFound (Nature, 2023): https://www.nature.com/articles/s41586-023-06555-x
- RETFound-Green (arXiv 2405.00117): https://arxiv.org/abs/2405.00117
- RETFound-Green kod ve ağırlıklar: https://github.com/justinengelmann/RETFound_Green
- FLAIR (arXiv 2308.07898): https://arxiv.org/abs/2308.07898
- FLAIR README: https://raw.githubusercontent.com/jusiro/FLAIR/main/README.md
- AIROGS challenge (arXiv 2302.01738): https://arxiv.org/pdf/2302.01738
- AIROGS eğitim kümesi (Zenodo): https://zenodo.org/records/5793241
- RETFound ağırlıkları (Hugging Face): https://huggingface.co/YukunZhou/RETFound_mae_meh, https://huggingface.co/bitfount/RETFound_MAE
