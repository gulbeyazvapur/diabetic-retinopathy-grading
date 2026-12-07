# EyePACS evre 0–1 hatası incelemesi (eğitimsiz)

7 Aralık 2026 · Betikler: `scripts/eyepacs_g01_analysis.py`, `scripts/eyepacs_g01_images.py`

**Kapsam:**
- Veri: EyePACS yeni doğrulama kümesi (427 görüntü; 138 evre 0, 61 evre 1).
- Eğitim ya da yeni çıkarım yapılmadı. Kayıtlı beş evre olasılıkları okundu. Bütün modeller aynı 392 px önbelleği ve en yüksek skor kuralını kullanıyor. Kural dosyalardan yeniden uygulandı ve kayıtlı tahminlerle birebir eşleşti.
- Açılmış 940 görüntülük APTOS testi ve DeepDRiD kullanılmadı. Referans ağırlıklarına dokunulmadı.

**Modeller:**
- RETFound-Green, APTOS ince ayarından önceki EyePACS ağırlıkları ("ince ayar öncesi")
- Mevcut APTOS referansı
- Üç karışık (aday) koşu: tohum 42, 43, 44
- Bağlam için üç kontrol koşusu da tablolarda var (istenmedi).

## 1. Evre 1 ve evre 0–1 ayrımı

AUC yalnızca gerçek evresi 0 ya da 1 olan 199 görüntüde hesaplandı. Skor: 1 − p(evre 0). Güven aralığı hasta bazlı bootstrap ile (2.000 tekrar, tohum 2026; 0 ya da 1 etiketli görüntüsü olan 123 hasta).

| Model | Evre 1 doğru / 61 | Evre 1 precision | Evre 0 yanlış alarm | AUC 0–1 [%95 GA] |
|---|---|---|---|---|
| İnce ayar öncesi | 1 | 0,17 (1/6) | 5/138 (%3,6) | **0,631** [0,544–0,714] |
| APTOS referans | 3 | 0,05 (3/60) | 16/138 (%11,6) | **0,514** [0,429–0,604] |
| Aday s42 | 0 | (evre 1 tahmini yok) | 9/138 (%6,5) | 0,619 [0,530–0,707] |
| Aday s43 | 0 | 0 (0/1) | 5/138 (%3,6) | 0,643 [0,553–0,733] |
| Aday s44 | 6 | 0,38 (6/16) | 4/138 (%2,9) | 0,656 [0,561–0,753] |
| *Kontrol s42 / s43 / s44* | *4 / 2 / 5* | *0,13 / 0,04 / 0,12* | *%11,6 / %5,8 / %11,6* | *0,495 / 0,517 / 0,481* |

İkinci skorla, p1 / (p0 + p1), sıralama aynı: 0,640 / 0,520 / 0,640 / 0,641 / 0,659.

**Eşleştirilmiş AUC farkı** (model eksi ince ayar öncesi; aynı bootstrap örnekleri):

| Model | Fark | %95 GA |
|---|---|---|
| APTOS referans | **−0,117** | −0,200 / −0,030 |
| Aday s42 / s43 / s44 | −0,012 / +0,013 / +0,025 | aralıklar 0'ı içeriyor |
| Kontrol s42 / s43 / s44 | −0,136 / −0,114 / −0,150 | aralıklar 0'ın altında |

## 2. Gerçek evre 1 görüntüleri hangi evrelere gitti (61 görüntü)

| Model | → 0 | → 1 | → 2 | → 3 | → 4 |
|---|---|---|---|---|---|
| İnce ayar öncesi | 58 | 1 | 2 | 0 | 0 |
| APTOS referans | 57 | 3 | 1 | 0 | 0 |
| Aday s42 | 59 | 0 | 2 | 0 | 0 |
| Aday s43 | 51 | 0 | 10 | 0 | 0 |
| Aday s44 | 51 | 6 | 4 | 0 | 0 |

Bütün modellerde evre 1 görüntülerinin %84–97'si evre 0'a gidiyor. Evre 3 ya da 4'e giden yok.

## 3. Keşifsel: evre 0 yanlış alarm oranı eşitlendiğinde

> **Keşifsel.** Eşik seçilmedi ve hiçbir karara girmedi. Her model ve her yanlış alarm düzeyi için, gerçek evre 0 görüntülerinin yalnızca o oranı skoru (1 − p0) aşacak şekilde bir kesme konup sayım yapıldı. "Yakalanan", gerçek evre 1'in "evre 0 değil" sayılması demektir; tam evre 1 tahmini değildir. Ayrıntı: `esit_yanlis_alarm_kesifsel.csv`.

| Evre 0 yanlış alarm → | %5 (6/138) | %10 (13) | %11,6 (16; referansın oranı) | %20 (27) | %30 (41) |
|---|---|---|---|---|---|
| İnce ayar öncesi | 6 | 14 | 16 | 20 | 31 |
| APTOS referans | 2 | 4 | 4 | 9 | 15 |
| Aday s42 | 1 | 11 | 14 | 25 | 28 |
| Aday s43 | 14 | 19 | 19 | 21 | 30 |
| Aday s44 | 9 | 22 | 23 | 26 | 29 |

Sayılar 61 gerçek evre 1 üzerinden.
- Referansın kendi yanlış alarm oranında (%11,6), ince ayar öncesi model 16, referans 4 evre 1 görüntüsünü "evre 0 değil" sayıyor.
- %30 yanlış alarmda bile en iyi model 61'in yarısını (31) geçemiyor.

## 4. Yorum

- **APTOS ince ayarı evre 0–1 ayrımını bozdu.** İnce ayar öncesi AUC 0,63, referans 0,51 (şans düzeyi); fark güven aralığıyla anlamlı. Kontrol koşuları da 0,48–0,52'de kalıyor: yalnızca APTOS ile devam etmek bu beceriyi geri getirmiyor.
- **Karışık eğitim ayrımı geri getirdi ama ileri taşımadı.** Aday koşular 0,62–0,66'da; ince ayar öncesine göre fark 0'dan ayırt edilemiyor.
- **Ayırma bütün modellerde zayıf.** En yüksek AUC 0,66. Eşitlenmiş yanlış alarm tablosu da bunu doğruluyor.
- **Evre 1'in düşük recall'u iki nedene bağlı:**
  1. Zayıf ayırma.
  2. En yüksek skor kuralında evre 1 olasılığının nadiren kazanması. İnce ayar öncesi model, 61 evre 1 görüntüsünden yalnızca 3'ünü evre 0 dışında bir evreye koyuyor.

## 5. Orijinal ve 392 px karşılaştırması (küçük örnek, keşifsel)

Ayırma bütün modellerde zayıf olduğu için bu karşılaştırma da yapıldı. Görseller `goruntu_karsilastirma/` klasöründe; yalnızca iç analiz içindir, sunum ve başvuru kopyalarına girmez.

**Örnek:**
- Tahminlere bakılmadan seçildi: tohum 2026 ile rastgele 6 gerçek evre 1 ve 2 gerçek evre 0 görüntüsü (`ornek.csv`).
- Her panelde iki bölge var: fundus merkezi ve merkezin %20 çap altı. Bölgeler önceden sabitlendi, lezyon aranarak seçilmedi.
- Orijinalden 512 × 512 piksel küçültmeden alındı ve 392 px sürümün aynı bölgesiyle yan yana kondu.

**Küçültme oranı** (bütün 199 evre 0–1 doğrulama görüntüsü, `kucultme_orani.csv`):
- Fundus çapı medyan 3.000 px; 392'ye küçültme oranı medyan **×7,7** (aralık ×4,7–×12,1).
- Evre 0 ve evre 1 arasında fark yok (medyan ×7,7 ve ×7,6). Küçültme oranı iki evreyi ayırt etmiyor.
- Orijinalde 512 px'lik bir bölge, 392 px sürümde 42–108 px'e düşüyor.

**Gözlem:**
- Damar kenarları ve ana dallar 392 px'te korunuyor.
- İnce kılcal dallar ve tek tek küçük noktalar orijinalde daha belirgin; 392 px'te yumuşuyor ya da birkaç piksele iniyor.
- Seçilen sabit bölgelerde kesin olarak mikroanevrizma olarak tanımlayabileceğim bir lezyon görmedim. Lezyonlar bu bölgelerin dışında olabilir.
- Yaklaşık hesap: 45° alanın yaklaşık 3.000 px'e yayıldığı varsayımıyla, 30–125 µm çaplı bir mikroanevrizma orijinalde kabaca 7–30 px, 392 px'te 1–4 px eder. Bu kaba bir tahmindir; kamera ve alan açısı görüntüden görüntüye değişir.

**Sınır:**
- Bu karşılaştırmadan etiketlerin doğruluğu hakkında sonuç çıkarılmaz.
- Lezyonu görmemiş olmam, lezyonun olmadığı anlamına gelmez. Örnek küçük, bölgeler sınırlı ve değerlendiren uzman değil.
- Karşılaştırma yalnızca şunu gösteriyor: 392 px'te en küçük lezyonlar birkaç piksele iniyor. Çözünürlüğün evre 1 ayrımını sınırlıyor olması mümkün, ama bu veriyle kanıtlanmış değil.

## 6. Önerilen sonraki eğitim tarifi (karar sizin, başlatılmadı)

İnce ayar öncesi model evre 0–1'i referanstan daha iyi ayırıyor. Bu beceriyi kaybetmemek için:

1. **Başlangıç:** APTOS referansı yerine **ince ayar öncesi RETFound-Green EyePACS ağırlıkları**.
2. **Veri:** Baştan iki kaynaklı batch; her batch'te 8 APTOS ve 8 EyePACS görüntüsü. APTOS eğitim kümesi ve EyePACS eğitim havuzu, öncekiyle aynı.
3. **Değişmeyenler:** 392 px, Focal γ = 2, aynı adım bütçesi, en yüksek skor kuralı. Böylece tek değişken başlangıç ağırlığı olur.
4. **Karşılaştırma:** Mevcut aday koşular (APTOS referansından başlayan karışık eğitim) kontrol olur. Tohumlar 42, 43, 44.
5. **Önceden kayıt** (eğitimden önce yazılır):
   - Seçim ölçütü aynı kalır: iki kaynağın evre başına ortalama recall'unun en düşüğü.
   - Ek koruma: EyePACS evre 0–1 AUC'si, başlangıç değeri olan 0,631'in altına inmemeli.
   - APTOS korumaları ve precision sınırı aynı kalır.

**Beklenti:** Bu tarif ayrımı ancak ince ayar öncesi düzeyde, AUC yaklaşık 0,63–0,66, tutabilir. Tek başına evre 1 için %80 recall'a yaklaştırması beklenmez. Bunun için ya daha ayırt edici bir girdi gerekir (daha yüksek çözünürlük) ya da daha güvenilir evre 1 etiketleri. Çözünürlük denemesi ayrı bir deney olarak sonraya bırakılmalı.

## Dosyalar

- `evre01_ozet.csv`: Bölüm 1 tablosu (kontroller dahil)
- `auc_farki_oncesine_gore.csv`: Eşleştirilmiş AUC farkları
- `gercek_evre1_dagilimi.csv`: Bölüm 2
- `esit_yanlis_alarm_kesifsel.csv`: Bölüm 3 (keşifsel)
- `meta.json`: Ayarlar
- `goruntu_karsilastirma/`:
  - `ornek.csv`, `kucultme_orani.csv`, `ozet.json`
  - 8 panel (yalnızca iç kullanım)
