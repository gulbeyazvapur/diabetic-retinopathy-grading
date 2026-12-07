# İki kaynaklı devam eğitimi: mevcut referans model korundu

6 Aralık 2026 · Betik: `scripts/course_mix.py` · Kayıt: `PREREGISTRATION.json` (eğitimden önce)

## Kurulum

**Başlangıç:** Mevcut APTOS ince ayarlı referans modelden "eğitime devam" edildi (SHA-256 `bf4829fa…`). Referans dosyalarına dokunulmadı; özetleri her adımda doğrulandı.

**Koşullar:**

| Koşul | Her batch'in içeriği (16 görüntü) |
|---|---|
| Kontrol | 16 APTOS eğitim görüntüsü |
| Aday | 8 APTOS + 8 EyePACS eğitim havuzu görüntüsü |

- Adayda iki kaynağın payı sabit (%50 / %50).
- Her kaynak kendi içinde tohumlu karıştırılır ve tekrar seçilmeden kullanılır; tükenince yeniden karıştırılır.
- EyePACS sınıf oranları havuzdaki doğal oranlar; sınıf ağırlığı yok.

**İki koşulda aynı tutulanlar:**

- 670 optimizer adımı, 67 adımlık ısınma; her 67 adımda değerlendirme (10 değerlendirme).
- 392 px giriş, Focal γ = 2 (sınıf ağırlıksız, referansla aynı).
- AdamW: omurga 1e-5, başlık 1e-4.
- Plato ve erken durdurma yok (eşit bütçe için).
- Batch 16, AMP, en yüksek skor kuralı.

**Tohumlar:** 42, 43, 44.

- Kontrol tohum 43 ilk denemede Windows sanal bellek hatasıyla (WinError 1455) düştü. Aynı ayarlarla yeniden çalıştırıldı; başarısız koşunun günlüğü saklandı.

**Seçim ölçütü:**

1. Her evre için APTOS doğrulamadaki (352) ve EyePACS yeni doğrulamadaki (427) recall'un ortalaması alınır.
2. Beş evrenin en düşüğü ölçüt değeridir.
3. Her koşuda bu değerin en yüksek olduğu değerlendirme seçilir.

**Kabul eşiği:** Dört referans koşusundan, eğitimden önce yeniden hesaplandı. Ölçüt değerleri 0,333 / 0,340 / 0,328 / 0,250; ortalama 0,313 ± 0,042. Eşik = ortalama + 2 std = **0,397**.

## Karar: mevcut referans model korunur

| Şart (hepsi gerekli) | Sonuç |
|---|---|
| Aday 3 tohum ortalama ölçüt ≥ 0,397 | **Hayır**: 0,320 |
| Her tohumda aday > aynı tohumun kontrolü ve > referans (0,333) | **Hayır**: tohum 42 ve 43'te 0,279 < 0,333 |
| APTOS evre 0 ≥ 181/183 | Evet: 182,0 |
| **APTOS evre 2 ≥ 76/91** | **Hayır**: 69,3 |
| EyePACS evre 0 ≥ 116/138 | Evet: 132,0 |
| EyePACS evre 2 ≥ 13/96 | Evet: 50,3 |
| Her evrede precision ≥ referans − 0,10 | **Hayır**: APTOS evre 1'de 0,655 (sınır 0,740) |

| Ölçüt (en düşük evre ortalaması) | Tohum 42 | Tohum 43 | Tohum 44 | Ortalama |
|---|---|---|---|---|
| Kontrol | 0,253 | 0,320 | 0,276 | 0,283 |
| Aday | 0,279 | 0,279 | 0,402 | 0,320 |
| Referans | | | | 0,333 |

## İstenen evreler: doğru / toplam, recall, precision (seçilen adım)

### EyePACS evre 1 ve 2

| | Referans | Kontrol 42 / 43 / 44 | Aday 42 / 43 / 44 |
|---|---|---|---|
| **EyePACS evre 1 (/61)** | 3 (0,049; p 0,05) | 4 / 2 / 5 (0,066 / 0,033 / 0,082; p 0,13 / 0,04 / 0,12) | **0 / 0 / 6** (0 / 0 / 0,098; p 0 / 0 / 0,38) |
| **EyePACS evre 2 (/96)** | 17 (0,177; p 0,22) | 31 / 18 / 21 (0,32 / 0,19 / 0,22; p ≈0,29–0,30) | **49 / 59 / 43** (0,51 / 0,61 / 0,45; p 0,42 / 0,42 / 0,42) |

### Evre 3 ve 4, iki kaynakta

| | Referans | Kontrol 42 / 43 / 44 | Aday 42 / 43 / 44 |
|---|---|---|---|
| APTOS evre 3 (/17) | 11 (0,65; p 0,44) | 11 / 8 / 6 (p 0,39 / 0,57 / 0,40) | 9 / 9 / 9 (0,53; p 0,28 / 0,50 / 0,41) |
| APTOS evre 4 (/27) | 13 (0,48; p 0,81) | 12 / 18 / 18 (p 0,71 / 0,67 / 0,69) | 18 / 14 / 17 (p 0,75 / 0,78 / 0,81) |
| **EyePACS evre 3 (/65)** | 12 (0,18; p 0,60) | 11 / 11 / 13 (p 0,58 / 0,85 / 0,62) | **24 / 22 / 21** (0,37 / 0,34 / 0,32; p 0,73 / 0,67 / 0,66) |
| EyePACS evre 4 (/67) | 27 (0,40; p 0,87) | 31 / 36 / 34 (p 0,84 / 0,72 / 0,79) | 33 / 29 / 37 (p 0,87 / 0,91 / 0,86) |

### Üç tohum ortalaması: doğru sayısı

| | APTOS evre 0 / 1 / 2 / 3 / 4 | EyePACS evre 0 / 1 / 2 / 3 / 4 |
|---|---|---|
| Referans | 183 / 21 / 81 / 11 / 13 | 122 / 3 / 17 / 12 / 27 |
| Kontrol | 183,0 / 18,3 / 78,3 / 8,3 / 16,0 | 124,7 / 3,7 / 23,3 / 11,7 / 33,7 |
| Aday | 182,0 / 20,7 / **69,3** / 9,0 / 16,3 | 132,0 / **2,0** / **50,3** / **22,3** / 33,0 |

Bütün koşular ve evreler `results_by_run.csv` dosyasında; her değerlendirmenin karışıklık matrisleri `runs/*/history.json` dosyalarında.

## Yorum

- **EyePACS verisi bazı evrelerde açıkça yardımcı oldu.** Kontrole göre EyePACS evre 2 doğruları 23'ten 50'ye, EyePACS evre 3 doğruları 12'den 22'ye çıktı (üç tohumun her birinde). Precision da arttı: EyePACS evre 2'de 0,30'dan 0,42'ye.
- **Darboğaz EyePACS evre 1.** Aday, EyePACS evre 1 görüntülerinin neredeyse hiçbirini bulamıyor; iki tohumda 0/61. Bu evreler çoğunlukla evre 0'a gidiyor. Seçim ölçütü bu yüzden düşük kalıyor. Kontrolde de durum aynı (2–5/61). Bu sorun yalnızca kaynak karışımıyla çözülmüyor.
- **Bedel APTOS'ta.** APTOS evre 2 doğruları ortalamada 78'den 69'a düştü (koruma sınırı 76). APTOS evre 1 precision'ı da 0,80'den 0,66'ya indi.
- **Ölçüt çok oynak.** Aynı koşu içinde ardışık değerlendirmelerde en düşük evre ortalaması 0,00 ile 0,40 arasında değişiyor. Tohum 44'ün 0,402 değeri tek bir değerlendirmede (son adım) görüldü. Ölçüt evre 1 recall'una bağlı; EyePACS evre 1'de birkaç görüntü değişince ölçüt çok oynuyor. Seçim kısmen bu gürültüye dayanıyor.

## Sonraki adım için not (karar sizin)

En düşük evre EyePACS evre 1. Kaçırılan görüntülerin çoğu evre 0'a gidiyor. Evre 1, yalnızca mikroanevrizmalarla tanımlanıyor. Bu yüzden bir sonraki deneyi seçmeden önce iki soru keşifsel olarak incelenebilir; ikisi de doğrulama kümesinde yapılır ve eğitim gerektirmez:

1. **Çözünürlük:** 392 px'te bu küçük lezyonlar görünür mü?
2. **Etiket gürültüsü:** EyePACS evre 1 etiketlerinin güvenilirliği nedir?
