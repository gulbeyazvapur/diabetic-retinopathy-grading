# Bölge pilotu: tam görüntü ve yüksek çözünürlüklü bölgeler

7 Aralık 2026 · Durum: **plan; eğitim başlamadı** · Veri listeleri: `veri_plani.csv` (SHA `6257442e…`), `kilitli_test.csv` (SHA `d45274ea…`), özet `split_summary.json`

## 0. Sabitler ve kapalı kümeler

**Referans model donduruldu:** `bf4829fa…` (APTOS ince ayarlı RETFound-Green). Ağırlıkları değişmez; yalnızca tahmin için kullanılır.

**Eşik taramaları kapatıldı:**
- Bu pilotta hiçbir yerde eşik taranmaz.
- Karar en yüksek skor kuralıyla verilir.
- Tek ayar, eğitimden önce yazılan sabit bir öncül düzeltmesidir (§3.3). Bu düzeltme veriden aranmaz.

**Kapalı kümeler:**
- DeepDRiD (indirilmedi)
- 940 görüntülük APTOS testi
- Bu planın kilitli test kümesi (§1.3): pilot boyunca açılmaz.

**EyePACS SAKLI yarısı:** Bugün sonucu görüldü; bu yüzden bağımsız test olarak kullanılmaz. Yalnızca doğrulamada kullanılır.

## 1. Veri planı (hasta bazında)

### 1.1 Eğitim

| Alt küme | Görüntü (evre 0 / 1 / 2 / 3 / 4) | Hasta |
|---|---|---|
| EyePACS yeni eğitim havuzu, kilitli test çıkarıldıktan sonra | 2.817 / 488 / 2.877 / 273 / 193 | 3.468 |
| EyePACS disk AYAR yarısı | 610 / 497 / 231 / 67 / 63 | 734 |
| APTOS eğitim | 550 / 103 / 273 / 50 / 82 | 1.058 |

### 1.2 Doğrulama (checkpoint seçimi ve pilot kabulü)

| Alt küme | Görüntü (evre 0 / 1 / 2 / 3 / 4) | Hasta |
|---|---|---|
| EyePACS disk SAKLI yarısı | 606 / 502 / 231 / 72 / 61 | 736 |
| EyePACS yeni doğrulama | 138 / 61 / 96 / 65 / 67 | 229 |
| APTOS doğrulama | 183 / 34 / 91 / 17 / 27 | 352 |

- EyePACS doğrulamasının iki alt kümesi birlikte değerlendirilir: 1.899 görüntü, 563 gerçek evre 1.
- Bu kümelerde referansın sonucu:
  - EyePACS evre 1: 47/563 (SAKLI 44/502, yeni doğrulama 3/61).
  - APTOS: evre 1 21/34 (precision 0,84), evre 0 183/183, evre 2 81/91.

### 1.3 Kilitli test (bu deney çizgisinin bağımsız testi)

**Tanım:** EyePACS yeni eğitim havuzundan hasta bazında %20 ayrıldı; hastanın en yüksek evresine göre tabakalı, tohum 2037.
- 1.662 görüntü, 868 hasta.
- Evre 0 / 1 / 2 / 3 / 4 = 709 / 112 / 728 / 69 / 44.

**Kullanım kuralları:**
- Pilot boyunca bu görüntüler ön işlenmez ve tahmin alınmaz.
- Yalnızca kabul edilen aday için tek bir açılışla değerlendirilir. Açılış için ayrıca onayınız istenir.

**Neden bağımsız:**
- Bu hastalar referans modelin, ince ayar öncesi modelin ve bu pilotta kullanılacak donmuş omurganın eğitiminde ve seçiminde hiç kullanılmadı.
- Daha önceki iki koşul ailesi (karışık eğitim ve 512 pilotu) bu hastalarla eğitilmişti. Ancak o modeller bu pilotta kullanılmıyor.

**Açık soru:** RETFound-Green ön eğitimi ile EyePACS arasındaki olası örtüşme bu kümede de çözülmüş değil.

### 1.4 Hasta ayrıklığı

Eğitim, doğrulama ve kilitli test hasta bazında birbirinden ayrık; `scripts/region_plan.py` bunu `assert` ile doğruluyor. APTOS bölmesi önceki deneylerdekiyle aynı.

## 2. İki koşul

Çerçeve, sinyalin nereden geldiğini ayırmak için seçildi. Pilot, referansın üstüne eklenen küçük bir **evre 0/1 modülü** eğitir. Omurga **donmuş**tur, böylece iki koşul arasındaki tek fark girdi olur.

**Ortak omurga:** İnce ayar öncesi RETFound-Green EyePACS ağırlıkları (`6db1a159…`), donmuş.
- Bu omurga bölge ölçeğinde eğitilmedi. Bu bir sınırlılık: karolarda lezyonlar, omurganın eğitimde gördüğünden yaklaşık 4 kat büyük görünür.
- Pilot olumlu çıkarsa karo kodlayıcının ince ayarı ayrı bir deney olur.

| | Kontrol | Aday |
|---|---|---|
| Girdi | Tam fundus, 392 px (mevcut ön işleme) | Aynı tam fundus + orijinalden alınan karolar |
| Gösterim | Tam görüntü gömmesi (384 boyut) | Tam görüntü gömmesi + karo gömmelerinin dikkatli havuzlaması (gated attention, Ilse ve ark. 2018) |
| Başlık | MLP: 384 → 509 → 3 (genişlik, adayın toplam parametre sayısına eşitlemek için seçildi) | Dikkat (V, U: 384 → 128; w: 128 → 1) + MLP: 768 → 128 → 3 |
| Eğitilebilir parametre | 197.495 | 197.508 (dikkat 98.689 + MLP 98.819) |
| Çıktı sınıfları | {evre 0, evre 1, evre ≥ 2} | aynı |

### 2.1 Bölge seçim kuralı (bütün evrelerde aynı)

Kural, etikete ve model çıktısına bakmaz; bütün görüntülere aynen uygulanır.

1. Orijinal dosya tam çözünürlükte açılır. Mevcut kural uygulanır: siyah kenar kırpma, kare dolgu.
2. Görüntü, fundus çapı **1.568 px** (4 × 392) olacak şekilde INTER_AREA ile ölçeklenir.
   - EyePACS'ta küçültme yaklaşık ×1,9 (392'ye küçültmede ×7,7).
   - Çapı 1.568'den küçük görüntüler büyütülür. Bunların sayısı kaynak başına raporlanır.
3. 4 × 4'lük sabit ızgarada örtüşmeyen 392 × 392 karolar alınır.
4. Fundus maskesinin (gri > 10) en az %50'sini içeren karolar tutulur. Beklenen sayı görüntü başına yaklaşık 12. Sayılar raporlanır.
5. **Lezyon aranmaz,** model ile karo seçilmez, rastgele karo kullanılmaz.

### 2.2 Etiket kullanımı

- Görüntünün evre etiketi yalnızca görüntü düzeyindeki çıktıya verilir.
- **Karolara ayrı etiket verilmez:** Evre 1 bir görüntünün karolarının çoğu normal görünür.
- Karolar dikkatli havuzlama ile tek bir görüntü gösterimine indirgenir (çoklu örnek öğrenmesi). Kayıp yalnızca görüntü düzeyinde hesaplanır.

## 3. Eğitim ve karar kuralı (iki koşulda aynı)

### 3.1 Gömmeler ve eğitim

- **Gömmeler:** Donmuş omurgayla bir kez hesaplanıp saklanır. Her görüntü için orijinali ve yatay çevrilmişi alınır. Eğitimde her dönemde ikisinden biri rastgele seçilir.
- **Eğitim:** Çapraz entropi; AdamW, lr 1e-3, wd 1e-2; batch 64; 30 dönem; her dönemde doğrulama; tohum 42 (pilot).
- **Örnekleme:** EyePACS ve APTOS eğitim görüntüleri birlikte, doğal sıklıklarıyla. Sınıf ağırlığı yok.

### 3.2 Sistem kararı (basamaklı)

1. Referans evre 2–4 dediyse bu tahmin aynen kalır.
2. Referans evre 0 ya da 1 dediyse, modülün en yüksek skorlu sınıfına bakılır:
   - modül "0" → evre 0
   - modül "1" → evre 1
   - modül "≥ 2" → referansın 0/1 tahmini aynen kalır.

### 3.3 Öncül düzeltmesi (sabit, taranmaz)

Modül logitlerine log(π_doğal / π_eğitim) eklenir.
- π_doğal: EyePACS trainLabels.csv dosyasındaki 35.126 görüntünün sınıf oranları. Evre 0: 0,735; evre 1: 0,070; evre ≥ 2: 0,196.
- π_eğitim: Birleşik eğitim kümesinin sınıf oranları.
- Aynı düzeltme APTOS'a da uygulanır, çünkü kural iki kaynakta ortak. Bu düzeltme APTOS'ta evre 1 kararlarını daha temkinli yapar.

### 3.4 Checkpoint seçimi (her koşu için)

**Uygun dönem:** Aşağıdaki kısıtların hepsini sağlayan dönem:
- EyePACS doğrulamasında evre 1 precision'ı, doğal orana ağırlıklı, **≥ 0,30**.
- APTOS evre 0 ≥ 181/183.
- APTOS evre 2 ≥ 76/91.
- APTOS evre 1 precision'ı ≥ 0,74.
- EyePACS evre 0 doğru oranı ≥ referansın oranı − 6/138.

**Seçim:** Uygun dönemler içinde EyePACS doğrulamasındaki evre 1 recall'u en yüksek olan seçilir. Eşitlikte önce precision'ı yüksek olan, sonra erken dönem.

**Uygun dönem yoksa** koşu "başarısız" sayılır.

**Doğal orana ağırlıklı precision:** EyePACS doğrulamasında her görüntü, evresinin doğal oranının doğrulamadaki oranına bölünmesiyle ağırlıklandırılır. Ham precision da raporlanır.

## 4. Kabul ölçütleri (denemeden önce)

Öncelik sırası:
1. EyePACS evre 1 recall'unun, doğal dağılıma göre en az 0,30 precision ile artması.
2. APTOS koruma sınırlarının sağlanması.

### 4.1 Pilot (tohum 42)

Aday için **hepsi** sağlanmalı:

| # | Şart |
|---|---|
| P1 | Adayın uygun bir dönemi var (§3.4 kısıtları; APTOS sınırları dahil) |
| P2 | EyePACS evre 1 recall'u (aday) ≥ referansınki + 0,05. Referans 47/563 = 0,0835; 0,1335 × 563 = 75,2, yani aday **en az 76/563**. (Düzeltildi: önceki sürümde 75 yazıyordu; eğitimden önce düzeltildi.) |
| P3 | EyePACS evre 1 recall'u (aday) − (kontrol) ≥ +0,05. Kontrolün uygun dönemi yoksa kontrol olarak referans alınır. |
| P4 | P3 farkının hasta bazında eşleştirilmiş bootstrap güven aralığının (%95, 2.000 tekrar, tohum 2026) alt sınırı > 0 |

- Hepsi sağlanırsa tohum 43 ve 44 iki koşulda da koşulur. Biri bile sağlanmazsa durulur ve raporlanır.
- P2–P4 için +0,05 bir öncelik tercihidir: 563 evre 1 içinde yaklaşık 28 ek görüntü. Daha küçük kazanımlar, önceki deneylerde gözlenen koşu içi gürültü düzeyinde kalıyor.

### 4.2 Üç tohum (aday kaydı için)

- Her tohumda P1 sağlanır ve aday − kontrol > 0 olur.
- Üç tohum ortalamasında aday − kontrol ≥ +0,05.
- Üç tohum ortalamasında bütün korumalar sağlanır.
- **Sonuç:** Aday kaydedilir; referans değişmez.
- **Sonraki adım:** Kilitli test, onayınızla tek kez açılır. Orada da aynı kısıtlar ve doğal orana ağırlıklı precision raporlanır.

### 4.3 Her koşuda raporlanacaklar

- **Evre 1:** Her kaynak için ayrı: doğru/toplam, recall, ham precision ve doğal precision.
- **Hata sayıları:** Evre 0 → 1 ve gerçek evre 2–4 → 1.
- **Korumalar:** APTOS evre 0, 2 ve 1 durumu ile EyePACS evre 0 durumu.
- **Evre 2–4:** Doğru sayıları. Tasarım gereği değişmez, değişmediği doğrulanır.
- **Karo sayıları:** Kaynak başına; büyütülen görüntü sayısı.
- **Dikkat ağırlıkları:** Dikkatin karolara dağılımı, yalnızca betimleyici olarak. Lezyon yeri iddiası yapılmaz.

## 5. Güvenilir lezyon anotasyonları

Projede yok: EyePACS ve APTOS etiketleri yalnızca görüntü düzeyinde. Kullanılabilecek açık kaynaklar (indirilmedi; lisans ve erişim koşulları ayrıca doğrulanmalı):

| Veri seti | İçerik | Not |
|---|---|---|
| IDRiD, Segmentation | 81 görüntü; mikroanevrizma, kanama, sert eksuda, yumuşak eksuda için piksel maskeleri | CC BY 4.0 olarak yayımlandı; küçük |
| DDR, lezyon alt kümesi | 757 görüntü; aynı dört lezyon için maske ve kutu | Daha büyük; kamera çeşitliliği yüksek |
| e-ophtha MA | 148 görüntü; mikroanevrizma | Evre 1 ile en doğrudan ilişkili |
| FGADR | 1.842 görüntü; piksel maskeleri | Erişim başvuru gerektiriyor |

**Bölge denetimi için kullanım (öneri, bu pilotta yok):**

1. **Karo düzeyi yardımcı hedef:** Aynı karo kuralı (§2.1) bu görüntülere uygulanır. Bir karonun etiketi, maskesinde mikroanevrizma ya da kanama pikseli olup olmadığına göre "lezyon var/yok" olur. Bu etiket görüntünün DR evresinden değil, doğrudan maskeden gelir.
   - Karo gömmelerine küçük bir yardımcı başlık eklenir. Toplam kayba ağırlığı önceden sabitlenen bir yardımcı terim olarak girer.
   - Bu terim yalnızca anotasyonlu görüntülerde hesaplanır. EyePACS ve APTOS karoları yine etiketsiz kalır.
2. **Yer doğrulaması (yalnızca değerlendirme):** Anotasyonlu görüntülerde, dikkatin en yüksek olduğu k karonun lezyon içerme oranı (pointing-game türü bir ölçü) raporlanır. Bu, modelin doğru bölgelere bakıp bakmadığını gösterir; seçim için kullanılmaz.
3. **Önkoşullar:**
   - Lisans kontrolü.
   - Projenin kopya kuralıyla bütün açılmış verilere ve DeepDRiD etiket listesine karşı tarama.
   - Bu kaynakların evre etiketleri eğitimde kullanılmaz; yalnızca maskeler kullanılır.
   - Kamera ve çözünürlük farkı nedeniyle karo ölçeği yeniden doğrulanır.

## 6. Sınırlılıklar

- **Donmuş omurga:** Lezyonların karo ölçeğinde görünmesi bir avantaj olabilir. Ama omurga bu ölçekte eğitilmediği için kazanç sınırlı olabilir. Olumsuz sonuç "bölge bilgisi işe yaramaz" anlamına gelmez; yalnızca bu kurulumda görülmediği anlamına gelir.
- **Seçim ve kabul aynı kümede:** Doğrulama hem seçimde hem kabulde kullanılıyor. Bu yüzden kazanım ancak kilitli testte doğrulanırsa geçerli sayılır.
- **Kaynak farkı:** Doğal öncül EyePACS'tan alındı. APTOS'ta farklı bir dağılım var; ortak kural APTOS'ta temkinli davranır.
- **Etiket güvenilirliği:** EyePACS evre 1 etiketlerinin güvenilirliği bilinmiyor. Kilitli test de aynı etiket kaynağından geliyor.
- **Süre tahmini:** Gömme hesabı yaklaşık 11.400 görüntü × yaklaşık 13 görüntü parçası × 2 (çevirme), yani 25–40 dakika. Eğitim her koşu için birkaç dakika.

## Değişiklik 1 (7 Aralık 2026, eğitimden önce; hiçbir sonuç görülmeden)

Gömme hesabında bir görüntüde, fundusun en az %50'sini içeren hiç karo çıkmadı; plan bu durumu tanımlamıyordu. Kural tamamlandı: Eşiği geçen karo yoksa, fundus oranı en yüksek tek karo alınır. Kural bütün evrelerde aynı. Etkilenen görüntüler evre, kaynak ve rol bilgisiyle `embed_report.json` ve `karo_sayilari.csv` dosyalarında raporlanır.
