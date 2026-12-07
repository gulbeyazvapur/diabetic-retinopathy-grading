# Plan: her evrede en az %80 recall

6 Aralık 2026 · Durum: **plan**. Bu aşamada eğitim ya da indirme yok.

## 1. Güncellenen ana hedef

**Hedef:** Beş evrenin (0–4) **her birinde recall ≥ %80**.

**Nasıl ölçülecek:**

- **Test kümesi:** Daha önce hiç kullanılmamış bir test. Mümkünse hasta bazında ayrılmış olacak.
- **Raporlanacaklar:** Her evre için doğru/toplam, recall, %95 güven aralığı (Wilson) ve precision.

**Başarı tanımı:**

- **Birincil:** Her evrede gözlenen recall ≥ 0,80.
- **Güçlü kanıt:** Ek olarak her evrede güven aralığının alt sınırı ≥ 0,80.

İki tanım da önceden kaydedilecek.

**Precision zorunlu.** Bir evreyi daha sık tahmin etmek, o evrenin recall'unu yükseltirken yanlış alarm üretir. Precision bu yanlış alarmları görünür kılar.

**Referans model:** APTOS'a ince ayarlı RETFound-Green, tohum 42 (`outputs/course_aptos_ft/runs/aptosft_s42/runs/R-FL/best.pt`, SHA-256 `bf4829fa…`). Doğrulamada genel doğruluğu %87,8. Bu model değiştirilmeyecek.

## 2. Bugünkü durum (referans, en yüksek skor kuralı)

Kaynak: `per_grade_recall_precision.csv`, `confusions.json`. Güven aralıkları Wilson %95.

**Açılmış 940 görüntülük APTOS testi.** Bu küme yalnızca hata analizi için kullanıldı.

| Evre | Doğru / toplam | Recall [%95 GA] | Tahmin sayısı | Precision [%95 GA] | Hedefe uzaklık |
|---|---|---|---|---|---|
| 0 | 476/489 | 0,973 [0,955; 0,984] | 479 | 0,994 [0,982; 0,998] | hedefte |
| 1 | 54/91 | 0,593 [0,491; 0,689] | 87 | 0,621 [0,516; 0,715] | −21 puan |
| 2 | 204/242 | 0,843 [0,792; 0,883] | 279 | 0,731 [0,676; 0,780] | hedefte (alt sınır değil) |
| 3 | 19/45 | **0,422** [0,290; 0,567] | 52 | **0,365** [0,248; 0,501] | −38 puan |
| 4 | 32/73 | **0,438** [0,330; 0,552] | 43 | 0,744 [0,598; 0,851] | −36 puan |

**Doğrulama (352 görüntü).** Ağırlık seçimi bu kümede yapıldı, bu yüzden değerler iyimser.

| Evre | Recall | Precision |
|---|---|---|
| 0 | 183/183 (1,000) | 0,995 |
| 1 | 21/34 (0,618) | 0,840 |
| 2 | 81/91 (0,890) | 0,794 |
| 3 | 11/17 (0,647) | 0,440 |
| 4 | 13/27 (0,481) | 0,812 |

**Açık değerlendirme:**

- Evre 0 ve 2 hedefte ya da hedefe yakın.
- Evre 1, 3 ve 4 hedefin 20–40 puan altında.
- Evre 3'ün hem recall'u hem precision'ı düşük. Model evre 3'ü az ayırt ediyor; yalnızca az tahmin ettiği için kaçırmıyor.

**Hedefin zorluğu:**

- Beş evrenin hepsinde %80 recall, yayımlanmış beş sınıflı DR çalışmalarında da zor bir hedef.
- Etiket gürültüsü bir tavan oluşturur. Yeni APTOS görüntülerinde etiketleri çelişen kopyalar vardı: 49 görüntü bu yüzden çıkarıldı.

Bu nedenle plan, hedefe ulaşılamazsa da yorumlanabilir sonuç verecek şekilde kuruldu (bkz. §7).

## 3. Öncelikli sınıf çiftleri (940 test, karışıklık matrisi)

```
gerçek\tahmin   0    1    2    3    4
0             476   12    1    0    0
1               2   54   30    1    4
2               0   20  204   16    2
3               0    0   21   19    5
4               1    1   23   16   32
```

| Öncelik | Çift | Hata sayısı | Neden önemli |
|---|---|---|---|
| **1** | **Evre 4 → 2** ve **evre 4 → 3** | 23 + 16 = 39 | Evre 4 recall'unu tek başına %44'te tutuyor. Klinik olarak en riskli düşük tahmin; evre 4 → 2, iki evre birden düşük tahmin. |
| **2** | **Evre 1 ↔ 2** | 1→2: 30 · 2→1: 20 | Evre 1'in kayıplarının %81'i evre 2'ye gidiyor. Ters yön, evre 2'nin başarısını ve evre 1'in precision'ını aşındırıyor. |
| **3** | **Evre 3 → 2** | 21 | Evre 3 recall'unu düşüren ana hata. |
| **4** | **Evre 3 ↔ 4** | 3→4: 5 · 4→3: 16 | Ağırlıklı örnekleme denemesi bu sınırın kolayca kaydığını gösterdi: evre 3 ile 4 birbirinin pahasına iyileşiyor. |
| — | Evre 0 → 1 | 12 | Küçük; korunmalı. |

**Doğrulamanın gösterdiği:** Aynı tarifle yapılan tekrarlar arasında evre 3 ve 4 doğruları 4–6 görüntü oynuyor (ağırlıklı örnekleme ve EMA denemeleri). Doğrulamada evre 3 için 17, evre 4 için 27 görüntü var. Bu kadar az görüntüyle bu sınıflar güvenilir biçimde seçilemiyor.

**Bu yüzden ilk iş eğitim değil, veri:** Hem eğitim hem doğrulama için daha fazla evre 1, 3 ve 4 görüntüsü gerekiyor.

## 4. Eklenebilecek yeni etiketli veri

### 4a. Hemen kullanılabilir, indirme gerektirmez: EyePACS'in kullanılmamış hastaları

Diskte EyePACS'in eğitim arşivinin tamamı var (`train.zip.001–005`, 35.126 görüntü). Şu ana kadar yalnızca 3.500 hastanın 7.000 görüntüsü açıldı. Hiç açılmamış hastalarda kalanlar:

| | Evre 0 | **Evre 1** | Evre 2 | **Evre 3** | **Evre 4** | Toplam |
|---|---|---|---|---|---|---|
| Görüntü | 22.772 | **704** | 3.907 | **429** | **314** | 28.126 |
| Bu evrede en az bir gözü olan hasta | — | **582** | — | **278** | **198** | 14.063 hasta |

**Artıları:**

- Hasta kimliği var. Hasta bazında ayrılabilir; çeşitlilik hasta sayısıyla gelir.
- İndirme gerekmez.

**Eksileri:**

- **Kaynak çeşitliliği yok.** Hepsi aynı EyePACS kaynağından; APTOS'taki alan kaymasını çözmez.
- **Çakışma riski.** RETFound-Green'in ön eğitim verisi (AIROGS) ile EyePACS arasındaki olası çakışma denetlenmedi. Bu yüzden EyePACS görüntüleri eğitim ve doğrulamada kullanılabilir, ama **nihai test olarak zayıf**.
- **Evre 1 için sınırlı.** Daha önce evre 1 açısından zengin örnekleme yapıldığından evre 1'de yalnızca 704 görüntü kaldı.

### 4b. Kaggle EyePACS test kümesi (53.576 görüntü)

- **Boyut:** `test.zip.001–007` toplam 49,8 GiB.
- **Etiketler:** Kaggle yarışma dosya listesinde test etiketleri **yok**. Etiketler başka bir yerde yayımlanmış olabilir; ama kaynağı ve lisansı doğrulanmadan bu küme plana dahil edilmez.
- **Çakışma riski:** EyePACS kökenli olduğu için AIROGS çakışma riski burada da geçerli.

### 4c. Yeni kaynaklar: çeşitlilik ve bağımsız test için

Tablodaki toplam görüntü ve hasta sayıları genel bilgiye dayanıyor. **Evre başına sayılar, erişimden sonra dosyalardan sayılacak.**

| Veri seti | Büyüklük | Hasta bazlı ayrım | Erişim | Not |
|---|---|---|---|---|
| **Messidor-2** | 1.748 görüntü, 874 muayene (iki göz) | **Evet** (muayene çiftleri) | Lisans formu | Fransa; ICDR 0–4 etiketleri ayrıca yayımlanmış. **Bağımsız test için güçlü aday.** |
| **DeepDRiD** | 2.000 standart fundus, 500 hasta | **Evet** | Açık (yarışma verisi) | Çin; 0–4 evre. **Bağımsız test ya da doğrulama için aday.** |
| **BRSET** | 16.266 görüntü, 8.524 hasta | **Evet** | PhysioNet, kimlik doğrulamalı | Brezilya; ICDR. Çeşitlilik yüksek, ama ileri evre sayısı az olabilir. |
| IDRiD | 516 görüntü | Hayır (belirsiz) | Açık | Hindistan; küçük, ileri evrece görece zengin. Yalnızca eğitim için. |
| DDR | 13.673 görüntü | Hayır | Açık | **RETFound-Green ön eğitiminde kullanıldı.** Eğitimde kullanılabilir (ön eğitim etiketleri görmedi), ama **test olarak kullanılamaz**. |

**Öneri:**

1. **Eğitim ve doğrulama** için EyePACS'in kullanılmamış hastaları (4a) ile DDR ya da IDRiD'den evre 1, 3 ve 4 eklenir. APTOS eğitim kümesi (1.058) korunur.
2. **Nihai bağımsız test** için Messidor-2 ya da DeepDRiD ayrılır ve **hiç açılmaz**. İkisi de hasta bazlı, ikisi de RETFound-Green ön eğitiminde yok, ikisi de EyePACS ve APTOS'tan bağımsız.
3. Erişim ve lisans her veri seti için ayrı onay gerektirir. Hiçbir şey indirilmedi.

**Test büyüklüğü:** Recall'un %95 güven aralığının alt sınırını 0,80'in üstünde görmek için, gözlenen recall 0,90 olduğunda evre başına yaklaşık **≥ 100 görüntü** gerekir; 0,85 olduğunda yaklaşık 300.

- Messidor-2 ve DeepDRiD'de evre 3 ve 4 bunun altında kalabilir.
- Bu durumda iki test kümesi birleştirilir ya da birincil başarı tanımı (gözlenen recall ≥ 0,80) kullanılır ve geniş güven aralığı açıkça raporlanır.

## 5. Evre 0 ve 2'deki başarıyı korumak

1. **Seçim kuralı bunu doğrudan korur:** En düşük evre recall'u en büyükleştirildiğinde evre 0 ya da 2 düşerse seçim puanı da düşer (bkz. §6).
2. **Ek koruma eşiği:** Bir aday, doğrulamada evre 0 ve 2 recall'u referansın 1 tohum-oynaklığı payından fazla altına düşerse elenir. Pay, tohum 42/43/44 tekrarlarından ölçülecek (`outputs/course_aptos_ft_seeds`, sonuç bekleniyor).
3. **Precision izlenir:** Evre 2'nin precision'ı 0,73'tür. Evre 1, 3 ve 4 tahminleri evre 2'den geri alındıkça evre 2'nin precision'ı yükselmeli, recall'u düşmemeli. Evre 0 → 1 yanlış alarmı ayrıca raporlanır.
4. **Veri dengesi:**
   - Evre 0 ve 2 eğitim verisinden çıkarılmaz.
   - Ek veri evre 1, 3 ve 4'ü artırır. Ağırlık ya da örnekleme değişikliği yapılacaksa ölçülü olur; tek değişiklik olarak eğitimden önce kaydedilir.
   - Ağırlıklı örnekleme denemesi, sınıf ağırlığını oynatmanın 3/4 sınırını kaydırdığını gösterdi. Bu yüzden önce gerçek veri artırılacak.

## 6. Model seçimi: doğrulamada en düşük evre recall'u

- **Birincil ölçüt:** Epoch ve aday seçimi, doğrulamada **min(recall₀ … recall₄)** değerini en büyük yapan modelle yapılır.
- **Eşitlik bozma:** Önce macro-recall, sonra MAE.
- **Doğrulama kümesinin büyütülmesi şart.** Evre 3'te 17 görüntüyle bir görüntü 6 puan oynatır.
  - Hedef: Evre 1, 3 ve 4'te en az **60–80 görüntü**.
  - Kaynak: 4a'daki kullanılmamış EyePACS hastaları ve yeni kaynaklar. APTOS doğrulaması korunur.
  - En düşük recall kaynak başına ayrı da raporlanır.
- **Tohum değişkenliği:** Karar tek tohumla değil, en az 3 tohumun ortalaması ve en kötü tohumu üzerinden verilir.
- **Erken durdurma:** Doğrulama kaybıyla devam eder; ölçüt aynı kalır. Seçilen epoch, en düşük recall'a göre belirlenir.
- **Kayıt:** Karar kuralı ve koruma eşikleri eğitimden önce `PREREGISTRATION.json` dosyasına yazılır.

## 7. Değerlendirme

**Nihai test:** Hiç kullanılmamış, hasta bazında ayrılmış bağımsız bir küme (Messidor-2 ya da DeepDRiD). Tek açılış yapılır.

**Raporlanacaklar:**

- **Evre başına:** doğru/toplam, recall [%95 Wilson GA], precision [%95 GA].
- **Karışıklık matrisi.**
- **Hata sayıları:** Evre 2–4 → 0–1 ve evre 4 → 2.
- **Bootstrap güven aralıkları:** Hasta bazlı bootstrap ile evre başına recall güven aralığı. Hasta kimliği yoksa görüntü bazlı.
- **Referansla fark:** Eşleştirilmiş farklar.

**Açılmış 940 görüntülük APTOS testi** yalnızca hata analizinde kullanılır: karışıklık çiftleri, düşük güvenli örnekler, kopya ya da etiket şüphesi. Model ve eşik seçiminde kullanılmaz; başarı iddiası bu kümeye dayanmaz.

**Hedefe ulaşılamazsa** sonuç şöyle raporlanır:

- Hangi evrede ne kadar uzak kalındığı ve güven aralıkları.
- Etiket gürültüsünün payı. Örneğin çelişen kopyalar ve isteğe bağlı uzman incelemesi; uzman incelemesi şimdilik ertelendi.

## 8. Sıradaki adımlar (onay gerektirir)

1. Tohum 42/43/44 değişkenliği çıkar. Bu adım çalışıyor; koruma payını belirleyecek.
2. Eklenecek veri setlerini seçin ve erişim izni verin:
   - EyePACS'in kullanılmamış hastaları: diskte, yalnızca çıkarma gerekir.
   - Messidor-2 ya da DeepDRiD: bağımsız test için.
   - IDRiD ya da DDR: ek eğitim verisi için.
3. Çıkarma ya da indirmeden sonra kalite ve kopya kontrolü yapılır: mevcut kural, açılmış bütün kümelere karşı. Ardından hasta bazlı bölme, evre başına sayılar ve kilit.
4. Seçim kuralı (§6) eğitimden önce kaydedilir. Sonra eğitim başlar.
