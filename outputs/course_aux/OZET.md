# Yardımcı ikili hedef deneyi (tohum 42): R-FL 384×384, 3.500 görüntü

6 Aralık 2026 · Betik: `scripts/course_aux.py` · Referans: `course_res384_big` r384big_s42

## Kurulum

**Tek değişiklik:** ResNet50'nin ortak özelliklerinden beslenen ek bir ikili çıkış eklendi: Linear(2048, 1).

- **Yardımcı hedef:** Gerçek evre 0–1 → 0, gerçek evre 2–4 → 1.
- **Kayıp:** Focal Loss (γ = 2) + 0,25 × BCEWithLogitsLoss. λ = 0,25 değeri eğitimden önce kaydedildi (`PREREGISTRATION.json`, 6 Aralık 2026 01:17).
- **Son tahmin:** Beş sınıflı çıkıştan geliyor. Yardımcı çıkış tahminde kullanılmıyor.

**Referansla aynı kalanlar:**

- Eğitim listesi (3.500 görüntü); manifestin SHA-256 özeti referansla aynı.
- Ön işleme ve veri artırma.
- ImageNet ağırlıkları.
- AdamW, plato düşürme ve erken durdurma sabrı (5).
- Ağırlık seçimi: eski 180 görüntülük doğrulama kümesinde en düşük MAE.
- Ayar dosyaları yalnızca çıktı klasöründe farklı.

**Erken durdurma notu:** Doğrulama kaybı, eğitimde en aza indirilen toplam kayıptır (Focal + 0,25·BCE). Focal ve BCE bileşenleri ayrıca kaydedildi (`runs/aux_s42/val_loss_components.csv`).

**Eğitim sonucu:**

| Model | Epoch | Seçilen epoch | Doğrulama MAE'si |
|---|---|---|---|
| Yardımcı hedefli | 15 | 12 | 0,361 |
| Referans | 13 | 5 | 0,406 |

**Eşik:** Benzer yanlış alarm karşılaştırması için eşik, her model için ayrı belirlendi: genişletilmiş doğrulama kümesinin (val2) 251 evre 0 gözünde yanlış alarm %10 olacak şekilde. Eşikler yalnızca doğrulama verisiyle hesaplandı (`FROZEN.json`): referans 0,449, yardımcı hedefli model 0,552.

**Karşılaştırma kümeleri:** Diğer bütün kümeler daha önce açılmıştı; bu yüzden yalnızca keşifseldir. Kullanılmamış APTOS görüntüleri kullanılmadı.

## Sonuç tablosu: benzer yanlış alarmda (eşik val2'de %10)

Hücrelerde referans → yardımcı hedefli model değerleri var. Köşeli parantez, hasta bazlı %95 GA (APTOS'ta görüntü bazlı).

| Küme | Gerçek evre 1 doğru | Evre 1 → 2+ | Evre 0 → 1 (yanlış alarm) | Evre 2 → 0–1 | Evre 3–4 → 0–1 | Macro-F1 | MAE |
|---|---|---|---|---|---|---|---|
| Nihai test `course_res384_big` (143 evre 1) | 27 → **31** (+4 [−6; +14]) | 27 → **20** (−7 [−16; +2]) | 29 (%10,4) → 31 (%11,1) | 35 → 38 (/107) | 0 → 1 (/70) | 0,531 → 0,579 | 0,515 → 0,487 |
| 600 görüntülük küme (205 evre 1) | 48 → 45 (−3 [−19; +12]) | 24 → 30 | 24 (%8,2) → 27 (%9,2) | 35 → 37 (/101) | – | 0,314 → 0,304 | 0,510 → 0,505 |
| `course_bin01` testi (133 evre 1) | 29 → 28 | 29 → 23 | 33 → 35 | 7 → 10 (/21) | – | 0,279 → 0,259 | 0,485 → 0,512 |
| Ek A (83 evre 1) | 16 → 20 | 16 → 11 | 10 → 15 | 25 → 30 (/115) | 10 → 13 (/161) | 0,508 → 0,523 | 0,636 → 0,624 |
| İç test (11 evre 1) | 2 → 2 | 1 → 2 | 13 → 10 | 12 → 13 (/28) | 0 → 0 (/10) | 0,602 → 0,589 | 0,406 → 0,378 |
| APTOS (51 evre 1) | 0 → 3 | 51 → **47** (−4 [−8; −1]) | 11 → 9 | 1 → 2 (/136) | 0 → 1 (/66) | 0,381 → 0,430 | 0,526 → 0,488 |
| *val2 (doğrulama; eşik burada belirlendi)* | *12 → 18* | *18 → 14* | *25 → 25* | *10 → 13 (/41)* | *0 → 0* | *0,480 → 0,557* | *0,447 → 0,413* |

**Kural değiştirilmeden (yalnızca en olası evre):** Yardımcı hedefli model çok daha sık evre 1 diyor. Nihai testte doğru evre 1 sayısı 19'dan 36'ya çıkıyor, ama yanlış alarm da %5,4'ten %13,9'a çıkıyor. Diğer kümelerde de evre 1 dediği görüntü sayısı benzer biçimde arttı. Yani bu kazançların büyük kısmı, karar noktasının evre 1 yönüne kaymasından geliyor.

Karışıklık matrislerinin tamamı `confusion_matrices.json`, bütün güven aralıkları `bootstrap_aux_minus_ref.csv` dosyasında.

## Yanıt: yardımcı hedef evre 1'i daha iyi tanımayı sağladı mı?

**Hayır, tutarlı biçimde sağlamadı. Ön kayıtlı "ön bulgu" koşulu karşılanmadı.**

- **Doğru evre 1 sayısı karışık.** Benzer yanlış alarmda +4, −3, −1, +4, 0 ve +3 (nihai test, 600 görüntülük küme, `course_bin01` testi, Ek A, iç test, APTOS). Güven aralıklarının hepsi 0'ı içeriyor.
- **Hedeflenen hata (evre 1 → 2+) altı kümenin dördünde azaldı:** −7, −6, −5 ve −4. Bunlardan yalnızca APTOS'taki azalma anlamlı (−4 [−8; −1]). 600 görüntülük kümede ve iç testte bu hata arttı (+6 ve +1).
- **Evre 2–4'ün düşük tahmini artıyor.**
  - Evre 2 → 0–1 hatası altı kümenin altısında da arttı (+1 ile +5 arası; hiçbiri tek başına anlamlı değil).
  - Evre 3–4 → 0–1 hatası, evre 3–4 içeren dört kümenin üçünde arttı (Ek A'da 10'dan 13'e); iç testte değişmedi.
- **Genel ölçütler karışık.** Nihai testte, Ek A'da ve APTOS'ta macro-F1 ve MAE iyileşti. 600 görüntülük kümede ve `course_bin01` testinde ise kötüleşti.

## Tohum 43 ve 44 ile tekrar etmeye değer mi?

**Mevcut haliyle hayır.**

1. **Ana koşul sağlanmadı.** Ön bulgu için iki koşul vardı: benzer yanlış alarmda daha fazla evre 1 yakalanması ve evre 2–4'ün düşük tahmininin artmaması. İkisi de sağlanmadı. Evre 1 kazancı kümeden kümeye işaret değiştiriyor. Evre 2–4'ün düşük tahmini ise her kümede küçük de olsa arttı.
2. **Görülen farklar tohum değişkenliğinin içinde.** Daha önceki deneylerde aynı ayarlarla yalnızca tohumu değiştirmek, nihai testte yakalanan evre 1 sayısını 10 görüntüye kadar oynatıyordu (24, 27, 31). Burada görülen ±4'lük farklar bu aralığın içinde.
3. **Yardımcı hedef sınırı kaydırıyor.** Etkinin yönü, evre 1 ile evre 2 arasındaki sınırın aşağı doğru kaymasıyla uyumlu: evre 1 → 2+ hatası azalırken evre 2 → 0–1 hatası artıyor. Bu, evre 1'in daha iyi ayırt edilmesinden çok aynı karar sınırında bir takas olduğunu düşündürüyor. Bu bir yorumdur; test edilmedi.

## Dosyalar

Bütün dosyalar `outputs/course_aux/` altında; ağırlıklar ve sonuçlar önceki deneylerden ayrı tutuldu.

| Dosya | İçerik |
|---|---|
| `PREREGISTRATION.json`, `FROZEN.json` | λ ve kurallar; eşikler ve ağırlık özetleri |
| `runs/aux_s42/` | `train_log.txt`, `val_loss_components.csv`, `runs/R-FL/` (`best.pt`, `history.csv`, `loss_curves.png`, `DONE.json`, `config_resolved.yaml`) |
| `predictions/` | İki modelin yedi kümedeki tahminleri |
| `results.csv`, `confusion_matrices.json`, `bootstrap_aux_minus_ref.csv` | Sonuçlar, karışıklık matrisleri, güven aralıkları |
