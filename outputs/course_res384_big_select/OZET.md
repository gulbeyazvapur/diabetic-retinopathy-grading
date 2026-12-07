# Ağırlık seçimi ölçütü denemesi: R-FL 384×384, 3.500 görüntü (tohum 42)

6 Aralık 2026 · Betik: `scripts/course_res384_big_select.py`

Bu denemede yeni veri eklenmedi. Daha önce açılmış test kümeleri ağırlık ya da eşik seçiminde kullanılmadı: `course_bin01` testi ve `course_res384_big` nihai testi.

## Sonuç

Umut verici bir fark çıkmadı. Bu yüzden deney tohum 43 ve 44'te tekrarlanmadı.

## Kurulum

- **Tekrar koşusu:** Eski koşularda epoch bazında ağırlık saklanmamıştı; yalnızca seçilen ağırlık (`best.pt`) ve son epoch (`last.pt`) vardı. Tohum 42 koşusu aynı ayarlarla tekrarlandı. Bu sırada her epoch'un ağırlığı ve genişletilmiş doğrulama kümesindeki tahminleri saklandı.
- **Doğrulama kümesi:** Genişletilmiş doğrulama kümesi (val2), eski doğrulama kümesi ile `course_bin01`'de eklenen 100 hastadan oluşuyor: 251 evre 0, 78 evre 1, 41 evre 2 gözü.
- **Eğitim kodu değişmedi:** Kayıt, doğrulama fonksiyonunun etrafına eklenen küçük bir sarmalayıcıyla yapıldı.
- **Tekrar birebir aynı:** Tekrar koşusu orijinal koşuyu birebir yeniden üretti. 13 epoch'un hepsinde doğrulama kaybı ve MAE aynı; MAE kuralının seçtiği epoch da aynı (5).

**Seçim kuralları:**

| Kural | Seçim ölçütü | Seçim verisi |
|---|---|---|
| A (mevcut) | En düşük doğrulama MAE'si | Eski doğrulama kümesi (180) |
| B (yeni) | %10 yanlış alarmda en çok evre 1 yakalayan epoch | Genişletilmiş doğrulama kümesi (val2) |

- **Eşik:** Her iki kuralda da eşik val2'nin evre 0 gözlerinde, yanlış alarm %10 olacak şekilde belirlendi.
- **Dondurma:** Seçilen ağırlıklar ve eşikler, karşılaştırmadan önce `SELECTION_s42.json` dosyasına kaydedildi.

## Doğrulamada epoch bazında (val2, 78 evre 1; kaynak `runs/rerun_s42/epoch_val2_scores.csv`)

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 (A) | 6 | 7 | 8 | 9 | 10 | 11 (B) | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Yakalanan evre 1 | 10 | 14 | 12 | 14 | 13 | 12 | 12 | 11 | 14 | 12 | 9 | **16** | 15 |
| Eski doğrulama MAE | 0,556 | 0,461 | 0,556 | 0,633 | 0,533 | **0,406** | 0,544 | 0,450 | 0,489 | 0,450 | 0,406 | 0,433 | 0,433 |

Epoch'lar arasındaki fark 9 ile 16 evre 1 arasında. Bu dalgalanma, 78 görüntülük bir kümede beklenen rastlantısal oynamayla uyumlu.

## Geliştirme kümesinde karşılaştırma (600 görüntü; 294 evre 0, 205 evre 1, 101 evre 2)

Bu küme ağırlık ve eşik seçiminde kullanılmadı, ama önceki analizlerde incelenmişti. Bu yüzden sonuçlar keşifseldir.

**Doğrulamada sabitlenen eşikle:**

| Kural | Epoch | Yakalanan evre 1 | Gerçekleşen yanlış alarm | Gerçek 2 → 1 | Evre 1 precision | AUC 1–0 | Macro-F1 |
|---|---|---|---|---|---|---|---|
| A (MAE) | 5 | 48 | %8,5 (25/294) | 13 | 0,558 | 0,675 | 0,314 |
| B (val2 evre 1) | 11 | 57 | %11,2 (33/294) | 12 | 0,559 | 0,677 | 0,314 |
| B − A | | +9 [−4; +22] | +2,7 puan [−0,7; +6,3] | −1 [−8; +6] | | | |

Köşeli parantezler hasta bazlı %95 güven aralığı (2.000 bootstrap).

**Aynı yanlış alarmda (keşifsel; eşik geliştirme kümesinin kendisinde ayarlandı):**

| Yanlış alarm | %5 | %8,5 | %10 | %11,2 | %15 |
|---|---|---|---|---|---|
| A: yakalanan evre 1 (gerçek 2 → 1) | 29 (8) | 48 (13) | **57** (14) | **66** (15) | 79 (16) |
| B: yakalanan evre 1 (gerçek 2 → 1) | 33 (5) | 47 (9) | **51** (10) | **57** (12) | 65 (13) |

**Yorum:**

- **B'nin üstünlüğü yanlış alarm farkından geliyor.** B'nin sabit eşikle yakaladığı +9 evre 1, gerçekleşen yanlış alarm oranının daha yüksek olmasından kaynaklanıyor (%8,5'e karşı %11,2). Yanlış alarm eşitlendiğinde, A %10'da 6, %11,2'de 9 evre 1 daha fazla yakalıyor.
- **B yalnızca çok düşük yanlış alarmda öne geçiyor.** %5'te B, 4 görüntü daha fazla yakalıyor.
- **İki kuralın ayırma gücü aynı:** AUC 0,675'e karşı 0,677.
- **Evre 2 → 1 hatası B'de biraz daha düşük:** Aynı yanlış alarmda 3–5 görüntü daha az.

## APTOS'taki 0,925 AUC

Kaynak: `outputs/course_res384_big/aptos_lowFA_exploratory.csv`.

- **Nasıl hesaplandı:** s = p1/(p0+p1) skoruyla, yalnızca gerçek evre 0 ve evre 1 görüntülerinde (245 + 51). Yalnızca p1 skoruyla AUC 0,07–0,32 arasında; bu rastgelenin de altında.
- **Neden sabit eşik az yakalıyor:** APTOS'taki 51 evre 1 görüntüsünün yeni modelde 44–51'inde (referansta 43–47'sinde) en olası evre 2 ya da üstü. Beş evreli kural bu görüntülere eşik ne olursa olsun evre 1 diyemiyor. Bu nedenle sabit eşikle ortalama yalnızca 1,7 görüntü yakalanıyor.
- **Düşük yanlış alarm bölgesi (keşifsel; eşik APTOS'un kendi evre 0 görüntülerinde ayarlandı):** Değerler 3 tohum ortalaması.

  | Yanlış alarm | %1 | %2 | %5 | %10 |
  |---|---|---|---|---|
  | Yalnızca s ile sıralama: referans → yeni | 7,7 → 21,0 | 10,0 → 23,7 | 16,7 → 33,3 | 19,7 → 40,0 |
  | Beş evreli kural: referans → yeni | 0,3 → 1,3 | 0,3 → 1,3 | 0,3 → 2,0 | 0,7 → 2,3 |

- **Sonuç:** Yüksek AUC, düşük yanlış alarm bölgesinde de bir sıralama avantajına karşılık geliyor. Ama mevcut karar kuralında bu avantaj kullanılamıyor, çünkü model APTOS'taki evre 1 görüntülerini zaten evre 2'ye atıyor. Bu, alan kaymasıyla ilgili bir sorun. Seçim ölçütüyle ya da eşikle çözülmesi beklenmiyor.

## Dosyalar

Bütün dosyalar `outputs/course_res384_big_select/` altında.

| Dosya | İçerik |
|---|---|
| `runs/rerun_s42/` | Tekrar koşusu: `train_log.txt`, `runs/R-FL/` (`history.csv`, `best.pt`); `epochs/` altında her epoch'un ağırlığı ve val2 tahminleri; `epoch_val2_scores.csv` |
| `SELECTION_s42.json` | İki kuralın dondurulmuş epoch, eşik ve ağırlık özetleri |
| `dev600_s42_*.csv`, `dev600_results.csv`, `dev600_bootstrap_B_minus_A.csv` | Geliştirme kümesindeki karşılaştırma |
