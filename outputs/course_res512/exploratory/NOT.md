# KEŞİFSEL: pilotların adım adım karşılaştırması (seçimde kullanılmaz)

7 Aralık 2026 · Betik: `scripts/course_res512_steps.py` · Tablo: `adim_karsilastirma.csv`

**Ne yapılmadı ve ne değişmedi:**
- Eğitim ya da çıkarım yapılmadı. Kaynak, iki koşunun kayıtlı `history.json` dosyalarındaki 11 değerlendirme adımı (0 ve her 67 adım).
- Pilot kararı (`PILOT_DECISION.json`: durulur) ve seçilen checkpoint'ler (adım 335) değişmedi. SHA-256 değerleri doğrulandı:
  - 392 `12573277…`
  - 512 `50be297a…`
  - referans `bf4829fa…`

## 512'de EyePACS evre 1 kazanımı ile APTOS evre 2 ≥ 76 aynı adımda mı?

"Kazanım" burada EyePACS evre 1 doğrusunun, 392'nin seçilen adımdaki değerini (0/61) geçmesi demek.

| 512 adımı | EyePACS evre 1 | precision | APTOS evre 2 | Bütün korumalar | Precision sınırını aşan evreler |
|---|---|---|---|---|---|
| 268 | 1/61 | 0,25 | **76/91** | Hayır | APTOS evre 2 ve 4, EyePACS evre 4 |
| 402 | 1/61 | 0,20 | **79/91** | Hayır | APTOS evre 4 (0,71 sınırının altında) |
| 335 (seçilen) | 2/61 | 0,20 | 65/91 | Hayır | APTOS evre 1 ve 4, EyePACS evre 4; ayrıca APTOS evre 0 ve EyePACS evre 0 sınırları |
| 536 | 3/61 | 0,43 | 72/91 | Hayır | APTOS evre 1 ve 4 |

- **Evet, ama kazanım çok küçük.** Kazanım ile APTOS evre 2 ≥ 76 yalnızca adım 268 ve 402'de birlikte görülüyor. İkisinde de EyePACS evre 1 kazanımı 61 görüntüde tek görüntü.
- **Bütün korumalar hiçbir adımda sağlanmadı.** Bu 392 ve 512'deki 22 değerlendirmenin hepsi için geçerli. Her adımda en az bir precision sınırı aşılıyor; çoğunlukla APTOS evre 4 ya da evre 1.
- **Zıt yönlü hareket:** EyePACS evre 1'in yükseldiği adımlarda APTOS evre 2 düşüyor (512 adım 335 ve 536). APTOS evre 2'nin 83–91 olduğu adımlarda EyePACS evre 1 0/61.
- **Eğitim öncesi değer:** 512'de adım 0'da (ince ayar öncesi model, eğitimsiz) EyePACS evre 1 4/61 doğru. Bu, sonraki bütün adımlardan yüksek. Ama aynı adımda APTOS evre 2 22/91 ve APTOS evre 1 0/34.

## Eksik metrikler

- **Ara adımların olasılık dosyaları kaydedilmedi.** Yalnızca adım 0 ve seçilen adım kaydedildi. Bu yüzden adım bazında EyePACS evre 0–1 AUC ve eşit yanlış alarm analizi hesaplanamaz.
- **Ara adımların ağırlıkları kaydedilmedi;** yalnızca seçilen `best.pt` var.
- **Tek tohum var;** adım bazındaki değişkenlik tahmin edilemez. Önceki deneylerde ölçüt koşu içinde 0,00–0,40 arasında oynuyordu.
