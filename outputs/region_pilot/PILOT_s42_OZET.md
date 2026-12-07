# Bölge pilotu, tohum 42: geçmedi

7 Aralık 2026 · Karar dosyası: `PILOT_DECISION_s42.json` · Dönem tanısı: `donem_tani_s42.csv`

**Ne kullanıldı, ne kapalı kaldı:**
- Kilitli test, DeepDRiD ve 940 görüntülük APTOS testi açılmadı.
- Referans ve omurga ağırlıkları değişmedi.
- Tohum 43 ve 44 koşulmadı.

**Eğitilebilir parametre:** Kontrol 197.495, aday 197.508 (dikkat 98.689 + MLP 98.819).

**Gömme hesabı:** 11.425 görüntü, 1.723 saniye. Karo sayısı medyan 12.
- Büyütülen görüntü: EyePACS 105, APTOS 721.
- Yedek karo kuralına (Değişiklik 1) düşen görüntü: 5, hepsi EyePACS. Evre dağılımı: evre 0'dan 1, evre 1'den 3, evre 3'ten 1.

## Sonuç ve kabul şartları

| | Referans | Kontrol | Aday |
|---|---|---|---|
| Uygun dönem (§3.4 kısıtlarının hepsi) | — | **Yok (0/30)** | **Yok (0/30)** |
| Takılan kısıt | — | Her dönemde yalnızca EyePACS evre 1 precision'ı (doğal) ≥ 0,30 | Aynı |
| EyePACS evre 1 doğru / toplam | 47/563 | seçilen dönem yok | seçilen dönem yok |
| EyePACS evre 1 precision (ham / doğal) | 0,216 / 0,054 | — | — |
| EyePACS evre 0 → 1 / gerçek evre 2–4 → 1 | 55 / 116 | — | — |
| APTOS evre 1 doğru / toplam · precision | 21/34 · 0,84 | — | — |
| APTOS evre 0 → 1 / gerçek evre 2–4 → 1 | 0 / 4 | — | — |
| Modülün erişemediği gerçek evre 1 (referans 2–4 dedi) | EyePACS 8/563, APTOS 12/34 | aynı | aynı |
| P1 adayın uygun dönemi | | | **Hayır** |
| P2 aday EyePACS evre 1 ≥ 76/563 | | | değerlendirilemez |
| P3 / P4 aday − kontrol | | | değerlendirilemez. Kontrolün uygun dönemi yok; bölge katkısı için doğrulayıcı sonuç **çıkarılamaz**. |
| **Karar** | | | **Pilot geçmedi; durulur** |

## Tanı (keşifsel; seçim için kullanılmaz)

Kaynak: 30 dönemin doğrulama kayıtları.

**APTOS korumaları:** Bütün dönemlerde sağlandı (evre 0 181–183, evre 2 81, evre 1 precision 0,77–0,85). Bu tasarımdan geliyor: referansın evre 2–4 kararları korunuyor ve modül APTOS'ta evre 1'i nadiren seçiyor.

**EyePACS evre 1 precision'ı (doğal):**

| | Aralık | Ham precision |
|---|---|---|
| Kontrol | 0,024–0,046 | en çok 0,16 |
| Aday | 0,027–0,106 | en çok 0,34 |

İkisi de 0,30 sınırının çok altında. Referans aynı ölçüde 0,054.

**EyePACS evre 1 doğru sayısı:**
- Kontrol: 8–23.
- Aday: 9–76. Son dönemlerde yükseliyor; ör. 29. dönemde 76/563.
- Aday, aynı dönemlerde kontrolden çoğunlukla daha yüksek. Ama hiçbir dönem uygun değil; bu yüzden karşılaştırma yalnızca betimleyicidir.

**Precision'ı düşüren asıl hata:** Gerçek evre 2–4 görüntülerinin evre 1 denmesi. Her dönemde 77–120 görüntü. Evre 0 → 1 hatası daha küçük: 1–31.
- Neden: Referansın 0/1 dediği EyePACS doğrulama görüntülerinin bir bölümü aslında evre 2–4. Modül bunları evre 1'e çeviriyor.
- Doğal orana ağırlıklandırınca evre 2 ağırlığı yüksek kaldığı için precision daha da düşüyor.

## Yorum

- **Kısıt dengesi:** Önceden kaydedilen precision sınırı (0,30, doğal) bu kurulumda hiçbir koşulda tutmuyor. APTOS korumaları ise sorun değil.
- **Bölge katkısı:** Aday EyePACS evre 1'i kontrolden daha çok yakalıyor gibi görünüyor. Ancak:
  - uygun dönem yok,
  - seçim ile karşılaştırma aynı kümede yapılıyor,
  - tek tohum var.

  Bu yüzden bölge katkısı için bir sonuç çıkarılmadı.
