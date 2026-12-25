"""%80 planı, adım 2: referansın kayıtlı doğrulama tahminlerinden hata tablosu + eğitim verisi ve kullanılabilir ek veri sayımı.

Yeni çıkarım veya eğitim yok; yalnızca kayıtlı CSV'ler ve etiket dosyaları okunur.
Kilitli testlerin (region_pilot 1.662, EyePACS ek test 1.000, APTOS 940) yalnızca görüntü adı / hasta kimliği dışlama için kullanılır.
Çıktı: outputs/rfg_addata/denetim.json, hata_tablosu.csv, egitim_sayim.csv, ek_veri_sayim.csv, ek_aday_listesi.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/rfg_addata")
OUT.mkdir(parents=True, exist_ok=True)
EM = Path("outputs/rfg_eyemix")


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# ---- 1) Hata tablosu (referans, 0,1290 kuralı = pred_esikli) ----
err, per = [], []
cms = {}
for src in ("eyepacs", "aptos"):
    d = pd.read_csv(EM / f"referans_val_{src}.csv")
    cm = pd.crosstab(d.y_true, d.pred_esikli).reindex(index=range(5), columns=range(5), fill_value=0).to_numpy()
    cms[src] = cm.tolist()
    for g in range(5):
        n, k, npred = int(cm[g].sum()), int(cm[g, g]), int(cm[:, g].sum())
        lo, hi = wilson(k, n)
        per.append({"kaynak": src, "evre": g, "dogru": k, "toplam": n, "recall": k / n, "ci_alt": lo, "ci_ust": hi,
                    "precision": k / npred if npred else np.nan, "yuzde80_icin_gereken": int(np.ceil(0.8 * n)),
                    "yuzde80e_kalan": max(0, int(np.ceil(0.8 * n)) - k)})
    pairs = {"eyepacs": [(1, 0), (3, 2)], "aptos": [(3, 2), (4, 2), (4, 3)]}[src]
    for t, p in pairs:
        n = int(cm[t].sum())
        err.append({"kaynak": src, "gercek": t, "tahmin": p, "sayi": int(cm[t, p]), "evre_toplam": n, "oran": cm[t, p] / n})
E = pd.DataFrame(err)
PER = pd.DataFrame(per)

# ---- 2) Referansın eğitim verisi ----
s1 = pd.read_csv("outputs/course_rfg_lr/runs/rfglr_s42/manifests/eyepacs_manifest.csv")
ap = pd.read_csv("outputs/course_aptos_ft/aptos_split.csv")
rows = []
for g in range(5):
    t = s1[(s1.split == "train") & (s1.label == g)]
    rows.append({"asama": "1 (EyePACS, course_rfg_lr)", "kaynak": "eyepacs", "evre": g, "goruntu": len(t), "hasta": t.patient_id.nunique()})
for g in range(5):
    t = ap[(ap.split == "train") & (ap.label == g)]
    rows.append({"asama": "2 (APTOS ince ayar, course_aptos_ft)", "kaynak": "aptos", "evre": g, "goruntu": len(t),
                 "hasta": None})
T = pd.DataFrame(rows)

# ---- 3) Doğrulama / test dışlama kümeleri ----
v = pd.read_csv(EM / "veri.csv")
val = v[v.rol == "dogrulama"]
val_ey = val[val.kaynak == "eyepacs"]
locked = pd.read_csv("outputs/region_pilot/kilitli_test.csv")
extra = pd.read_csv("outputs/eyepacs_test_extra/kilitli_ek_test.csv")
excl_pat = set(val_ey.patient_id) | set(locked.patient_id) | set(extra.patient_id) | set(s1[s1.split != "train"].patient_id)
excl_img = set(val_ey.image) | set(locked.image) | set(extra.image) | set(s1[s1.split != "train"].image)

# Referans 1. aşama eğitimi ile yeni doğrulama arasında örtüşme (bilgi için: referans doğrulama sonuçlarının yanlılığı)
s1tr = s1[s1.split == "train"]
ovl = {"s1_egitim_goruntu_dogrulamada": int(s1tr.image.isin(val_ey.image).sum()),
       "s1_egitim_hasta_dogrulamada": int(len(set(s1tr.patient_id) & set(val_ey.patient_id))),
       "s1_dogrulama_test_goruntu_yeni_dogrulamada": int(s1[s1.split != "train"].image.isin(val_ey.image).sum())}

# ---- 4) Kullanılabilir ek EyePACS: rfg_eyemix eğitim havuzu (zaten kopya taramasından geçmiş) − referans 1. aşama eğitimi ----
pool = v[(v.kaynak == "eyepacs") & (v.rol == "egitim")]
pool = pool[~pool.image.isin(s1tr.image) & ~pool.image.isin(excl_img) & ~pool.patient_id.isin(excl_pat)]
# referans eğitimindeki hastaların diğer gözü: gerçek ve farklı görüntü ama aynı hasta → ayrıca say
pool = pool.assign(ayni_hasta_s1=pool.patient_id.isin(s1tr.patient_id))

# ---- 5) Kullanılabilir ek APTOS: önceden açılmış 1.074 (APTOS dış test olarak kullanılmıştı; 940/352/1.058 ile kopya taraması yapılmıştı) ----
lab = pd.read_csv("C:/dr_data/raw/aptos/train.csv").set_index("id_code").diagnosis
opened = [l.strip() for l in open("outputs/course_aptos_ft/opened_before_1074.txt") if l.strip()]
ap_used = set(ap.image)
ap_pool = pd.DataFrame({"image": opened, "label": lab.loc[opened].to_numpy()})
ap_pool = ap_pool[~ap_pool.image.isin(ap_used)]
all_ids = set(lab.index)
ap_left = all_ids - set(opened) - ap_used
removed = pd.read_csv("outputs/course_aptos_ft/removed_images.csv")

rows = []
for g in range(5):
    p = pool[pool.label == g]
    rows.append({"kaynak": "eyepacs", "evre": g, "ek_goruntu": len(p), "ek_hasta": p.patient_id.nunique(),
                 "ek_goruntu_yeni_hasta": int((~p.ayni_hasta_s1).sum()),
                 "ek_hasta_yeni": p[~p.ayni_hasta_s1].patient_id.nunique(), "ref_egitim_goruntu": int((s1tr.label == g).sum())})
for g in range(5):
    p = ap_pool[ap_pool.label == g]
    rows.append({"kaynak": "aptos", "evre": g, "ek_goruntu": len(p), "ek_hasta": None, "ek_goruntu_yeni_hasta": None,
                 "ek_hasta_yeni": None, "ref_egitim_goruntu": int(((ap.split == "train") & (ap.label == g)).sum())})
X = pd.DataFrame(rows)

E.to_csv(OUT / "hata_tablosu.csv", index=False)
PER.to_csv(OUT / "referans_evre_ci.csv", index=False)
T.to_csv(OUT / "egitim_sayim.csv", index=False)
X.to_csv(OUT / "ek_veri_sayim.csv", index=False)
pd.concat([pool.assign(kaynak="eyepacs")[["image", "patient_id", "label", "path", "kaynak", "ayni_hasta_s1"]],
           ap_pool.assign(kaynak="aptos", patient_id=-1, path=[f"C:/dr_data/raw/aptos/train_images/{i}.png" for i in ap_pool.image],
                          ayni_hasta_s1=False)]).to_csv(OUT / "ek_aday_listesi.csv", index=False)
json.dump({"referans_cm": cms, "ortusme": ovl, "aptos_etiketli_toplam": len(all_ids), "aptos_hic_kullanilmamis": len(ap_left),
           "aptos_kopya_ile_cikarilan_238": len(removed), "not": "APTOS'ta hasta kimliği yok; birim görüntü."},
          open(OUT / "denetim.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

pd.set_option("display.width", 220)
print("== Hata tablosu (referans, 0,1290 kuralı) ==\n", E.round(3).to_string(index=False))
print("\n== Evre başına (Wilson %95 GA) ==\n", PER.round(3).to_string(index=False))
print("\n== Referans eğitim verisi ==\n", T.to_string(index=False))
print("\n== Kullanılabilir ek gerçek veri ==\n", X.to_string(index=False))
print("\n== Örtüşme ==", ovl, "| APTOS hiç kullanılmamış:", len(ap_left))
