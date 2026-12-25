"""Geliştirme analizi: aynı EyePACS (1.899) ve APTOS (352) doğrulama görüntülerinde kayıtlı tahmini olan her model,
kendi önceden kayıtlı karar kuralıyla. Yeni eğitim/çıkarım/eşik/checkpoint seçimi yok; testler kullanılmaz."""
import json
import math

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_res384_threshold import five_class  # noqa: E402

THR = 0.12896332144737244
E, A = "outputs/rfg_eyemix", "outputs/rfg_addata"
M = {  # ad: (eyepacs csv, aptos csv, kural, kural kaynağı)
    "referans (bf4829fa)": (f"{E}/referans_val_eyepacs.csv", f"{E}/referans_val_aptos.csv", "esikli", "FROZEN.json 0,12896332"),
    **{f"eyemix_kontrol_s{s}": (f"{E}/runs/kontrol_s{s}/best_val_eyepacs.csv", f"{E}/runs/kontrol_s{s}/best_val_aptos.csv", "argmax",
                                "rfg_eyemix ön kayıt: en yüksek skorlu evre") for s in (42, 43, 44)},
    **{f"eyemix_aday_s{s}": (f"{E}/runs/aday_s{s}/best_val_eyepacs.csv", f"{E}/runs/aday_s{s}/best_val_aptos.csv", "argmax",
                             "rfg_eyemix ön kayıt: en yüksek skorlu evre") for s in (42, 44)},
    "ekveri_s42 (8ad9efd9)": (f"{A}/runs/s42/val_eyepacs.csv", f"{A}/runs/s42/val_aptos.csv", "esikli", "rfg_addata ön kayıt: 0,12896332"),
}
v = pd.read_csv(f"{E}/veri.csv")
ref_lists = {k: v[(v.rol == "dogrulama") & (v.kaynak == k)].set_index("image").label for k in ("eyepacs", "aptos")}
rows, summ = [], []
for name, (fe, fa, rule, src) in M.items():
    rec = {}
    for k, f in (("eyepacs", fe), ("aptos", fa)):
        d = pd.read_csv(f)
        assert set(d.image) == set(ref_lists[k].index) and len(d) == len(ref_lists[k]), (name, k)
        d = d.set_index("image").loc[ref_lists[k].index].reset_index()
        assert (d.y_true.to_numpy() == ref_lists[k].to_numpy()).all()
        p = five_class(d, THR) if rule == "esikli" else d[[f"prob_{i}" for i in range(5)]].to_numpy().argmax(1)
        if rule == "argmax" and "y_pred" in d:
            assert (p == d.y_pred.to_numpy()).all()
        y = d.y_true.to_numpy()
        for g in range(5):
            n, c = int((y == g).sum()), int(((y == g) & (p == g)).sum())
            rec[(k, g)] = c / n
            rows.append({"model": name, "kural": src, "kaynak": k, "evre": g, "dogru": c, "toplam": n, "recall": c / n,
                         "yuzde80e_kalan": max(0, math.ceil(0.8 * n) - c)})
    mn = min(rec, key=rec.get)
    summ.append({"model": name, "kural": src, "en_dusuk_recall": rec[mn], "en_dusuk_yer": f"{mn[0]} evre {mn[1]}",
                 "yuzde80_cift_sayisi": int(sum(r >= 0.8 for r in rec.values())), "yuzde80_ciftler": [f"{k} {g}" for (k, g), r in rec.items() if r >= 0.8]})
T, S = pd.DataFrame(rows), pd.DataFrame(summ)
T.to_csv("outputs/gelistirme_karsilastirma/evre_tablosu.csv", index=False)
S.to_csv("outputs/gelistirme_karsilastirma/ozet.csv", index=False)
ayri = {"eyemix_aday_s43": "ön kayıtlı kuralla seçilebilir checkpoint yok",
        "region_pilot kontrol/aday s42": "uygun dönem yok (PILOT_DECISION_s42.json); seçilmiş model yok",
        "course_mix kontrol/aday s42–44": "EyePACS doğrulaması farklı alt küme (val_new 427); 1.899 ile karşılaştırılamaz",
        "rfg_freeze aday s42": "yalnız EyePACS B yarısı (952) + APTOS 352",
        "1. aşama checkpoint'leri (6db1a159, bdec3295)": "yalnız EyePACS A yarısı (947); APTOS yok"}
json.dump({"tur": "geliştirme analizi; testler kullanılmadı; yeni eşik/checkpoint seçilmedi", "eyepacs_n": len(ref_lists["eyepacs"]),
           "aptos_n": len(ref_lists["aptos"]), "goruntu_listeleri_eslesti": True, "ozet": summ, "ayri_belirtilen": ayri},
          open("outputs/gelistirme_karsilastirma/ozet.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
pd.set_option("display.width", 250)
print(T.assign(s=T.dogru.astype(str) + "/" + T.toplam.astype(str)).pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first").to_string())
print(S.round(3).to_string(index=False))
