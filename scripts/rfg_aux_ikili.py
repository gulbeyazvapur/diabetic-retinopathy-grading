"""Komşu evre çiftlerinde iyimser ikili üst sınır (EĞİTİM YOK, TEST YOK, uygulama eşiği SEÇİLMEZ).

Her kaynak (EyePACS 1.899, APTOS 352 geliştirme doğrulaması), her çift (0–1, 1–2, 2–3, 3–4) ve model (referans, kontrol, aday):
yalnız o iki gerçek evrenin görüntüleri; skor s = p_üst / (p_alt + p_üst). Eşikler gözlenen benzersiz skor değerleridir
(eşit skorlu görüntüler birlikte aynı tarafa düşer; interpolasyon yok). s ≥ t → üst. Her eşikte iki evrenin doğru sayıları;
min(recall_alt, recall_üst) en yüksek olan nokta raporlanır (eşitlikte diğer recall'u büyük olan).
İYİMSER: nokta geliştirme etiketlerine bakılarak her çift/kaynak/model için ayrı bulunur. Beş sınıflı hedefi göstermez.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from drgrade.utils import resolve, save_json  # noqa: E402
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/rfg_aux/ikili_ust_sinir")
SRC = {"referans": lambda k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv"),
       "kontrol": lambda k: resolve(f"outputs/rfg_kd/runs/kontrol_s42/gelistirme_{k}.csv"),
       "aday": lambda k: resolve(f"outputs/rfg_aux/runs/aday_s42/gelistirme_{k}.csv")}
ds = K.dev_sets()


def best(y_hi, s):
    n_hi, n_lo = int(y_hi.sum()), int((~y_hi).sum())
    ts = np.concatenate([np.unique(s), [np.inf]])
    best_r = None
    for t in ts:
        up = s >= t
        d_hi, d_lo = int((up & y_hi).sum()), int((~up & ~y_hi).sum())
        r = (min(d_hi / n_hi, d_lo / n_lo), max(d_hi / n_hi, d_lo / n_lo), d_lo, d_hi)
        if best_r is None or r[:2] > best_r[:2]:
            best_r = r
    return {"alt_dogru": best_r[2], "alt_n": n_lo, "ust_dogru": best_r[3], "ust_n": n_hi, "min_recall": best_r[0],
            "ikisi_80": bool(best_r[2] >= math.ceil(0.8 * n_lo) and best_r[3] >= math.ceil(0.8 * n_hi))}


rows = []
for k in ["eyepacs", "aptos"]:
    for mn, f in SRC.items():
        o = pd.read_csv(f(k)).set_index("image").loc[ds[k].image].reset_index()
        assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
        for lo in range(4):
            hi = lo + 1
            m = o.y_true.isin([lo, hi]).to_numpy()
            s = (o[f"prob_{hi}"] / (o[f"prob_{lo}"] + o[f"prob_{hi}"]).clip(lower=1e-12)).to_numpy()[m]
            rows.append({"kaynak": k, "cift": f"{lo}-{hi}", "model": mn, **best(o.y_true.to_numpy()[m] == hi, s)})
T = pd.DataFrame(rows)
T["hedefe_uzaklik"] = (0.8 - T.min_recall).clip(lower=0)
T.to_csv(OUT / "ikili_ust_sinir.csv", index=False)
ozet = {"not": "iyimser ikili tanı; nokta geliştirme etiketleriyle her çift/kaynak/model için ayrı bulundu; uygulama eşiği değildir; "
               "beş sınıflı modelin hedefi sağladığını göstermez; eğitim/test yok; ana sonuç referans + sabit 0,12896332",
        "en_uzak": {k: T[T.kaynak == k].sort_values("min_recall").iloc[0][["cift", "model", "min_recall"]].to_dict() for k in ["eyepacs", "aptos"]},
        "uc_modelde_de_80_alti": {k: [c for c in T.cift.unique() if not T[(T.kaynak == k) & (T.cift == c)].ikisi_80.any()] for k in ["eyepacs", "aptos"]}}
save_json(json.loads(json.dumps(ozet, default=str)), OUT / "ozet.json")
pd.set_option("display.width", 200)
print(T.to_string(index=False))
print(json.dumps(ozet, ensure_ascii=False, indent=1, default=str))
