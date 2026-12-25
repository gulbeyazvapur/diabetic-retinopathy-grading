"""rfg_kd tohum 42 sonrası tanı (EĞİTİM YOK, yeni eşik YOK, test YOK).

Yalnız kayıtlı geliştirme doğrulama olasılıkları (EyePACS 1.899, APTOS 352) kullanılır.
Ön kayıtlı başarısızlık kararı (KARAR_s42.json) değişmez. Argmax sonuçları keşifseldir.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from drgrade.utils import resolve, save_json  # noqa: E402
from course_res384_threshold import five_class  # noqa: E402

OUT = resolve("outputs/rfg_kd")
TD = OUT / "tani"
THR = 0.12896332144737244
P = [f"prob_{k}" for k in range(5)]
SRC = {"aday": lambda k: OUT / f"runs/aday_s42/gelistirme_{k}.csv",
       "kontrol": lambda k: OUT / f"runs/kontrol_s42/gelistirme_{k}.csv",
       "referans": lambda k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv")}
KAR = json.loads((OUT / "KARAR_s42.json").read_text(encoding="utf-8"))


def load(mn, k):
    o = pd.read_csv(SRC[mn](k))
    p = o[P].to_numpy()
    o["am"] = p.argmax(1)
    o["s"] = p[:, 1] / np.clip(p[:, 0] + p[:, 1], 1e-12, None)
    # bağımsız yeniden üretim: argmax ∈ {0,1} ise s ≥ t → 1, değilse 0; argmax 2–4 değişmez
    o["kural"] = np.where(np.isin(o.am, [0, 1]), np.where(o.s >= THR, 1, 0), o.am)
    o["fc"] = five_class(o, THR)
    return o


def boot_auc(o, score, reps=2000, seed=2026):
    m = o[o.y_true.isin([0, 1])].reset_index(drop=True)
    y, s = (m.y_true == 1).to_numpy(), score(m)
    pts = m.patient_id.to_numpy()
    up = np.unique(pts)
    idx = {p: np.flatnonzero(pts == p) for p in up}
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(reps):
        ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if y[ii].all() or not y[ii].any():
            continue
        v.append(roc_auc_score(y[ii], s[ii]))
    return float(roc_auc_score(y, s)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


res = {"not": "Tanı; geliştirme doğrulaması; eğitim/eşik araması/test yok; KARAR_s42 (başarısız) değişmez; argmax satırları keşifsel"}
D = {mn: {k: load(mn, k) for k in ["eyepacs", "aptos"]} for mn in SRC}

# 1) kural doğrulama
chk = {}
for mn in SRC:
    for k in ["eyepacs", "aptos"]:
        o = D[mn][k]
        cm = np.zeros((5, 5), int)
        np.add.at(cm, (o.y_true.to_numpy(), o.kural.to_numpy()), 1)
        chk[f"{mn}_{k}"] = {"n": len(o), "kural_eq_five_class": int((o.kural == o.fc).sum()),
                            "y_pred_eq_argmax_(am_2-4)": int((o.y_pred[o.am >= 2] == o.am[o.am >= 2]).sum()), "am_2-4_n": int((o.am >= 2).sum()),
                            "cm_KARAR_ile_ayni": bool((cm == np.array(KAR["cm"][mn][k])).all())}
res["1_kural_dogrulama"] = chk

# 2) 0↔1 geçişleri (EyePACS ve APTOS)
g = {}
for mn in SRC:
    for k in ["eyepacs", "aptos"]:
        o = D[mn][k]
        r = {}
        for c in [0, 1]:
            t = o[o.y_true == c]
            r[f"gercek{c}"] = {"n": len(t),
                               "kural_0": int((t.kural == 0).sum()), "kural_1": int((t.kural == 1).sum()),
                               "kural_1__argmax0": int(((t.kural == 1) & (t.am == 0)).sum()),
                               "kural_1__argmax1": int(((t.kural == 1) & (t.am == 1)).sum()),
                               "kural_0__argmax1": int(((t.kural == 0) & (t.am == 1)).sum()),
                               "kural_0__argmax0": int(((t.kural == 0) & (t.am == 0)).sum()),
                               "argmax_dogru_KESIFSEL": int((t.am == c).sum()),
                               "s_medyan": float(t.s[t.am <= 1].median())}
        g[f"{mn}_{k}"] = r
res["2_gecisler"] = g

# 3) AUC (gerçek 0 vs 1)
a = {}
for mn in SRC:
    for k in ["eyepacs", "aptos"]:
        o = D[mn][k]
        a[f"{mn}_{k}"] = {"1-p0": boot_auc(o, lambda m: 1 - m.prob_0.to_numpy()),
                          "p1/(p0+p1)_onceki_tani": boot_auc(o, lambda m: (m.prob_1 / (m.prob_0 + m.prob_1).clip(lower=1e-12)).to_numpy())}
res["3_auc_01"] = a

# 4) EyePACS gerçek evre 2
e = {}
ad, ko = D["aday"]["eyepacs"], D["kontrol"]["eyepacs"]
assert (ad.image == ko.image).all()
m2 = ad.y_true == 2
for mn, o in [("aday", ad), ("kontrol", ko), ("referans", D["referans"]["eyepacs"])]:
    t = o[o.y_true == 2]
    e[f"{mn}_dagilim_kural"] = [int((t.kural == c).sum()) for c in range(5)]
    e[f"{mn}_dagilim_argmax_KESIFSEL"] = [int((t.am == c).sum()) for c in range(5)]
ct = pd.crosstab(ko.kural[m2].rename("kontrol"), ad.kural[m2].rename("aday"))
ct.to_csv(TD / "evre2_kontrol_x_aday.csv")
e["kontrol_x_aday"] = {f"k{i}": {f"a{j}": int(ct.loc[i, j]) if (i in ct.index and j in ct.columns) else 0 for j in range(5)} for i in range(5)}
kaybedilen = m2 & (ko.kural == 2) & (ad.kural != 2)
kazanilan = m2 & (ko.kural != 2) & (ad.kural == 2)
e["kontrol_dogru_aday_yanlis"] = {"n": int(kaybedilen.sum()), "aday_tahmini": ad.kural[kaybedilen].value_counts().sort_index().to_dict(),
                                  "aday_argmax_KESIFSEL": ad.am[kaybedilen].value_counts().sort_index().to_dict()}
e["aday_dogru_kontrol_yanlis"] = {"n": int(kazanilan.sum()), "kontrol_tahmini": ko.kural[kazanilan].value_counts().sort_index().to_dict()}
e["net"] = int(kazanilan.sum() - kaybedilen.sum())
res["4_evre2"] = e
save_json(json.loads(json.dumps(res, default=int)), TD / "tani.json")
print(json.dumps(res, ensure_ascii=False, indent=1, default=int))
