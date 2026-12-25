"""Evre 2 komşu sınır analizi (EĞİTİM YOK, eşik taraması YOK, test YOK).

Kayıtlı geliştirme doğrulama olasılıkları: aday (rfg_aux s42), kontrol (rfg_kd kontrol_s42), referans (bf4829fa…).
  1–2 AUC: yalnız gerçek 1 veya 2; skor p2/(p1+p2).   2–3 AUC: yalnız gerçek 2 veya 3; skor p3/(p2+p3).
Eşleştirilmiş bootstrap (2.000, tohum 2026): EyePACS hasta bazında, APTOS görüntü bazında (hasta kimliği yok).
Evre 2 geçişleri: sabit five_class t = 0,12896332 kuralıyla. Yardımcı kayıp pilotunun kararı (KARAR_s42.json) değişmez.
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
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/rfg_aux/sinir")
THR = K.THR
SRC = {"aday": lambda k: resolve(f"outputs/rfg_aux/runs/aday_s42/gelistirme_{k}.csv"),
       "kontrol": lambda k: resolve(f"outputs/rfg_kd/runs/kontrol_s42/gelistirme_{k}.csv"),
       "referans": lambda k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv")}
PAIRS = {"1-2": (1, 2), "2-3": (2, 3)}
REPS, BSEED = 2000, 2026
ds = K.dev_sets()


def load(mn, k):
    o = pd.read_csv(SRC[mn](k)).set_index("image").loc[ds[k].image].reset_index()
    assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
    return o


res, rows = {"not": "keşifsel tanı; geliştirme doğrulaması; eğitim/eşik taraması/test yok; APTOS evre 3 yalnız 17 görüntü"}, []
for k in ["eyepacs", "aptos"]:
    D = {mn: load(mn, k) for mn in SRC}
    y = D["aday"].y_true.to_numpy()
    grp = ds[k].patient_id.to_numpy() if k == "eyepacs" else np.arange(len(y))
    for pn, (lo, hi) in PAIRS.items():
        m = np.isin(y, [lo, hi])
        yt = (y[m] == hi)
        sc = {mn: (D[mn][f"prob_{hi}"] / (D[mn][f"prob_{lo}"] + D[mn][f"prob_{hi}"]).clip(lower=1e-12)).to_numpy()[m] for mn in SRC}
        g = pd.factorize(grp[m])[0]
        ng = g.max() + 1
        pt = {mn: roc_auc_score(yt, sc[mn]) for mn in SRC}
        rng = np.random.default_rng(BSEED)
        bs = {mn: [] for mn in SRC}
        for _ in range(REPS):
            w = np.bincount(rng.integers(0, ng, ng), minlength=ng)[g]
            if not (w[yt].sum() and w[~yt].sum()):
                continue
            for mn in SRC:
                bs[mn].append(roc_auc_score(yt, sc[mn], sample_weight=w))
        bs = {mn: np.array(v) for mn, v in bs.items()}
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        r = {"n_lo": int((y == lo).sum()), "n_hi": int((y == hi).sum()), "yeniden_ornekleme": "hasta" if k == "eyepacs" else "görüntü",
             "auc": {mn: {"nokta": float(pt[mn]), "ga95": ci(bs[mn])} for mn in SRC},
             "aday_eksi_kontrol": {"nokta": float(pt["aday"] - pt["kontrol"]), "ga95": ci(bs["aday"] - bs["kontrol"])},
             "aday_eksi_referans": {"nokta": float(pt["aday"] - pt["referans"]), "ga95": ci(bs["aday"] - bs["referans"])},
             "kontrol_eksi_referans": {"nokta": float(pt["kontrol"] - pt["referans"]), "ga95": ci(bs["kontrol"] - bs["referans"])}}
        res[f"{k}_{pn}"] = r
        for mn in SRC:
            rows.append({"kaynak": k, "cift": pn, "model": mn, "n_alt": r["n_lo"], "n_ust": r["n_hi"], "auc": pt[mn],
                         "ga_alt": r["auc"][mn]["ga95"][0], "ga_ust": r["auc"][mn]["ga95"][1]})
pd.DataFrame(rows).to_csv(OUT / "auc_tablosu.csv", index=False)

# 2) EyePACS 327 gerçek evre 2: kontrol → aday geçişleri (sabit kural)
a, c = load("aday", "eyepacs"), load("kontrol", "eyepacs")
pa, pc = five_class(a, THR), five_class(c, THR)
m2 = a.y_true.to_numpy() == 2
ct = pd.crosstab(pd.Series(pc[m2], name="kontrol"), pd.Series(pa[m2], name="aday")).reindex(index=range(5), columns=range(5), fill_value=0)
ct.to_csv(OUT / "evre2_kontrol_x_aday.csv")
kaz = m2 & (pc != 2) & (pa == 2)
kay = m2 & (pc == 2) & (pa != 2)
yanlis_degisen = m2 & (pc != 2) & (pa != 2) & (pc != pa)
res["evre2_gecis"] = {
    "kontrol_x_aday": {f"k{i}": [int(v) for v in ct.loc[i]] for i in range(5)},
    "kazanilan_kontrol_yanlis_aday_dogru": {"n": int(kaz.sum()), "kontrol_tahmini": {int(i): int(v) for i, v in pd.Series(pc[kaz]).value_counts().sort_index().items()}},
    "kaybedilen_kontrol_dogru_aday_yanlis": {"n": int(kay.sum()), "aday_tahmini": {int(i): int(v) for i, v in pd.Series(pa[kay]).value_counts().sort_index().items()}},
    "net": int(kaz.sum() - kay.sum()),
    "ikisi_de_yanlis_farkli_evre": int(yanlis_degisen.sum()), "ikisi_de_dogru": int((m2 & (pc == 2) & (pa == 2)).sum())}
save_json(json.loads(json.dumps(res, default=int)), OUT / "sinir.json")
print(json.dumps(res, ensure_ascii=False, indent=1, default=int))
