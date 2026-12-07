"""İki aşamalı karar kuralı (eğitim YOK): course_res384_big 3.500 görüntülük R-FL 384×384 modelleri (tohum 42/43/44).

Kurallar:
  mevcut  : argmax ∈ {0,1} ise s = p1/(p0+p1) ≥ t_m → 1, değilse 0; argmax ∈ {2,3,4} değişmez (t_m: FROZEN.json, val2 FA %10)
  iki aşama: h = p2+p3+p4 ≥ 0,5 → argmax{p2,p3,p4}; değilse s ≥ t_2 → 1, değilse 0 (t_2: val2 evre 0 gözlerinde FA ≤ %10)
Eşikler yalnız val2 (course_bin01: eski doğrulama + 100 hasta) tahminleriyle, karşılaştırmadan ÖNCE TWOSTAGE_FROZEN.json'a yazılır.
APTOS'a özel eşik denenmez (bkz. OZET.md); APTOS 498 yalnız keşifsel.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.metrics import confusion, macro_f1_from_cm
from drgrade.utils import resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_res384_threshold import five_class, score  # noqa: E402

BIG = resolve("outputs/course_res384_big")
OUT = resolve("outputs/course_twostage")
SEEDS = [42, 43, 44]
TAU_H = 0.5
P = [f"prob_{k}" for k in range(5)]
SETS = ["nihai_test", "dev600", "bin01_test", "ekA", "ic_test", "aptos"]


def two_stage(o, t, tau_h=TAU_H):
    p = o[P].to_numpy()
    h = p[:, 2:].sum(1)
    s = p[:, 1] / np.clip(p[:, 0] + p[:, 1], 1e-12, None)
    high = 2 + p[:, 2:].argmax(1)
    low = np.where(s >= t, 1, 0)
    return np.where(h >= tau_h, high, low)


def thr_two_stage(o, fa=0.10, tau_h=TAU_H):
    p = o[P].to_numpy()
    y = o.y_true.to_numpy()
    h = p[:, 2:].sum(1)
    s = score(o)
    s0 = np.sort(s[(y == 0) & (h < tau_h)])[::-1]
    k = int(np.floor(fa * (y == 0).sum()))
    return float(np.nextafter(s0[k], np.inf)) if k < len(s0) else float("-inf")


def stats(y, pr):
    cm = confusion(y, pr)
    return {"dogru_1": int(cm[1, 1]), "n1": int(cm[1].sum()), "gercek0_1": int(cm[0, 1]), "n0": int(cm[0].sum()),
            "FA_0to1": cm[0, 1] / max(cm[0].sum(), 1), "gercek2_1": int(cm[2, 1]), "n2": int(cm[2].sum()),
            "evre34_to_01": int(cm[3:, :2].sum()), "n34": int(cm[3:].sum()),
            "evre1_precision": cm[1, 1] / cm[:, 1].sum() if cm[:, 1].sum() else np.nan,
            "macro_f1": macro_f1_from_cm(cm), "accuracy": float(np.trace(cm) / cm.sum()), "severe": float((np.abs(y - pr) >= 2).mean()),
            "dogru_2": int(cm[2, 2]), "dogru_3": int(cm[3, 3]), "dogru_4": int(cm[4, 4])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    froz = json.load(open(BIG / "FROZEN.json", encoding="utf-8"))
    # 1) eşikler: yalnız val2
    thr = {}
    for s in SEEDS:
        v = pd.read_csv(BIG / "predictions" / f"yeni_s{s}_val2.csv")
        thr[s] = {"mevcut": froz["thresholds_val2_FA10"][f"yeni_s{s}"], "iki_asama": thr_two_stage(v)}
    vrows = []
    for s in SEEDS:
        v = pd.read_csv(BIG / "predictions" / f"yeni_s{s}_val2.csv")
        y = v.y_true.to_numpy()
        for rule, pr in (("mevcut", five_class(v, thr[s]["mevcut"])), ("iki_asama", two_stage(v, thr[s]["iki_asama"]))):
            vrows.append({"tohum": s, "kural": rule, **stats(y, pr)})
    save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "tau_h": TAU_H, "thresholds": {str(k): v for k, v in thr.items()},
               "note": "eşikler yalnız val2 ile; karşılaştırma kümelerine bakılmadan sabitlendi"}, OUT / "TWOSTAGE_FROZEN.json")
    pd.DataFrame(vrows).to_csv(OUT / "val2_check.csv", index=False)

    # 2) karşılaştırma
    rows, preds = [], {}
    for sname in SETS:
        for s in SEEDS:
            o = pd.read_csv(BIG / "predictions" / f"yeni_s{s}_{sname}.csv")
            y = o.y_true.to_numpy()
            for rule, pr in (("argmax", o.y_pred.to_numpy()), ("mevcut", five_class(o, thr[s]["mevcut"])),
                             ("iki_asama", two_stage(o, thr[s]["iki_asama"]))):
                rows.append({"küme": sname, "tohum": s, "kural": rule, **stats(y, pr)})
                preds[(sname, s, rule)] = (y, pr, o["patient_id"].to_numpy() if "patient_id" in o else None)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results_per_seed.csv", index=False)
    mean = res.groupby(["küme", "kural"], sort=False).mean(numeric_only=True).drop(columns="tohum").reset_index()
    mean.to_csv(OUT / "results_mean.csv", index=False)

    # 3) hasta bazlı bootstrap (EyePACS kümeleri; APTOS görüntü bazlı): iki aşama − mevcut
    brow = []
    for sname in SETS:
        y, _, pid = preds[(sname, 42, "mevcut")]
        groups = pid if pid is not None and not pd.isna(pid).all() else np.arange(len(y))
        uniq, inv = np.unique(groups, return_inverse=True)
        mem = [np.where(inv == i)[0] for i in range(len(uniq))]
        def f(idx, met):
            out = {}
            for s in SEEDS:
                yy = y[idx]
                for rule in ("mevcut", "iki_asama"):
                    pr = preds[(sname, s, rule)][1][idx]
                    out[(s, rule)] = {"dogru_1": ((pr == 1) & (yy == 1)).sum(), "gercek0_1": ((pr == 1) & (yy == 0)).sum(),
                                      "gercek2_1": ((pr == 1) & (yy == 2)).sum(), "evre34_to_01": ((yy >= 3) & (pr <= 1)).sum(),
                                      "macro_f1": macro_f1_from_cm(confusion(yy, pr))}[met]
            return out
        rng = np.random.default_rng(2026)
        idxs = [np.concatenate([mem[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(2000)]
        for met in ("dogru_1", "gercek0_1", "gercek2_1", "evre34_to_01", "macro_f1"):
            pt = f(np.arange(len(y)), met)
            bs = [f(ix, met) for ix in idxs]
            for lab, sds in [("ortalama", SEEDS)] + [(f"tohum {s}", [s]) for s in SEEDS]:
                d = lambda o: np.mean([o[(s, "iki_asama")] for s in sds]) - np.mean([o[(s, "mevcut")] for s in sds])
                dd = np.array([d(b) for b in bs], float)
                brow.append({"küme": sname, "ölçüt": met, "karşılaştırma": lab, "fark": d(pt), "ga_alt": np.quantile(dd, .025),
                             "ga_üst": np.quantile(dd, .975), "birim": "hasta" if pid is not None and not pd.isna(pid).all() else "görüntü"})
    boot = pd.DataFrame(brow)
    boot.to_csv(OUT / "bootstrap_twostage_minus_current.csv", index=False)

    pd.set_option("display.width", 260)
    print("eşikler:", json.dumps({str(k): {kk: round(vv, 4) for kk, vv in v.items()} for k, v in thr.items()}))
    print(pd.DataFrame(vrows).round(3).to_string(index=False))
    c = ["küme", "tohum", "kural", "dogru_1", "n1", "gercek0_1", "FA_0to1", "gercek2_1", "evre34_to_01", "n34", "evre1_precision", "macro_f1", "accuracy", "severe"]
    print(res[c].round(3).to_string(index=False))
    print(mean[[x for x in c if x != "tohum"]].round(3).to_string(index=False))
    print(boot[boot["karşılaştırma"] == "ortalama"].round(3).to_string(index=False))
    print(boot[(boot["karşılaştırma"] != "ortalama") & (boot["ölçüt"] == "dogru_1")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
