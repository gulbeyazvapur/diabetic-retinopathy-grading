"""Keşifsel eşik analizi: 224 ↔ 384 R-FL (3 tohum), mevcut tahmin skorlarıyla (EĞİTİM YOK).

Skor: s = p1 / (p0 + p1).
  A) İkili evre 0–1 ayrımı (karşılaştırma kümesi, gerçek 0/1): aynı yanlış alarm oranında (FA = P(s≥t | gerçek 0))
     evre 1 recall'u; tohumlar eşleştirilmiş; hasta bazlı bootstrap.
  B) Beş evreli kural: argmax ∈ {0,1} ise tahmin = 1 (s ≥ t) / 0 (s < t); argmax ∈ {2,3,4} ise değişmez.
     Aynı FA'da evre 1 recall'u, gerçek 2–4 → tahmin 1 sayıları, macro-F1, ≥2 sapma.
  C) Ayrı veride sabitlenen eşik: t, eski doğrulama kümesinin (180) 128 evre 0 görüntüsünde hedef FA'yı verecek şekilde
     belirlenir; karşılaştırma kümesine bir kez uygulanır.
  D) Uzman incelemesi için kör seçim listesi ve (uzman notları gelince) yeniden hesap: `expert` alt komutu.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.metrics import confusion, macro_f1_from_cm
from drgrade.utils import resolve, save_json

OUT = resolve("outputs/course_res384")
TA = OUT / "threshold_analysis"
RES, SEEDS = [224, 384], [42, 43, 44]
FA_GRID = [0.05, 0.10, 0.15, 0.20, 0.30]
P = [f"prob_{k}" for k in range(5)]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_res384 import auc  # noqa: E402


def load(sname):
    return {(r, s): pd.read_csv(OUT / f"predictions/r{r}_s{s}_{sname}.csv") for r in RES for s in SEEDS}


def score(o):
    p = o[P].to_numpy()
    return p[:, 1] / np.clip(p[:, 0] + p[:, 1], 1e-12, None)


def thr_for_fa(s0, fa):
    """En küçük t: P(s ≥ t | gerçek 0) ≤ fa (kesin; bağlar dahil)."""
    v = np.sort(s0)[::-1]
    k = int(np.floor(fa * len(v)))  # en fazla k tane yanlış alarm
    if k == 0:
        return np.inf
    if k >= len(v):
        return -np.inf
    return np.nextafter(v[k], np.inf)  # yalnız v[k]'dan kesin büyükler (≤ k tane) alarm verir


def five_class(o, t):
    pr = o.y_pred.to_numpy().copy()
    am = o[P].to_numpy().argmax(1)
    s = score(o)
    m = np.isin(am, [0, 1])
    pr[m] = np.where(s[m] >= t, 1, 0)
    return pr


def summarize(y, pr):
    cm = confusion(y, pr)
    return {"recall_1": cm[1, 1] / max(cm[1].sum(), 1), "yakalanan_1": int(cm[1, 1]), "gercek0_tahmin1": int(cm[0, 1]),
            "FA_0to1": cm[0, 1] / max(cm[0].sum(), 1), "gercek2_tahmin1": int(cm[2, 1]), "gercek3_tahmin1": int(cm[3, 1]),
            "gercek4_tahmin1": int(cm[4, 1]), "tahmin1_toplam": int(cm[:, 1].sum()),
            "precision_1": cm[1, 1] / cm[:, 1].sum() if cm[:, 1].sum() else np.nan,
            "macro_f1": macro_f1_from_cm(cm), "severe_error_rate": float((np.abs(y - pr) >= 2).mean()), "accuracy": float((y == pr).mean())}


def binary_tpr(y, s, fa):
    t = thr_for_fa(s[y == 0], fa)
    return float((s[y == 1] >= t).mean()), float((s[y == 0] >= t).mean())


def cmd_analyze(a):
    TA.mkdir(parents=True, exist_ok=True)
    dev = load("dev")
    y = dev[(224, 42)].y_true.to_numpy()
    pid = dev[(224, 42)].patient_id.to_numpy()
    for o in dev.values():
        assert (o.y_true.to_numpy() == y).all()
    m01 = np.isin(y, [0, 1])
    S = {k: score(o) for k, o in dev.items()}

    # A) ikili: aynı FA'da recall, tohum bazında ve ortalama; hasta bazlı bootstrap (eşik her örneklemde yeniden)
    rows = []
    for fa in FA_GRID:
        for k in dev:
            tpr, fa_real = binary_tpr(y[m01], S[k][m01], fa)
            rows.append({"FA_hedef": fa, "çözünürlük": k[0], "tohum": k[1], "recall_1": tpr, "FA_gerçek": fa_real,
                         "yakalanan_1_(/205)": round(tpr * (y == 1).sum(), 1)})
    A = pd.DataFrame(rows)
    A.to_csv(TA / "A_binary_recall_at_fa_per_seed.csv", index=False)
    uniq, inv = np.unique(pid, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(2026)
    boots = []
    for _ in range(2000):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        yy = y[idx]
        mm = np.isin(yy, [0, 1])
        r = {}
        for fa in FA_GRID:
            for k in dev:
                r[(fa, k)] = binary_tpr(yy[mm], S[k][idx][mm], fa)[0]
        r.update({("auc", k): auc(yy[mm] == 1, S[k][idx][mm]) for k in dev})
        boots.append(r)
    brow = []
    for fa in FA_GRID + ["auc"]:
        def d(r, sd=None):
            if sd is None:
                return np.mean([r[(fa, (384, s))] for s in SEEDS]) - np.mean([r[(fa, (224, s))] for s in SEEDS])
            return r[(fa, (384, sd))] - r[(fa, (224, sd))]
        pt = {}
        for k in dev:
            pt[(fa, k)] = (auc(y[m01] == 1, S[k][m01]) if fa == "auc" else binary_tpr(y[m01], S[k][m01], fa)[0])
        for lab, sd in [("ortalama", None)] + [(f"tohum {s}", s) for s in SEEDS]:
            dd = np.array([d(r, sd) for r in boots])
            brow.append({"ölçüt": "AUC" if fa == "auc" else f"recall@FA={fa}", "karşılaştırma": lab,
                         "224": np.mean([pt[(fa, (224, s))] for s in SEEDS]) if sd is None else pt[(fa, (224, sd))],
                         "384": np.mean([pt[(fa, (384, s))] for s in SEEDS]) if sd is None else pt[(fa, (384, sd))],
                         "fark": d(pt, sd), "ek_yakalanan_(/205)": round(d(pt, sd) * 205, 1),
                         "ga_alt": np.quantile(dd, .025), "ga_üst": np.quantile(dd, .975)})
    B0 = pd.DataFrame(brow)
    B0.to_csv(TA / "A_binary_384_minus_224_bootstrap.csv", index=False)

    # B) beş evreli kural, karşılaştırma kümesinde aynı FA (keşifsel: eşik bu kümede bulunur)
    rows = []
    for fa in FA_GRID:
        for k, o in dev.items():
            am = o[P].to_numpy().argmax(1)
            elig0 = (y == 0) & np.isin(am, [0, 1])
            # beş evreli FA = (#gerçek0 ve tahmin1) / #gerçek0; eşik yalnız argmax∈{0,1} olan gerçek 0'larda aranır
            s0 = S[k][elig0]
            kmax = int(np.floor(fa * (y == 0).sum()))
            v = np.sort(s0)[::-1]
            t = np.inf if kmax == 0 or len(v) == 0 else (np.nextafter(v[kmax], np.inf) if kmax < len(v) else -np.inf)
            rows.append({"FA_hedef": fa, "çözünürlük": k[0], "tohum": k[1], "eşik": t, **summarize(y, five_class(o, t))})
        for k, o in dev.items():
            pass
    Bdf = pd.DataFrame(rows)
    base = pd.DataFrame([{"FA_hedef": "argmax (mevcut)", "çözünürlük": k[0], "tohum": k[1], "eşik": np.nan,
                          **summarize(y, o.y_pred.to_numpy())} for k, o in dev.items()])
    Bdf = pd.concat([base, Bdf], ignore_index=True)
    Bdf.to_csv(TA / "B_five_class_rule_dev_per_seed.csv", index=False)

    # C) eşik ayrı veride: eski doğrulama (180) evre 0 görüntülerinde hedef FA → karşılaştırma kümesine bir kez uygula;
    #    ayrıca geçmiş kümelerde (iç test, Ek A, APTOS) evre 2–4 → 1 çekilmesi
    val = load("dogrulama")
    hist = {s: load(s) for s in ("ic_test", "ekA", "aptos")}
    crow = []
    for fa in (0.05, 0.10, 0.15):
        for k in dev:
            v = val[k]
            yv = v.y_true.to_numpy()
            am = v[P].to_numpy().argmax(1)
            s0 = np.sort(score(v)[(yv == 0) & np.isin(am, [0, 1])])[::-1]
            kmax = int(np.floor(fa * (yv == 0).sum()))
            t = np.inf if kmax == 0 else (np.nextafter(s0[kmax], np.inf) if kmax < len(s0) else -np.inf)
            r = {"FA_hedef_val": fa, "çözünürlük": k[0], "tohum": k[1], "eşik_val": t, "küme": "dev (600)",
                 **summarize(y, five_class(dev[k], t))}
            crow.append(r)
            for sname, d in hist.items():
                yy = d[k].y_true.to_numpy()
                crow.append({"FA_hedef_val": fa, "çözünürlük": k[0], "tohum": k[1], "eşik_val": t, "küme": sname,
                             **summarize(yy, five_class(d[k], t))})
            for sname, d in hist.items():
                yy = d[k].y_true.to_numpy()
                crow.append({"FA_hedef_val": "argmax", "çözünürlük": k[0], "tohum": k[1], "eşik_val": np.nan, "küme": sname,
                             **summarize(yy, d[k].y_pred.to_numpy())}) if fa == 0.05 else None
    C = pd.DataFrame(crow)
    C.to_csv(TA / "C_threshold_from_val_applied.csv", index=False)

    pd.set_option("display.width", 250)
    print("== A: ikili, aynı FA'da recall (tohum ortalaması ve fark)")
    print(B0.round(3).to_string(index=False))
    print("== A: tohum bazında")
    print(A.pivot_table(index=["FA_hedef", "tohum"], columns="çözünürlük", values="yakalanan_1_(/205)").to_string())
    cols = ["FA_hedef", "çözünürlük", "tohum", "recall_1", "yakalanan_1", "gercek0_tahmin1", "FA_0to1", "gercek2_tahmin1",
            "precision_1", "macro_f1", "severe_error_rate", "accuracy"]
    print("== B: beş evreli kural, dev")
    print(Bdf[cols].round(3).to_string(index=False))
    print(Bdf.groupby(["FA_hedef", "çözünürlük"], sort=False)[cols[3:]].mean().round(3).to_string())
    print("== C: eşik doğrulamada (128 evre 0), dev ve geçmiş kümelerde")
    c2 = ["küme", "FA_hedef_val", "çözünürlük", "recall_1", "yakalanan_1", "gercek0_tahmin1", "FA_0to1", "gercek2_tahmin1",
          "gercek3_tahmin1", "gercek4_tahmin1", "precision_1", "macro_f1", "severe_error_rate"]
    print(C.groupby(["küme", "FA_hedef_val", "çözünürlük"], sort=False)[c2[3:]].mean().round(3).to_string())


def cmd_expert_list(a):
    """Kör uzman incelemesi için liste: karşılaştırma kümesinden 50 etiket-1 + 50 etiket-0 (hasta başına en çok 1 göz)."""
    dev = pd.read_csv(OUT / "manifests/dev_224.csv")
    rng = np.random.default_rng(2030)
    picks = []
    for g in (1, 0):
        d = dev[dev.label == g]
        d = d.loc[rng.permutation(d.index)].drop_duplicates("patient_id")
        picks.append(d.head(50))
    sel = pd.concat(picks)
    sel = sel.loc[rng.permutation(sel.index)].reset_index(drop=True)
    sel.insert(0, "kör_no", [f"U{i + 1:03d}" for i in range(len(sel))])
    TA.mkdir(parents=True, exist_ok=True)
    sel[["kör_no", "image", "patient_id", "label", "path"]].to_csv(TA / "expert_key_GIZLI.csv", index=False)  # uzmana verilmez
    form = sel[["kör_no"]].assign(uzman_evre="", gorunt_kalitesi_yeterli_mi="", not_="")
    form.to_csv(TA / "expert_form.csv", index=False)
    print(f"{len(sel)} görüntü; anahtar: expert_key_GIZLI.csv (uzmana VERİLMEZ), form: expert_form.csv")


def cmd_expert(a):
    """Uzman formu doldurulunca: etiket uyumu + modelin uzman etiketine ve veri seti etiketine göre performansı.
    Uzmanın derecelendirdiği TÜM görüntüler dahil (anlaşmazlıklar dahil)."""
    from sklearn.metrics import cohen_kappa_score
    key = pd.read_csv(TA / "expert_key_GIZLI.csv")
    form = pd.read_csv(TA / "expert_form.csv").dropna(subset=["uzman_evre"])
    d = key.merge(form, on="kör_no")
    d["uzman_evre"] = d["uzman_evre"].astype(int)
    agree = {"n": len(d), "tam_uyum": float((d.label == d.uzman_evre).mean()),
             "kappa": float(cohen_kappa_score(d.label, d.uzman_evre)),
             "kappa_karesel": float(cohen_kappa_score(d.label, d.uzman_evre, weights="quadratic")),
             "çapraz_tablo": pd.crosstab(d.label, d.uzman_evre).to_dict()}
    dev = load("dev")
    rows = []
    for k, o in dev.items():
        o = o.set_index("image").loc[d.image]
        s = score(o.reset_index())
        for ref in ("label", "uzman_evre"):
            yy = d[ref].to_numpy()
            m = np.isin(yy, [0, 1])
            rows.append({"çözünürlük": k[0], "tohum": k[1], "referans": ref, "n_0": int((yy == 0).sum()), "n_1": int((yy == 1).sum()),
                         "AUC_1v0": auc(yy[m] == 1, s[m]), **summarize(yy, o.y_pred.to_numpy())})
    pd.DataFrame(rows).to_csv(TA / "expert_model_performance.csv", index=False)
    save_json(agree, TA / "expert_agreement.json")
    print(json.dumps(agree, ensure_ascii=False, indent=1, default=str))
    print(pd.DataFrame(rows).groupby(["referans", "çözünürlük"])[["AUC_1v0", "recall_1", "precision_1"]].mean().round(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["analyze", "expert-list", "expert"])
    a = ap.parse_args()
    {"analyze": cmd_analyze, "expert-list": cmd_expert_list, "expert": cmd_expert}[a.cmd](a)


if __name__ == "__main__":
    main()
