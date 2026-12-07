"""Referans + 512 px: referansın 0/1 dediği görüntülerde küçük karar katmanı.

Ağırlıklar SABİT (yalnızca çıkarım). Referansın 2–4 tahminleri aynen kalır.
Ayar kümesi: diskteki EyePACS görüntülerinden, iki modelin soyunda (ince ayar öncesi eğitim/doğrulama/test, val2,
yeni eğitim havuzu, yeni doğrulama) hiç kullanılmamış hastalar. Hasta bazında ikiye bölünür: AYAR / SAKLI.
APTOS'ta temiz küme yok → APTOS doğrulama (352) ve EyePACS yeni doğrulama (427) yalnızca keşifsel karşılaştırma.
940 APTOS testi ve DeepDRiD açılmaz.

  register | infer | fit | evaluate
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_res384 as R  # noqa: E402
import course_res512 as X  # noqa: E402
import course_rfg as C  # noqa: E402

OUT = resolve("outputs/ref_512_layer")
CACHE = Path("C:/dr_data/processed/ref_512_layer")
DISK = Path("C:/dr_data/raw/eyepacs/train")
LABELS = Path("C:/dr_data/raw/eyepacs/trainLabels.csv")
REF_CKPT, REF_SHA = X.M.REF_CKPT, X.M.REF_SHA
M512 = X.OUT / "runs/r512_s42/best.pt"
M512_SHA = "50be297aec771e54aca7cd20630541333a16d40e3b9b62a0b3fcfbe0acb51413"
P = X.P
SPLIT_SEED = 2036
PREC_FLOOR = 0.30
E0_MARGIN = 6 / 138          # EyePACS evre 0 koruma payı (116/138 sınırı = referans 122 − 6), oran olarak


def unused_pool():
    lab = pd.read_csv(LABELS)
    lab["patient_id"] = lab.image.str.split("_").str[0].astype(int)
    disk = {os.path.splitext(f)[0] for f in os.listdir(DISK)}
    d = lab[lab.image.isin(disk)].rename(columns={"level": "label"})
    pre = pd.read_csv(resolve("outputs/course_rfg_lr/runs/rfglr_s42/manifests/eyepacs_manifest.csv"))
    v2 = pd.read_csv(resolve("outputs/course_rfg_lr/predictions/RETFound-Green_2_koşu_6_val2.csv"))
    v2p = set(v2.patient_id) if "patient_id" in v2 else set(v2.image.str.split("_").str[0].astype(int))
    ns = pd.read_csv(X.M.EY_DIR / "final_split.csv")
    used = set(pre.patient_id) | v2p | set(ns.patient_id)
    r = d[~d.patient_id.isin(used)].copy()
    r["path"] = [str(DISK / f"{i}.jpeg") for i in r.image]
    return r.sort_values("image").reset_index(drop=True), lab


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(REF_CKPT) == REF_SHA and sha256_file(M512) == M512_SHA
    r, lab = unused_pool()
    # hasta bazında tabakalı bölme (hastanın en yüksek evresi)
    pm = r.groupby("patient_id").label.max()
    rng = np.random.default_rng(SPLIT_SEED)
    part = {}
    for g, ids in pm.groupby(pm):
        ids = rng.permutation(ids.index.to_numpy())
        h = len(ids) // 2
        part.update({i: "ayar" for i in ids[:h]})
        part.update({i: "sakli" for i in ids[h:]})
    r["part"] = r.patient_id.map(part)
    r.to_csv(OUT / "kume.csv", index=False)
    nat = lab.label.value_counts(normalize=True).sort_index() if "label" in lab else lab.level.value_counts(normalize=True).sort_index()
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "weights_fixed": {"referans": [str(REF_CKPT), REF_SHA], "512": [str(M512), M512_SHA]},
        "tuning_pool": {"kaynak": "diskteki EyePACS (7.000) − iki modelin soyunda kullanılan hastalar",
                        "haric": ["ince ayar öncesi eğitim/doğrulama/test", "val2", "yeni eğitim havuzu + yeni doğrulama"],
                        "n_goruntu": len(r), "n_hasta": int(r.patient_id.nunique()),
                        "bolme": f"hasta bazında, hastanın en yüksek evresine göre tabakalı, tohum {SPLIT_SEED}",
                        "sayim": {p: r[r.part == p].label.value_counts().sort_index().to_dict() for p in ("ayar", "sakli")},
                        "not": "Bu görüntüler başka (bu iki modelle ilgisiz) deneylerde kullanılmış olabilir; iki modelin eğitim "
                               "ve seçiminde kullanılmadı. RETFound-Green ön eğitimi ile EyePACS örtüşmesi açık soru."},
        "aptos_clean_set": "yok — APTOS doğrulama yalnızca keşifsel karşılaştırma",
        "natural_prevalence_eyepacs": {int(k): float(v) for k, v in nat.items()},
        "precision_weighting": "EyePACS AYAR/SAKLI kümelerinde precision, evre oranları doğal EyePACS oranlarına (trainLabels.csv, "
                               "35.126) ağırlıklanarak hesaplanır; ham değer de raporlanır",
        "rules": {
            "referans": "en yüksek skor",
            "tek_esik": "referans 0/1 dediyse: s = p1/(p0+p1) [512] > t → 1, değilse 0",
            "karar_katmani": "referans 0/1 dediyse: lojistik regresyon(logit s, q = p2+p3+p4 [512]) > u → 1, değilse 0. "
                             "Pozitif: gerçek evre 1; negatif: gerçek evre 0 ve 2–4. Yalnızca AYAR yarısında, referansın 0/1 "
                             "dediği görüntülerde öğrenilir.",
            "ortak": "t ve u (ve katman katsayıları) iki kaynakta AYNEN kullanılır"},
        "threshold_choice_on_AYAR": {
            "amac": "evre 1 recall en yüksek",
            "kisit_1": f"evre 0 doğru oranı ≥ referansın AYAR'daki oranı − {E0_MARGIN:.4f} (EyePACS koruma payı 6/138)",
            "kisit_2": f"evre 1 precision (doğal orana ağırlıklı) ≥ {PREC_FLOOR}",
            "esitlik": "aynı recall'da daha yüksek precision, sonra daha yüksek eşik"},
        "precision_floor_grade1": {"deger": PREC_FLOOR, "gerekce": "doğal EyePACS'ta evre 1 oranı ~%7; 0,30 bunun ~4 katı ve "
                                   "referansın EyePACS yeni doğrulamadaki 0,05'inin çok üstünde. APTOS'ta mevcut 0,74 sınırı da geçerli.",
                                   "uygulama": "her kaynakta ayrı: EyePACS SAKLI (ağırlıklı), EyePACS yeni doğrulama, APTOS doğrulama"},
        "evaluation": {"birincil_temiz": "EyePACS SAKLI yarısı (iki modelde ve ayarda kullanılmadı)",
                       "keşifsel": ["EyePACS yeni doğrulama 427 (512 seçiminde kullanıldı)",
                                    "APTOS doğrulama 352 (her iki modelin seçiminde kullanıldı)"]},
        "closed": "940 APTOS testi ve DeepDRiD açılmaz"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1))


def cmd_infer(a):
    import torch
    from drgrade.evaluate import _predict_df
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(REF_CKPT) == REF_SHA and sha256_file(M512) == M512_SHA
    r = pd.read_csv(OUT / "kume.csv")
    R.CACHE, R.RES = CACHE, [392, 512]
    R.cache_both(r[["image", "path"]])
    C.patch_norm()
    dev = torch.device("cuda")
    ref = C.make_model_class()(load=False)
    ref.load_state_dict(torch.load(REF_CKPT, map_location="cpu", weights_only=False)["model"], strict=True)
    m5 = X.make_model(512)
    m5.load_state_dict(torch.load(M512, map_location="cpu", weights_only=False)["model"], strict=True)
    for name, m, s in (("referans", ref, 392), ("512", m5, 512)):
        df = r.assign(cached_path=[str(CACHE / str(s) / f"{i}.png") for i in r.image])
        cfg = X.cfg_for(s, 42, workers=4)
        o = _predict_df(m.to(dev).eval(), df, "softmax", cfg, dev, True).set_index("image").loc[r.image].reset_index()
        o.to_csv(OUT / f"tahmin_{name}.csv", index=False)
        m.cpu()
        print(name, len(o))
    assert sha256_file(REF_CKPT) == REF_SHA and sha256_file(M512) == M512_SHA


# ---------------------------------------------------------------- karar kuralları
def feats(q):
    p = q[P].to_numpy()
    s = np.clip(p[:, 1] / (p[:, 0] + p[:, 1] + 1e-12), 1e-6, 1 - 1e-6)
    return np.c_[np.log(s / (1 - s)), p[:, 2:].sum(1)], s


def apply(ref_pred, score, thr):
    out = ref_pred.copy()
    m = np.isin(ref_pred, [0, 1])
    out[m] = np.where(score[m] > thr, 1, 0)
    return out


def metrics(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    tp = ((y == 1) & (p == 1))
    pp = (p == 1)
    return {"e1_dogru": int(tp.sum()), "e1_toplam": int((y == 1).sum()), "e1_recall": tp.sum() / max((y == 1).sum(), 1),
            "e1_tahmin": int(pp.sum()), "e1_precision": tp.sum() / pp.sum() if pp.sum() else np.nan,
            "e1_precision_dogal": (w * tp).sum() / (w * pp).sum() if pp.sum() else np.nan,
            "e0_dogru": int(((y == 0) & (p == 0)).sum()), "e0_toplam": int((y == 0).sum()),
            "gercek0_to_1": int(((y == 0) & (p == 1)).sum()), "gercek2_4_to_1": int(((y >= 2) & (p == 1)).sum()),
            "e2_4_dogru": int(((y >= 2) & (y == p)).sum())}


def nat_weights(y, reg):
    nat = {int(k): v for k, v in reg["natural_prevalence_eyepacs"].items()}
    obs = pd.Series(y).value_counts(normalize=True)
    return np.array([nat[g] / obs[g] for g in y])


def load_pair(kind):
    """kind: 'ayar' | 'sakli' (disk havuzu) | 'eyepacs_val' | 'aptos_val'. Döner: y, referans tahmini, 512 olasılıkları."""
    if kind in ("ayar", "sakli"):
        k = pd.read_csv(OUT / "kume.csv")
        rr = pd.read_csv(OUT / "tahmin_referans.csv").set_index("image")
        q = pd.read_csv(OUT / "tahmin_512.csv").set_index("image")
        img = k[k.part == kind].image
        rr, q = rr.loc[img], q.loc[img]
    else:
        src = kind.split("_")[0]
        rr = pd.read_csv({"aptos": X.M.resolve("outputs/course_aptos_ft_seeds/predictions/val_42.csv"),
                          "eyepacs": X.M.EY_DIR / "val_new_predictions_referans.csv"}[src]).set_index("image")
        q = pd.read_csv(X.OUT / f"runs/r512_s42/best_val_{src}.csv").set_index("image").loc[rr.index]
    assert (rr.y_true.to_numpy() == q.y_true.to_numpy()).all()
    return rr.y_true.to_numpy(), rr[P].to_numpy().argmax(1), q


def choose(y, rp, score, w, e0_min, grid):
    best = None
    for t in grid:
        mt = metrics(y, apply(rp, score, t), w)
        if mt["e0_dogru"] / mt["e0_toplam"] < e0_min or not (mt["e1_precision_dogal"] >= PREC_FLOOR):
            continue
        key = (mt["e1_dogru"], mt["e1_precision_dogal"], t)
        if best is None or key > best[0]:
            best = (key, float(t), mt)
    return best


def cmd_fit(a):
    from sklearn.linear_model import LogisticRegression
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert not (OUT / "FROZEN.json").exists()
    y, rp, q = load_pair("ayar")
    w = nat_weights(y, reg)
    F, s = feats(q)
    m01 = np.isin(rp, [0, 1])
    lr = LogisticRegression(C=1.0).fit(F[m01], (y[m01] == 1).astype(int))
    z = lr.predict_proba(F)[:, 1]
    base = metrics(y, rp, w)
    e0_min = base["e0_dogru"] / base["e0_toplam"] - E0_MARGIN
    grid = np.round(np.arange(0.01, 1.0, 0.005), 3)
    t1 = choose(y, rp, s, w, e0_min, grid)
    t2 = choose(y, rp, z, w, e0_min, grid)
    fr = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "e0_min_oran_ayar": e0_min, "referans_ayar": base,
          "tek_esik": None if t1 is None else {"t": t1[1], "ayar": t1[2]},
          "karar_katmani": None if t2 is None else {"u": t2[1], "coef": lr.coef_.ravel().tolist(),
                                                    "intercept": float(lr.intercept_[0]), "ayar": t2[2]},
          "not": "eşikler yalnızca AYAR yarısında seçildi; SAKLI ve doğrulama kümelerine bakılmadan donduruldu"}
    save_json(fr, OUT / "FROZEN.json")
    print(json.dumps(fr, ensure_ascii=False, indent=1, default=float))


def cmd_evaluate(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    fr = json.load(open(OUT / "FROZEN.json", encoding="utf-8"))
    rows = []
    for kind, label in (("sakli", "EyePACS SAKLI (temiz)"), ("eyepacs_val", "EyePACS yeni doğrulama (keşifsel)"),
                        ("aptos_val", "APTOS doğrulama (keşifsel)")):
        y, rp, q = load_pair(kind)
        w = nat_weights(y, reg) if kind == "sakli" else None
        F, s = feats(q)
        rules = {"referans": rp}
        if fr["tek_esik"]:
            rules["tek eşik"] = apply(rp, s, fr["tek_esik"]["t"])
        if fr["karar_katmani"]:
            k = fr["karar_katmani"]
            z = 1 / (1 + np.exp(-(F @ np.array(k["coef"]) + k["intercept"])))
            rules["karar katmanı"] = apply(rp, z, k["u"])
        for rn, p in rules.items():
            mt = metrics(y, p, w)
            prec_key = "e1_precision_dogal" if kind == "sakli" else "e1_precision"
            rows.append({"küme": label, "kural": rn, **mt,
                         f"precision ≥ {PREC_FLOOR}": bool(mt[prec_key] >= PREC_FLOOR),
                         **({"APTOS e1 prec ≥ 0,74": bool(mt["e1_precision"] >= 0.74)} if kind == "aptos_val" else {})})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "karsilastirma.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "infer", "fit", "evaluate"])
    a = ap.parse_args()
    {"register": cmd_register, "infer": cmd_infer, "fit": cmd_fit, "evaluate": cmd_evaluate}[a.cmd](a)
