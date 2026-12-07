"""Çözünürlük deneyi: R-FL (ResNet50 + Focal), 1.740 görüntülük eğitim listesi, 224×224 ↔ 384×384, tohum 42/43/44.

Alt komutlar (sırayla):
  select   : 300 hastalık yeni karşılaştırma kümesini (EyePACS, hiç kullanılmamış hastalar) sabit kuralla seçer
  extract  : yalnızca seçilen görüntüleri arşivden çıkarır ve kalite kontrolünden geçirir
  prepare  : kopya taraması; iki çözünürlükte aynı protokolle önbellek; koşu manifestleri
  lock     : eğitimden önce listeleri, protokolü ve ana ölçütü kilitler
  train    : 6 koşu (2 çözünürlük × 3 tohum), sırayla, ayrı süreçlerde
  evaluate : karşılaştırma kümesinde ana/ikincil ölçütler, tohum bazında ve ortalama, hasta bazlı bootstrap

Ön işleme protokolü (iki çözünürlükte aynı, orijinalden):
  cv2.imread(IMREAD_COLOR, tam çözünürlük) → siyah kenar kırpma (eşik 10) → kare dolgu → cv2.resize(S×S, INTER_AREA) → PNG.
  img_size = S olduğundan DataLoader'daki T.Resize özdeşliktir. Mevcut 224 koşusu (256 ara önbellek + ikinci küçültme,
  >3 MB dosyalarda yarı çözünürlükte okuma) bu protokole uymadığı için KULLANILMAZ; 224 de yeniden eğitilir.
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.preprocess import crop_pad_resize
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_pilot_images import PARTS, MultiPart, check_image  # noqa: E402

SEL_SEED = 2029
QUOTA = {1: 140, 0: 100, 2: 60}  # hastanın max(sol, sağ) evresi → hasta sayısı (doldurma sırası 1, 0, 2)
RES = [224, 384]
SEEDS = [42, 43, 44]
OUT = resolve("outputs/course_res384")
PILOT = resolve("outputs/pilot1200")
EXT = resolve("outputs/course_extended_eval")
EXP = resolve("outputs/course_rfl_expanded")
ST = resolve("outputs/course_rfl_stage12")
LABELS = Path("C:/dr_data/raw/eyepacs/trainLabels.csv")
IMG_DIR = Path("C:/dr_data/raw/eyepacs/train")
CACHE = Path("C:/dr_data/processed/course_res384")
CONFIG = "configs/course_res384.yaml"
COLS = ["image", "patient_id", "eye", "label", "split"]
PRIMARY = "AUC_1v0: skor = p1/(p0+p1), yalnız gerçek evre 0 ve 1 görüntüleri, karşılaştırma kümesi"


def sha_df(df):
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def run_name(res, seed):
    return f"r{res}_s{seed}"


def excluded_patients():
    s = {"pilot_split": PILOT / "manifests/pilot1200_split.csv", "pilot_excluded": PILOT / "manifests/pilot1200_excluded.csv",
         "ekA": EXT / "manifest.csv", "ekA_excluded": EXT / "excluded_patients.csv",
         "exp_new": EXP / "new_train_selection.csv", "exp_excluded": EXP / "excluded_patients.csv",
         "st_new": ST / "new_train_selection.csv", "st_excluded": ST / "excluded_patients.csv"}
    return {k: set(pd.read_csv(v)["patient_id"].astype(int)) for k, v in s.items()}


# ----------------------------------------------------------------------------- seçim
def cmd_select(a):
    lab = pd.read_csv(LABELS)
    lab["patient_id"] = lab["image"].str.split("_").str[0].astype(int)
    lab["eye"] = lab["image"].str.split("_").str[1]
    per = lab.groupby("patient_id").agg(n=("eye", "nunique"), stratum=("level", "max"))
    ex = excluded_patients()
    all_ex = set().union(*ex.values())
    own_f = OUT / "excluded_patients.csv"
    own = set(pd.read_csv(own_f)["patient_id"].astype(int)) if own_f.exists() else set()
    pool = per[(per["n"] == 2) & ~per.index.isin(all_ex)]
    rng = np.random.default_rng(SEL_SEED)
    picks, stratum_of = [], {}
    for k in QUOTA:  # 1, 0, 2
        cand = [int(p) for p in rng.permutation(np.sort(pool.index[pool["stratum"] == k].to_numpy())) if int(p) not in own]
        picks += cand[:QUOTA[k]]
        stratum_of.update({p: k for p in cand[:QUOTA[k]]})
    sel = lab[lab["patient_id"].isin(picks)].rename(columns={"level": "label"}).copy()
    sel["stratum"] = sel["patient_id"].map(stratum_of)
    sel["split"] = "dev"
    sel = sel[["image", "patient_id", "eye", "label", "stratum", "split"]].sort_values(["stratum", "patient_id", "eye"]).reset_index(drop=True)
    assert len(sel) == 600 and not (set(sel.patient_id) & all_ex)
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "dev_selection.csv", index=False)
    reg = {
        "status": "karşılaştırma kümesi, tohumlar, ön işleme protokolü ve ölçütler eğitimden önce kaydedildi",
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_seed": SEL_SEED,
        "dev_rules": {"pool": "iki gözü olan, daha önce hiçbir kümede kullanılmamış/dışlanmamış EyePACS hastaları",
                      "strata_patients": {str(k): v for k, v in QUOTA.items()}, "stratum": "hasta max(sol, sağ) evresi",
                      "order": f"tabaka içinde sıralı ID → np.random.default_rng({SEL_SEED}).permutation (sıra 1, 0, 2)",
                      "quality_duplicates": "pilotla aynı kalite ve kopya kuralı; eğitim 1.740, doğrulama 180, iç test 180, Ek A 500, APTOS 498'e karşı",
                      "replacement": "takılan hasta iki gözüyle çıkarılır; aynı tabakadan sıradaki aday girer"},
        "pool_patients_by_stratum": {int(k): int(v) for k, v in pool["stratum"].value_counts().sort_index().items()},
        "excluded_patient_sets": {k: len(v) for k, v in ex.items()},
        "training": {"train_list": "outputs/course_rfl_stage12 (1.740 eğitim)", "model": "ResNet50 + Focal (γ=2)",
                     "resolutions": RES, "seeds": SEEDS, "selection": "mevcut 180 görüntülük doğrulama, val MAE (eşitlikte QWK)",
                     "other": "pilot1200.yaml ile aynı (AdamW 1e-4, wd 1e-2, batch 16, hflip + 15° döndürme, val_loss erken durdurma sabır 5)"},
        "preprocessing": "orijinal tam çözünürlük → siyah kenar kırpma → kare dolgu → INTER_AREA ile tek adımda S×S; img_size = S",
        "primary_metric": PRIMARY,
        "primary_comparison": "3 tohum ortalaması: AUC(384) − AUC(224); %95 GA hasta bazlı eşleştirilmiş bootstrap (2.000, seed 2026)",
        "target": "ortalama AUC_1v0 ≥ 0,65",
        "decision_rule": {"işe yaradı": "384 ortalama AUC ≥ 0,65 VE fark GA'sı 0'ı içermiyor (>0) VE 3 tohum eşleşmesinde de 384 > 224",
                          "işe yaramadı": "fark GA'sı üst sınırı ≤ 0 ya da 384 ortalama AUC < 0,60 ve fark GA'sı 0'ı içeriyor",
                          "belirsiz": "diğer durumlar (ör. fark > 0 ama GA 0'ı içeriyor veya tohumlar çelişiyor)"},
        "secondary": ["evre 1 recall", "evre 1 precision (ham ve tabaka ağırlıklı)", "gerçek evre 0 → tahmin 1 sayısı",
                      "macro-F1", "≥2 evre sapma", "doğruluk", "AUC_1v0 (p1) ve AUC_1v0 (1 − p0)"],
        "dev_counts": {"patients": int(sel.patient_id.nunique()), "images_by_grade": {int(k): int(v) for k, v in sel.label.value_counts().reindex(range(5), fill_value=0).items()}},
        "own_replacements": pd.read_csv(own_f).to_dict("records") if own_f.exists() else [],
        "dev_selection_sha256": sha256_file(OUT / "dev_selection.csv"),
    }
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("pool_patients_by_stratum", "dev_counts", "own_replacements")}, ensure_ascii=False))


def _exclude(new):
    f = OUT / "excluded_patients.csv"
    prev = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["patient_id", "reason"])
    pd.concat([prev, new]).drop_duplicates("patient_id").to_csv(f, index=False)


def cmd_extract(a):
    sel = pd.read_csv(OUT / "dev_selection.csv")
    mp = MultiPart(PARTS)
    rows = []
    with zipfile.ZipFile(io.BufferedReader(mp, buffer_size=1 << 20)) as z:
        for img in sel["image"]:
            dst = IMG_DIR / f"{img}.jpeg"
            zi = z.getinfo(f"train/{img}.jpeg")
            if not (dst.exists() and dst.stat().st_size == zi.file_size):
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(z.read(zi))
                tmp.replace(dst)
            r = check_image(dst)
            r.update({"image": img, "bytes": dst.stat().st_size})
            rows.append(r)
    mp.close()
    chk = pd.DataFrame(rows).merge(sel, on="image")
    chk.to_csv(OUT / "image_check.csv", index=False)
    lab = pd.read_csv(LABELS).set_index("image")["level"]
    mism = int((chk["label"] != chk["image"].map(lab)).sum())
    bad = chk[~chk["ok"].astype(bool)]
    print(f"çıkarılan {len(chk)}, geçerli {len(chk) - len(bad)}, geçersiz {len(bad)}, etiket uyuşmazlığı {mism}, {chk['bytes'].sum() / 2**30:.3f} GiB")
    if len(bad):
        _exclude(bad.groupby("patient_id")["reason"].apply(lambda s: "kalite: " + "; ".join(s)).reset_index())
        print(bad[["image", "label", "reason"]].to_string(index=False))
        sys.exit(3)
    if mism:
        sys.exit(4)


# ----------------------------------------------------------------------------- önbellek + manifest
def _cache_one(item):
    image, path, outs = item
    if all(os.path.exists(o) for o in outs.values()):
        return
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # tam çözünürlük, iki boyut için aynı kaynak
    if img is None:
        raise IOError(path)
    for s, o in outs.items():
        if not os.path.exists(o):
            cv2.imwrite(o, crop_pad_resize(img, s))


def cache_both(df):
    for s in RES:
        (CACHE / str(s)).mkdir(parents=True, exist_ok=True)
    items = [(i, p, {s: str(CACHE / str(s) / f"{i}.png") for s in RES}) for i, p in zip(df["image"], df["path"])]
    with Pool(8) as pool:
        pool.map(_cache_one, items, chunksize=16)
    return {s: [str(CACHE / str(s) / f"{i}.png") for i in df["image"]] for s in RES}


def sets_frames():
    st = pd.read_csv(ST / "manifests/eyepacs_manifest.csv")
    dev = pd.read_csv(OUT / "dev_selection.csv")
    dev["path"] = [str(IMG_DIR / f"{i}.jpeg") for i in dev["image"]]
    return {"eyepacs": st, "dev": dev, "aptos": pd.read_csv(ST / "manifests/aptos_external_manifest.csv"),
            "ekA": pd.read_csv(EXT / "manifest.csv")}


def cmd_prepare(a):
    from drgrade.dedup import scan_cross_dataset

    cfg = load_config(CONFIG)
    d = cfg["data"]
    kw = dict(phash_strict=int(d["dedup"]["phash_strict"]), phash_candidate=int(d["dedup"]["phash_candidate"]),
              ncc_threshold=float(d["dedup"]["ncc_threshold"]), top_k=int(d["dedup"]["top_k"]),
              workers=int(d.get("workers", 4)), internal_check=False)
    f = sets_frames()
    dev = f["dev"]
    ref = pd.concat([f["eyepacs"][["image", "path", "label", "split", "patient_id"]],
                     f["ekA"].assign(split="ekA")[["image", "path", "label", "split", "patient_id"]]], ignore_index=True)
    scan_cross_dataset(ref, dev[["image", "label", "path"]], OUT / "dedup_vs_existing", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_existing/aptos_removed.csv")
    r1 = r1.assign(new_image=r1["aptos_image"], other=r1["eyepacs_image"] + " (" + r1["eyepacs_split"] + ")")
    scan_cross_dataset(dev[["image", "path", "label", "split", "patient_id"]], f["aptos"][["image", "label", "path"]], OUT / "dedup_vs_aptos", **kw)
    r2 = pd.read_csv(OUT / "dedup_vs_aptos/aptos_removed.csv")
    r2 = r2.assign(new_image=r2["eyepacs_image"], other="APTOS " + r2["aptos_image"])
    hits = pd.concat([r1[["new_image", "other", "reason", "hamming", "ncc_highpass"]], r2[["new_image", "other", "reason", "hamming", "ncc_highpass"]]])
    print(f"kopya taraması: mevcut EyePACS ile {len(r1)}, APTOS ile {len(r2)} eşleşme")
    if len(hits):
        pid = dev.set_index("image")["patient_id"]
        ex = hits.assign(patient_id=hits["new_image"].map(pid))
        ex["reason"] = "kopya: " + ex["reason"] + " ~ " + ex["other"]
        _exclude(ex[["patient_id", "reason"]])
        print(hits.to_string(index=False))
        sys.exit(3)
    # iki çözünürlükte önbellek (aynı protokol) ve koşu manifestleri
    mdir = OUT / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    for name, df in f.items():
        paths = cache_both(df)
        for s in RES:
            out = df.copy()
            out["cached_path"] = paths[s]
            out.to_csv(mdir / f"{name}_{s}.csv", index=False)
    for s in RES:
        for seed in SEEDS:
            rd = OUT / "runs" / run_name(s, seed) / "manifests"
            rd.mkdir(parents=True, exist_ok=True)
            m = pd.read_csv(mdir / f"eyepacs_{s}.csv")
            m.to_csv(rd / "eyepacs_manifest.csv", index=False)
            pd.read_csv(mdir / f"aptos_{s}.csv").to_csv(rd / "aptos_external_manifest.csv", index=False)
    # boyut kontrolü
    for s in RES:
        sz = {cv2.imread(p).shape for p in pd.read_csv(mdir / f"eyepacs_{s}.csv")["cached_path"].sample(20, random_state=0)}
        assert sz == {(s, s, 3)}, sz
    print("önbellek ve manifestler hazır:", {s: len(pd.read_csv(mdir / f"eyepacs_{s}.csv")) for s in RES})


def cmd_lock(a):
    f = sets_frames()
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert reg["dev_selection_sha256"] == sha256_file(OUT / "dev_selection.csv"), "liste kayıttan sonra değişmiş"
    st, dev = f["eyepacs"], f["dev"]
    checks = {}
    for k, other in (("train", st[st.split == "train"]), ("val", st[st.split == "val"]), ("ic_test", st[st.split == "test"]),
                     ("ekA", f["ekA"])):
        checks[f"patient_overlap_{k}"] = len(set(dev.patient_id) & set(other.patient_id))
        checks[f"image_overlap_{k}"] = len(set(dev.image) & set(other.image))
    checks["image_overlap_aptos"] = len(set(dev.image) & set(f["aptos"].image))
    checks["patient_overlap_all_previous_sets"] = len(set(dev.patient_id) & set().union(*excluded_patients().values()))
    assert all(v == 0 for v in checks.values()), checks
    for s in RES:
        m = pd.read_csv(OUT / f"manifests/eyepacs_{s}.csv")
        assert sha_df(m[COLS].sort_values("image")) == sha_df(st[COLS].sort_values("image")), "eğitim/doğrulama/test listesi değişmiş"
    assert not any((OUT / "runs" / run_name(s, sd) / "runs").exists() for s in RES for sd in SEEDS), "eğitim kilitten önce başlamamalı"
    lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "overlap_checks": checks,
            "train_val_test_sha256": sha_df(st[COLS].sort_values("image")),
            "dev_sha256": sha_df(dev[["image", "patient_id", "eye", "label", "stratum"]].sort_values("image")),
            "dev_counts": {"patients": int(dev.patient_id.nunique()), "images_by_grade": {int(k): int(v) for k, v in dev.label.value_counts().reindex(range(5), fill_value=0).items()},
                           "patients_by_stratum": {int(k): int(v) for k, v in dev.groupby("stratum").patient_id.nunique().items()}},
            "imagenet_weights_sha256": sha256_file(Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"),
            "primary_metric": PRIMARY, "target": 0.65}
    save_json(lock, OUT / "LOCK.json")
    print(json.dumps(lock, ensure_ascii=False, indent=1))


def cmd_train(a):
    py = sys.executable
    for s in RES:
        for seed in SEEDS:
            rd = OUT / "runs" / run_name(s, seed)
            if (rd / "runs/R-FL/DONE.json").exists():
                continue
            cmd = [py, "scripts/train.py", "--config", CONFIG, "--backbone", "resnet50", "--loss", "focal",
                   f"paths.output={rd.relative_to(resolve('.')).as_posix()}", f"data.img_size={s}", f"seed={seed}"]
            print(">>", " ".join(cmd[1:]), flush=True)
            with open(rd / "train_log.txt", "w", encoding="utf-8") as log:
                r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=resolve("."))
            if r.returncode:
                raise SystemExit(f"{run_name(s, seed)} hata {r.returncode}")
            dj = json.load(open(rd / "runs/R-FL/DONE.json", encoding="utf-8"))
            print(f"   {run_name(s, seed)}: {dj['epochs_run']} epoch, seçilen {dj['best_epoch']}, val MAE {dj['best_val']['mae']:.3f}", flush=True)


# ----------------------------------------------------------------------------- değerlendirme
def auc(y, s):
    """Mann–Whitney AUC (bağlar 0,5)."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metric_row(y, pr, P, w=None):
    from drgrade.metrics import compute_metrics
    m01 = np.isin(y, [0, 1])
    y01 = y[m01] == 1
    p0, p1 = P[m01, 0], P[m01, 1]
    mt = compute_metrics(y, pr)
    pred1 = pr == 1
    out = {"AUC_1v0": auc(y01, p1 / np.clip(p0 + p1, 1e-12, None)), "AUC_1v0_p1": auc(y01, p1), "AUC_1v0_1-p0": auc(y01, 1 - p0),
           "recall_1": float((pr[y == 1] == 1).mean()), "precision_1": float((y[pred1] == 1).mean()) if pred1.any() else np.nan,
           "tahmin1_toplam": int(pred1.sum()), "tahmin1_dogru": int((pred1 & (y == 1)).sum()),
           "gercek0_tahmin1": int(((y == 0) & pred1).sum()), "gercek0_n": int((y == 0).sum()),
           "gercek1_n": int((y == 1).sum()), "macro_f1": mt["macro_f1"], "severe_error_rate": mt["severe_error_rate"],
           "accuracy": mt["accuracy"], "mae": mt["mae"]}
    if w is not None:  # tabaka ağırlıklı precision (havuzdaki 0/1/2 tabakalarının doğal oranına göre)
        tp = (w * (pred1 & (y == 1))).sum()
        out["precision_1_agirlikli"] = float(tp / (w * pred1).sum()) if pred1.any() else np.nan
    return out


def cmd_evaluate(a):
    import torch

    from drgrade.evaluate import _predict_df
    from drgrade.models import DRModel

    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    froz = {}
    preds = {}
    for s in RES:
        cfg = load_config(CONFIG, [f"data.img_size={s}", "train.num_workers=0"])
        sets = {"dev": pd.read_csv(OUT / f"manifests/dev_{s}.csv")}
        st = pd.read_csv(OUT / f"manifests/eyepacs_{s}.csv")
        sets["dogrulama"], sets["ic_test"] = st[st.split == "val"].reset_index(drop=True), st[st.split == "test"].reset_index(drop=True)
        sets["aptos"], sets["ekA"] = pd.read_csv(OUT / f"manifests/aptos_{s}.csv"), pd.read_csv(OUT / f"manifests/ekA_{s}.csv")
        assert sha_df(sets["dev"][["image", "patient_id", "eye", "label", "stratum"]].sort_values("image")) == lock["dev_sha256"]
        for seed in SEEDS:
            rn = run_name(s, seed)
            p = OUT / "runs" / rn / "runs/R-FL/best.pt"
            froz[rn] = sha256_file(p)
            ck = torch.load(p, map_location=device, weights_only=False)
            m = DRModel(ck["backbone"], ck["head"], pretrained=False).to(device)
            m.load_state_dict(ck["model"])
            for sname, df in sets.items():
                o = _predict_df(m, df, ck["head"], cfg, device, device.type == "cuda").set_index("image").loc[df["image"]].reset_index()
                o.to_csv(pdir / f"{rn}_{sname}.csv", index=False)
                preds[(s, seed, sname)] = o
            del m
    save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoints_sha256": froz}, OUT / "FROZEN.json")

    dev = pd.read_csv(OUT / "manifests/dev_224.csv")
    pool = {int(k): v for k, v in reg["pool_patients_by_stratum"].items()}
    npat = dev.groupby("stratum").patient_id.nunique()
    w = dev["stratum"].map(lambda k: pool[k] / npat[k]).to_numpy()
    rows = []
    for (s, seed, sname), o in preds.items():
        y, pr, P = o.y_true.to_numpy(), o.y_pred.to_numpy(), o[[f"prob_{k}" for k in range(5)]].to_numpy()
        rows.append({"küme": sname, "çözünürlük": s, "tohum": seed, **metric_row(y, pr, P, w if sname == "dev" else None)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "metrics_per_seed.csv", index=False)
    mean = res.groupby(["küme", "çözünürlük"]).mean(numeric_only=True).drop(columns="tohum").reset_index()
    mean.to_csv(OUT / "metrics_mean_over_seeds.csv", index=False)

    # hasta bazlı eşleştirilmiş bootstrap: 3 tohum ortalaması (384) − (224); her tohum çifti ayrı
    y = dev.label.to_numpy()
    pid = dev.patient_id.to_numpy()
    uniq, inv = np.unique(pid, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    D = {(s, sd): preds[(s, sd, "dev")] for s in RES for sd in SEEDS}
    for k, o in D.items():
        assert (o.image.to_numpy() == dev.image.to_numpy()).all()
    def stats(idx):
        out = {}
        for (s, sd), o in D.items():
            yy, pr, P = y[idx], o.y_pred.to_numpy()[idx], o[[f"prob_{k}" for k in range(5)]].to_numpy()[idx]
            m01 = np.isin(yy, [0, 1])
            out[(s, sd)] = {"AUC_1v0": auc(yy[m01] == 1, P[m01, 1] / np.clip(P[m01, 0] + P[m01, 1], 1e-12, None)),
                            "recall_1": (pr[yy == 1] == 1).mean(), "precision_1": (yy[pr == 1] == 1).mean() if (pr == 1).any() else np.nan,
                            "gercek0_tahmin1_oran": ((yy == 0) & (pr == 1)).sum() / max((yy == 0).sum(), 1),
                            "macro_f1": None, "severe_error_rate": (np.abs(yy - pr) >= 2).mean(), "accuracy": (yy == pr).mean()}
            from drgrade.metrics import macro_f1_from_cm, confusion
            out[(s, sd)]["macro_f1"] = macro_f1_from_cm(confusion(yy, pr))
        return out
    metrics = ["AUC_1v0", "recall_1", "precision_1", "gercek0_tahmin1_oran", "macro_f1", "severe_error_rate", "accuracy"]
    point = stats(np.arange(len(y)))
    rng = np.random.default_rng(int(load_config(CONFIG)["report"]["boot_seed"]))
    B = int(load_config(CONFIG)["report"]["n_boot"])
    boots = []
    for _ in range(B):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        boots.append(stats(idx))
    brow = []
    for mname in metrics:
        comps = {"ortalama (3 tohum)": [(384, sd) for sd in SEEDS]}
        for label, pairs in [("ortalama (3 tohum)", None)] + [(f"tohum {sd}", sd) for sd in SEEDS]:
            def diff(st_):
                if pairs is None:
                    a384 = np.nanmean([st_[(384, sd)][mname] for sd in SEEDS])
                    a224 = np.nanmean([st_[(224, sd)][mname] for sd in SEEDS])
                    return a384, a224
                return st_[(384, pairs)][mname], st_[(224, pairs)][mname]
            b384, b224 = diff(point)
            dd = np.array([np.subtract(*diff(bs)) for bs in boots], float)
            dd = dd[~np.isnan(dd)]
            lo, hi = np.quantile(dd, [0.025, 0.975])
            brow.append({"ölçüt": mname, "karşılaştırma": label, "224": b224, "384": b384, "fark_384-224": b384 - b224,
                         "ga_alt": lo, "ga_üst": hi, "ga_0_içermiyor": bool(lo > 0 or hi < 0)})
        _ = comps
    boot = pd.DataFrame(brow)
    boot.to_csv(OUT / "bootstrap_384_minus_224_dev.csv", index=False)
    # karar kuralı (ön kayıtlı)
    r = boot[(boot["ölçüt"] == "AUC_1v0") & (boot["karşılaştırma"] == "ortalama (3 tohum)")].iloc[0]
    seeds_agree = all(point[(384, sd)]["AUC_1v0"] > point[(224, sd)]["AUC_1v0"] for sd in SEEDS)
    if r["384"] >= 0.65 and r["ga_alt"] > 0 and seeds_agree:
        verdict = "işe yaradı"
    elif r["ga_üst"] <= 0 or (r["384"] < 0.60 and r["ga_alt"] <= 0 <= r["ga_üst"]):
        verdict = "işe yaramadı"
    else:
        verdict = "belirsiz"
    save_json({"verdict": verdict, "auc_384_mean": r["384"], "auc_224_mean": r["224"], "diff": r["fark_384-224"],
               "ci": [r["ga_alt"], r["ga_üst"]], "all_seeds_384_gt_224": seeds_agree}, OUT / "DECISION.json")
    # karışıklık matrisleri (dev)
    cm_rows = []
    for (s, sd), o in D.items():
        cm = pd.crosstab(pd.Categorical(o.y_true, categories=range(5)), pd.Categorical(o.y_pred, categories=range(5)), dropna=False)
        for g in range(5):
            cm_rows.append({"çözünürlük": s, "tohum": sd, "gerçek": g, **{f"tahmin_{j}": int(cm.loc[g, j]) for j in range(5)}})
    pd.DataFrame(cm_rows).to_csv(OUT / "confusion_dev.csv", index=False)
    pd.set_option("display.width", 260)
    print(res[res["küme"] == "dev"].round(3).to_string(index=False))
    print(mean.round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))
    print("KARAR:", verdict, "| tüm tohumlarda 384 > 224:", seeds_agree)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "extract", "prepare", "lock", "train", "evaluate"])
    a = ap.parse_args()
    {"select": cmd_select, "extract": cmd_extract, "prepare": cmd_prepare, "lock": cmd_lock,
     "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
