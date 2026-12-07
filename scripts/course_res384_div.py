"""Ek deney: daha çeşitli evre 1 verisiyle R-FL 384×384 (3 tohum); karşılaştırma: mevcut 384 modelleri (course_res384).

Alt komutlar: select → extract → prepare → lock → train → evaluate

Önceden sabit kurallar:
  * Havuz: iki gözü olan EyePACS hastaları; daha önce herhangi bir kümede kullanılan/dışlanan hastalar (pilot, Ek A,
    iki ek deney, course_res384 karşılaştırma kümesi ve dışlananları) HARİÇ.
  * Tabakalar (göz çifti evreleri): {0,1}, {1,1}, {1,2}. Kota EyePACS'in tamamındaki oranla (842 : 600 : 393) → 115 / 82 / 53 hasta
    = 250 hasta / 500 görüntü. İki göz birlikte eğitime girer, her göz kendi etiketiyle.
  * Sıra: tabaka içinde sıralı ID → np.random.default_rng(2031).permutation (tabaka sırası 0-1, 1-1, 1-2).
  * Kalite/kopya kuralı öncekilerle aynı (mevcut 2.700 EyePACS görüntüsü + APTOS 498'e karşı); takılan hasta yedekle değişir.
  * Eğitim: course_res384 ile aynı protokol (384×384, orijinalden tek adımda küçültme), ResNet50 + Focal (γ=2),
    aynı ImageNet ağırlıkları, tohum 42/43/44, val_loss erken durdurma (sabır 5), seçim: mevcut doğrulama (180), val MAE.
  * Ana ölçüt: karşılaştırma kümesinde (course_res384 dev, 600) AUC_1v0 (p1/(p0+p1)), 3 tohum ortalaması, yeni − mevcut 384;
    hasta bazlı bootstrap. Eşikli karşılaştırma: eşik mevcut doğrulama kümesinin evre 0 görüntülerinde (FA %10) belirlenir.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_res384 as R  # noqa: E402
from course_res384_threshold import five_class, score, summarize  # noqa: E402

SEL_SEED = 2031
TIERS = [("0-1", 115), ("1-1", 82), ("1-2", 53)]
SEEDS = [42, 43, 44]
OUT = resolve("outputs/course_res384_div")
RES_OUT = resolve("outputs/course_res384")
CACHE = Path("C:/dr_data/processed/course_res384_div/384")
CONFIG = "configs/course_res384.yaml"
COLS = R.COLS
P = [f"prob_{k}" for k in range(5)]


def all_excluded():
    ex = R.excluded_patients()
    ex["res384_dev"] = set(pd.read_csv(RES_OUT / "dev_selection.csv").patient_id)
    ex["res384_excluded"] = set(pd.read_csv(RES_OUT / "excluded_patients.csv").patient_id)
    return ex


def cmd_select(a):
    lab = pd.read_csv(R.LABELS)
    lab["patient_id"] = lab["image"].str.split("_").str[0].astype(int)
    lab["eye"] = lab["image"].str.split("_").str[1]
    per = lab.groupby("patient_id").agg(n=("eye", "nunique"), lo=("level", "min"), hi=("level", "max"))
    per = per[per.n == 2]
    per["pair"] = per.lo.astype(str) + "-" + per.hi.astype(str)
    ex = all_excluded()
    all_ex = set().union(*ex.values())
    own_f = OUT / "excluded_patients.csv"
    own = set(pd.read_csv(own_f).patient_id.astype(int)) if own_f.exists() else set()
    pool = per[~per.index.isin(all_ex)]
    rng = np.random.default_rng(SEL_SEED)
    picks, tier_of = [], {}
    for name, n in TIERS:
        cand = [int(p) for p in rng.permutation(np.sort(pool.index[pool.pair == name].to_numpy())) if int(p) not in own]
        picks += cand[:n]
        tier_of.update({p: name for p in cand[:n]})
    sel = lab[lab.patient_id.isin(picks)].rename(columns={"level": "label"}).copy()
    sel["stratum"] = sel.patient_id.map(tier_of)
    sel["split"] = "train"
    sel = sel[["image", "patient_id", "eye", "label", "stratum", "split"]].sort_values(["stratum", "patient_id", "eye"]).reset_index(drop=True)
    assert len(sel) == 500 and not (set(sel.patient_id) & all_ex)
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "new_train_selection.csv", index=False)
    by = sel.label.value_counts().reindex(range(5), fill_value=0)
    reg = {"status": "seçim kuralı, tohum ve liste eğitimden önce kaydedildi; model tahminleri kullanılmadı",
           "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_seed": SEL_SEED,
           "tiers_patients": dict(TIERS), "tier_rationale": "EyePACS'in tamamında evre 1 gözü olan hastaların göz çifti oranı 842:600:393",
           "pool_by_pair": {k: int(v) for k, v in pool.pair.value_counts().items() if k in dict(TIERS)},
           "excluded_patient_sets": {k: len(v) for k, v in ex.items()},
           "own_replacements": pd.read_csv(own_f).to_dict("records") if own_f.exists() else [],
           "new_images_by_grade": {int(k): int(v) for k, v in by.items()},
           "grade1_distinct_patients": int(sel.loc[sel.label == 1, "patient_id"].nunique()),
           "training": "course_res384 protokolü, 384×384, ResNet50 + Focal γ=2, ImageNet resnet50-11ad3fa6, tohum 42/43/44, "
                       "val_loss erken durdurma sabır 5, seçim val MAE (mevcut 180 doğrulama)",
           "primary_metric": "karşılaştırma kümesi (course_res384 dev, 600) AUC_1v0, 3 tohum ortalaması, yeni − mevcut 384, hasta bazlı bootstrap",
           "threshold_rule": "eşikli karşılaştırmada eşik mevcut doğrulamanın 128 evre 0 görüntüsünde FA %10 olacak şekilde, model başına",
           "selection_sha256": sha256_file(OUT / "new_train_selection.csv")}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("pool_by_pair", "new_images_by_grade", "grade1_distinct_patients", "own_replacements")}, ensure_ascii=False))


def cmd_extract(a):
    # course_res384.cmd_extract ile aynı mantık; yalnız dosya adları farklı
    R.OUT, sel_name = OUT, "new_train_selection.csv"
    sel = pd.read_csv(OUT / sel_name)
    (OUT / "dev_selection.csv").write_text(sel.to_csv(index=False), encoding="utf-8")  # geçici: R.cmd_extract bu adı okur
    try:
        R.cmd_extract(a)
    finally:
        (OUT / "dev_selection.csv").unlink(missing_ok=True)


def cmd_prepare(a):
    from drgrade.dedup import scan_cross_dataset

    cfg = load_config(CONFIG)
    d = cfg["data"]
    kw = dict(phash_strict=int(d["dedup"]["phash_strict"]), phash_candidate=int(d["dedup"]["phash_candidate"]),
              ncc_threshold=float(d["dedup"]["ncc_threshold"]), top_k=int(d["dedup"]["top_k"]),
              workers=int(d.get("workers", 4)), internal_check=False)
    sel = pd.read_csv(OUT / "new_train_selection.csv")
    sel["path"] = [str(R.IMG_DIR / f"{i}.jpeg") for i in sel.image]
    base = pd.read_csv(RES_OUT / "manifests/eyepacs_384.csv")
    dev = pd.read_csv(RES_OUT / "manifests/dev_384.csv")
    eka = pd.read_csv(RES_OUT / "manifests/ekA_384.csv")
    aptos = pd.read_csv(RES_OUT / "manifests/aptos_384.csv")
    ref = pd.concat([base[["image", "path", "label", "split", "patient_id"]],
                     dev.assign(split="dev")[["image", "path", "label", "split", "patient_id"]],
                     eka.assign(split="ekA")[["image", "path", "label", "split", "patient_id"]]], ignore_index=True)
    scan_cross_dataset(ref, sel[["image", "label", "path"]], OUT / "dedup_vs_existing", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_existing/aptos_removed.csv")
    r1 = r1.assign(new_image=r1["aptos_image"], other=r1["eyepacs_image"] + " (" + r1["eyepacs_split"] + ")")
    scan_cross_dataset(sel[["image", "path", "label", "split", "patient_id"]], aptos[["image", "label", "path"]], OUT / "dedup_vs_aptos", **kw)
    r2 = pd.read_csv(OUT / "dedup_vs_aptos/aptos_removed.csv")
    r2 = r2.assign(new_image=r2["eyepacs_image"], other="APTOS " + r2["aptos_image"])
    hits = pd.concat([r1[["new_image", "other", "reason", "hamming", "ncc_highpass"]], r2[["new_image", "other", "reason", "hamming", "ncc_highpass"]]])
    print(f"kopya taraması: mevcut EyePACS ile {len(r1)}, APTOS ile {len(r2)} eşleşme")
    if len(hits):
        R.OUT = OUT
        pid = sel.set_index("image")["patient_id"]
        ex = hits.assign(patient_id=hits["new_image"].map(pid))
        ex["reason"] = "kopya: " + ex["reason"] + " ~ " + ex["other"]
        R._exclude(ex[["patient_id", "reason"]])
        print(hits.to_string(index=False))
        sys.exit(3)
    # önbellek: course_res384 ile aynı protokol (orijinal → kırp → kare → INTER_AREA 384)
    R.CACHE, R.RES = CACHE.parent, [384]
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = R.cache_both(sel)[384]
    new = sel.assign(cached_path=paths)
    man = pd.concat([base, new[base.columns.intersection(new.columns)]], ignore_index=True)
    assert man.image.is_unique and (man.groupby("patient_id").split.nunique() == 1).all()
    mdir = OUT / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    man.to_csv(mdir / "eyepacs_384.csv", index=False)
    new[COLS + ["stratum"]].to_csv(mdir / "new_train_images.csv", index=False)
    for seed in SEEDS:
        rd = OUT / "runs" / f"r384div_s{seed}" / "manifests"
        rd.mkdir(parents=True, exist_ok=True)
        man.to_csv(rd / "eyepacs_manifest.csv", index=False)
        aptos.to_csv(rd / "aptos_external_manifest.csv", index=False)
    import cv2
    assert {cv2.imread(p).shape for p in paths[:20]} == {(384, 384, 3)}
    cnt = lambda df: {"images": int(len(df)), "patients": int(df.patient_id.nunique()),
                      "images_by_grade": {int(k): int(v) for k, v in df.label.value_counts().reindex(range(5), fill_value=0).items()},
                      "patients_with_grade": {int(k): int(df.loc[df.label == k, "patient_id"].nunique()) for k in range(5)}}
    save_json({"egitim_1740": cnt(base[base.split == "train"]), "eklenen": cnt(new), "yeni_egitim": cnt(man[man.split == "train"]),
               "eklenen_goz_cifti": new.groupby("stratum").patient_id.nunique().to_dict()}, OUT / "split_counts_before_after.json")
    print("eğitim:", int((base.split == "train").sum()), "→", int((man.split == "train").sum()))


def cmd_lock(a):
    man = pd.read_csv(OUT / "manifests/eyepacs_384.csv")
    base = pd.read_csv(RES_OUT / "manifests/eyepacs_384.csv")
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert reg["selection_sha256"] == sha256_file(OUT / "new_train_selection.csv")
    for s in ("val", "test"):
        assert R.sha_df(man[man.split == s][COLS].sort_values("image")) == R.sha_df(base[base.split == s][COLS].sort_values("image")), s
    old_tr = base[base.split == "train"]
    assert R.sha_df(man[man.image.isin(old_tr.image)][COLS].sort_values("image")) == R.sha_df(old_tr[COLS].sort_values("image"))
    new = man[~man.image.isin(base.image)]
    others = {"val": base[base.split == "val"], "ic_test": base[base.split == "test"], "dev": pd.read_csv(RES_OUT / "manifests/dev_384.csv"),
              "ekA": pd.read_csv(RES_OUT / "manifests/ekA_384.csv"), "train_1740": old_tr}
    checks = {f"patient_overlap_{k}": len(set(new.patient_id) & set(v.patient_id)) for k, v in others.items()}
    checks.update({f"image_overlap_{k}": len(set(new.image) & set(v.image)) for k, v in others.items()})
    checks["image_overlap_aptos"] = len(set(new.image) & set(pd.read_csv(RES_OUT / "manifests/aptos_384.csv").image))
    assert all(v == 0 for v in checks.values()), checks
    assert not any((OUT / "runs" / f"r384div_s{s}" / "runs").exists() for s in SEEDS)
    lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "overlap_checks": checks,
            "manifest_sha256": R.sha_df(man[COLS].sort_values("image")),
            "counts": json.load(open(OUT / "split_counts_before_after.json", encoding="utf-8")),
            "imagenet_weights_sha256": sha256_file(Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"),
            "reference_384_checkpoints_sha256": json.load(open(RES_OUT / "FROZEN.json", encoding="utf-8"))["checkpoints_sha256"]}
    save_json(lock, OUT / "LOCK.json")
    print(json.dumps({k: lock[k] for k in ("locked_at", "overlap_checks", "manifest_sha256")}, ensure_ascii=False, indent=1))


def cmd_train(a):
    for seed in SEEDS:
        rd = OUT / "runs" / f"r384div_s{seed}"
        if (rd / "runs/R-FL/DONE.json").exists():
            continue
        cmd = [sys.executable, "scripts/train.py", "--config", CONFIG, "--backbone", "resnet50", "--loss", "focal",
               f"paths.output={rd.relative_to(resolve('.')).as_posix()}", "data.img_size=384", f"seed={seed}"]
        print(">>", " ".join(cmd[1:]), flush=True)
        with open(rd / "train_log.txt", "w", encoding="utf-8") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=resolve("."))
        if r.returncode:
            raise SystemExit(f"s{seed} hata {r.returncode}")
        dj = json.load(open(rd / "runs/R-FL/DONE.json", encoding="utf-8"))
        print(f"   s{seed}: {dj['epochs_run']} epoch, seçilen {dj['best_epoch']}, en düşük val loss epoch {dj['min_val_loss_epoch']}, "
              f"val MAE {dj['best_val']['mae']:.3f}", flush=True)


def cmd_evaluate(a):
    import torch

    from drgrade.evaluate import _predict_df
    from drgrade.models import DRModel

    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    for k, v in lock["reference_384_checkpoints_sha256"].items():
        assert sha256_file(RES_OUT / "runs" / k / "runs/R-FL/best.pt") == v, f"{k} değişmiş"
    cfg = load_config(CONFIG, ["data.img_size=384", "train.num_workers=0"])
    st = pd.read_csv(RES_OUT / "manifests/eyepacs_384.csv")
    sets = {"dev": pd.read_csv(RES_OUT / "manifests/dev_384.csv"), "dogrulama": st[st.split == "val"].reset_index(drop=True),
            "ic_test": st[st.split == "test"].reset_index(drop=True), "aptos": pd.read_csv(RES_OUT / "manifests/aptos_384.csv"),
            "ekA": pd.read_csv(RES_OUT / "manifests/ekA_384.csv")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    froz = {}
    for seed in SEEDS:
        p = OUT / "runs" / f"r384div_s{seed}" / "runs/R-FL/best.pt"
        froz[f"r384div_s{seed}"] = sha256_file(p)
        ck = torch.load(p, map_location=device, weights_only=False)
        m = DRModel(ck["backbone"], ck["head"], pretrained=False).to(device)
        m.load_state_dict(ck["model"])
        for sname, df in sets.items():
            o = _predict_df(m, df, ck["head"], cfg, device, device.type == "cuda").set_index("image").loc[df.image].reset_index()
            o.to_csv(pdir / f"r384div_s{seed}_{sname}.csv", index=False)
        del m
    save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoints_sha256": froz}, OUT / "FROZEN.json")

    # tahminler: eski = course_res384 r384_s*, yeni = r384div_s*
    def pred(kind, seed, sname):
        f = (RES_OUT / f"predictions/r384_s{seed}_{sname}.csv") if kind == "mevcut" else (pdir / f"r384div_s{seed}_{sname}.csv")
        return pd.read_csv(f)
    rows = []
    thr = {}
    for kind in ("mevcut", "yeni"):
        for seed in SEEDS:
            v = pred(kind, seed, "dogrulama")
            yv = v.y_true.to_numpy()
            am = v[P].to_numpy().argmax(1)
            s0 = np.sort(score(v)[(yv == 0) & np.isin(am, [0, 1])])[::-1]
            kmax = int(np.floor(0.10 * (yv == 0).sum()))
            thr[(kind, seed)] = np.nextafter(s0[kmax], np.inf) if kmax < len(s0) else -np.inf
            for sname in sets:
                o = pred(kind, seed, sname)
                y = o.y_true.to_numpy()
                m01 = np.isin(y, [0, 1])
                base_row = {"küme": sname, "model": kind, "tohum": seed, "AUC_1v0": R.auc(y[m01] == 1, score(o)[m01])}
                rows.append({**base_row, "kural": "en olası evre", **summarize(y, o.y_pred.to_numpy())})
                rows.append({**base_row, "kural": "eşik (val FA %10)", "eşik": thr[(kind, seed)], **summarize(y, five_class(o, thr[(kind, seed)]))})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "metrics_per_seed.csv", index=False)
    mean = res.groupby(["küme", "kural", "model"], sort=False).mean(numeric_only=True).drop(columns="tohum").reset_index()
    mean.to_csv(OUT / "metrics_mean_over_seeds.csv", index=False)

    # hasta bazlı bootstrap (dev): yeni − mevcut, 3 tohum ortalaması ve tohum çiftleri
    dev = sets["dev"]
    y = dev.label.to_numpy()
    uniq, inv = np.unique(dev.patient_id.to_numpy(), return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    D = {}
    for kind in ("mevcut", "yeni"):
        for seed in SEEDS:
            o = pred(kind, seed, "dev")
            assert (o.image.to_numpy() == dev.image.to_numpy()).all()
            D[(kind, seed)] = (score(o), o.y_pred.to_numpy(), five_class(o, thr[(kind, seed)]))

    def stat(idx):
        out = {}
        yy = y[idx]
        m01 = np.isin(yy, [0, 1])
        for k, (s, pa, pt) in D.items():
            r = {"AUC_1v0": R.auc(yy[m01] == 1, s[idx][m01])}
            for lab, pr in (("argmax", pa[idx]), ("eşik", pt[idx])):
                r[f"recall_1|{lab}"] = (pr[yy == 1] == 1).mean()
                r[f"precision_1|{lab}"] = (yy[pr == 1] == 1).mean() if (pr == 1).any() else np.nan
                r[f"FA_0to1|{lab}"] = (pr[yy == 0] == 1).mean()
                r[f"gercek2_to1_oran|{lab}"] = (pr[yy == 2] == 1).mean()
                r[f"accuracy|{lab}"] = (yy == pr).mean()
                from drgrade.metrics import confusion, macro_f1_from_cm
                r[f"macro_f1|{lab}"] = macro_f1_from_cm(confusion(yy, pr))
            out[k] = r
        return out
    pt = stat(np.arange(len(y)))
    rng = np.random.default_rng(2026)
    boots = [stat(np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])) for _ in range(2000)]
    brow = []
    for mname in pt[("yeni", 42)]:
        for lab, sd in [("ortalama", None)] + [(f"tohum {s}", s) for s in SEEDS]:
            def diff(st_):
                if sd is None:
                    return np.nanmean([st_[("yeni", s)][mname] for s in SEEDS]), np.nanmean([st_[("mevcut", s)][mname] for s in SEEDS])
                return st_[("yeni", sd)][mname], st_[("mevcut", sd)][mname]
            a_, b_ = diff(pt)
            dd = np.array([np.subtract(*diff(b)) for b in boots], float)
            dd = dd[~np.isnan(dd)]
            brow.append({"ölçüt": mname, "karşılaştırma": lab, "mevcut_384": b_, "yeni_384": a_, "fark": a_ - b_,
                         "ga_alt": np.quantile(dd, .025), "ga_üst": np.quantile(dd, .975)})
    boot = pd.DataFrame(brow)
    boot.to_csv(OUT / "bootstrap_new_minus_current_dev.csv", index=False)
    pd.set_option("display.width", 260)
    c = ["küme", "kural", "model", "AUC_1v0", "recall_1", "yakalanan_1", "precision_1", "gercek0_tahmin1", "FA_0to1",
         "gercek2_tahmin1", "gercek3_tahmin1", "gercek4_tahmin1", "accuracy", "macro_f1", "severe_error_rate"]
    print(res[res["küme"] == "dev"][c[:3] + ["tohum"] + c[3:]].round(3).to_string(index=False))
    print(mean[c].round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))
    print("eşikler:", {f"{k[0]}_s{k[1]}": round(float(v), 4) for k, v in thr.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "extract", "prepare", "lock", "train", "evaluate"])
    a = ap.parse_args()
    {"select": cmd_select, "extract": cmd_extract, "prepare": cmd_prepare, "lock": cmd_lock, "train": cmd_train,
     "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
