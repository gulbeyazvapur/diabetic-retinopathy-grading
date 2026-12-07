"""Veri genişletme deneyi: R-FL 384×384, eğitim 1.740 → ~3.500 görüntü (beş evre), tohum 42/43/44.
Referans: course_res384 r384_s{42,43,44} (1.740; aynı protokol, aynı seçim kümesi ve ölçütü → yeniden eğitilmez).

Alt komutlar: select → extract → prepare → lock → train → freeze → evaluate

Önceden sabit kurallar (PREREGISTRATION.json):
  * Havuz: daha önce hiçbir kümede kullanılmamış/dışlanmamış iki gözlü EyePACS hastaları.
  * Eğitim eklemesi: hasta max evresine göre 280/220/240/70/70 hasta (evre 0..4) = 880 hasta / 1.760 görüntü; göz eşleşmesi şartı yok.
  * Nihai test: aynı tabakalardan, eğitim seçiminden SONRAKİ adaylar: 100/100/60/20/20 hasta = 300 hasta / 600 görüntü.
  * Sıra: tabaka içinde sıralı ID → default_rng(2033).permutation; önce eğitim, sonra test.
  * Kalite/kopya kuralı öncekilerle aynı (mevcut bütün EyePACS kümeleri, APTOS 498, yeni eğitim ↔ yeni test); takılan hasta yedekle değişir.
  * Eğitim: course_res384 ile aynı (384, orijinalden tek adım küçültme, ResNet50 + Focal γ=2, AdamW 1e-4, batch 16, ≤30 epoch,
    val_loss erken durdurma sabır 5, seçim: eski doğrulama 180, val MAE). Tohum 42/43/44.
  * Eşik (her model ayrı): val2 (course_bin01: eski doğrulama + 100 yeni hasta) evre 0 gözlerinde, beş evreli kuralla
    (argmax∈{0,1} ise s=p1/(p0+p1) ≥ t → 1, değilse 0; argmax∈{2,3,4} değişmez) yanlış alarm ≤ %10. Eşik ve ağırlıklar test
    tahminlerinden ÖNCE FROZEN.json'a yazılır.
  * Ana ölçüt (test): yakalanan evre 1 göz sayısı, yeni − referans; 3 tohum + ortalama; hasta bazlı bootstrap (2.000).
  * İkincil: AUC 1–0 (s), evre 1 precision, gerçek 2 → 1, macro-F1 (eşikli kural ve argmax), gerçekleşen yanlış alarm.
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
import course_bin01 as B  # noqa: E402
import course_res384 as R  # noqa: E402
from course_res384_threshold import five_class, score, summarize  # noqa: E402

SEL_SEED = 2033
TRAIN_Q = {0: 280, 1: 220, 2: 240, 3: 70, 4: 70}
TEST_Q = {0: 100, 1: 100, 2: 60, 3: 20, 4: 20}
SEEDS = [42, 43, 44]
OUT = resolve("outputs/course_res384_big")
RES_OUT = resolve("outputs/course_res384")
BIN_OUT = resolve("outputs/course_bin01")
DIV_OUT = resolve("outputs/course_res384_div")
CACHE = Path("C:/dr_data/processed/course_res384_big")
CONFIG = "configs/course_res384.yaml"
COLS = R.COLS
P = [f"prob_{k}" for k in range(5)]


def all_excluded():
    ex = B.all_excluded()
    ex["bin01_new"] = set(pd.read_csv(BIN_OUT / "new_selection.csv").patient_id)
    ex["bin01_excluded"] = set(pd.read_csv(BIN_OUT / "excluded_patients.csv").patient_id)
    return ex


def cmd_select(a):
    lab = pd.read_csv(R.LABELS)
    lab["patient_id"] = lab["image"].str.split("_").str[0].astype(int)
    lab["eye"] = lab["image"].str.split("_").str[1]
    per = lab.groupby("patient_id").agg(n=("eye", "nunique"), hi=("level", "max"))
    per = per[per.n == 2]
    ex = all_excluded()
    all_ex = set().union(*ex.values())
    own_f = OUT / "excluded_patients.csv"
    own = set(pd.read_csv(own_f).patient_id.astype(int)) if own_f.exists() else set()
    pool = per[~per.index.isin(all_ex)]
    rng = np.random.default_rng(SEL_SEED)
    assign = {}
    for g in range(5):
        cand = [int(p) for p in rng.permutation(np.sort(pool.index[pool.hi == g].to_numpy())) if int(p) not in own]
        nt, ns = TRAIN_Q[g], TEST_Q[g]
        assert len(cand) >= nt + ns
        assign.update({p: ("train", g) for p in cand[:nt]})
        assign.update({p: ("test", g) for p in cand[nt:nt + ns]})
    sel = lab[lab.patient_id.isin(assign)].rename(columns={"level": "label"}).copy()
    sel["split"] = sel.patient_id.map(lambda p: assign[p][0])
    sel["stratum"] = sel.patient_id.map(lambda p: assign[p][1])
    sel = sel[["image", "patient_id", "eye", "label", "stratum", "split"]].sort_values(["split", "stratum", "patient_id", "eye"]).reset_index(drop=True)
    assert len(sel) == 2 * (sum(TRAIN_Q.values()) + sum(TEST_Q.values())) and not (set(sel.patient_id) & all_ex)
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "new_selection.csv", index=False)
    cnt = {s: {"patients": int(d.patient_id.nunique()),
               "images_by_grade": {int(k): int(v) for k, v in d.label.value_counts().reindex(range(5), fill_value=0).items()},
               "patients_with_grade": {int(k): int(d.loc[d.label == k, "patient_id"].nunique()) for k in range(5)}} for s, d in sel.groupby("split")}
    reg = {"status": "kurallar, tohum ve listeler eğitimden önce kaydedildi; model tahminleri kullanılmadı",
           "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_seed": SEL_SEED,
           "train_patients_by_max_grade": TRAIN_Q, "test_patients_by_max_grade": TEST_Q,
           "pool_by_max_grade": {int(k): int(v) for k, v in pool.hi.value_counts().sort_index().items()},
           "excluded_patient_sets": {k: len(v) for k, v in ex.items()}, "new_counts": cnt,
           "own_replacements": pd.read_csv(own_f).to_dict("records") if own_f.exists() else [],
           "reference": "course_res384 r384_s{42,43,44}: aynı protokol, seçim eski doğrulama (180) val MAE → yeniden eğitilmez",
           "training": "course_res384 ile aynı; yalnız eğitim listesi büyür", "selection": "eski doğrulama (180), val MAE (eşitlikte QWK)",
           "threshold": "val2 (course_bin01) evre 0 gözlerinde, beş evreli eşikli kuralla yanlış alarm ≤ %10; test öncesi dondurulur",
           "primary": "nihai testte yakalanan evre 1 göz sayısı (yeni − referans), 3 tohum ve ortalama, hasta bazlı bootstrap",
           "selection_sha256": sha256_file(OUT / "new_selection.csv")}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("pool_by_max_grade", "new_counts", "own_replacements")}, ensure_ascii=False))


def cmd_extract(a):
    R.OUT = OUT
    sel = pd.read_csv(OUT / "new_selection.csv")
    (OUT / "dev_selection.csv").write_text(sel.to_csv(index=False), encoding="utf-8")  # geçici: R.cmd_extract bu adı okur
    try:
        R.cmd_extract(a)
    finally:
        (OUT / "dev_selection.csv").unlink(missing_ok=True)


def ref_frames():
    base = pd.read_csv(RES_OUT / "manifests/eyepacs_384.csv")
    p = lambda df: df.assign(path=[str(R.IMG_DIR / f"{i}.jpeg") for i in df.image]) if "path" not in df else df
    return {"base": base, "dev600": pd.read_csv(RES_OUT / "manifests/dev_384.csv"), "ekA": pd.read_csv(RES_OUT / "manifests/ekA_384.csv"),
            "div": p(pd.read_csv(DIV_OUT / "manifests/new_train_images.csv")),
            "bin01": pd.read_csv(BIN_OUT / "manifests/bin01_manifest.csv"), "aptos": pd.read_csv(RES_OUT / "manifests/aptos_384.csv")}


def cmd_prepare(a):
    from drgrade.dedup import scan_cross_dataset

    cfg = load_config(CONFIG)
    d = cfg["data"]
    kw = dict(phash_strict=int(d["dedup"]["phash_strict"]), phash_candidate=int(d["dedup"]["phash_candidate"]),
              ncc_threshold=float(d["dedup"]["ncc_threshold"]), top_k=int(d["dedup"]["top_k"]),
              workers=int(d.get("workers", 4)), internal_check=False)
    sel = pd.read_csv(OUT / "new_selection.csv")
    sel["path"] = [str(R.IMG_DIR / f"{i}.jpeg") for i in sel.image]
    f = ref_frames()
    c = ["image", "path", "label", "split", "patient_id"]
    binnew = f["bin01"][f["bin01"].stratum.fillna("").ne("") & f["bin01"].stratum.ne("eski_dogrulama")]
    ref = pd.concat([f["base"][c], f["dev600"].assign(split="dev600")[c], f["ekA"].assign(split="ekA")[c],
                     f["div"].assign(split="div_train")[c], binnew.assign(split="bin01_" + binnew.split)[c]], ignore_index=True)
    ref = ref.drop_duplicates("image")
    scan_cross_dataset(ref, sel[["image", "label", "path"]], OUT / "dedup_vs_existing", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_existing/aptos_removed.csv")
    r1 = r1.assign(new_image=r1["aptos_image"], other=r1["eyepacs_image"] + " (" + r1["eyepacs_split"] + ")")
    scan_cross_dataset(sel[c], f["aptos"][["image", "label", "path"]], OUT / "dedup_vs_aptos", **kw)
    r2 = pd.read_csv(OUT / "dedup_vs_aptos/aptos_removed.csv")
    r2 = r2.assign(new_image=r2["eyepacs_image"], other="APTOS " + r2["aptos_image"])
    tr, te = sel[sel.split == "train"], sel[sel.split == "test"]
    scan_cross_dataset(tr[c], te[["image", "label", "path"]], OUT / "dedup_train_vs_test", **kw)
    r3 = pd.read_csv(OUT / "dedup_train_vs_test/aptos_removed.csv")
    r3 = r3.assign(new_image=r3["aptos_image"], other=r3["eyepacs_image"] + " (yeni eğitim)")
    hits = pd.concat([r[["new_image", "other", "reason", "hamming", "ncc_highpass"]] for r in (r1, r2, r3)])
    print(f"kopya taraması: mevcut EyePACS {len(r1)}, APTOS {len(r2)}, yeni eğitim↔test {len(r3)} eşleşme")
    if len(hits):
        pid = sel.set_index("image")["patient_id"]
        ex = hits.assign(patient_id=hits["new_image"].map(pid))
        ex["reason"] = "kopya: " + ex["reason"] + " ~ " + ex["other"]
        R.OUT = OUT
        R._exclude(ex[["patient_id", "reason"]])
        print(hits.to_string(index=False))
        sys.exit(3)
    R.CACHE, R.RES = CACHE, [384]
    new = sel.assign(cached_path=R.cache_both(sel)[384])
    base = f["base"]
    man = pd.concat([base, new[new.split == "train"][base.columns.intersection(new.columns)]], ignore_index=True)
    assert man.image.is_unique and (man.groupby("patient_id").split.nunique() == 1).all()
    mdir = OUT / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    man.to_csv(mdir / "eyepacs_384.csv", index=False)
    new[new.split == "test"].to_csv(mdir / "final_test_384.csv", index=False)
    new[new.split == "train"][COLS + ["stratum"]].to_csv(mdir / "new_train_images.csv", index=False)
    for seed in SEEDS:
        rd = OUT / "runs" / f"r384big_s{seed}" / "manifests"
        rd.mkdir(parents=True, exist_ok=True)
        man.to_csv(rd / "eyepacs_manifest.csv", index=False)
        f["aptos"].to_csv(rd / "aptos_external_manifest.csv", index=False)
    cnt = lambda df: {"images": int(len(df)), "patients": int(df.patient_id.nunique()),
                      "images_by_grade": {int(k): int(v) for k, v in df.label.value_counts().reindex(range(5), fill_value=0).items()},
                      "patients_with_grade": {int(k): int(df.loc[df.label == k, "patient_id"].nunique()) for k in range(5)}}
    save_json({"egitim_1740": cnt(base[base.split == "train"]), "eklenen": cnt(new[new.split == "train"]),
               "yeni_egitim": cnt(man[man.split == "train"]), "nihai_test": cnt(new[new.split == "test"])}, OUT / "split_counts.json")
    print("eğitim:", int((base.split == "train").sum()), "→", int((man.split == "train").sum()), "| nihai test:", int((new.split == "test").sum()))


def cmd_lock(a):
    man = pd.read_csv(OUT / "manifests/eyepacs_384.csv")
    test = pd.read_csv(OUT / "manifests/final_test_384.csv")
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert reg["selection_sha256"] == sha256_file(OUT / "new_selection.csv")
    f = ref_frames()
    base = f["base"]
    for s in ("val", "test"):
        assert R.sha_df(man[man.split == s][COLS].sort_values("image")) == R.sha_df(base[base.split == s][COLS].sort_values("image")), s
    old_tr = base[base.split == "train"]
    assert R.sha_df(man[man.image.isin(old_tr.image)][COLS].sort_values("image")) == R.sha_df(old_tr[COLS].sort_values("image"))
    new_tr = man[~man.image.isin(base.image)]
    others = {"train_1740": old_tr, "eski_dogrulama": base[base.split == "val"], "ic_test": base[base.split == "test"], "dev600": f["dev600"],
              "ekA": f["ekA"], "div_train": f["div"], "bin01_val2_test": f["bin01"][f["bin01"].split.isin(["val2", "test"])]}
    checks = {}
    for nm, d in (("yeni_egitim", new_tr), ("nihai_test", test)):
        for k, v in others.items():
            checks[f"{nm}_hasta_{k}"] = len(set(d.patient_id) & set(v.patient_id))
            checks[f"{nm}_goruntu_{k}"] = len(set(d.image) & set(v.image))
        checks[f"{nm}_goruntu_aptos"] = len(set(d.image) & set(f["aptos"].image))
    checks["yeni_egitim_nihai_test_hasta"] = len(set(new_tr.patient_id) & set(test.patient_id))
    assert all(v == 0 for v in checks.values()), {k: v for k, v in checks.items() if v}
    assert not any((OUT / "runs" / f"r384big_s{s}" / "runs").exists() for s in SEEDS)
    lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": checks,
            "manifest_sha256": R.sha_df(man[COLS].sort_values("image")),
            "final_test_sha256": R.sha_df(test[["image", "patient_id", "label"]].sort_values("image")),
            "counts": json.load(open(OUT / "split_counts.json", encoding="utf-8")),
            "imagenet_weights_sha256": sha256_file(Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"),
            "reference_checkpoints_sha256": {k: v for k, v in json.load(open(RES_OUT / "FROZEN.json", encoding="utf-8"))["checkpoints_sha256"].items() if k.startswith("r384_")}}
    save_json(lock, OUT / "LOCK.json")
    print(json.dumps({k: lock[k] for k in ("locked_at", "manifest_sha256", "final_test_sha256")}, ensure_ascii=False, indent=1))
    print("bütün çakışma kontrolleri 0:", len(checks), "kontrol")


def cmd_train(a):
    for seed in SEEDS:
        rd = OUT / "runs" / f"r384big_s{seed}"
        if (rd / "runs/R-FL/DONE.json").exists():
            continue
        cmd = [sys.executable, "-W", "ignore", "scripts/train.py", "--config", CONFIG, "--backbone", "resnet50", "--loss", "focal",
               f"paths.output={rd.relative_to(resolve('.')).as_posix()}", "data.img_size=384", f"seed={seed}"]
        print(">>", " ".join(cmd[3:]), flush=True)
        with open(rd / "train_log.txt", "w", encoding="utf-8") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=resolve("."))
        if r.returncode:
            raise SystemExit(f"s{seed} hata {r.returncode}")
        dj = json.load(open(rd / "runs/R-FL/DONE.json", encoding="utf-8"))
        print(f"   s{seed}: {dj['epochs_run']} epoch, seçilen {dj['best_epoch']}, en düşük val loss epoch {dj['min_val_loss_epoch']}, "
              f"val MAE {dj['best_val']['mae']:.3f}", flush=True)


# ----------------------------------------------------------------------------- tahmin yardımcıları
def ckpt(kind, seed):
    return (RES_OUT / "runs" / f"r384_s{seed}" if kind == "referans" else OUT / "runs" / f"r384big_s{seed}") / "runs/R-FL/best.pt"


def predict_sets(kinds_seeds, sets, tag):
    import torch

    from drgrade.evaluate import _predict_df
    from drgrade.models import DRModel
    cfg = load_config(CONFIG, ["data.img_size=384", "train.num_workers=0"])
    dev = torch.device("cuda")
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    out = {}
    for kind, seed in kinds_seeds:
        ck = torch.load(ckpt(kind, seed), map_location=dev, weights_only=False)
        m = DRModel(ck["backbone"], ck["head"], pretrained=False).to(dev)
        m.load_state_dict(ck["model"])
        for sname, df in sets.items():
            f = pdir / f"{kind}_s{seed}_{sname}.csv"
            o = _predict_df(m, df, ck["head"], cfg, dev, True).set_index("image").loc[df.image].reset_index()
            o["patient_id"] = df["patient_id"].to_numpy() if "patient_id" in df else np.nan
            o.to_csv(f, index=False)
            out[(kind, seed, sname)] = o
        del m
    return out


KS = [(k, s) for k in ("referans", "yeni") for s in SEEDS]


def cmd_freeze(a):
    """Ağırlıklar + eşikler: yalnız doğrulama verisiyle; nihai teste bakılmadan dondurulur."""
    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    for k, v in lock["reference_checkpoints_sha256"].items():
        assert sha256_file(RES_OUT / "runs" / k / "runs/R-FL/best.pt") == v, f"{k} değişmiş"
    assert not (OUT / "FROZEN.json").exists(), "zaten dondurulmuş"
    v2 = pd.read_csv(BIN_OUT / "manifests/bin01_manifest.csv")
    v2 = v2[v2.split == "val2"].reset_index(drop=True)
    pr = predict_sets(KS, {"val2": v2}, "val2")
    thr = {}
    for kind, seed in KS:
        o = pr[(kind, seed, "val2")]
        y = o.y_true.to_numpy()
        am = o[P].to_numpy().argmax(1)
        s0 = np.sort(score(o)[(y == 0) & np.isin(am, [0, 1])])[::-1]
        k = int(np.floor(0.10 * (y == 0).sum()))
        thr[f"{kind}_s{seed}"] = float(np.nextafter(s0[k], np.inf)) if k < len(s0) else float("-inf")
    froz = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "thresholds_val2_FA10": thr,
            "checkpoints_sha256": {f"{k}_s{s}": sha256_file(ckpt(k, s)) for k, s in KS},
            "note": "eşik ve ağırlıklar nihai test tahminlerinden önce sabitlendi"}
    save_json(froz, OUT / "FROZEN.json")
    print(json.dumps(froz, indent=1, ensure_ascii=False))


def cmd_evaluate(a):
    froz = json.load(open(OUT / "FROZEN.json", encoding="utf-8"))
    for k, s in KS:
        assert sha256_file(ckpt(k, s)) == froz["checkpoints_sha256"][f"{k}_s{s}"]
    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    test = pd.read_csv(OUT / "manifests/final_test_384.csv")
    assert R.sha_df(test[["image", "patient_id", "label"]].sort_values("image")) == lock["final_test_sha256"]
    f = ref_frames()
    base = f["base"]
    binte = f["bin01"][f["bin01"].split == "test"].reset_index(drop=True)
    sets = {"nihai_test": test, "dev600": f["dev600"], "bin01_test": binte, "ic_test": base[base.split == "test"].reset_index(drop=True),
            "ekA": f["ekA"], "aptos": f["aptos"]}
    pr = predict_sets(KS, sets, "eval")
    thr = {tuple([k.rsplit("_s", 1)[0], int(k.rsplit("_s", 1)[1])]): v for k, v in froz["thresholds_val2_FA10"].items()}
    from drgrade.metrics import confusion, macro_f1_from_cm
    rows = []
    for (kind, seed, sname), o in pr.items():
        y = o.y_true.to_numpy()
        m01 = np.isin(y, [0, 1])
        pt = five_class(o, thr[(kind, seed)])
        r = summarize(y, pt)
        rows.append({"küme": sname, "model": kind, "tohum": seed, "AUC_1v0": R.auc(y[m01] == 1, score(o)[m01]), **r,
                     "n1": int((y == 1).sum()), "n0": int((y == 0).sum()), "n2": int((y == 2).sum()),
                     "macro_f1_argmax": macro_f1_from_cm(confusion(y, o.y_pred.to_numpy())),
                     "recall1_argmax": float((o.y_pred.to_numpy()[y == 1] == 1).mean()) if (y == 1).any() else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results_per_seed.csv", index=False)
    mean = res.groupby(["küme", "model"], sort=False).mean(numeric_only=True).drop(columns="tohum").reset_index()
    mean.to_csv(OUT / "results_mean.csv", index=False)

    # hasta bazlı bootstrap: yeni − referans (nihai test; keşifsel: dev600, bin01_test)
    brows = []
    for sname in ("nihai_test", "dev600", "bin01_test"):
        o0 = pr[("referans", 42, sname)]
        y = o0.y_true.to_numpy()
        uniq, inv = np.unique(o0.patient_id.to_numpy(), return_inverse=True)
        mem = [np.where(inv == i)[0] for i in range(len(uniq))]
        D = {(k, s): (score(pr[(k, s, sname)]), five_class(pr[(k, s, sname)], thr[(k, s)])) for k, s in KS}

        def st(idx):
            yy = y[idx]
            m01 = np.isin(yy, [0, 1])
            o = {}
            for key, (sc, p5) in D.items():
                pp = p5[idx]
                o[key] = {"yakalanan_1": float(((pp == 1) & (yy == 1)).sum()), "AUC_1v0": R.auc(yy[m01] == 1, sc[idx][m01]),
                          "FA": float((pp[yy == 0] == 1).mean()), "precision_1": float((yy[pp == 1] == 1).mean()) if (pp == 1).any() else np.nan,
                          "gercek2_tahmin1": float(((pp == 1) & (yy == 2)).sum()), "macro_f1": macro_f1_from_cm(confusion(yy, pp))}
            return o
        ptv = st(np.arange(len(y)))
        rng = np.random.default_rng(2026)
        boots = [st(np.concatenate([mem[i] for i in rng.integers(0, len(uniq), len(uniq))])) for _ in range(2000)]
        for met in ("yakalanan_1", "AUC_1v0", "FA", "precision_1", "gercek2_tahmin1", "macro_f1"):
            for lab, sd in [("ortalama", None)] + [(f"tohum {s}", s) for s in SEEDS]:
                def diff(o):
                    if sd is None:
                        return np.nanmean([o[("yeni", s)][met] for s in SEEDS]) - np.nanmean([o[("referans", s)][met] for s in SEEDS])
                    return o[("yeni", sd)][met] - o[("referans", sd)][met]
                dd = np.array([diff(b) for b in boots], float)
                dd = dd[~np.isnan(dd)]
                brows.append({"küme": sname, "ölçüt": met, "karşılaştırma": lab, "referans": np.nanmean([ptv[("referans", s)][met] for s in SEEDS]) if sd is None else ptv[("referans", sd)][met],
                              "yeni": np.nanmean([ptv[("yeni", s)][met] for s in SEEDS]) if sd is None else ptv[("yeni", sd)][met],
                              "fark": diff(ptv), "ga_alt": np.quantile(dd, .025), "ga_üst": np.quantile(dd, .975)})
    boot = pd.DataFrame(brows)
    boot.to_csv(OUT / "bootstrap_new_minus_reference.csv", index=False)
    pd.set_option("display.width", 260)
    c = ["küme", "model", "tohum", "AUC_1v0", "yakalanan_1", "n1", "gercek0_tahmin1", "FA_0to1", "precision_1", "gercek2_tahmin1",
         "macro_f1", "macro_f1_argmax", "recall1_argmax", "accuracy", "severe_error_rate"]
    print(res[res.küme == "nihai_test"][c].round(3).to_string(index=False))
    print(mean[[x for x in c if x != "tohum"]].round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "extract", "prepare", "lock", "train", "freeze", "evaluate"])
    a = ap.parse_args()
    {"select": cmd_select, "extract": cmd_extract, "prepare": cmd_prepare, "lock": cmd_lock, "train": cmd_train,
     "freeze": cmd_freeze, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
