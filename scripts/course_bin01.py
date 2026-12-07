"""Deney: 384×384 ResNet50 ile evre 0–1 İKİLİ sınıflandırma; mevcut beş evreli 384 R-FL (course_res384) ile karşılaştırma.

Alt komutlar: select → extract → prepare → lock → train → evaluate   (train-one: tek tohum, train tarafından çağrılır)

Önceden sabit kurallar (PREREGISTRATION.json):
  * Eğitim: course_res384 eğitim listesindeki (1.740) evre 0 ve evre 1 gözleri (679 + 329 = 1.008 görüntü).
    Aynı hastanın evre ≥2 gözü kullanılmaz (başka bölüme de konmaz).
  * Doğrulama (val2): eski doğrulama (180) içindeki evre 0/1 gözleri + arşivden 100 yeni hasta
    (50 evre-1 içeren: göz çifti 0-1/1-1/1-2 = 23/16/11; 50 iki gözü evre 0). Checkpoint seçimi ve eşik burada.
  * Test (nihai, ayrı hasta grubu): arşivden 200 yeni hasta (100 evre-1 içeren: 46/33/21; 100 iki gözü 0). Eğitimden önce kilitlenir.
  * Havuz: daha önce hiçbir kümede kullanılmamış/dışlanmamış iki gözlü EyePACS hastaları; sıra: tabaka içinde sıralı ID →
    default_rng(2032).permutation; önce val2, sonra test. Kalite/kopya kuralı öncekilerle aynı; takılan hasta yedekle değişir.
  * İkili model: ResNet50 (ImageNet resnet50-11ad3fa6) + Linear(2048, 2); Focal γ=2; AdamW 1e-4, wd 1e-2; batch 16;
    hflip + 15° döndürme; AMP; en çok 30 epoch; erken durdurma val2 kaybı (sabır 5); ReduceLROnPlateau (val2 AUC, max, 0,5, sabır 2);
    checkpoint = en yüksek val2 AUC (eşitlikte düşük val2 kaybı). Tohum 42/43/44. Önbellek: course_res384 protokolü (384).
  * Skorlar: ikili p1; beş evreli model s = p1/(p0+p1). Eşik: her model için val2 evre 0 gözlerinde yanlış alarm ≤ %10.
  * Ana sonuç: testte, val2 eşiğiyle yakalanan evre 1 göz sayısı (ikili − beş evreli), 3 tohum ve ortalama; hasta bazlı bootstrap GA.
    Tutarlı iyileşme: ortalama fark GA'sı > 0 VE 3 tohumun üçünde de ikili > beş evreli.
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

SEL_SEED = 2032
VAL_Q = {"0-1": 23, "1-1": 16, "1-2": 11, "0-0": 50}
TEST_Q = {"0-1": 46, "1-1": 33, "1-2": 21, "0-0": 100}
SEEDS = [42, 43, 44]
OUT = resolve("outputs/course_bin01")
RES_OUT = resolve("outputs/course_res384")
DIV_OUT = resolve("outputs/course_res384_div")
CACHE = Path("C:/dr_data/processed/course_bin01")
CONFIG = "configs/course_res384.yaml"
P5 = [f"prob_{k}" for k in range(5)]


def all_excluded():
    ex = R.excluded_patients()
    ex["res384_dev"] = set(pd.read_csv(RES_OUT / "dev_selection.csv").patient_id)
    ex["res384_excluded"] = set(pd.read_csv(RES_OUT / "excluded_patients.csv").patient_id)
    ex["div_new"] = set(pd.read_csv(DIV_OUT / "new_train_selection.csv").patient_id)
    ex["div_excluded"] = set(pd.read_csv(DIV_OUT / "excluded_patients.csv").patient_id)
    return ex


# ----------------------------------------------------------------------------- seçim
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
    assign = {}
    for pair in ("0-1", "1-1", "1-2", "0-0"):
        cand = [int(p) for p in rng.permutation(np.sort(pool.index[pool.pair == pair].to_numpy())) if int(p) not in own]
        nv, nt = VAL_Q[pair], TEST_Q[pair]
        assign.update({p: ("val2", pair) for p in cand[:nv]})
        assign.update({p: ("test", pair) for p in cand[nv:nv + nt]})
    sel = lab[lab.patient_id.isin(assign)].rename(columns={"level": "label"}).copy()
    sel["split"] = sel.patient_id.map(lambda p: assign[p][0])
    sel["stratum"] = sel.patient_id.map(lambda p: assign[p][1])
    sel = sel[["image", "patient_id", "eye", "label", "stratum", "split"]].sort_values(["split", "stratum", "patient_id", "eye"]).reset_index(drop=True)
    assert len(sel) == 600 and not (set(sel.patient_id) & all_ex) and (sel.groupby("patient_id").split.nunique() == 1).all()
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "new_selection.csv", index=False)
    cnt = {s: {"patients": int(d.patient_id.nunique()), "images_by_grade": {int(k): int(v) for k, v in d.label.value_counts().reindex(range(5), fill_value=0).items()},
               "grade1_patients": int(d.loc[d.label == 1, "patient_id"].nunique())} for s, d in sel.groupby("split")}
    reg = {"status": "kurallar, tohum ve listeler eğitimden önce kaydedildi; model tahminleri kullanılmadı",
           "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_seed": SEL_SEED,
           "val2_new_patients": VAL_Q, "test_patients": TEST_Q, "pool_by_pair": {k: int(v) for k, v in pool.pair.value_counts().items() if k in VAL_Q},
           "excluded_patient_sets": {k: len(v) for k, v in ex.items()}, "new_counts": cnt,
           "own_replacements": pd.read_csv(own_f).to_dict("records") if own_f.exists() else [],
           "train": "course_res384 eğitim listesi (1.740) içindeki evre 0/1 gözleri",
           "binary_model": "ResNet50 + Linear(2048,2), Focal γ=2, AdamW 1e-4/1e-2, batch 16, hflip+15°, AMP, ≤30 epoch, "
                           "erken durdurma val2 kaybı sabır 5, plato val2 AUC (0,5; 2), seçim en yüksek val2 AUC; tohum 42/43/44",
           "five_class_reference": "course_res384 r384_s{42,43,44} (ağırlıklar değiştirilmez)",
           "threshold": "her model için val2 evre 0 gözlerinde yanlış alarm ≤ %10",
           "primary": "testte val2 eşiğiyle yakalanan evre 1 göz sayısı: ikili − beş evreli (3 tohum ve ortalama), hasta bazlı bootstrap",
           "consistent_improvement": "ortalama fark GA alt sınırı > 0 VE üç tohumda da ikili > beş evreli",
           "secondary": ["AUC 1–0 (test)", "gerçekleşen yanlış alarm", "precision", "600 görüntülük karşılaştırma kümesi (keşifsel)"],
           "selection_sha256": sha256_file(OUT / "new_selection.csv")}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("pool_by_pair", "new_counts", "own_replacements")}, ensure_ascii=False))


def cmd_extract(a):
    R.OUT = OUT
    sel = pd.read_csv(OUT / "new_selection.csv")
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
    sel = pd.read_csv(OUT / "new_selection.csv")
    sel["path"] = [str(R.IMG_DIR / f"{i}.jpeg") for i in sel.image]
    base = pd.read_csv(RES_OUT / "manifests/eyepacs_384.csv")
    dev = pd.read_csv(RES_OUT / "manifests/dev_384.csv")
    eka = pd.read_csv(RES_OUT / "manifests/ekA_384.csv")
    div = pd.read_csv(DIV_OUT / "manifests/new_train_images.csv")
    div["path"] = [str(R.IMG_DIR / f"{i}.jpeg") for i in div.image]
    aptos = pd.read_csv(RES_OUT / "manifests/aptos_384.csv")
    ref = pd.concat([base[["image", "path", "label", "split", "patient_id"]], dev.assign(split="dev")[["image", "path", "label", "split", "patient_id"]],
                     eka.assign(split="ekA")[["image", "path", "label", "split", "patient_id"]],
                     div.assign(split="div_train")[["image", "path", "label", "split", "patient_id"]]], ignore_index=True)
    # yeni görüntüler ↔ mevcut EyePACS ve APTOS; ayrıca val2 ↔ test (yeni gruplar arası)
    scan_cross_dataset(ref, sel[["image", "label", "path"]], OUT / "dedup_vs_existing", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_existing/aptos_removed.csv")
    r1 = r1.assign(new_image=r1["aptos_image"], other=r1["eyepacs_image"] + " (" + r1["eyepacs_split"] + ")")
    scan_cross_dataset(sel[["image", "path", "label", "split", "patient_id"]], aptos[["image", "label", "path"]], OUT / "dedup_vs_aptos", **kw)
    r2 = pd.read_csv(OUT / "dedup_vs_aptos/aptos_removed.csv")
    r2 = r2.assign(new_image=r2["eyepacs_image"], other="APTOS " + r2["aptos_image"])
    v2, te = sel[sel.split == "val2"], sel[sel.split == "test"]
    scan_cross_dataset(v2[["image", "path", "label", "split", "patient_id"]], te[["image", "label", "path"]], OUT / "dedup_val2_vs_test", **kw)
    r3 = pd.read_csv(OUT / "dedup_val2_vs_test/aptos_removed.csv")
    r3 = r3.assign(new_image=r3["aptos_image"], other=r3["eyepacs_image"] + " (val2)")
    hits = pd.concat([r[["new_image", "other", "reason", "hamming", "ncc_highpass"]] for r in (r1, r2, r3)])
    print(f"kopya taraması: mevcut EyePACS {len(r1)}, APTOS {len(r2)}, val2↔test {len(r3)} eşleşme")
    if len(hits):
        pid = sel.set_index("image")["patient_id"]
        ex = hits.assign(patient_id=hits["new_image"].map(pid))
        ex["reason"] = "kopya: " + ex["reason"] + " ~ " + ex["other"]
        R.OUT = OUT
        R._exclude(ex[["patient_id", "reason"]])
        print(hits.to_string(index=False))
        sys.exit(3)
    R.CACHE, R.RES = CACHE, [384]
    paths = R.cache_both(sel)[384]
    new = sel.assign(cached_path=paths)
    tr = base[(base.split == "train") & base.label.isin([0, 1])].assign(split="train", stratum="")
    oldval = base[base.split == "val"].assign(split="val2", stratum="eski_dogrulama")
    man = pd.concat([tr, oldval, new[tr.columns.intersection(new.columns)]], ignore_index=True)
    assert man.image.is_unique and (man.groupby("patient_id").split.nunique() == 1).all()
    mdir = OUT / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    man.to_csv(mdir / "bin01_manifest.csv", index=False)  # val2/test'te evre ≥2 gözler de durur; metrikte yalnız 0/1 kullanılır
    for s in ("train", "val2", "test"):
        d_ = man[man.split == s]
        print(s, len(d_), "görüntü,", d_.patient_id.nunique(), "hasta | evre:", d_.label.value_counts().sort_index().to_dict())
    save_json({s: {"images_by_grade": {int(k): int(v) for k, v in man[man.split == s].label.value_counts().reindex(range(5), fill_value=0).items()},
                   "patients": int(man[man.split == s].patient_id.nunique()),
                   "grade1_patients": int(man[(man.split == s) & (man.label == 1)].patient_id.nunique())} for s in ("train", "val2", "test")},
              OUT / "split_counts.json")


def cmd_lock(a):
    man = pd.read_csv(OUT / "manifests/bin01_manifest.csv")
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert reg["selection_sha256"] == sha256_file(OUT / "new_selection.csv")
    base = pd.read_csv(RES_OUT / "manifests/eyepacs_384.csv")
    others = {"train_1740": base[base.split == "train"], "eski_dogrulama": base[base.split == "val"], "ic_test": base[base.split == "test"],
              "dev600": pd.read_csv(RES_OUT / "manifests/dev_384.csv"), "ekA": pd.read_csv(RES_OUT / "manifests/ekA_384.csv"),
              "div_train": pd.read_csv(DIV_OUT / "manifests/new_train_images.csv")}
    new = man[man.split.isin(["val2", "test"]) & (man.stratum != "eski_dogrulama")]
    checks = {}
    for k, v in others.items():
        checks[f"new_patient_overlap_{k}"] = len(set(new.patient_id) & set(v.patient_id))
        checks[f"new_image_overlap_{k}"] = len(set(new.image) & set(v.image))
    for s1, s2 in (("train", "val2"), ("train", "test"), ("val2", "test")):
        checks[f"patient_overlap_{s1}_{s2}"] = len(set(man[man.split == s1].patient_id) & set(man[man.split == s2].patient_id))
    checks["image_overlap_aptos"] = len(set(man.image) & set(pd.read_csv(RES_OUT / "manifests/aptos_384.csv").image))
    assert all(v == 0 for v in checks.values()), checks
    assert not (OUT / "runs").exists()
    lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": checks,
            "manifest_sha256": R.sha_df(man[["image", "patient_id", "label", "split"]].sort_values("image")),
            "counts": json.load(open(OUT / "split_counts.json", encoding="utf-8")),
            "imagenet_weights_sha256": sha256_file(Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"),
            "five_class_checkpoints_sha256": json.load(open(RES_OUT / "FROZEN.json", encoding="utf-8"))["checkpoints_sha256"]}
    save_json(lock, OUT / "LOCK.json")
    print(json.dumps({k: lock[k] for k in ("locked_at", "checks", "counts")}, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------- ikili eğitim
def _auc(y, s):
    return R.auc(np.asarray(y) == 1, np.asarray(s))


def cmd_train_one(a):
    import torch
    from torch import nn

    from drgrade.data import make_loader
    from drgrade.losses import FocalLoss
    from drgrade.models import build_backbone
    from drgrade.utils import set_seed

    seed = a.seed
    cfg = load_config(CONFIG, ["data.img_size=384", f"seed={seed}"])
    t = cfg["train"]
    run = OUT / "runs" / f"bin_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    set_seed(seed, t.get("deterministic", True))
    dev = torch.device("cuda")
    man = pd.read_csv(OUT / "manifests/bin01_manifest.csv")
    tr = man[man.split == "train"].reset_index(drop=True)
    va = man[(man.split == "val2") & man.label.isin([0, 1])].reset_index(drop=True)
    assert set(tr.label) == {0, 1}

    class Bin(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, d, _ = build_backbone("resnet50", True)
            self.head = nn.Linear(d, 2)

        def forward(self, x):
            return self.head(self.backbone(x))

    model = Bin().to(dev)
    crit = FocalLoss(gamma=float(t.get("focal_gamma", 2.0))).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=t.get("plateau_factor", 0.5), patience=t.get("plateau_patience", 2))
    scaler = torch.amp.GradScaler("cuda")
    bs = 16
    tl, vl = make_loader(tr, cfg, True, bs, seed), make_loader(va, cfg, False, bs, seed)
    save_json({"seed": seed, "train_images": len(tr), "train_by_label": tr.label.value_counts().to_dict(), "val2_images": len(va),
               "val2_by_label": va.label.value_counts().to_dict(), "batch_size": bs, "img_size": cfg["data"]["img_size"],
               "lr": t["lr"], "weight_decay": t["weight_decay"], "augment": cfg["data"]["augment"], "max_epochs": t["max_epochs"],
               "patience": t["early_stopping_patience"]}, run / "config_effective.json")
    hist, best, best_vl, bad = [], None, None, 0
    for ep in range(int(t["max_epochs"])):
        t0 = time.time()
        model.train()
        tl.generator.manual_seed(seed + ep)
        tot, n = 0.0, 0
        for x, y, _ in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                lo = model(x)
            loss = crit(lo.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        model.eval()
        ys, ps, vtot = [], [], 0.0
        with torch.no_grad():
            for x, y, _ in vl:
                x, yd = x.to(dev), y.to(dev)
                with torch.autocast("cuda"):
                    lo = model(x)
                vtot += crit(lo.float(), yd).item() * len(y)
                ys.append(y.numpy())
                ps.append(torch.softmax(lo.float(), 1)[:, 1].cpu().numpy())
        yv, pv = np.concatenate(ys), np.concatenate(ps)
        vloss, vauc = vtot / len(yv), _auc(yv, pv)
        sched.step(vauc)
        improved = best is None or vauc > best["val_auc"] + 1e-12 or (np.isclose(vauc, best["val_auc"]) and vloss < best["val_loss"])
        if improved:
            best = {"epoch": ep, "val_auc": vauc, "val_loss": vloss}
            torch.save({"model": model.state_dict(), "epoch": ep, "val_auc": vauc, "val_loss": vloss}, run / "best.pt")
        vli = best_vl is None or vloss < best_vl
        best_vl = vloss if vli else best_vl
        bad = 0 if vli else bad + 1
        hist.append({"epoch": ep, "train_loss": tot / n, "val_loss": vloss, "val_auc": vauc, "lr": opt.param_groups[0]["lr"],
                     "is_best": improved, "val_loss_improved": vli, "seconds": round(time.time() - t0, 1)})
        pd.DataFrame(hist).to_csv(run / "history.csv", index=False)
        print(f"[bin s{seed}] ep {ep:02d} train {tot / n:.4f} val loss {vloss:.4f} val AUC {vauc:.4f} {'*' if improved else ''}", flush=True)
        if bad >= int(t["early_stopping_patience"]):
            print(f"[bin s{seed}] erken durdurma", flush=True)
            break
    h = pd.DataFrame(hist)
    save_json({"seed": seed, "best": best, "epochs_run": len(h), "min_val_loss_epoch": int(h.loc[h.val_loss.idxmin(), "epoch"]),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, run / "DONE.json")


def cmd_train(a):
    for s in SEEDS:
        run = OUT / "runs" / f"bin_s{s}"
        if (run / "DONE.json").exists():
            continue
        run.mkdir(parents=True, exist_ok=True)
        with open(run / "train_log.txt", "w", encoding="utf-8") as log:
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, "train-one", "--seed", str(s)], stdout=log, stderr=subprocess.STDOUT, cwd=resolve("."))
        if r.returncode:
            raise SystemExit(f"s{s} hata")
        d = json.load(open(run / "DONE.json", encoding="utf-8"))
        print(f"s{s}: {d['epochs_run']} epoch, seçilen {d['best']['epoch']}, val2 AUC {d['best']['val_auc']:.3f}, en düşük val2 kaybı epoch {d['min_val_loss_epoch']}", flush=True)


# ----------------------------------------------------------------------------- değerlendirme
def thr_fa(s0, fa=0.10):
    v = np.sort(np.asarray(s0))[::-1]
    k = int(np.floor(fa * len(v)))
    return np.inf if k == 0 else (-np.inf if k >= len(v) else np.nextafter(v[k], np.inf))


def cmd_evaluate(a):
    import torch
    from torch import nn

    from drgrade.data import make_loader
    from drgrade.evaluate import _predict_df
    from drgrade.models import DRModel, build_backbone

    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    for k, v in lock["five_class_checkpoints_sha256"].items():
        if k.startswith("r384_"):
            assert sha256_file(RES_OUT / "runs" / k / "runs/R-FL/best.pt") == v, f"{k} değişmiş"
    cfg = load_config(CONFIG, ["data.img_size=384", "train.num_workers=0"])
    man = pd.read_csv(OUT / "manifests/bin01_manifest.csv")
    assert R.sha_df(man[["image", "patient_id", "label", "split"]].sort_values("image")) == lock["manifest_sha256"]
    sets = {"val2": man[(man.split == "val2") & man.label.isin([0, 1])].reset_index(drop=True),
            "test": man[(man.split == "test") & man.label.isin([0, 1])].reset_index(drop=True)}
    d6 = pd.read_csv(RES_OUT / "manifests/dev_384.csv")
    sets["dev600"] = d6[d6.label.isin([0, 1])].reset_index(drop=True)
    test_all = man[man.split == "test"].reset_index(drop=True)  # evre 2 gözleri dahil (yalnız beş evreli yardımcı bilgi)
    device = torch.device("cuda")
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    S = {}
    froz = {}
    for seed in SEEDS:
        # ikili
        p = OUT / "runs" / f"bin_s{seed}" / "best.pt"
        froz[f"bin_s{seed}"] = sha256_file(p)
        bb, d, _ = build_backbone("resnet50", False)
        m = nn.Sequential()
        m.backbone, m.head = bb, nn.Linear(d, 2)
        m.forward = lambda x, m=m: m.head(m.backbone(x))
        m.load_state_dict(torch.load(p, map_location=device, weights_only=False)["model"])
        m.to(device).eval()
        for sname, df in sets.items():
            loader = make_loader(df, cfg, False, 32, seed)
            out = []
            with torch.no_grad():
                for x, y, idx in loader:
                    with torch.autocast("cuda"):
                        lo = m(x.to(device))
                    out.append(pd.DataFrame({"i": idx.numpy(), "p1": torch.softmax(lo.float(), 1)[:, 1].cpu().numpy()}))
            o = pd.concat(out).sort_values("i")
            r = df[["image", "patient_id", "label"]].copy()
            r["score"] = o.p1.to_numpy()
            r.to_csv(pdir / f"bin_s{seed}_{sname}.csv", index=False)
            S[("ikili", seed, sname)] = r
        # beş evreli (mevcut 384; ağırlıklar yalnız okunur)
        ck = torch.load(RES_OUT / "runs" / f"r384_s{seed}" / "runs/R-FL/best.pt", map_location=device, weights_only=False)
        m5 = DRModel(ck["backbone"], ck["head"], pretrained=False).to(device)
        m5.load_state_dict(ck["model"])
        for sname, df in list(sets.items()) + [("test_all", test_all)]:
            o = _predict_df(m5, df, ck["head"], cfg, device, True).set_index("image").loc[df.image].reset_index()
            o.to_csv(pdir / f"five_s{seed}_{sname}.csv", index=False)
            pr = o[P5].to_numpy()
            r = df[["image", "patient_id", "label"]].copy()
            r["score"] = pr[:, 1] / np.clip(pr[:, 0] + pr[:, 1], 1e-12, None)
            r["y_pred5"] = o.y_pred.to_numpy()
            r["argmax01"] = np.isin(pr.argmax(1), [0, 1])
            S[("beş", seed, sname)] = r
    save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "binary_checkpoints_sha256": froz}, OUT / "FROZEN.json")

    # eşik: val2 evre 0 gözlerinde FA ≤ %10
    thr = {(m, s): thr_fa(S[(m, s, "val2")].query("label == 0").score) for m in ("ikili", "beş") for s in SEEDS}
    rows = []
    for (m, s, sname), r in S.items():
        if sname == "test_all":
            continue
        y, sc = r.label.to_numpy(), r.score.to_numpy()
        hit = sc >= thr[(m, s)]
        rows.append({"küme": sname, "model": m, "tohum": s, "eşik": thr[(m, s)], "n0": int((y == 0).sum()), "n1": int((y == 1).sum()),
                     "AUC_1v0": _auc(y, sc), "yakalanan_1": int((hit & (y == 1)).sum()), "recall_1": float(hit[y == 1].mean()),
                     "yanlis_alarm_0": int((hit & (y == 0)).sum()), "FA": float(hit[y == 0].mean()),
                     "precision_1": float((y[hit] == 1).mean()) if hit.any() else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results_per_seed.csv", index=False)
    mean = res.groupby(["küme", "model"], sort=False).mean(numeric_only=True).drop(columns="tohum").reset_index()
    mean.to_csv(OUT / "results_mean.csv", index=False)

    # hasta bazlı bootstrap: ikili − beş (yakalanan evre 1 sayısı/recall, FA, AUC), test ve dev600
    brows = []
    for sname in ("test", "dev600"):
        base = S[("ikili", 42, sname)]
        y = base.label.to_numpy()
        for (m, s) in thr:
            assert (S[(m, s, sname)].image.to_numpy() == base.image.to_numpy()).all()
        uniq, inv = np.unique(base.patient_id.to_numpy(), return_inverse=True)
        mem = [np.where(inv == i)[0] for i in range(len(uniq))]

        def st(idx):
            yy = y[idx]
            o = {}
            for (m, s) in thr:
                sc = S[(m, s, sname)].score.to_numpy()[idx]
                hit = sc >= thr[(m, s)]
                o[(m, s)] = {"yakalanan_1": (hit & (yy == 1)).sum(), "recall_1": hit[yy == 1].mean(), "FA": hit[yy == 0].mean(),
                             "AUC_1v0": _auc(yy, sc)}
            return o
        pt = st(np.arange(len(y)))
        rng = np.random.default_rng(2026)
        boots = [st(np.concatenate([mem[i] for i in rng.integers(0, len(uniq), len(uniq))])) for _ in range(2000)]
        n1 = int((y == 1).sum())
        for met in ("recall_1", "FA", "AUC_1v0"):
            for lab, sd in [("ortalama", None)] + [(f"tohum {s}", s) for s in SEEDS]:
                def diff(o):
                    if sd is None:
                        return np.mean([o[("ikili", s)][met] for s in SEEDS]) - np.mean([o[("beş", s)][met] for s in SEEDS])
                    return o[("ikili", sd)][met] - o[("beş", sd)][met]
                dd = np.array([diff(b) for b in boots])
                row = {"küme": sname, "ölçüt": met, "karşılaştırma": lab, "fark_ikili-beş": diff(pt),
                       "ga_alt": np.quantile(dd, .025), "ga_üst": np.quantile(dd, .975)}
                if met == "recall_1":
                    row.update({"ek_yakalanan": diff(pt) * n1, "ek_ga_alt": row["ga_alt"] * n1, "ek_ga_üst": row["ga_üst"] * n1, "n1": n1})
                brows.append(row)
    boot = pd.DataFrame(brows)
    boot.to_csv(OUT / "bootstrap_binary_minus_fiveclass.csv", index=False)
    r = boot[(boot.küme == "test") & (boot.ölçüt == "recall_1") & (boot.karşılaştırma == "ortalama")].iloc[0]
    per_seed = res[(res.küme == "test")].pivot(index="tohum", columns="model", values="yakalanan_1")
    consistent = bool(r.ga_alt > 0 and (per_seed["ikili"] > per_seed["beş"]).all())
    # beş evreli modelin testteki evre 2 gözlerinde, aynı eşikle "evre 1" sayılma sayısı (bilgi; ikili model evre 2'yi görmez)
    e2 = {s: int(((S[("beş", s, "test_all")].label == 2) & (S[("beş", s, "test_all")].score >= thr[("beş", s)])).sum()) for s in SEEDS}
    save_json({"consistent_improvement": consistent, "test_mean_extra_grade1": r.ek_yakalanan, "ci": [r.ek_ga_alt, r.ek_ga_üst],
               "per_seed_caught": per_seed.to_dict(), "thresholds": {f"{m}_s{s}": float(v) for (m, s), v in thr.items()},
               "five_class_test_grade2_scored_as_1": e2}, OUT / "DECISION.json")
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    print(mean.round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))
    print("TUTARLI İYİLEŞME:", consistent, "| beş evreli, test evre 2 gözleri skor≥eşik:", e2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "extract", "prepare", "lock", "train", "train-one", "evaluate"])
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"select": cmd_select, "extract": cmd_extract, "prepare": cmd_prepare, "lock": cmd_lock, "train": cmd_train,
     "train-one": cmd_train_one, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
