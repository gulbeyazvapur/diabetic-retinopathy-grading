"""Ek deney: R-FL'nin eğitim kümesini evre 1, 3 ve 4'ten yeni EyePACS hastalarıyla genişletip yeniden eğitmek.

Alt komutlar (sırayla):
  select   : önceden sabit kuralla yeni eğitim hastalarını seçer (model tahmini KULLANILMAZ)
  extract  : yalnızca seçilen görüntüleri arşivden çıkarır (parçalar salt okunur) ve doğrular
  prepare  : kopya taraması (mevcut 1.700 değerlendirme/eğitim görüntüsü + APTOS 498), önbellek, manifest
  lock     : eğitimden önce manifest ve sayıları kilitler (LOCK.json)
  [eğitim] : python scripts/train.py --config configs/course_rfl_expanded.yaml --backbone resnet50 --loss focal
  evaluate : eski ve yeni R-FL'yi aynı iç test (180), APTOS (498) ve Ek A (500) örneklerinde karşılaştırır

Önceden sabit kurallar:
  * Havuz: iki gözü olan EyePACS hastaları; pilot eğitim/doğrulama/iç test (600), pilotta dışlanan (4),
    Ek A'daki 250 hasta ve Ek A'da dışlanan (6) hastalar HARİÇ.
  * Öncelik: hastanın max(sol, sağ) evresi 1, 3 veya 4 olan tabakalar; kota 84 / 83 / 83 hasta
    (iki göz → 500 görüntü). Her göz kendi etiketini korur; iki göz birlikte eğitime girer.
  * Sıra: tabaka içinde sıralı ID → np.random.default_rng(2027).permutation; ilk n hasta.
  * Kalite (pilotla aynı) veya kopya kuralına (pilotla aynı; mevcut 1.700 EyePACS görüntüsüne ve
    APTOS dış testindeki 498 görüntüye karşı) takılan hasta iki gözüyle çıkarılır; aynı tabakadan sıradaki yedek girer.
  * Doğrulama ve iç test listeleri değişmez; model seçimi yalnız mevcut 180 görüntülük doğrulama kümesiyle.
"""
import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_pilot_images import PARTS, MultiPart, check_image  # noqa: E402

SEED = 2027
QUOTA = {1: 84, 3: 83, 4: 83}
OUT = resolve("outputs/course_rfl_expanded")
PILOT = resolve("outputs/pilot1200")
FULL = resolve("outputs/course_full_matrix")
EXT = resolve("outputs/course_extended_eval")
LABELS = Path("C:/dr_data/raw/eyepacs/trainLabels.csv")
IMG_DIR = Path("C:/dr_data/raw/eyepacs/train")
CACHE = Path("C:/dr_data/processed/course_rfl_expanded/eyepacs")
CONFIG = "configs/course_rfl_expanded.yaml"
COLS = ["image", "patient_id", "eye", "label", "split"]


def sha_df(df):
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def counts(df):
    """Bölüm × evre: görüntü ve hasta sayıları."""
    out = {}
    for s, d in df.groupby("split"):
        out[s] = {"images": int(len(d)), "patients": int(d["patient_id"].nunique()),
                  "images_by_grade": {int(k): int(v) for k, v in d["label"].value_counts().reindex(range(5), fill_value=0).items()},
                  "patients_with_grade": {int(k): int(d.loc[d["label"] == k, "patient_id"].nunique()) for k in range(5)}}
    return out


def excluded_sets():
    sp = pd.read_csv(PILOT / "manifests/pilot1200_split.csv")
    pex = pd.read_csv(PILOT / "manifests/pilot1200_excluded.csv")
    ea = pd.read_csv(EXT / "manifest.csv")
    eex = pd.read_csv(EXT / "excluded_patients.csv")
    return {"pilot_split": set(sp["patient_id"]), "pilot_excluded": set(pex["patient_id"]),
            "ekA": set(ea["patient_id"]), "ekA_excluded": set(eex["patient_id"])}


def cmd_select(a):
    lab = pd.read_csv(LABELS)
    lab["patient_id"] = lab["image"].str.split("_").str[0].astype(int)
    lab["eye"] = lab["image"].str.split("_").str[1]
    per = lab.groupby("patient_id").agg(n=("eye", "nunique"), stratum=("level", "max"))
    ex = excluded_sets()
    all_ex = set().union(*ex.values())
    own_f = OUT / "excluded_patients.csv"
    own = pd.read_csv(own_f) if own_f.exists() else pd.DataFrame(columns=["patient_id", "reason"])
    pool = per[(per["n"] == 2) & ~per.index.isin(all_ex)]
    rng = np.random.default_rng(SEED)
    picks, stratum_of = [], {}
    for k in sorted(QUOTA):  # 1, 3, 4 — tohumlu sıra bu tabaka sırasına bağlıdır
        order = [int(p) for p in rng.permutation(np.sort(pool.index[pool["stratum"] == k].to_numpy()))]
        cand = [p for p in order if p not in set(own["patient_id"].astype(int))]
        if len(cand) < QUOTA[k]:
            raise SystemExit(f"Tabaka {k}: yeterli aday yok")
        picks += cand[:QUOTA[k]]
        stratum_of.update({p: k for p in cand[:QUOTA[k]]})
    sel = lab[lab["patient_id"].isin(picks)].rename(columns={"level": "label"}).copy()
    sel["stratum"] = sel["patient_id"].map(stratum_of)
    sel["split"] = "train"
    sel = sel[["image", "patient_id", "eye", "label", "stratum", "split"]].sort_values(["stratum", "patient_id", "eye"]).reset_index(drop=True)
    assert not (set(sel["patient_id"]) & all_ex) and len(sel) == 2 * sum(QUOTA.values())
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "new_train_selection.csv", index=False)
    reg = {
        "status": "seçim kuralı ve liste eğitimden ve tahminlerden önce kaydedildi; model tahminleri kullanılmadı",
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "rules": {
            "pool": "iki gözü olan EyePACS hastaları; pilot 600 hasta (train/val/test), pilot dışlanan 4, Ek A 250 ve Ek A dışlanan 6 hasta hariç",
            "priority_quota_patients": {str(k): v for k, v in QUOTA.items()},
            "stratum": "hasta max(sol, sağ) evresi; iki göz birlikte eğitime girer, her göz kendi etiketiyle",
            "order": f"tabaka içinde sıralı ID → np.random.default_rng({SEED}).permutation (tabaka sırası 1, 3, 4)",
            "quality": "pilotla aynı geçerlilik kuralı + zip CRC-32",
            "duplicates": "pilotla aynı kopya kuralı; mevcut pilot 1.200 + Ek A 500 EyePACS görüntüsüne ve APTOS 498 dış test görüntüsüne karşı",
            "replacement": "kalite/kopya kuralına takılan hasta iki gözüyle çıkarılır; aynı tabakadan sıradaki aday girer",
            "fixed_sets": "doğrulama (90 hasta/180) ve iç test (90 hasta/180) pilotla aynı; APTOS 498 ve Ek A 500 değişmez",
            "training": "orijinal R-FL ile aynı yapılandırma (pilot1200.yaml), ImageNet başlangıcı, seed 42, val_loss erken durdurma, val MAE seçimi",
        },
        "pool_by_stratum": {int(k): int(v) for k, v in pool["stratum"].value_counts().sort_index().items()},
        "excluded_sets": {k: len(v) for k, v in ex.items()}, "own_replacements": own.to_dict("records"),
        "new_patients": int(sel["patient_id"].nunique()), "new_images": int(len(sel)),
        "new_images_by_grade": {int(k): int(v) for k, v in sel["label"].value_counts().reindex(range(5), fill_value=0).items()},
        "selection_sha256": sha256_file(OUT / "new_train_selection.csv"),
    }
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("pool_by_stratum", "new_patients", "new_images", "new_images_by_grade", "own_replacements")}, ensure_ascii=False))


def _exclude(new: pd.DataFrame):
    f = OUT / "excluded_patients.csv"
    prev = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["patient_id", "reason"])
    pd.concat([prev, new]).drop_duplicates("patient_id").to_csv(f, index=False)


def cmd_extract(a):
    sel = pd.read_csv(OUT / "new_train_selection.csv")
    mp = MultiPart(PARTS)
    rows = []
    with zipfile.ZipFile(io.BufferedReader(mp, buffer_size=1 << 20)) as z:
        for img in sel["image"]:
            dst = IMG_DIR / f"{img}.jpeg"
            zi = z.getinfo(f"train/{img}.jpeg")
            if not (dst.exists() and dst.stat().st_size == zi.file_size):
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(z.read(zi))  # CRC-32 doğrulanır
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


def cmd_prepare(a):
    from drgrade.dedup import scan_cross_dataset
    from drgrade.preprocess import cache_images

    cfg = load_config(CONFIG)
    d = cfg["data"]
    kw = dict(phash_strict=int(d["dedup"]["phash_strict"]), phash_candidate=int(d["dedup"]["phash_candidate"]),
              ncc_threshold=float(d["dedup"]["ncc_threshold"]), top_k=int(d["dedup"]["top_k"]),
              workers=int(d.get("workers", 4)), internal_check=False)
    sel = pd.read_csv(OUT / "new_train_selection.csv")
    sel["path"] = [str(IMG_DIR / f"{i}.jpeg") for i in sel["image"]]
    base = pd.read_csv(FULL / "manifests/eyepacs_manifest.csv")
    eka = pd.read_csv(EXT / "manifest.csv").assign(split="ekA")
    ref = pd.concat([base[["image", "path", "label", "split", "patient_id"]], eka[["image", "path", "label", "split", "patient_id"]]], ignore_index=True)
    # 1) yeni eğitim görüntüleri ↔ mevcut EyePACS (eğitim, doğrulama, iç test, Ek A)
    scan_cross_dataset(ref, sel[["image", "label", "path"]], OUT / "dedup_vs_existing", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_existing/aptos_removed.csv")  # dedup modülünün adlandırması
    r1 = r1.assign(new_image=r1["aptos_image"], other=r1["eyepacs_image"] + " (" + r1["eyepacs_split"] + ")")
    # 2) APTOS dış test (498) ↔ yeni eğitim görüntüleri: dış teste sızıntı olmasın
    aptos = pd.read_csv(FULL / "manifests/aptos_external_manifest.csv")
    scan_cross_dataset(sel[["image", "path", "label", "split", "patient_id"]], aptos[["image", "label", "path"]], OUT / "dedup_vs_aptos", **kw)
    r2 = pd.read_csv(OUT / "dedup_vs_aptos/aptos_removed.csv")
    r2 = r2.assign(new_image=r2["eyepacs_image"], other="APTOS " + r2["aptos_image"])
    hits = pd.concat([r1[["new_image", "other", "reason", "hamming", "ncc_highpass"]], r2[["new_image", "other", "reason", "hamming", "ncc_highpass"]]])
    print(f"kopya taraması: mevcut EyePACS ile {len(r1)}, APTOS ile {len(r2)} eşleşme")
    if len(hits):
        pid = sel.set_index("image")["patient_id"]
        ex = hits.assign(patient_id=hits["new_image"].map(pid))
        ex["reason"] = "kopya: " + ex["reason"] + " ~ " + ex["other"]
        _exclude(ex[["patient_id", "reason"]])
        print(hits.to_string(index=False))
        sys.exit(3)
    new = cache_images(sel, CACHE, int(d["cache_size"]), int(d.get("workers", 4)))
    man = pd.concat([base, new[base.columns.intersection(new.columns)]], ignore_index=True)
    assert man["image"].is_unique and (man.groupby("patient_id")["split"].nunique() == 1).all()
    mdir = OUT / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    man.to_csv(mdir / "eyepacs_manifest.csv", index=False)
    aptos.to_csv(mdir / "aptos_external_manifest.csv", index=False)
    new[COLS].to_csv(mdir / "new_train_images.csv", index=False)
    save_json({"before": counts(base), "after": counts(man), "added": counts(new)}, OUT / "split_counts_before_after.json")
    print("önbellek:", len(new), "| eğitim:", int((base.split == "train").sum()), "→", int((man.split == "train").sum()))


def cmd_lock(a):
    man = pd.read_csv(OUT / "manifests/eyepacs_manifest.csv")
    base = pd.read_csv(FULL / "manifests/eyepacs_manifest.csv")
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert reg["selection_sha256"] == sha256_file(OUT / "new_train_selection.csv"), "seçim kayıttan sonra değişmiş"
    for s in ("val", "test"):
        assert sha_df(man[man.split == s][COLS].sort_values("image")) == sha_df(base[base.split == s][COLS].sort_values("image")), f"{s} değişmiş"
    new_p = set(man[man.split == "train"]["patient_id"]) - set(base[base.split == "train"]["patient_id"])
    assert not (new_p & set(base[base.split.isin(["val", "test"])]["patient_id"])) and not (new_p & set(pd.read_csv(EXT / "manifest.csv")["patient_id"]))
    assert not (OUT / "runs").exists(), "eğitim kilitten önce başlamamalı"
    lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "manifest_sha256": sha_df(man[COLS].sort_values("image")),
            "val_test_unchanged": True, "new_patients_disjoint_from_val_test_ekA": True,
            "counts": json.load(open(OUT / "split_counts_before_after.json", encoding="utf-8")),
            "imagenet_weights": {"file": "resnet50-11ad3fa6.pth",
                                 "sha256": sha256_file(Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")},
            "original_rfl_best_pt_sha256": json.load(open(FULL / "frozen/FROZEN.json"))["checkpoints"]["R-FL"]}
    save_json(lock, OUT / "LOCK.json")
    print(json.dumps({k: lock[k] for k in ("locked_at", "manifest_sha256", "imagenet_weights")}, indent=1))


def cmd_evaluate(a):
    import torch

    from drgrade.evaluate import _predict_df
    from drgrade.metrics import compute_metrics
    from drgrade.models import DRModel
    from drgrade.stats import paired_bootstrap

    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    man = pd.read_csv(OUT / "manifests/eyepacs_manifest.csv")
    assert sha_df(man[COLS].sort_values("image")) == lock["manifest_sha256"], "manifest kilitten sonra değişmiş"
    cfg = load_config(CONFIG, ["train.num_workers=0"])  # değerlendirmede artırma yok; sonuçları etkilemez
    weights = {"eski": FULL / "runs/R-FL/best.pt", "yeni": OUT / "runs/R-FL/best.pt"}
    froz = {k: sha256_file(p) for k, p in weights.items()}
    assert froz["eski"] == lock["original_rfl_best_pt_sha256"]
    save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoints_sha256": froz,
               "note": "yeni R-FL seçimi yalnız doğrulama (180) ile yapıldı; test kümelerine bakılmadan donduruldu"}, OUT / "FROZEN.json")
    sets = {"ic_test": man[man.split == "test"].reset_index(drop=True),
            "aptos": pd.read_csv(OUT / "manifests/aptos_external_manifest.csv"),
            "ekA": pd.read_csv(EXT / "manifest.csv")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    preds = {}
    for tag, p in weights.items():
        ck = torch.load(p, map_location=device, weights_only=False)
        m = DRModel(ck["backbone"], ck["head"], pretrained=False).to(device)
        m.load_state_dict(ck["model"])
        for sname, df in sets.items():
            out = _predict_df(m, df, ck["head"], cfg, device, amp).set_index("image").loc[df["image"]].reset_index()
            out.to_csv(pdir / f"R-FL_{tag}_{sname}.csv", index=False)
            preds[(tag, sname)] = out
    # eski R-FL tahminleri önceki dosyalarla aynı mı (aynı ağırlık, aynı kod)
    same = {}
    for sname, f in (("ic_test", "R-FL_internal.csv"), ("aptos", "R-FL_external.csv")):
        old = pd.read_csv(FULL / "predictions" / f).set_index("image").loc[preds[("eski", sname)]["image"]]
        same[sname] = bool((old["y_pred"].to_numpy() == preds[("eski", sname)]["y_pred"].to_numpy()).all())

    per_rows, sum_rows, boot = [], [], []
    for sname, df in sets.items():
        y = df["label"].to_numpy()
        po, pn = preds[("eski", sname)]["y_pred"].to_numpy(), preds[("yeni", sname)]["y_pred"].to_numpy()
        for g in range(5):
            msk = y == g
            n = int(msk.sum())
            co, cn = int((po[msk] == g).sum()), int((pn[msk] == g).sum())
            per_rows.append({"küme": sname, "evre": g, "örnek": n, "eski doğru": co, "yeni doğru": cn,
                             "eski recall": round(co / n, 3) if n else np.nan, "yeni recall": round(cn / n, 3) if n else np.nan,
                             "recall farkı": round((cn - co) / n, 3) if n else np.nan})
        for tag, pr in (("eski", po), ("yeni", pn)):
            mt = compute_metrics(y, pr)
            sum_rows.append({"küme": sname, "model": tag, "n": len(y), **{k: mt[k] for k in ("accuracy", "macro_f1", "mae", "severe_error_rate", "qwk")}})
        groups = df["patient_id"].to_numpy() if sname in ("ic_test", "ekA") else None
        b = paired_bootstrap(y, po, pn, groups=groups, metrics=["accuracy", "macro_f1", "mae", "severe_error_rate",
                                                                   "recall_0", "recall_1", "recall_2", "recall_3", "recall_4"],
                             n_boot=int(cfg["report"]["n_boot"]), seed=int(cfg["report"]["boot_seed"]))
        b.insert(0, "küme", sname)
        b.insert(1, "birim", "hasta" if groups is not None else "görüntü")
        boot.append(b)
    pd.DataFrame(per_rows).to_csv(OUT / "per_grade_comparison.csv", index=False)
    pd.DataFrame(sum_rows).to_csv(OUT / "summary_metrics.csv", index=False)
    pd.concat(boot).to_csv(OUT / "paired_bootstrap_new_minus_old.csv", index=False)
    save_json({"old_predictions_reproduced": same}, OUT / "evaluation_checks.json")
    pd.set_option("display.width", 250)
    print("eski R-FL tahminleri önceki dosyalarla aynı:", same)
    print(pd.DataFrame(per_rows).to_string(index=False))
    print(pd.DataFrame(sum_rows).round(3).to_string(index=False))
    print(pd.concat(boot)[["küme", "birim", "metric", "A", "B", "diff_B_minus_A", "ci_low", "ci_high", "ci_excludes_0"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "extract", "prepare", "lock", "evaluate"])
    a = ap.parse_args()
    {"select": cmd_select, "extract": cmd_extract, "prepare": cmd_prepare, "lock": cmd_lock, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
