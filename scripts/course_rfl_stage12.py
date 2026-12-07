"""Ek deney 2: R-FL'nin 1.340 görüntülük eğitim kümesine evre 2 ve evre 1'den yeni EyePACS hastaları eklemek.

Amaç: evre 2 recall'u toparlanıyor mu, evre 3'teki kazanım korunuyor mu, evre 1 ne kadar değişiyor.

Alt komutlar (sırayla):
  select   : önceden sabit kuralla yeni eğitim hastalarını seçer (model tahmini KULLANILMAZ)
  extract  : yalnızca seçilen görüntüleri arşivden çıkarır (parçalar salt okunur) ve doğrular
  prepare  : kopya taraması (mevcut 2.200 EyePACS görüntüsü + APTOS 498), önbellek, manifest
  lock     : eğitimden önce manifest ve sayıları kilitler (LOCK.json)
  [eğitim] : python scripts/train.py --config configs/course_rfl_stage12.yaml --backbone resnet50 --loss focal
  evaluate : 840 / 1.340 / yeni eğitim kümesiyle eğitilmiş üç R-FL'yi aynı doğrulama (180), iç test (180),
             APTOS (498) ve Ek A (500) örneklerinde karşılaştırır

Önceden sabit kurallar:
  * Havuz: iki gözü olan EyePACS hastaları; pilot 600 hasta (train/val/test), pilotta dışlanan 4, Ek A 250,
    Ek A'da dışlanan 6, course_rfl_expanded'da eklenen 250 ve orada dışlanan 7 hasta HARİÇ.
  * Tabakalar gerçek göz etiketleriyle tanımlanır ve öncelik sırasıyla doldurulur:
      1) iki gözü de evre 2 olan hastalar: 120 hasta (240 evre 2 görüntüsü)
      2) iki gözü de evre 1 olan hastalar:  80 hasta (160 evre 1 görüntüsü)
    Toplam 200 hasta / 400 görüntü; iki göz birlikte eğitime girer.
  * Sıra: tabaka içinde sıralı ID → np.random.default_rng(2028).permutation (tabaka sırası 2, 1); ilk n hasta.
  * Kalite veya kopya kuralına takılan hasta iki gözüyle çıkarılır; aynı tabakadan sıradaki yedek girer.
  * 1.340 eğitim, doğrulama, iç test, APTOS ve Ek A listeleri değişmez; model seçimi yalnız doğrulama (180) ile.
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

SEED = 2028
# (tabaka adı, göz etiketi, hasta sayısı) — öncelik sırası
TIERS = [("both_eyes_2", 2, 120), ("both_eyes_1", 1, 80)]
OUT = resolve("outputs/course_rfl_stage12")
PILOT = resolve("outputs/pilot1200")
FULL = resolve("outputs/course_full_matrix")
EXT = resolve("outputs/course_extended_eval")
EXP = resolve("outputs/course_rfl_expanded")
LABELS = Path("C:/dr_data/raw/eyepacs/trainLabels.csv")
IMG_DIR = Path("C:/dr_data/raw/eyepacs/train")
CACHE = Path("C:/dr_data/processed/course_rfl_stage12/eyepacs")
CONFIG = "configs/course_rfl_stage12.yaml"
COLS = ["image", "patient_id", "eye", "label", "split"]
MODELS = {"840": FULL / "runs/R-FL/best.pt", "1340": EXP / "runs/R-FL/best.pt", "yeni": OUT / "runs/R-FL/best.pt"}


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
    return {"pilot_split": set(pd.read_csv(PILOT / "manifests/pilot1200_split.csv")["patient_id"]),
            "pilot_excluded": set(pd.read_csv(PILOT / "manifests/pilot1200_excluded.csv")["patient_id"]),
            "ekA": set(pd.read_csv(EXT / "manifest.csv")["patient_id"]),
            "ekA_excluded": set(pd.read_csv(EXT / "excluded_patients.csv")["patient_id"]),
            "expanded_new_train": set(pd.read_csv(EXP / "new_train_selection.csv")["patient_id"]),
            "expanded_excluded": set(pd.read_csv(EXP / "excluded_patients.csv")["patient_id"])}


def cmd_select(a):
    lab = pd.read_csv(LABELS)
    lab["patient_id"] = lab["image"].str.split("_").str[0].astype(int)
    lab["eye"] = lab["image"].str.split("_").str[1]
    per = lab.groupby("patient_id").agg(n=("eye", "nunique"), lo=("level", "min"), hi=("level", "max"))
    ex = excluded_sets()
    all_ex = set().union(*ex.values())
    own_f = OUT / "excluded_patients.csv"
    own = set(pd.read_csv(own_f)["patient_id"].astype(int)) if own_f.exists() else set()
    pool = per[(per["n"] == 2) & ~per.index.isin(all_ex)]
    rng = np.random.default_rng(SEED)
    picks, stratum_of, pool_sizes = [], {}, {}
    for name, g, n in TIERS:
        ids = np.sort(pool.index[(pool["lo"] == g) & (pool["hi"] == g)].to_numpy())
        pool_sizes[name] = int(len(ids))
        cand = [int(p) for p in rng.permutation(ids) if int(p) not in own]
        if len(cand) < n:
            raise SystemExit(f"{name}: yeterli aday yok")
        picks += cand[:n]
        stratum_of.update({p: name for p in cand[:n]})
    sel = lab[lab["patient_id"].isin(picks)].rename(columns={"level": "label"}).copy()
    sel["stratum"] = sel["patient_id"].map(stratum_of)
    sel["split"] = "train"
    sel = sel[["image", "patient_id", "eye", "label", "stratum", "split"]].sort_values(["stratum", "patient_id", "eye"]).reset_index(drop=True)
    assert not (set(sel["patient_id"]) & all_ex) and len(sel) == 2 * sum(t[2] for t in TIERS) <= 400
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "new_train_selection.csv", index=False)
    reg = {
        "status": "seçim kuralı, tohum ve liste eğitimden ve tahminlerden önce kaydedildi; model tahminleri kullanılmadı",
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "rules": {
            "pool": "iki gözü olan EyePACS hastaları; pilot 600 (train/val/test), pilot dışlanan 4, Ek A 250, Ek A dışlanan 6, "
                    "course_rfl_expanded eklenen 250 ve dışlanan 7 hasta hariç",
            "tiers_in_priority_order": [{"stratum": s, "eye_labels": f"sol = sağ = {g}", "patients": n, "images": 2 * n} for s, g, n in TIERS],
            "order": f"tabaka içinde sıralı ID → np.random.default_rng({SEED}).permutation (tabaka sırası: evre 2, sonra evre 1)",
            "quality": "pilotla aynı geçerlilik kuralı + zip CRC-32",
            "duplicates": "pilotla aynı kopya kuralı; mevcut 2.200 EyePACS görüntüsüne (1.340 eğitim, 180 doğrulama, 180 iç test, Ek A 500) "
                          "ve APTOS 498 dış test görüntüsüne karşı",
            "replacement": "kalite/kopya kuralına takılan hasta iki gözüyle çıkarılır; aynı tabakadan sıradaki aday girer",
            "fixed_sets": "1.340 eğitim, doğrulama (180), iç test (180), APTOS 498 ve Ek A 500 değişmez",
            "training": "R-FL ile aynı yapılandırma (pilot1200.yaml), aynı ImageNet ağırlıkları, seed 42, Focal γ=2, "
                        "val_loss erken durdurma (sabır 5), val MAE seçimi",
        },
        "pool_by_stratum": pool_sizes, "excluded_sets": {k: len(v) for k, v in ex.items()},
        "own_replacements": pd.read_csv(own_f).to_dict("records") if own_f.exists() else [],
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
    base = pd.read_csv(EXP / "manifests/eyepacs_manifest.csv")
    eka = pd.read_csv(EXT / "manifest.csv").assign(split="ekA")
    ref = pd.concat([base[["image", "path", "label", "split", "patient_id"]], eka[["image", "path", "label", "split", "patient_id"]]], ignore_index=True)
    # 1) yeni eğitim görüntüleri ↔ mevcut EyePACS (1.340 eğitim, doğrulama, iç test, Ek A)
    scan_cross_dataset(ref, sel[["image", "label", "path"]], OUT / "dedup_vs_existing", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_existing/aptos_removed.csv")  # dedup modülünün adlandırması
    r1 = r1.assign(new_image=r1["aptos_image"], other=r1["eyepacs_image"] + " (" + r1["eyepacs_split"] + ")")
    # 2) APTOS dış test (498) ↔ yeni eğitim görüntüleri
    aptos = pd.read_csv(EXP / "manifests/aptos_external_manifest.csv")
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
    pilot = pd.read_csv(FULL / "manifests/eyepacs_manifest.csv")
    save_json({"egitim_840": counts(pilot), "egitim_1340": counts(base), "yeni_egitim": counts(man), "eklenen": counts(new)},
              OUT / "split_counts_before_after.json")
    print("önbellek:", len(new), "| eğitim:", int((base.split == "train").sum()), "→", int((man.split == "train").sum()))


def cmd_lock(a):
    man = pd.read_csv(OUT / "manifests/eyepacs_manifest.csv")
    base = pd.read_csv(EXP / "manifests/eyepacs_manifest.csv")
    pilot = pd.read_csv(FULL / "manifests/eyepacs_manifest.csv")
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert reg["selection_sha256"] == sha256_file(OUT / "new_train_selection.csv"), "seçim kayıttan sonra değişmiş"
    for s in ("val", "test"):
        ref = sha_df(pilot[pilot.split == s][COLS].sort_values("image"))
        assert sha_df(man[man.split == s][COLS].sort_values("image")) == ref == sha_df(base[base.split == s][COLS].sort_values("image")), f"{s} değişmiş"
    old_train = base[base.split == "train"][COLS].sort_values("image")
    assert sha_df(man[man.image.isin(old_train.image)][COLS].sort_values("image")) == sha_df(old_train), "1.340 eğitim değişmiş"
    new_p = set(man[man.split == "train"]["patient_id"]) - set(base[base.split == "train"]["patient_id"])
    assert not (new_p & set(base[base.split.isin(["val", "test"])]["patient_id"])) and not (new_p & set(pd.read_csv(EXT / "manifest.csv")["patient_id"]))
    assert not (OUT / "runs").exists(), "eğitim kilitten önce başlamamalı"
    lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "manifest_sha256": sha_df(man[COLS].sort_values("image")),
            "val_test_unchanged": True, "train_1340_unchanged": True, "new_patients_disjoint_from_val_test_ekA": True,
            "counts": json.load(open(OUT / "split_counts_before_after.json", encoding="utf-8")),
            "imagenet_weights": {"file": "resnet50-11ad3fa6.pth",
                                 "sha256": sha256_file(Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")},
            "previous_checkpoints_sha256": {"840": json.load(open(FULL / "frozen/FROZEN.json"))["checkpoints"]["R-FL"],
                                            "1340": json.load(open(EXP / "FROZEN.json", encoding="utf-8"))["checkpoints_sha256"]["yeni"]}}
    save_json(lock, OUT / "LOCK.json")
    print(json.dumps({k: lock[k] for k in ("locked_at", "manifest_sha256", "imagenet_weights", "previous_checkpoints_sha256")}, indent=1))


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
    froz = {k: sha256_file(p) for k, p in MODELS.items()}
    for k in ("840", "1340"):
        assert froz[k] == lock["previous_checkpoints_sha256"][k], f"{k} ağırlığı değişmiş"
    save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoints_sha256": froz,
               "note": "yeni R-FL seçimi yalnız doğrulama (180) ile yapıldı; test kümelerine bakılmadan donduruldu"}, OUT / "FROZEN.json")
    sets = {"dogrulama": man[man.split == "val"].reset_index(drop=True),
            "ic_test": man[man.split == "test"].reset_index(drop=True),
            "aptos": pd.read_csv(OUT / "manifests/aptos_external_manifest.csv"),
            "ekA": pd.read_csv(EXT / "manifest.csv")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    preds = {}
    for tag, p in MODELS.items():
        ck = torch.load(p, map_location=device, weights_only=False)
        m = DRModel(ck["backbone"], ck["head"], pretrained=False).to(device)
        m.load_state_dict(ck["model"])
        for sname, df in sets.items():
            out = _predict_df(m, df, ck["head"], cfg, device, amp).set_index("image").loc[df["image"]].reset_index()
            out.to_csv(pdir / f"R-FL_{tag}_{sname}.csv", index=False)
            preds[(tag, sname)] = out["y_pred"].to_numpy()
        del m
    # önceki tahminler yeniden üretiliyor mu (aynı ağırlık, aynı kod)
    same = {}
    for tag, old_tag in (("840", "eski"), ("1340", "yeni")):
        for sname in ("ic_test", "aptos", "ekA"):
            old = pd.read_csv(EXP / "predictions" / f"R-FL_{old_tag}_{sname}.csv").set_index("image").loc[sets[sname]["image"]]
            same[f"{tag}_{sname}"] = bool((old["y_pred"].to_numpy() == preds[(tag, sname)]).all())

    per_rows, sum_rows, boot, conf_rows = [], [], [], []
    for sname, df in sets.items():
        y = df["label"].to_numpy()
        for g in range(5):
            msk = y == g
            n = int(msk.sum())
            row = {"küme": sname, "evre": g, "örnek": n}
            for tag in MODELS:
                c = int((preds[(tag, sname)][msk] == g).sum())
                row[f"{tag} doğru"] = c
                row[f"{tag} recall"] = round(c / n, 3) if n else np.nan
            per_rows.append(row)
        for tag in MODELS:
            pr = preds[(tag, sname)]
            mt = compute_metrics(y, pr)
            sum_rows.append({"küme": sname, "model": tag, "n": len(y), **{k: mt[k] for k in ("accuracy", "macro_f1", "mae", "severe_error_rate", "qwk")},
                             "gercek2_tahmin3": int(((y == 2) & (pr == 3)).sum()), "gercek2_n": int((y == 2).sum())})
            cm = pd.crosstab(pd.Categorical(y, categories=range(5)), pd.Categorical(pr, categories=range(5)), dropna=False)
            for g in range(5):
                conf_rows.append({"küme": sname, "model": tag, "gerçek": g, **{f"tahmin_{j}": int(cm.loc[g, j]) for j in range(5)}})
        groups = None if sname == "aptos" else df["patient_id"].to_numpy()
        for ref in ("1340", "840"):
            b = paired_bootstrap(y, preds[(ref, sname)], preds[("yeni", sname)], groups=groups,
                                 metrics=["accuracy", "macro_f1", "mae", "severe_error_rate", "recall_0", "recall_1", "recall_2", "recall_3", "recall_4"],
                                 n_boot=int(cfg["report"]["n_boot"]), seed=int(cfg["report"]["boot_seed"]))
            b.insert(0, "küme", sname)
            b.insert(1, "karşılaştırma", f"yeni - {ref}")
            b.insert(2, "birim", "hasta" if groups is not None else "görüntü")
            boot.append(b)
    pd.DataFrame(per_rows).to_csv(OUT / "per_grade_comparison.csv", index=False)
    pd.DataFrame(sum_rows).to_csv(OUT / "summary_metrics.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(OUT / "confusion_matrices.csv", index=False)
    pd.concat(boot).to_csv(OUT / "paired_bootstrap.csv", index=False)
    save_json({"previous_predictions_reproduced": same}, OUT / "evaluation_checks.json")
    pd.set_option("display.width", 250)
    print("önceki tahminler yeniden üretildi:", same)
    print(pd.DataFrame(per_rows).to_string(index=False))
    print(pd.DataFrame(sum_rows).round(3).to_string(index=False))
    print(pd.concat(boot)[["küme", "karşılaştırma", "birim", "metric", "A", "B", "diff_B_minus_A", "ci_low", "ci_high", "ci_excludes_0"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "extract", "prepare", "lock", "evaluate"])
    a = ap.parse_args()
    {"select": cmd_select, "extract": cmd_extract, "prepare": cmd_prepare, "lock": cmd_lock, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
