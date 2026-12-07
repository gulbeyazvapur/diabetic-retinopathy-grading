"""Kullanılmamış EyePACS hastalarından hasta bazlı yeni eğitim havuzu + yeni doğrulama (eğitim YOK).

  split   : hasta bazlı bölme (etiketlerden; görüntü açılmadan). Hariç: diskteki 7.000 görüntünün hastaları ve
            outputs/ altındaki herhangi bir CSV'de geçen EyePACS kimliklerinin hastaları (sentetik akış dahil, temkinli).
            Doğrulama: tohumlu açgözlü hasta seçimi; hedef evre 1/3/4 için 60–80 görüntü (hedef 70), evre 0 ≥ 150, evre 2 ≥ 100.
            Eğitim havuzu: kalan hastalardan en az bir gözü evre ≥1 olan HERKES + evre-0-yalnız hastalardan tohumlu 1.500 hasta.
            Kalan evre-0-yalnız hastalar çıkarılmaz (yedek).
  extract : yalnızca seçilen görüntüleri train.zip.001–005'ten çıkarır (CRC-32), parçalar değiştirilmez.
  check   : kalite + kopya (açılmış EyePACS 7.000 + APTOS 3.662'ye karşı; yeni görüntüler kendi içinde, bölümler arası)
            + sayım tabloları. Kopya/kalite nedeniyle çıkan görüntünün hastası bölümünde kalır (iki göz aynı bölüm kuralı bozulmaz).
"""
import argparse
import glob
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_pilot_images import PARTS, MultiPart, check_image  # noqa: E402

OUT = resolve("outputs/eyepacs_new_split")
LABELS = "C:/dr_data/raw/eyepacs/trainLabels.csv"
DISK = Path("C:/dr_data/raw/eyepacs/train")
NEW_DIR = Path("C:/dr_data/raw/eyepacs/train_new")
APTOS_DIR = Path("C:/dr_data/raw/aptos/train_images")
SEED = 2035
N_TRAIN_G0_PATIENTS = 1500
TARGET = {0: 150, 1: 70, 2: 100, 3: 70, 4: 70}
CAP = {1: 80, 3: 80, 4: 80}


def used_ids():
    disk = {f[:-5] for f in os.listdir(DISK) if f.endswith(".jpeg")}
    ids = set(disk)
    for f in glob.glob(str(resolve("outputs") / "**/*.csv"), recursive=True):
        if "eyepacs_new_split" in f:
            continue
        try:
            d = pd.read_csv(f, dtype=str, usecols=lambda c: c in ("image", "eyepacs_image", "a", "b"))
        except Exception:
            continue
        for c in d.columns:
            ids |= {x for x in d[c].dropna() if re.fullmatch(r"\d+_(left|right)", x)}
    return disk, ids


def cmd_split(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "split.csv").exists()
    lab = pd.read_csv(LABELS)
    lab["patient_id"] = lab.image.str.split("_").str[0].astype(int)
    disk, ids = used_ids()
    used_p = {int(i.split("_")[0]) for i in ids}
    un = lab[~lab.patient_id.isin(used_p)].copy()
    rng = np.random.default_rng(SEED)
    pats = un.groupby("patient_id")["level"].apply(list)
    order = rng.permutation(np.array(pats.index))
    cnt = {g: 0 for g in range(5)}
    val = []

    def helps(levels):
        if any(cnt[g] + levels.count(g) > CAP[g] for g in CAP):
            return False
        return any(cnt[g] < TARGET[g] and g in levels for g in range(5))
    # önce nadir evreler (4, 3, 1), sonra 2 ve 0; her turda tohumlu sırayla
    for focus in (4, 3, 1, 2, 0):
        for p in order:
            if cnt[focus] >= TARGET[focus]:
                break
            lv = pats[p]
            if p in val or focus not in lv or not helps(lv):
                continue
            val.append(p)
            for g in lv:
                cnt[g] += 1
    valset = set(val)
    rest = pats[~pats.index.isin(valset)]
    pos = rest[rest.apply(lambda l: max(l) >= 1)].index
    g0 = np.array(sorted(rest[rest.apply(lambda l: max(l) == 0)].index))
    g0_train = set(rng.choice(g0, N_TRAIN_G0_PATIENTS, replace=False).tolist())
    un["split"] = np.where(un.patient_id.isin(valset), "val_new",
                           np.where(un.patient_id.isin(pos) | un.patient_id.isin(g0_train), "train_pool", "reserve_not_extracted"))
    un.rename(columns={"level": "label"}).to_csv(OUT / "split.csv", index=False)
    assert un.groupby("patient_id").split.nunique().max() == 1  # iki göz aynı bölüm
    assert not (set(un.image) & ids)
    save_json({"seed": SEED, "excluded_patients": len(used_p), "excluded_images_known": len(ids), "disk_images": len(disk),
               "targets": TARGET, "caps": CAP, "n_train_g0_only_patients": N_TRAIN_G0_PATIENTS,
               "rule": "hasta bazlı; iki göz aynı bölüm; doğrulama tohumlu açgözlü (önce evre 4, 3, 1, sonra 2, 0)"}, OUT / "split_meta.json")
    print(table(un.rename(columns={"level": "label"})).to_string())


def table(df):
    rows = []
    for s, g in df.groupby("split"):
        r = {"bölüm": s, "hasta": g.patient_id.nunique(), "görüntü": len(g)}
        for k in range(5):
            r[f"evre{k}_görüntü"] = int((g.label == k).sum())
            r[f"evre{k}_hasta"] = int(g[g.label == k].patient_id.nunique())
        rows.append(r)
    return pd.DataFrame(rows).set_index("bölüm").T


def cmd_extract(a):
    sp = pd.read_csv(OUT / "split.csv")
    want = sp[sp.split.isin(["train_pool", "val_new"])].image.tolist()
    NEW_DIR.mkdir(parents=True, exist_ok=True)
    mp = MultiPart(PARTS)
    n_new = 0
    with zipfile.ZipFile(io.BufferedReader(mp, buffer_size=1 << 20)) as z:
        by_base = {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
        miss = [i for i in want if f"{i}.jpeg" not in by_base]
        assert not miss, miss[:5]
        for k, img in enumerate(want, 1):
            dst = NEW_DIR / f"{img}.jpeg"
            zi = z.getinfo(by_base[f"{img}.jpeg"])
            if not (dst.exists() and dst.stat().st_size == zi.file_size):
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(z.read(zi))  # CRC-32 burada denetlenir
                tmp.replace(dst)
                n_new += 1
            if k % 1000 == 0:
                print(f"{k}/{len(want)}", flush=True)
    mp.close()
    save_json({"requested": len(want), "newly_written": n_new, "dir": str(NEW_DIR),
               "bytes": int(sum((NEW_DIR / f"{i}.jpeg").stat().st_size for i in want))}, OUT / "extract_report.json")
    print(json.loads((OUT / "extract_report.json").read_text(encoding="utf-8")))


def cmd_check(a):
    from drgrade.dedup import ncc, pairs_within, phash_from_signature, read_gray, scan_cross_dataset, signature
    sp = pd.read_csv(OUT / "split.csv")
    new = sp[sp.split.isin(["train_pool", "val_new"])].reset_index(drop=True)
    new["path"] = [str(NEW_DIR / f"{i}.jpeg") for i in new.image]
    from multiprocessing import Pool
    with Pool(8) as pool:
        q = pool.map(check_image, [Path(p) for p in new.path], chunksize=32)
    q = pd.DataFrame([{**r, "image": i} for r, i in zip(q, new.image)])
    q.to_csv(OUT / "quality_check.csv", index=False)
    bad_q = set(q.loc[~q.ok.astype(bool), "image"])
    cfg = load_config("configs/course_res384.yaml")
    d = cfg["data"]["dedup"]
    kw = dict(phash_strict=int(d["phash_strict"]), phash_candidate=int(d["phash_candidate"]), ncc_threshold=float(d["ncc_threshold"]),
              top_k=int(d["top_k"]), workers=8, internal_check=False)
    eyl = pd.read_csv(LABELS).set_index("image").level
    ey_ids = sorted(f[:-5] for f in os.listdir(DISK) if f.endswith(".jpeg"))
    ap = pd.read_csv("C:/dr_data/raw/aptos/train.csv")
    ref = pd.concat([
        pd.DataFrame({"image": ey_ids, "path": [str(DISK / f"{i}.jpeg") for i in ey_ids], "label": eyl.loc[ey_ids].to_numpy(),
                      "split": "eyepacs_acilmis", "patient_id": [int(i.split("_")[0]) for i in ey_ids]}),
        pd.DataFrame({"image": ap.id_code, "path": [str(APTOS_DIR / f"{i}.png") for i in ap.id_code], "label": ap.diagnosis,
                      "split": "aptos_tumu", "patient_id": -1})], ignore_index=True)
    cand = new[~new.image.isin(bad_q)].reset_index(drop=True)
    scan_cross_dataset(ref[["image", "path", "label", "split", "patient_id"]], cand[["image", "label", "path"]], OUT / "dedup_vs_opened", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_opened/aptos_removed.csv")
    bad_x = set(r1.aptos_image)
    rest = cand[~cand.image.isin(bad_x)].reset_index(drop=True)
    sig = [signature(read_gray(p)) for p in rest.path]
    ph = np.array([phash_from_signature(s) for s in sig], dtype=np.uint64)
    links = []
    for i, j, h in pairs_within(ph, int(d["phash_candidate"])):
        n = ncc(sig[i], sig[j])
        if h <= int(d["phash_strict"]) or n >= float(d["ncc_threshold"]):
            links.append({"a": rest.image[i], "b": rest.image[j], "split_a": rest.split[i], "split_b": rest.split[j],
                          "ayni_hasta": rest.patient_id[i] == rest.patient_id[j], "hamming": h, "ncc_highpass": round(n, 4)})
    lk = pd.DataFrame(links, columns=["a", "b", "split_a", "split_b", "ayni_hasta", "hamming", "ncc_highpass"])
    lk.to_csv(OUT / "internal_duplicate_links.csv", index=False)
    # bölümler arası iç kopya → doğrulama tarafındaki görüntü çıkarılır (eğitim havuzu korunur); bölüm içi → bilgi
    cross = lk[lk.split_a != lk.split_b]
    bad_i = set(np.where(cross.split_a == "val_new", cross.a, cross.b))
    removed = ([{"image": i, "neden": "kalite: " + q.set_index("image").reason[i]} for i in sorted(bad_q)]
               + [{"image": r.aptos_image, "neden": f"açılmış veriyle kopya: {r.reason} ~ {r.eyepacs_image} ({r.eyepacs_split}); NCC {r.ncc_highpass}"}
                  for r in r1.itertuples()]
               + [{"image": i, "neden": "eğitim havuzundaki bir görüntüyle bölümler arası kopya"} for i in sorted(bad_i)])
    pd.DataFrame(removed, columns=["image", "neden"]).to_csv(OUT / "removed_images.csv", index=False)
    drop = bad_q | bad_x | bad_i
    final = new[~new.image.isin(drop)].reset_index(drop=True)
    final[["image", "patient_id", "label", "split", "path"]].to_csv(OUT / "final_split.csv", index=False)
    t_before = table(new)
    t_after = table(final)
    t_after.to_csv(OUT / "counts_final.csv")
    v = final[final.split == "val_new"]
    summary = {"quality_removed": len(bad_q), "dup_vs_opened_removed": len(bad_x), "cross_split_internal_dup_removed": len(bad_i),
               "within_split_internal_dup_links": int((lk.split_a == lk.split_b).sum()),
               "same_patient_links": int(lk.ayni_hasta.sum()) if len(lk) else 0,
               "patient_overlap_with_previous": 0, "image_overlap_with_previous_ids": 0,
               "val_grade_images_patients": {g: [int((v.label == g).sum()), int(v[v.label == g].patient_id.nunique())] for g in range(5)},
               "two_eyes_same_split": bool(final.groupby("patient_id").split.nunique().max() == 1)}
    save_json(summary, OUT / "check_summary.json")
    print("ÖNCE\n", t_before.to_string(), "\nSONRA\n", t_after.to_string())
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def cmd_topup(a):
    """Kopya kuralı sonrası evre 1 doğrulamada 59'a düştü → eğitim havuzundan, görüntüsü çıkarılmamış ve yalnızca evre 1
    gözleri olan hastalar (tohumlu sıra) doğrulamaya taşınır; hedef ≥ 60. Hiçbir model tahmini alınmadan yapılır."""
    f = pd.read_csv(OUT / "final_split.csv")
    assert not (OUT / "topup.json").exists()
    v = f[f.split == "val_new"]
    need = 60 - int((v.label == 1).sum())
    moved = []
    if need > 0:
        tp = f[f.split == "train_pool"]
        cand = tp.groupby("patient_id").label.agg(lambda s: sorted(s))
        cand = cand[cand.apply(lambda l: l == [1, 1])].index.to_numpy()
        rng = np.random.default_rng(SEED + 1)
        for p in rng.permutation(np.sort(cand)):
            if need <= 0:
                break
            moved.append(int(p))
            need -= 2
        f.loc[f.patient_id.isin(moved), "split"] = "val_new"
    f.to_csv(OUT / "final_split.csv", index=False)
    table(f).to_csv(OUT / "counts_final.csv")
    save_json({"moved_patients": moved, "reason": "evre 1 doğrulama hedefi ≥60 (kopya kuralı sonrası 59)", "seed": SEED + 1}, OUT / "topup.json")
    assert f.groupby("patient_id").split.nunique().max() == 1
    print(moved); print(table(f).to_string())


def cmd_baseline(a):
    """Referans modelin (APTOS ince ayarlı RFG, tohum 42) yeni EyePACS doğrulamasındaki başlangıç değerleri (yalnızca tahmin)."""
    import course_aptos_ft as F
    import course_res384 as R
    from drgrade.metrics import confusion
    f = pd.read_csv(OUT / "final_split.csv")
    v = f[f.split == "val_new"].reset_index(drop=True)
    R.CACHE, R.RES = Path("C:/dr_data/processed/eyepacs_new_split"), [392]
    v["cached_path"] = R.cache_both(v)[392]
    ref = resolve("outputs/course_aptos_ft/runs/aptosft_s42/runs/R-FL/best.pt")
    o = F.predict(ref, v)
    o.to_csv(OUT / "val_new_predictions_referans.csv", index=False)
    y = v.label.to_numpy()
    p = o[[f"prob_{k}" for k in range(5)]].to_numpy().argmax(1)
    cm = confusion(y, p)
    rows = [{"evre": g, "doğru": int(cm[g, g]), "toplam": int(cm[g].sum()), "recall": cm[g, g] / cm[g].sum(),
             "tahmin": int(cm[:, g].sum()), "precision": cm[g, g] / cm[:, g].sum() if cm[:, g].sum() else np.nan} for g in range(5)]
    pd.DataFrame(rows).to_csv(OUT / "baseline_referans_val_new.csv", index=False)
    save_json({"confusion": cm.tolist(), "accuracy": float(np.trace(cm) / cm.sum()), "n": int(cm.sum())}, OUT / "baseline_referans_val_new.json")
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print(cm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "extract", "check", "topup", "baseline"])
    a = ap.parse_args()
    {"split": cmd_split, "extract": cmd_extract, "check": cmd_check, "topup": cmd_topup, "baseline": cmd_baseline}[a.cmd](a)
