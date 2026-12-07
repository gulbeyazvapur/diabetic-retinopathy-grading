"""APTOS'a uyarlama deneyi: RETFound-Green 2. koşu (EyePACS) → APTOS ince ayar (tohum 42); kilitli APTOS testinde 3 koşul.

Alt komutlar (sırayla):
  prepare  : 2.588 yeni APTOS görüntüsü → indirme doğrulaması, kalite, kopya (açılmış 1.074 APTOS + diskteki 7.000 EyePACS;
             yeni görüntüler kendi içinde kopya kümeleri), bölme %45 / %15 / %40 (evreye göre tabakalı, tohum 2034), 392 önbellek
  lock     : bölme listelerinin özetleri, test kilidi (tahmin yok)
  train    : 2. koşu ağırlıklarından başla; APTOS eğitim (train) + doğrulama (val); ayarlar 2. koşuyla aynı
             (omurga lr 1e-5, başlık 1e-4, ilk epoch doğrusal ısınma, Focal γ=2, 392, batch 16, ≤30 epoch,
             val_loss erken durdurma sabır 5, seçim val MAE)
  freeze   : ağırlık özetleri + eşikler (EyePACS eşiği; APTOS doğrulama evre 0'da FA ≤ %10) — test açılmadan
  evaluate : kilitli testte 3 koşul + görüntü bazlı bootstrap
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_res384 as R  # noqa: E402
import course_rfg as C  # noqa: E402
import course_rfg_lr as L  # noqa: E402
from course_res384_threshold import five_class, score  # noqa: E402
from extract_pilot_images import check_image  # noqa: E402

SEED = 42
SPLIT_SEED = 2034
FRAC = {"train": 0.45, "val": 0.15, "test": 0.40}
OUT = resolve("outputs/course_aptos_ft")
APTOS_DIR = Path("C:/dr_data/raw/aptos/train_images")
EYE_DIR = Path("C:/dr_data/raw/eyepacs/train")
CACHE = Path("C:/dr_data/processed/course_aptos_ft")
CUR_CKPT = resolve("outputs/course_rfg_lr/runs/rfglr_s42/runs/R-FL/best.pt")
EYEPACS_THR = ("outputs/course_rfg_lr/thresholds.json", "RETFound-Green 2. koşu (lr 1e-5/1e-4 + ısınma)")
P = [f"prob_{k}" for k in range(5)]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def cmd_prepare(a):
    from drgrade.dedup import ncc, pairs_within, phash_from_signature, read_gray, scan_cross_dataset, signature
    lab = pd.read_csv("C:/dr_data/raw/aptos/train.csv").set_index("id_code").diagnosis
    ids = [l.strip()[:-4] for l in open(OUT / "new_aptos_2588.txt") if l.strip()]
    opened = [l.strip() for l in open(OUT / "opened_before_1074.txt") if l.strip()]
    assert len(ids) == 2588 and not (set(ids) & set(opened))
    new = pd.DataFrame({"image": ids, "label": lab.loc[ids].to_numpy(), "path": [str(APTOS_DIR / f"{i}.png") for i in ids]})
    missing = [p for p in new.path if not os.path.exists(p)]
    assert not missing, f"eksik dosya {len(missing)}"
    # 1) kalite
    q = pd.DataFrame([{**check_image(Path(p)), "image": i} for i, p in zip(new.image, new.path)])
    q.to_csv(OUT / "quality_check.csv", index=False)
    bad_q = set(q.loc[~q.ok.astype(bool), "image"])
    cfg = load_config("configs/course_res384.yaml")
    d = cfg["data"]["dedup"]
    kw = dict(phash_strict=int(d["phash_strict"]), phash_candidate=int(d["phash_candidate"]), ncc_threshold=float(d["ncc_threshold"]),
              top_k=int(d["top_k"]), workers=8, internal_check=False)
    c = ["image", "path", "label", "split", "patient_id"]
    # 2) açılmış verilerle: 1.074 APTOS + diskteki bütün EyePACS (7.000)
    ap_old = pd.DataFrame({"image": opened, "path": [str(APTOS_DIR / f"{i}.png") for i in opened], "label": lab.loc[opened].to_numpy(),
                           "split": "aptos_acilmis", "patient_id": -1})
    eyl = pd.read_csv("C:/dr_data/raw/eyepacs/trainLabels.csv").set_index("image").level
    ey_ids = sorted(f[:-5] for f in os.listdir(EYE_DIR) if f.endswith(".jpeg"))
    ey = pd.DataFrame({"image": ey_ids, "path": [str(EYE_DIR / f"{i}.jpeg") for i in ey_ids], "label": eyl.loc[ey_ids].to_numpy(),
                       "split": "eyepacs_disk", "patient_id": [int(i.split("_")[0]) for i in ey_ids]})
    cand = new[~new.image.isin(bad_q)].reset_index(drop=True)
    scan_cross_dataset(pd.concat([ap_old, ey], ignore_index=True)[c], cand[["image", "label", "path"]], OUT / "dedup_vs_opened", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_opened/aptos_removed.csv")
    bad_x = set(r1.aptos_image)
    # 3) yeni görüntüler kendi içinde: kopya kümeleri (union-find)
    rest = cand[~cand.image.isin(bad_x)].reset_index(drop=True)
    sig = [signature(read_gray(p)) for p in rest.path]
    ph = np.array([phash_from_signature(s) for s in sig], dtype=np.uint64)
    m5 = [md5(p) for p in rest.path]
    parent = list(range(len(rest)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    links = []
    for i, j, h in pairs_within(ph, int(d["phash_candidate"])):
        n = ncc(sig[i], sig[j])
        if m5[i] == m5[j] or h <= int(d["phash_strict"]) or n >= float(d["ncc_threshold"]):
            parent[find(i)] = find(j)
            links.append({"a": rest.image[i], "b": rest.image[j], "hamming": h, "ncc_highpass": round(n, 4), "md5_ayni": m5[i] == m5[j],
                          "etiket_a": int(rest.label[i]), "etiket_b": int(rest.label[j])})
    pd.DataFrame(links).to_csv(OUT / "internal_duplicate_links.csv", index=False)
    rest["kume"] = [find(i) for i in range(len(rest))]
    rows_removed = [{"image": i, "neden": "kalite: " + q.set_index("image").reason[i]} for i in sorted(bad_q)]
    rows_removed += [{"image": r.aptos_image, "neden": f"açılmış veriyle kopya: {r.reason} ~ {r.eyepacs_image} ({r.eyepacs_split}); NCC {r.ncc_highpass}"}
                     for r in r1.itertuples()]
    keep = []
    for k, g in rest.groupby("kume"):
        g = g.sort_values("image")
        if g.label.nunique() > 1:
            rows_removed += [{"image": i, "neden": f"yeni görüntüler içinde kopya kümesi, çelişen etiketler {sorted(g.label.unique().tolist())}"} for i in g.image]
            continue
        keep.append(g.iloc[0])
        rows_removed += [{"image": i, "neden": f"yeni görüntüler içinde kopya (tutulan {g.image.iloc[0]})"} for i in g.image.iloc[1:]]
    final = pd.DataFrame(keep).reset_index(drop=True)
    pd.DataFrame(rows_removed).to_csv(OUT / "removed_images.csv", index=False)
    # 4) bölme: evreye göre tabakalı, tohum 2034
    rng = np.random.default_rng(SPLIT_SEED)
    split = {}
    for g in range(5):
        ims = np.sort(final.loc[final.label == g, "image"].to_numpy())
        ims = ims[rng.permutation(len(ims))]
        n = len(ims)
        ntr, nva = int(round(FRAC["train"] * n)), int(round(FRAC["val"] * n))
        split.update({i: "train" for i in ims[:ntr]})
        split.update({i: "val" for i in ims[ntr:ntr + nva]})
        split.update({i: "test" for i in ims[ntr + nva:]})
    final["split"] = final.image.map(split)
    final["patient_id"] = np.arange(len(final)) + 10_000_000  # APTOS'ta hasta kimliği yok: görüntü başına sahte kimlik
    R.CACHE, R.RES = CACHE, [C.SIZE]
    final["cached_path"] = R.cache_both(final)[C.SIZE]
    final[["image", "patient_id", "label", "split", "path", "cached_path"]].to_csv(OUT / "aptos_split.csv", index=False)
    counts = {"baslangic": new.label.value_counts().reindex(range(5), fill_value=0).to_dict(), "kalite_disi": len(bad_q),
              "acilmis_veriyle_kopya": len(bad_x), "ic_kopya_veya_celiski_cikarilan": len(rest) - len(final),
              "kalan": final.label.value_counts().reindex(range(5), fill_value=0).to_dict(),
              **{s: final[final.split == s].label.value_counts().reindex(range(5), fill_value=0).to_dict() for s in ("train", "val", "test")}}
    counts = json.loads(json.dumps(counts, default=int))
    save_json(counts, OUT / "split_counts.json")
    print(json.dumps(counts, ensure_ascii=False, indent=1))


def cmd_lock(a):
    sp = pd.read_csv(OUT / "aptos_split.csv")
    assert not (OUT / "runs").exists()
    lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "split_seed": SPLIT_SEED, "fractions": FRAC,
            "sha256": {s: R.sha_df(sp[sp.split == s][["image", "label"]].sort_values("image")) for s in ("train", "val", "test")},
            "counts": json.load(open(OUT / "split_counts.json", encoding="utf-8")),
            "note": "test listesi kilitlendi; ağırlık ve eşikler test açılmadan FROZEN.json'a yazılacak; APTOS'ta hasta kimliği yok"}
    save_json(lock, OUT / "LOCK.json")
    print(json.dumps(lock, ensure_ascii=False, indent=1))


def cmd_train(a):
    import torch

    import drgrade.train as T
    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    sp = pd.read_csv(OUT / "aptos_split.csv")
    assert R.sha_df(sp[sp.split == "train"][["image", "label"]].sort_values("image")) == lock["sha256"]["train"]
    rd = OUT / "runs" / f"aptosft_s{SEED}"
    (rd / "manifests").mkdir(parents=True, exist_ok=True)
    sp[sp.split.isin(["train", "val"])].to_csv(rd / "manifests/eyepacs_manifest.csv", index=False)  # eğitim kodu bu adı okur
    C.patch_norm()
    RFG = C.make_model_class()
    holder = {}
    cur = torch.load(CUR_CKPT, map_location="cpu", weights_only=False)["model"]

    def model_factory(backbone, head, pretrained=True):
        m = RFG(load=False)
        m.load_state_dict(cur, strict=True)  # 2. koşu (EyePACS) ağırlıklarından başla
        holder["m"] = m
        return m
    T.DRModel = model_factory
    torch.optim.AdamW = L.make_optimizer_class(holder, math.ceil((sp.split == "train").sum() / 16))
    save_json({"start_from": str(CUR_CKPT), "start_sha256": sha256_file(CUR_CKPT), "lr_backbone": L.LR_BACKBONE, "lr_head": L.LR_HEAD,
               "warmup_steps": math.ceil((sp.split == "train").sum() / 16), "seed": SEED,
               "unchanged": "Focal γ=2, 392, normalizasyon 0,5, batch 16, ≤30 epoch, plato val MAE (0,5; 2), val_loss erken durdurma 5, seçim val MAE, hflip+15°, AMP"},
              OUT / "TRAIN_SETUP.json")
    cfg = load_config(C.CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", f"data.img_size={C.SIZE}", f"seed={SEED}"])
    print(T.train_condition(cfg, "resnet50", "focal", False, False))


def predict(ckpt, df):
    import torch

    from drgrade.evaluate import _predict_df
    C.patch_norm()
    m = C.make_model_class()(load=False).cuda()
    m.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=False)["model"])
    cfg = load_config(C.CONFIG, [f"data.img_size={C.SIZE}", "train.num_workers=0"])
    return _predict_df(m, df, "softmax", cfg, torch.device("cuda"), True).set_index("image").loc[df.image].reset_index()


def thr_val(o):
    y = o.y_true.to_numpy()
    am = o[P].to_numpy().argmax(1)
    s0 = np.sort(score(o)[(y == 0) & np.isin(am, [0, 1])])[::-1]
    k = int(np.floor(0.10 * (y == 0).sum()))
    return float(np.nextafter(s0[k], np.inf)) if k < len(s0) else float("-inf")


MODELS = {"mevcut": CUR_CKPT, "ince_ayarli": OUT / "runs" / f"aptosft_s{SEED}" / "runs/R-FL/best.pt"}


def cmd_freeze(a):
    assert not (OUT / "FROZEN.json").exists()
    sp = pd.read_csv(OUT / "aptos_split.csv")
    va = sp[sp.split == "val"].reset_index(drop=True)
    thr = {}
    for k, p in MODELS.items():
        o = predict(p, va)
        o.to_csv(OUT / f"val_predictions_{k}.csv", index=False)
        thr[k] = thr_val(o)
    fn, key = EYEPACS_THR
    froz = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoints_sha256": {k: sha256_file(p) for k, p in MODELS.items()},
            "conditions": {"1_mevcut_EyePACS_esigi": {"model": "mevcut", "threshold": float(json.load(open(resolve(fn), encoding="utf-8"))["thresholds_val2_FA10"][key])},
                           "2_mevcut_APTOS_dogrulama_esigi": {"model": "mevcut", "threshold": thr["mevcut"]},
                           "3_ince_ayarli_APTOS_dogrulama_esigi": {"model": "ince_ayarli", "threshold": thr["ince_ayarli"]}},
            "threshold_rule": "argmax∈{0,1} ise s=p1/(p0+p1) ≥ eşik → 1, değilse 0; argmax∈{2,3,4} değişmez. APTOS eşiği: doğrulama evre 0'da FA ≤ %10",
            "preprocessing": "orijinal → siyah kenar kırpma → kare dolgu → INTER_AREA 392×392; normalizasyon 0,5/0,5",
            "test_sha256": json.load(open(OUT / "LOCK.json", encoding="utf-8"))["sha256"]["test"],
            "note": "test tahmini alınmadan sabitlendi; test sonucuna göre değiştirilmez"}
    save_json(froz, OUT / "FROZEN.json")
    print(json.dumps(froz, ensure_ascii=False, indent=1))


def stats(y, pr):
    from drgrade.metrics import confusion, macro_f1_from_cm
    cm = confusion(y, pr)
    o = {f"evre{g}": f"{cm[g, g]}/{cm[g].sum()}" for g in range(5)}
    o.update({f"evre{g}_dogru": int(cm[g, g]) for g in range(5)})
    o.update({"evre1_dogru_n": int(cm[1, 1]), "evre1_recall": cm[1, 1] / max(cm[1].sum(), 1),
              "evre1_precision": cm[1, 1] / cm[:, 1].sum() if cm[:, 1].sum() else np.nan,
              "evre0_to_1": int(cm[0, 1]), "evre0_FA_oran": cm[0, 1] / max(cm[0].sum(), 1),
              "evre2_to_01": int(cm[2, :2].sum()), "evre34_to_01": int(cm[3:, :2].sum()), "evre2_4_to_01": int(cm[2:, :2].sum()),
              "dogru": int(np.trace(cm)), "n": int(cm.sum()), "accuracy": float(np.trace(cm) / cm.sum()), "macro_f1": macro_f1_from_cm(cm),
              "cm": cm.tolist()})
    return o


def cmd_evaluate(a):
    froz = json.load(open(OUT / "FROZEN.json", encoding="utf-8"))
    for k, p in MODELS.items():
        assert sha256_file(p) == froz["checkpoints_sha256"][k]
    sp = pd.read_csv(OUT / "aptos_split.csv")
    te = sp[sp.split == "test"].reset_index(drop=True)
    assert R.sha_df(te[["image", "label"]].sort_values("image")) == froz["test_sha256"]
    out = {k: predict(p, te) for k, p in MODELS.items()}
    (OUT / "predictions").mkdir(exist_ok=True)
    for k, o in out.items():
        o.to_csv(OUT / "predictions" / f"test_{k}.csv", index=False)
    y = te.label.to_numpy()
    preds = {c: five_class(out[v["model"]], v["threshold"]) for c, v in froz["conditions"].items()}
    preds_argmax = {f"{k}_en_yuksek_skor": o.y_pred.to_numpy() for k, o in out.items()}
    rows = [{"koşul": c, **stats(y, p)} for c, p in {**preds, **preds_argmax}.items()]
    res = pd.DataFrame(rows)
    res.drop(columns="cm").to_csv(OUT / "results.csv", index=False)
    res[["koşul", "cm"]].to_json(OUT / "confusion_matrices.json", orient="records", force_ascii=False, indent=1)
    rng = np.random.default_rng(2026)
    idxs = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    mets = ["evre1_dogru_n", "evre1_recall", "evre1_precision", "evre0_to_1", "evre0_FA_oran", "evre2_to_01", "evre34_to_01", "evre2_4_to_01",
            "accuracy", "macro_f1"] + [f"evre{g}_dogru" for g in range(5)]
    brow = []
    cs = list(froz["conditions"])
    for a_, b_ in ((cs[2], cs[1]), (cs[1], cs[0]), (cs[2], cs[0])):
        pa, pb = preds[a_], preds[b_]
        pt = {m: stats(y, pa)[m] - stats(y, pb)[m] for m in mets}
        bs = [{m: stats(y[ix], pa[ix])[m] - stats(y[ix], pb[ix])[m] for m in mets} for ix in idxs]
        for m in mets:
            dd = np.array([b[m] for b in bs], float)
            dd = dd[~np.isnan(dd)]
            brow.append({"karşılaştırma": f"{a_} − {b_}", "ölçüt": m, "fark": pt[m], "ga_alt": np.quantile(dd, .025), "ga_üst": np.quantile(dd, .975)})
    boot = pd.DataFrame(brow)
    boot.to_csv(OUT / "bootstrap.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns="cm").round(3).T.to_string())
    for r in rows:
        print(r["koşul"]); print(np.array(r["cm"]))
    print(boot.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "lock", "train", "freeze", "evaluate"])
    a = ap.parse_args()
    {"prepare": cmd_prepare, "lock": cmd_lock, "train": cmd_train, "freeze": cmd_freeze, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
