"""Nihai APTOS rezerv değerlendirmesi: RETFound-Green 2. koşu (tohum 42) ↔ ResNet50 R-FL 384 (3.500 EyePACS, tohum 42).

  freeze   : rezerv listesi (diskteki, 500'lük seçim dışı 574 APTOS görüntüsü) → kopya kontrolü (APTOS 498, EyePACS eğitim 3.500 +
             doğrulama 180 + val2 yeni 200, rezerv içi) → ağırlık özetleri, ön işleme, EyePACS val2'de sabitlenmiş eşikler → FROZEN.json.
             Tahmin alınmaz.
  evaluate : FROZEN.json'daki ağırlık/eşiklerle iki model × iki kural; bootstrap (görüntü bazlı; APTOS'ta hasta kimliği yok).
Kopya kuralı öncekilerle aynı: MD5 veya imza-pHash Hamming ≤ 2 veya (Hamming ≤ 12 ve yüksek geçiren NCC ≥ 0,90).
Rezerv içi kopyada alfabetik olarak ilk görüntü tutulur, diğeri çıkarılır.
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
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_res384 as R  # noqa: E402
import course_rfg as C  # noqa: E402
from course_res384_threshold import five_class  # noqa: E402

OUT = resolve("outputs/course_aptos_reserve")
APTOS_DIR = Path("C:/dr_data/raw/aptos/train_images")
APTOS_CSV = Path("C:/dr_data/raw/aptos/train.csv")
CACHE = Path("C:/dr_data/processed/course_aptos_reserve")
MODELS = {"ResNet50": {"ckpt": resolve("outputs/course_res384_big/runs/r384big_s42/runs/R-FL/best.pt"), "size": 384, "norm": "imagenet",
                       "thr_src": ("outputs/course_res384_big/FROZEN.json", "thresholds_val2_FA10", "yeni_s42")},
          "RETFound-Green": {"ckpt": resolve("outputs/course_rfg_lr/runs/rfglr_s42/runs/R-FL/best.pt"), "size": 392, "norm": "0.5",
                             "thr_src": ("outputs/course_rfg_lr/thresholds.json", "thresholds_val2_FA10", "RETFound-Green 2. koşu (lr 1e-5/1e-4 + ısınma)")}}
P = [f"prob_{k}" for k in range(5)]


def reserve_list():
    sel = set(pd.read_csv(resolve("outputs/pilot1200/manifests/aptos500_selection.csv")).id_code)
    disk = sorted(f[:-4] for f in os.listdir(APTOS_DIR) if f.endswith(".png"))
    lab = pd.read_csv(APTOS_CSV).set_index("id_code").diagnosis
    ids = [i for i in disk if i not in sel]
    return pd.DataFrame({"image": ids, "label": lab.loc[ids].to_numpy(), "path": [str(APTOS_DIR / f"{i}.png") for i in ids]})


def cmd_freeze(a):
    from drgrade.dedup import hash_table, ncc, read_gray, crop_fundus_gray, signature, scan_cross_dataset, _to_u64, pairs_within
    assert not (OUT / "FROZEN.json").exists(), "zaten dondurulmuş"
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/course_res384.yaml")
    d = cfg["data"]["dedup"]
    kw = dict(phash_strict=int(d["phash_strict"]), phash_candidate=int(d["phash_candidate"]), ncc_threshold=float(d["ncc_threshold"]),
              top_k=int(d["top_k"]), workers=8, internal_check=False)
    res = reserve_list()
    used = set(pd.read_csv(resolve("outputs/course_res384/manifests/aptos_384.csv")).image)
    assert len(res) == 574 and not (set(res.image) & used)
    c = ["image", "path", "label", "split", "patient_id"]
    # 1) rezerv ↔ önceki APTOS 498
    ap = pd.read_csv(resolve("outputs/course_res384/manifests/aptos_384.csv")).assign(split="aptos498", patient_id=-1)
    scan_cross_dataset(ap[c], res[["image", "label", "path"]], OUT / "dedup_vs_aptos498", **kw)
    r1 = pd.read_csv(OUT / "dedup_vs_aptos498/aptos_removed.csv").assign(neden="önceki APTOS 498 ile kopya")
    # 2) rezerv ↔ EyePACS eğitim (3.500) + doğrulama (180) + val2 yeni (200)
    f = C.frames()
    ey = pd.concat([f["eyepacs"][f["eyepacs"].split.isin(["train", "val"])][c],
                    f["val2"][f["val2"].stratum.ne("eski_dogrulama")].assign(split="val2_yeni")[c]], ignore_index=True)
    scan_cross_dataset(ey, res[["image", "label", "path"]], OUT / "dedup_vs_eyepacs_train_val", **kw)
    r2 = pd.read_csv(OUT / "dedup_vs_eyepacs_train_val/aptos_removed.csv").assign(neden="EyePACS eğitim/doğrulama ile kopya")
    # 3) rezerv içi
    import hashlib
    md5 = {i: hashlib.md5(open(p, "rb").read()).hexdigest() for i, p in zip(res.image, res.path)}
    sig = {i: signature(read_gray(p)) for i, p in zip(res.image, res.path)}  # scan_cross_dataset ile aynı imza
    from drgrade.dedup import phash_from_signature
    ph = np.array([phash_from_signature(sig[i]) for i in res.image], dtype=np.uint64)
    pairs = pairs_within(ph, int(d["phash_candidate"]))
    internal = []
    for i, j, h in pairs:
        a_, b_ = res.image.iloc[i], res.image.iloc[j]
        n = ncc(sig[a_], sig[b_])
        if md5[a_] == md5[b_] or h <= int(d["phash_strict"]) or n >= float(d["ncc_threshold"]):
            keep, drop = sorted([a_, b_])
            internal.append({"aptos_image": drop, "eyepacs_image": keep, "hamming": h, "ncc_highpass": n, "neden": "rezerv içi kopya",
                             "etiket_tutulan": int(res.set_index("image").label[keep]), "etiket_cikarilan": int(res.set_index("image").label[drop])})
    # MD5 eşleri aynı imzaya (Hamming 0) sahip olduğundan pairs_within ile zaten yakalanır
    r3 = pd.DataFrame(internal)
    removed = pd.concat([r1, r2, r3], ignore_index=True)
    removed.to_csv(OUT / "removed_images.csv", index=False)
    drop = set(removed["aptos_image"])
    final = res[~res.image.isin(drop)].reset_index(drop=True)
    final.to_csv(OUT / "reserve_final.csv", index=False)
    thr = {}
    for k, m in MODELS.items():
        fn, key, sub = m["thr_src"]
        thr[k] = float(json.load(open(resolve(fn), encoding="utf-8"))[key][sub])
    froz = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "models": {k: {"checkpoint": str(m["ckpt"]), "sha256": sha256_file(m["ckpt"]), "input": f"{m['size']}×{m['size']}",
                           "normalization": "ImageNet ortalama/std" if m["norm"] == "imagenet" else "0,5/0,5",
                           "threshold_val2_FA10": thr[k], "threshold_source": m["thr_src"][0]} for k, m in MODELS.items()},
            "preprocessing": "orijinal tam çözünürlük → siyah kenar kırpma (eşik 10) → kare dolgu → INTER_AREA ile tek adımda S×S (drgrade.preprocess.crop_pad_resize)",
            "decision_rules": {"ana": "EyePACS val2'de sabitlenen eşik: argmax∈{0,1} ise s=p1/(p0+p1) ≥ eşik → 1, değilse 0; argmax∈{2,3,4} değişmez",
                               "ek": "en yüksek skorlu evre (argmax)"},
            "reserve": {"initial": 574, "initial_by_grade": res.label.value_counts().sort_index().to_dict(), "removed": len(drop),
                        "final": len(final), "final_by_grade": final.label.value_counts().sort_index().to_dict(),
                        "final_list_sha256": sha256_file(OUT / "reserve_final.csv")},
            "patient_level": "APTOS'ta hasta kimliği yok; hasta bazlı ayrım ve aynı hastanın iki gözü doğrulanamaz",
            "note": "APTOS sonuçlarına göre eşik veya ağırlık değiştirilmez"}
    save_json(froz, OUT / "FROZEN.json")
    print(json.dumps(froz["reserve"], ensure_ascii=False, indent=1))
    if len(removed):
        print(removed.to_string(index=False))


def predict(name, df):
    import torch

    from drgrade.evaluate import _predict_df
    from drgrade.models import DRModel
    m = MODELS[name]
    R.CACHE, R.RES = CACHE, [m["size"]]
    paths = R.cache_both(df)[m["size"]]
    d = df.assign(cached_path=paths)
    cfg = load_config("configs/course_res384.yaml", [f"data.img_size={m['size']}", "train.num_workers=0"])
    dev = torch.device("cuda")
    ck = torch.load(m["ckpt"], map_location=dev, weights_only=False)
    if name == "RETFound-Green":
        C.patch_norm()
        model = C.make_model_class()(load=False).to(dev)
    else:
        model = DRModel("resnet50", ck["head"], pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    return _predict_df(model, d, "softmax", cfg, dev, True).set_index("image").loc[d.image].reset_index()


def stats(y, pr):
    from drgrade.metrics import confusion, macro_f1_from_cm
    cm = confusion(y, pr)
    out = {}
    for g in range(5):
        out[f"evre{g}_dogru"] = int(cm[g, g]); out[f"evre{g}_n"] = int(cm[g].sum())
    out.update({"dogru": int(np.trace(cm)), "n": int(cm.sum()), "accuracy": float(np.trace(cm) / cm.sum()), "macro_f1": macro_f1_from_cm(cm),
                "evre1_recall": cm[1, 1] / max(cm[1].sum(), 1), "evre1_precision": cm[1, 1] / cm[:, 1].sum() if cm[:, 1].sum() else np.nan,
                "tahmin1_toplam": int(cm[:, 1].sum()), "evre0_to_1": int(cm[0, 1]), "evre0_to_1_oran": cm[0, 1] / max(cm[0].sum(), 1),
                "evre2_to_01": int(cm[2, :2].sum()), "evre34_to_01": int(cm[3:, :2].sum()), "evre34_n": int(cm[3:].sum()), "cm": cm.tolist()})
    return out


def cmd_evaluate(a):
    froz = json.load(open(OUT / "FROZEN.json", encoding="utf-8"))
    final = pd.read_csv(OUT / "reserve_final.csv")
    assert sha256_file(OUT / "reserve_final.csv") == froz["reserve"]["final_list_sha256"]
    for k, m in MODELS.items():
        assert sha256_file(m["ckpt"]) == froz["models"][k]["sha256"], f"{k} ağırlığı değişmiş"
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    preds = {}
    for k in MODELS:
        o = predict(k, final)
        assert (o.y_true.to_numpy() == final.label.to_numpy()).all()
        o.to_csv(pdir / f"{k}_s42_aptos_reserve.csv", index=False)
        thr = froz["models"][k]["threshold_val2_FA10"]
        preds[(k, "EyePACS eşiği")] = five_class(o, thr)
        preds[(k, "en yüksek skor")] = o.y_pred.to_numpy()
    y = final.label.to_numpy()
    rows = [{"model": k, "kural": r, **stats(y, p)} for (k, r), p in preds.items()]
    res = pd.DataFrame(rows)
    res.drop(columns="cm").to_csv(OUT / "results.csv", index=False)
    res[["model", "kural", "cm"]].to_json(OUT / "confusion_matrices.json", orient="records", force_ascii=False, indent=1)
    # görüntü bazlı bootstrap (2.000): RETFound-Green − ResNet50, her kural
    rng = np.random.default_rng(2026)
    idxs = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    mets = ["accuracy", "macro_f1", "evre1_recall", "evre1_precision", "evre0_to_1", "evre0_to_1_oran", "evre2_to_01", "evre34_to_01"] + \
           [f"evre{g}_dogru" for g in range(5)]
    brow = []
    for rule in ("EyePACS eşiği", "en yüksek skor"):
        a_, b_ = preds[("RETFound-Green", rule)], preds[("ResNet50", rule)]
        pt = {m: stats(y, a_)[m] - stats(y, b_)[m] for m in mets}
        bs = []
        for ix in idxs:
            sa, sb = stats(y[ix], a_[ix]), stats(y[ix], b_[ix])
            bs.append({m: sa[m] - sb[m] for m in mets})
        for m in mets:
            dd = np.array([b[m] for b in bs], float)
            dd = dd[~np.isnan(dd)]
            brow.append({"kural": rule, "ölçüt": m, "fark_RFG-ResNet50": pt[m], "ga_alt": np.quantile(dd, .025), "ga_üst": np.quantile(dd, .975)})
    boot = pd.DataFrame(brow)
    boot.to_csv(OUT / "bootstrap_rfg_minus_resnet50.csv", index=False)
    pd.set_option("display.width", 260)
    print(res.drop(columns="cm").round(3).T.to_string())
    for r in rows:
        print(r["model"], r["kural"]); print(np.array(r["cm"]))
    print(boot.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "evaluate"])
    a = ap.parse_args()
    {"freeze": cmd_freeze, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
