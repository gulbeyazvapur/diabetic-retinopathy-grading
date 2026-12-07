"""APTOS ince ayarı, tek değişiklik: eğitimde evre 3 ve 4'ün örnekleme ağırlığı 1,5 (diğerleri 1).

Referans: outputs/course_aptos_ft (ince ayarlı RETFound-Green, epoch 8) — DOKUNULMAZ, yalnızca okunur.
Aynı başlangıç ağırlıkları (RFG 2. koşu), aynı APTOS eğitim/doğrulama listeleri, tohum 42, aynı ayarlar.
Örnekleme: WeightedRandomSampler(ağırlık 1 / 1,5; replacement=True; num_samples = eğitim boyu; tohumlu üreteç).
Karşılaştırma: yalnızca APTOS doğrulama (352); her iki model en yüksek skorlu evreyi tahmin eder.
Kilitli/açılmış 940 test görüntüsü bu betikte hiç okunmaz.

  register : karar kuralı ve kurulum, eğitimden önce PREREGISTRATION.json
  train    : eğitim
  compare  : doğrulamada karşılaştırma + karar
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_aptos_ft as F  # noqa: E402
import course_res384 as R  # noqa: E402
import course_rfg as C  # noqa: E402
import course_rfg_lr as L  # noqa: E402

SEED = 42
W34 = 1.5
OUT = resolve("outputs/course_aptos_ft_w34")
REF_DIR = F.OUT
REF_CKPT = REF_DIR / "runs/aptosft_s42/runs/R-FL/best.pt"
NEW_CKPT = OUT / f"runs/aptosft_w34_s{SEED}/runs/R-FL/best.pt"
P = [f"prob_{k}" for k in range(5)]


def ref_hashes():
    return {"best.pt": sha256_file(REF_CKPT), "FROZEN.json": sha256_file(REF_DIR / "FROZEN.json"),
            "results.csv": sha256_file(REF_DIR / "results.csv"), "aptos_split.csv": sha256_file(REF_DIR / "aptos_split.csv")}


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    lock = json.load(open(REF_DIR / "LOCK.json", encoding="utf-8"))
    save_json({"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "reference": {"checkpoint": str(REF_CKPT), "sha256": ref_hashes(), "note": "referans model saklanır, üzerine yazılmaz"},
               "start_from": {"checkpoint": str(F.CUR_CKPT), "sha256": sha256_file(F.CUR_CKPT)},
               "data": {"train_sha256": lock["sha256"]["train"], "val_sha256": lock["sha256"]["val"]},
               "single_change": f"eğitim örnekleme ağırlığı: evre 3 ve 4 → {W34}, evre 0–2 → 1 (WeightedRandomSampler, replacement=True, "
                                "num_samples = eğitim boyu, tohum 42). Referans eğitimde karıştırma (shuffle) kullanılmıştı.",
               "unchanged": "omurga lr 1e-5, başlık 1e-4, ilk epoch ısınma, Focal γ=2 (sınıf ağırlıkları eğitim kümesinden, aynı formül), "
                            "392, normalizasyon 0,5, batch 16, ≤30 epoch, plato val MAE, val_loss erken durdurma 5, seçim val MAE, hflip+15°, AMP",
               "decision_rule": {"set": "APTOS doğrulama (352), her iki model en yüksek skorlu evre",
                                 "switch_if_all": ["evre 3 doğru sayısı veya evre 4 doğru sayısından en az biri artar, diğeri azalmaz",
                                                   "evre 0, 1, 2 doğru sayıları azalmaz", "genel doğruluk azalmaz"],
                                 "otherwise": "referans model korunur",
                                 "test": "açılmış 940 görüntülük test model seçiminde kullanılmaz"}},
              OUT / "PREREGISTRATION.json")
    print((OUT / "PREREGISTRATION.json").read_text(encoding="utf-8"))


def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    import drgrade.data as D
    import drgrade.train as T
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    sp = pd.read_csv(REF_DIR / "aptos_split.csv")
    assert R.sha_df(sp[sp.split == "train"][["image", "label"]].sort_values("image")) == reg["data"]["train_sha256"]
    assert sha256_file(F.CUR_CKPT) == reg["start_from"]["sha256"]
    rd = OUT / "runs" / f"aptosft_w34_s{SEED}"
    assert not (rd / "runs/R-FL/DONE.json").exists()
    (rd / "manifests").mkdir(parents=True, exist_ok=True)
    sp[sp.split.isin(["train", "val"])].to_csv(rd / "manifests/eyepacs_manifest.csv", index=False)
    C.patch_norm()
    RFG = C.make_model_class()
    holder = {}
    cur = torch.load(F.CUR_CKPT, map_location="cpu", weights_only=False)["model"]

    def model_factory(backbone, head, pretrained=True):
        m = RFG(load=False)
        m.load_state_dict(cur, strict=True)
        holder["m"] = m
        return m
    T.DRModel = model_factory
    n_tr = int((sp.split == "train").sum())
    torch.optim.AdamW = L.make_optimizer_class(holder, math.ceil(n_tr / 16))
    orig = D.make_loader
    info = {}

    def weighted_loader(df, cfg, train, batch_size, seed):
        if not train:
            return orig(df, cfg, train, batch_size, seed)
        w = np.where(df["label"].to_numpy() >= 3, W34, 1.0)
        g = torch.Generator()
        g.manual_seed(seed)
        info.update({"n": len(df), "weights": {int(k): float(v) for k, v in zip(df.label, w)},
                     "expected_share_34": float(w[df.label.to_numpy() >= 3].sum() / w.sum()),
                     "raw_share_34": float((df.label.to_numpy() >= 3).mean())})
        nw = cfg["train"].get("num_workers", 4)
        return DataLoader(D.FundusDataset(df, D.build_transform(True, cfg)), batch_size=batch_size,
                          sampler=WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(df), replacement=True, generator=g),
                          drop_last=False, num_workers=nw, pin_memory=torch.cuda.is_available(), generator=g,
                          worker_init_fn=D._seed_worker, persistent_workers=nw > 0)
    T.make_loader = weighted_loader
    cfg = load_config(C.CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", f"data.img_size={C.SIZE}", f"seed={SEED}"])
    res = T.train_condition(cfg, "resnet50", "focal", False, False)
    save_json({"sampler": info, "start_sha256": sha256_file(F.CUR_CKPT), "warmup_steps": math.ceil(n_tr / 16)}, OUT / "TRAIN_SETUP.json")
    print(res)


def cmd_compare(a):
    from drgrade.metrics import confusion
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert ref_hashes() == reg["reference"]["sha256"], "referans dosyaları değişmiş"
    sp = pd.read_csv(REF_DIR / "aptos_split.csv")
    va = sp[sp.split == "val"].reset_index(drop=True)
    assert R.sha_df(va[["image", "label"]].sort_values("image")) == reg["data"]["val_sha256"]
    (OUT / "predictions").mkdir(exist_ok=True)
    preds = {}
    for k, ck in (("referans", REF_CKPT), ("w34", NEW_CKPT)):
        o = F.predict(ck, va)
        o.to_csv(OUT / "predictions" / f"val_{k}.csv", index=False)
        preds[k] = o[P].to_numpy().argmax(1)
    old = pd.read_csv(REF_DIR / "val_predictions_ince_ayarli.csv").set_index("image").loc[va.image]
    same_ref = bool((old[P].to_numpy().argmax(1) == preds["referans"]).all())
    y = va.label.to_numpy()
    cms = {k: confusion(y, p) for k, p in preds.items()}
    rows = []
    for g in range(5):
        r = {"ölçüt": f"evre {g} doğru"}
        for k, cm in cms.items():
            r[k] = f"{cm[g, g]}/{cm[g].sum()} (%{100 * cm[g, g] / cm[g].sum():.1f})"
        r["fark"] = int(cms["w34"][g, g] - cms["referans"][g, g])
        rows.append(r)
    rows.append({"ölçüt": "genel doğruluk", **{k: f"{np.trace(cm)}/{cm.sum()} (%{100 * np.trace(cm) / cm.sum():.1f})" for k, cm in cms.items()},
                 "fark": int(np.trace(cms["w34"]) - np.trace(cms["referans"]))})
    for t in (3, 4):
        rows.append({"ölçüt": f"evre 2 → {t}", **{k: int(cm[2, t]) for k, cm in cms.items()}, "fark": int(cms["w34"][2, t] - cms["referans"][2, t])})
    rows.append({"ölçüt": "evre 2 → 3 veya 4", **{k: int(cm[2, 3:].sum()) for k, cm in cms.items()},
                 "fark": int(cms["w34"][2, 3:].sum() - cms["referans"][2, 3:].sum())})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "comparison_val.csv", index=False)
    d = {g: int(cms["w34"][g, g] - cms["referans"][g, g]) for g in range(5)}
    dacc = int(np.trace(cms["w34"]) - np.trace(cms["referans"]))
    c1 = (d[3] > 0 and d[4] >= 0) or (d[4] > 0 and d[3] >= 0)
    c2 = all(d[g] >= 0 for g in (0, 1, 2))
    c3 = dacc >= 0
    switch = bool(c1 and c2 and c3)
    changed = int((preds["w34"] != preds["referans"]).sum())
    fixed = int(((preds["w34"] == y) & (preds["referans"] != y)).sum())
    broke = int(((preds["w34"] != y) & (preds["referans"] == y)).sum())
    dec = {"decided_at": time.strftime("%Y-%m-%d %H:%M:%S"), "set": "APTOS doğrulama (352)", "rule": "en yüksek skor",
           "reference_val_predictions_reproduced": same_ref,
           "diff_correct_by_grade": d, "diff_correct_total": dacc,
           "conditions": {"evre3_veya_4_iyilesir_digeri_dusmez": c1, "evre0_1_2_dusmez": c2, "genel_dogruluk_dusmez": c3},
           "decision": "YENİ MODEL ADAY" if switch else "MEVCUT MODEL KORUNUR",
           "changed_predictions": changed, "newly_correct": fixed, "newly_wrong": broke,
           "confusion": {k: cm.tolist() for k, cm in cms.items()},
           "checkpoints_sha256": {"referans": sha256_file(REF_CKPT), "w34": sha256_file(NEW_CKPT)},
           "test_used": False}
    save_json(dec, OUT / "DECISION.json")
    if switch:
        save_json({"candidate": str(NEW_CKPT), "sha256": dec["checkpoints_sha256"]["w34"], "rule": "en yüksek skor",
                   "basis": f"doğrulama 352 görüntü; {changed} tahmin değişti ({fixed} yeni doğru, {broke} yeni yanlış)",
                   "note": "aday; açılmış 940 test ile doğrulanmadı ve seçimde kullanılmadı"}, OUT / "CANDIDATE.json")
    pd.set_option("display.width", 200)
    print(tab.to_string(index=False))
    for k, cm in cms.items():
        print(k); print(cm)
    print(json.dumps({k: v for k, v in dec.items() if k != "confusion"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "train", "compare"])
    a = ap.parse_args()
    {"register": cmd_register, "train": cmd_train, "compare": cmd_compare}[a.cmd](a)
