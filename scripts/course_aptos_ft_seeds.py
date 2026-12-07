"""Orijinal APTOS ince ayar tarifinin tohum tekrarları (43, 44): EMA yok, ağırlıklı örnekleme yok.

Tarif scripts/course_aptos_ft.py cmd_train ile aynı; yalnızca tohum ve çıktı klasörü farklı.
Referans (tohum 42, outputs/course_aptos_ft) DOKUNULMAZ. "42 tekrarı" = outputs/course_aptos_ft_ema içindeki normal
ağırlıklar (EMA yalnızca gölge kopya tuttu; eğitim yolunu etkilemedi).
Karşılaştırma yalnızca APTOS doğrulama (352), en yüksek skor. 940 görüntülük test okunmaz.

  train --seed N | compare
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

OUT = resolve("outputs/course_aptos_ft_seeds")
REF_DIR = F.OUT
P = [f"prob_{k}" for k in range(5)]
RUNS = {"42 (referans)": REF_DIR / "runs/aptosft_s42/runs/R-FL",
        "42 tekrarı": resolve("outputs/course_aptos_ft_ema/runs/aptosft_ema_s42/runs/R-FL"),
        "43": OUT / "runs/aptosft_s43/runs/R-FL",
        "44": OUT / "runs/aptosft_s44/runs/R-FL"}


def cmd_train(a):
    import torch

    import drgrade.train as T
    seed = a.seed
    assert seed in (43, 44)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.load(open(REF_DIR / "LOCK.json", encoding="utf-8"))
    sp = pd.read_csv(REF_DIR / "aptos_split.csv")
    assert R.sha_df(sp[sp.split == "train"][["image", "label"]].sort_values("image")) == lock["sha256"]["train"]
    rd = OUT / "runs" / f"aptosft_s{seed}"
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
    save_json({"seed": seed, "start_from": str(F.CUR_CKPT), "start_sha256": sha256_file(F.CUR_CKPT), "lr_backbone": L.LR_BACKBONE,
               "lr_head": L.LR_HEAD, "warmup_steps": math.ceil(n_tr / 16), "recipe": "course_aptos_ft.cmd_train ile aynı; EMA yok, ağırlıklı örnekleme yok",
               "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}, OUT / f"TRAIN_SETUP_s{seed}.json")
    cfg = load_config(C.CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", f"data.img_size={C.SIZE}", f"seed={seed}"])
    print(T.train_condition(cfg, "resnet50", "focal", False, False))


def cmd_compare(a):
    from drgrade.metrics import confusion
    lock = json.load(open(REF_DIR / "LOCK.json", encoding="utf-8"))
    sp = pd.read_csv(REF_DIR / "aptos_split.csv")
    va = sp[sp.split == "val"].reset_index(drop=True)
    assert R.sha_df(va[["image", "label"]].sort_values("image")) == lock["sha256"]["val"]
    ref_sha = sha256_file(RUNS["42 (referans)"] / "best.pt")
    assert ref_sha == "bf4829fac23a61a6a85db8d781bf75ab12f454fd393b381d44ddcca9434fc8c2", "referans ağırlıkları değişmiş"
    (OUT / "predictions").mkdir(exist_ok=True)
    y = va.label.to_numpy()
    pred, cms, info = {}, {}, {}
    for k, d in RUNS.items():
        o = F.predict(d / "best.pt", va)
        o.to_csv(OUT / "predictions" / f"val_{k.split()[0]}{'_tekrar' if 'tekrar' in k else ''}.csv", index=False)
        pred[k] = o[P].to_numpy().argmax(1)
        cms[k] = confusion(y, pred[k])
        done = json.load(open(d / "DONE.json", encoding="utf-8"))
        info[k] = {"best_epoch": done["best_epoch"], "epochs_run": done["epochs_run"], "sha256": sha256_file(d / "best.pt")}
    rows = []
    for g in range(5):
        c = {k: int(cm[g, g]) for k, cm in cms.items()}
        rows.append({"ölçüt": f"evre {g} doğru (/{int(cms['43'][g].sum())})", **{k: f"{v}/{cms[k][g].sum()} (%{100 * v / cms[k][g].sum():.1f})" for k, v in c.items()},
                     "en düşük": min(c.values()), "en yüksek": max(c.values()), "aralık": max(c.values()) - min(c.values()),
                     "ortalama": round(float(np.mean(list(c.values()))), 2), "std": round(float(np.std(list(c.values()), ddof=1)), 2)})
    c = {k: int(np.trace(cm)) for k, cm in cms.items()}
    rows.append({"ölçüt": "genel doğru (/352)", **{k: f"{v}/352 (%{100 * v / 352:.1f})" for k, v in c.items()},
                 "en düşük": min(c.values()), "en yüksek": max(c.values()), "aralık": max(c.values()) - min(c.values()),
                 "ortalama": round(float(np.mean(list(c.values()))), 2), "std": round(float(np.std(list(c.values()), ddof=1)), 2)})
    rows.append({"ölçüt": "seçilen epoch", **{k: v["best_epoch"] for k, v in info.items()}})
    rows.append({"ölçüt": "çalışan epoch", **{k: v["epochs_run"] for k, v in info.items()}})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "seed_table_val.csv", index=False)
    ks = list(RUNS)
    pair = []
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a_, b_ = ks[i], ks[j]
            r = {"koşu A": a_, "koşu B": b_, "farklı tahmin": int((pred[a_] != pred[b_]).sum())}
            for g in (1, 3, 4):
                m = y == g
                r[f"evre {g}: yalnız A doğru"] = int(((pred[a_] == g) & (pred[b_] != g) & m).sum())
                r[f"evre {g}: yalnız B doğru"] = int(((pred[b_] == g) & (pred[a_] != g) & m).sum())
            pair.append(r)
    pairs = pd.DataFrame(pair)
    pairs.to_csv(OUT / "pairwise_val.csv", index=False)
    stable = {}
    for g in (1, 3, 4):
        m = y == g
        allc = np.all([pred[k][m] == g for k in ks], axis=0)
        anyc = np.any([pred[k][m] == g for k in ks], axis=0)
        stable[g] = {"n": int(m.sum()), "dördünde_de_doğru": int(allc.sum()), "en_az_birinde_doğru": int(anyc.sum()),
                     "koşuya_göre_değişen": int((anyc & ~allc).sum()), "hiçbirinde_doğru_değil": int((~anyc).sum())}
    save_json({"runs": info, "stability": stable, "confusion": {k: cm.tolist() for k, cm in cms.items()}, "test_used": False,
               "reference_unchanged_sha256": ref_sha}, OUT / "summary.json")
    pd.set_option("display.width", 250)
    print(tab.to_string(index=False))
    print(pairs.to_string(index=False))
    print(json.dumps(stable, ensure_ascii=False, indent=1))
    for k, cm in cms.items():
        print(k); print(cm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "compare"])
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"train": cmd_train, "compare": cmd_compare}[a.cmd](a)
