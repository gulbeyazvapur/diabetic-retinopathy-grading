"""Ağırlık seçimi ölçütü denemesi (yeni veri yok): 3.500 görüntülük R-FL 384×384.

  rerun --seed S : course_res384_big koşusunu AYNI ayarlarla tekrarlar; her epoch'ta ağırlık + val2 (course_bin01: eski doğrulama
                   + 100 yeni hasta) tahminlerini saklar. Eğitim kodu değişmez: drgrade.train.validate sarmalanır.
  select --seed S: iki seçim kuralı (yalnız val2 / eski doğrulama ile):
                   A) mevcut: eski doğrulama (180) val MAE en düşük (eşitlikte QWK) — eğitim kodunun kendi seçimi
                   B) yeni : val2'de evre 0 gözlerinde yanlış alarm ≤ %10 eşiğiyle (beş evreli kural) en çok evre 1 yakalayan epoch
                      (eşitlikte düşük val2 kaybı yok → düşük eski-doğrulama MAE)
                   Her kural için eşik val2'de; ağırlık + eşik dondurulur (SELECTION_s{S}.json).
  dev --seeds    : dondurulmuş seçimleri geliştirme kümesinde (course_res384 dev600; ağırlık/eşik seçiminde kullanılmadı) karşılaştırır.
Açılmış test kümeleri (course_bin01 testi, course_res384_big nihai testi) seçim/eşik için KULLANILMAZ.
"""
import argparse
import json
import shutil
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

BIG = resolve("outputs/course_res384_big")
BIN = resolve("outputs/course_bin01")
RES = resolve("outputs/course_res384")
OUT = resolve("outputs/course_res384_big_select")
CONFIG = "configs/course_res384.yaml"
P = [f"prob_{k}" for k in range(5)]


def val2():
    m = pd.read_csv(BIN / "manifests/bin01_manifest.csv")
    return m[m.split == "val2"].reset_index(drop=True)


def thr_val2(o):
    y = o.y_true.to_numpy()
    am = o[P].to_numpy().argmax(1)
    s0 = np.sort(score(o)[(y == 0) & np.isin(am, [0, 1])])[::-1]
    k = int(np.floor(0.10 * (y == 0).sum()))
    return float(np.nextafter(s0[k], np.inf)) if k < len(s0) else float("-inf")


def cmd_rerun(a):
    import torch

    import drgrade.train as T
    from drgrade.evaluate import _predict_df

    seed = a.seed
    rd = OUT / "runs" / f"rerun_s{seed}"
    (rd / "manifests").mkdir(parents=True, exist_ok=True)
    src = BIG / "runs" / f"r384big_s{seed}" / "manifests"
    for f in ("eyepacs_manifest.csv", "aptos_external_manifest.csv"):
        shutil.copyfile(src / f, rd / "manifests" / f)
    cfg = load_config(CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", "data.img_size=384", f"seed={seed}"])
    pcfg = load_config(CONFIG, ["data.img_size=384", "train.num_workers=0", f"seed={seed}"])
    v2 = val2()
    ep_dir = rd / "epochs"
    ep_dir.mkdir(exist_ok=True)
    orig = T.validate
    state = {"epoch": 0}

    def validate_and_dump(model, loader, head, criterion, device, amp, limit=None):
        out = orig(model, loader, head, criterion, device, amp, limit)
        e = state["epoch"]
        with torch.no_grad():
            o = _predict_df(model, v2, head, pcfg, device, amp).set_index("image").loc[v2.image].reset_index()
        o.to_csv(ep_dir / f"val2_ep{e:02d}.csv", index=False)
        torch.save({"model": model.state_dict(), "epoch": e, "backbone": "resnet50", "head": head}, ep_dir / f"ep{e:02d}.pt")
        state["epoch"] += 1
        return out

    T.validate = validate_and_dump
    print(T.train_condition(cfg, "resnet50", "focal", False, False))


def cmd_select(a):
    import torch
    seed = a.seed
    rd = OUT / "runs" / f"rerun_s{seed}"
    h = pd.read_csv(rd / "runs/R-FL/history.csv")
    rows = []
    for e in h.epoch:
        o = pd.read_csv(rd / "epochs" / f"val2_ep{e:02d}.csv")
        y = o.y_true.to_numpy()
        t = thr_val2(o)
        r = summarize(y, five_class(o, t))
        m01 = np.isin(y, [0, 1])
        rows.append({"epoch": int(e), "eşik": t, "val2_yakalanan_1": r["yakalanan_1"], "val2_FA": r["FA_0to1"], "val2_2to1": r["gercek2_tahmin1"],
                     "val2_AUC_1v0": R.auc(y[m01] == 1, score(o)[m01]), "eski_val_MAE": float(h.loc[h.epoch == e, "val_mae"].iloc[0]),
                     "eski_val_QWK": float(h.loc[h.epoch == e, "val_qwk"].iloc[0]), "is_best_MAE": bool(h.loc[h.epoch == e, "is_best"].iloc[0])})
    ep = pd.DataFrame(rows)
    ep.to_csv(rd / "epoch_val2_scores.csv", index=False)
    a_ep = int(torch.load(rd / "runs/R-FL/best.pt", map_location="cpu", weights_only=False)["epoch"])
    b_ep = int(ep.sort_values(["val2_yakalanan_1", "eski_val_MAE"], ascending=[False, True]).iloc[0].epoch)
    sel = {"seed": seed, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "A_MAE": {"epoch": a_ep, "threshold": float(ep.loc[ep.epoch == a_ep, "eşik"].iloc[0]),
                     "weights": str(rd / "epochs" / f"ep{a_ep:02d}.pt"), "sha256": sha256_file(rd / "epochs" / f"ep{a_ep:02d}.pt")},
           "B_val2_evre1": {"epoch": b_ep, "threshold": float(ep.loc[ep.epoch == b_ep, "eşik"].iloc[0]),
                            "weights": str(rd / "epochs" / f"ep{b_ep:02d}.pt"), "sha256": sha256_file(rd / "epochs" / f"ep{b_ep:02d}.pt")},
           "note": "seçim ve eşikler yalnız val2 / eski doğrulama ile; açılmış test kümeleri kullanılmadı"}
    save_json(sel, OUT / f"SELECTION_s{seed}.json")
    pd.set_option("display.width", 220)
    print(ep.round(3).to_string(index=False))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "weights"}) for k, v in sel.items()}, ensure_ascii=False, indent=1))


def cmd_dev(a):
    import torch

    from drgrade.evaluate import _predict_df
    from drgrade.models import DRModel
    cfg = load_config(CONFIG, ["data.img_size=384", "train.num_workers=0"])
    dev = pd.read_csv(RES / "manifests/dev_384.csv")
    device = torch.device("cuda")
    rows, preds = [], {}
    for seed in a.seeds:
        sel = json.load(open(OUT / f"SELECTION_s{seed}.json", encoding="utf-8"))
        for rule in ("A_MAE", "B_val2_evre1"):
            s = sel[rule]
            assert sha256_file(s["weights"]) == s["sha256"]
            ck = torch.load(s["weights"], map_location=device, weights_only=False)
            m = DRModel("resnet50", ck["head"], pretrained=False).to(device)
            m.load_state_dict(ck["model"])
            o = _predict_df(m, dev, ck["head"], cfg, device, True).set_index("image").loc[dev.image].reset_index()
            o["patient_id"] = dev.patient_id.to_numpy()
            o.to_csv(OUT / f"dev600_s{seed}_{rule}.csv", index=False)
            y = o.y_true.to_numpy()
            m01 = np.isin(y, [0, 1])
            r = summarize(y, five_class(o, s["threshold"]))
            rows.append({"tohum": seed, "kural": rule, "epoch": s["epoch"], "AUC_1v0": R.auc(y[m01] == 1, score(o)[m01]), **r})
            preds[(seed, rule)] = (o, s["threshold"])
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "dev600_results.csv", index=False)
    # hasta bazlı bootstrap: B − A (yakalanan evre 1, FA, 2→1)
    y = dev.label.to_numpy()
    uniq, inv = np.unique(dev.patient_id.to_numpy(), return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(uniq))]
    P5 = {k: five_class(o, t) for k, (o, t) in preds.items()}

    def st(idx):
        yy = y[idx]
        return {k: {"yakalanan_1": ((p[idx] == 1) & (yy == 1)).sum(), "FA": (p[idx][yy == 0] == 1).mean(), "2to1": ((p[idx] == 1) & (yy == 2)).sum()} for k, p in P5.items()}
    pt = st(np.arange(len(y)))
    rng = np.random.default_rng(2026)
    bs = [st(np.concatenate([mem[i] for i in rng.integers(0, len(uniq), len(uniq))])) for _ in range(2000)]
    brow = []
    for met in ("yakalanan_1", "FA", "2to1"):
        for lab, sds in [("ortalama", a.seeds)] + [(f"tohum {s}", [s]) for s in a.seeds]:
            d = lambda o: np.mean([o[(s, "B_val2_evre1")][met] for s in sds]) - np.mean([o[(s, "A_MAE")][met] for s in sds])
            dd = np.array([d(b) for b in bs], float)
            brow.append({"ölçüt": met, "karşılaştırma": lab, "fark_B-A": d(pt), "ga_alt": np.quantile(dd, .025), "ga_üst": np.quantile(dd, .975)})
    boot = pd.DataFrame(brow)
    boot.to_csv(OUT / "dev600_bootstrap_B_minus_A.csv", index=False)
    pd.set_option("display.width", 220)
    print(res[["tohum", "kural", "epoch", "AUC_1v0", "yakalanan_1", "gercek0_tahmin1", "FA_0to1", "gercek2_tahmin1", "precision_1", "macro_f1"]].round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rerun", "select", "dev"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    {"rerun": cmd_rerun, "select": cmd_select, "dev": cmd_dev}[a.cmd](a)


if __name__ == "__main__":
    main()
