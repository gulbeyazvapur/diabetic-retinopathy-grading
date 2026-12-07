"""APTOS ince ayarı + EMA (0,99, her optimizer adımından sonra). Eğitim yolu referansla aynı.

Referans: outputs/course_aptos_ft (DOKUNULMAZ). Aynı başlangıç ağırlıkları, aynı bölmeler, normal karıştırma, tohum 42.
EMA eğitimi etkilemez: kayıp, erken durdurma ve epoch seçimi normal ağırlıklarla, referanstaki gibi.
Her epoch'un doğrulamasından sonra EMA ağırlıkları ema_epochs/ema_epXX.pt olarak saklanır; seçilen epoch'unki karşılaştırılır.
Karşılaştırma yalnızca APTOS doğrulama (352), en yüksek skor kuralı. 940 görüntülük test okunmaz.

  register | train | compare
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
DECAY = 0.99
OUT = resolve("outputs/course_aptos_ft_ema")
REF_DIR = F.OUT
REF_CKPT = REF_DIR / "runs/aptosft_s42/runs/R-FL/best.pt"
RD = OUT / f"runs/aptosft_ema_s{SEED}"
RUN = RD / "runs/R-FL"
P = [f"prob_{k}" for k in range(5)]


def ref_hashes():
    return {"best.pt": sha256_file(REF_CKPT), "FROZEN.json": sha256_file(REF_DIR / "FROZEN.json"),
            "results.csv": sha256_file(REF_DIR / "results.csv"), "aptos_split.csv": sha256_file(REF_DIR / "aptos_split.csv"),
            "val_predictions_ince_ayarli.csv": sha256_file(REF_DIR / "val_predictions_ince_ayarli.csv")}


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    lock = json.load(open(REF_DIR / "LOCK.json", encoding="utf-8"))
    save_json({"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "reference": {"checkpoint": str(REF_CKPT), "sha256": ref_hashes(), "best_epoch": 8},
               "start_from": {"checkpoint": str(F.CUR_CKPT), "sha256": sha256_file(F.CUR_CKPT)},
               "data": {"train_sha256": lock["sha256"]["train"], "val_sha256": lock["sha256"]["val"]},
               "single_change": f"EMA, katsayı {DECAY}, her gerçek optimizer adımından sonra; başlangıç = başlangıç ağırlıkları; "
                                "kayan nokta tensörleri ortalanır, diğer tamponlar kopyalanır. EMA eğitimi, erken durdurmayı ve epoch seçimini etkilemez.",
               "unchanged": "normal karıştırma, tohum 42, omurga lr 1e-5, başlık 1e-4, ilk epoch ısınma, Focal γ=2, 392, batch 16, ≤30 epoch, "
                            "plato val MAE, val_loss erken durdurma 5, seçim val MAE (normal ağırlıklar), hflip+15°, AMP",
               "comparison": "seçilen epoch'un normal ve EMA ağırlıkları, APTOS doğrulama 352, en yüksek skor",
               "reproduction_check": "normal ağırlıkların doğrulama tahminleri referansla karşılaştırılır (seçilen epoch, argmax eşleşmesi, olasılık farkı)",
               "decision_rule": {"switch_if_all": ["evre 3 veya 4 doğru sayısından en az biri artar, diğeri azalmaz",
                                                   "evre 0, 1, 2 doğru sayıları azalmaz", "genel doğruluk azalmaz"],
                                 "baseline": "aynı koşunun aynı epoch'taki normal ağırlıkları; normal ağırlıklar referansı birebir yeniden üretmezse "
                                             "şartlar referans modele karşı da sağlanmalı",
                                 "otherwise": "mevcut (referans) model kullanılmaya devam eder",
                                 "test": "940 görüntülük test seçimde kullanılmaz"}},
              OUT / "PREREGISTRATION.json")
    print((OUT / "PREREGISTRATION.json").read_text(encoding="utf-8"))


def cmd_train(a):
    import torch

    import drgrade.train as T
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    sp = pd.read_csv(REF_DIR / "aptos_split.csv")
    assert R.sha_df(sp[sp.split == "train"][["image", "label"]].sort_values("image")) == reg["data"]["train_sha256"]
    assert sha256_file(F.CUR_CKPT) == reg["start_from"]["sha256"]
    assert not (RUN / "DONE.json").exists()
    (RD / "manifests").mkdir(parents=True, exist_ok=True)
    (RD / "ema_epochs").mkdir(parents=True, exist_ok=True)
    sp[sp.split.isin(["train", "val"])].to_csv(RD / "manifests/eyepacs_manifest.csv", index=False)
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
    Warm = L.make_optimizer_class(holder, math.ceil(n_tr / 16))
    ema = {}

    class EMAAdamW(Warm):
        def step(self, closure=None):
            out = super().step(closure)
            with torch.no_grad():
                sd = holder["m"].state_dict()
                if not ema:
                    ema.update({k: torch.as_tensor(cur[k]).to(v.device).clone() for k, v in sd.items()})
                    ema["__steps"] = 0
                for k, v in sd.items():
                    if v.dtype.is_floating_point:
                        ema[k].mul_(DECAY).add_(v.detach(), alpha=1 - DECAY)
                    else:
                        ema[k].copy_(v)
                ema["__steps"] += 1
            return out
    torch.optim.AdamW = EMAAdamW
    orig_validate = T.validate
    state = {"epoch": 0}

    def validate_and_snapshot(*args, **kw):
        res = orig_validate(*args, **kw)  # normal ağırlıklarla; seçim ve erken durdurma bunu kullanır
        torch.save({"model": {k: v.detach().cpu().clone() for k, v in ema.items() if k != "__steps"},
                    "epoch": state["epoch"], "ema_steps": ema.get("__steps", 0), "decay": DECAY},
                   RD / "ema_epochs" / f"ema_ep{state['epoch']:02d}.pt")
        state["epoch"] += 1
        return res
    T.validate = validate_and_snapshot
    save_json({"start_sha256": sha256_file(F.CUR_CKPT), "warmup_steps": math.ceil(n_tr / 16), "ema_decay": DECAY,
               "steps_per_epoch": math.ceil(n_tr / 16)}, OUT / "TRAIN_SETUP.json")
    cfg = load_config(C.CONFIG, [f"paths.output={RD.relative_to(resolve('.')).as_posix()}", f"data.img_size={C.SIZE}", f"seed={SEED}"])
    print(T.train_condition(cfg, "resnet50", "focal", False, False))


def counts(y, p):
    from drgrade.metrics import confusion
    return confusion(y, p)


def cmd_compare(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert ref_hashes() == reg["reference"]["sha256"], "referans dosyaları değişmiş"
    done = json.load(open(RUN / "DONE.json", encoding="utf-8"))
    ep = int(done["best_epoch"])
    ema_ck = RD / "ema_epochs" / f"ema_ep{ep:02d}.pt"
    sp = pd.read_csv(REF_DIR / "aptos_split.csv")
    va = sp[sp.split == "val"].reset_index(drop=True)
    assert R.sha_df(va[["image", "label"]].sort_values("image")) == reg["data"]["val_sha256"]
    (OUT / "predictions").mkdir(exist_ok=True)
    out = {}
    for k, ck in (("referans", REF_CKPT), ("normal", RUN / "best.pt"), ("ema", ema_ck)):
        o = F.predict(ck, va)
        o.to_csv(OUT / "predictions" / f"val_{k}.csv", index=False)
        out[k] = o
    y = va.label.to_numpy()
    pred = {k: o[P].to_numpy().argmax(1) for k, o in out.items()}
    ref_hist = pd.read_csv(REF_DIR / "runs/aptosft_s42/runs/R-FL/history.csv")
    new_hist = pd.read_csv(RUN / "history.csv")
    n = min(len(ref_hist), len(new_hist))
    cols = ["train_loss", "val_loss", "val_mae"]
    repro = {"best_epoch_ref": 8, "best_epoch_new": ep, "epochs_run_ref": len(ref_hist), "epochs_run_new": len(new_hist),
             "argmax_identical": bool((pred["normal"] == pred["referans"]).all()),
             "argmax_diff_n": int((pred["normal"] != pred["referans"]).sum()),
             "prob_max_abs_diff": float(np.abs(out["normal"][P].to_numpy() - out["referans"][P].to_numpy()).max()),
             "weights_sha_identical": sha256_file(RUN / "best.pt") == sha256_file(REF_CKPT),
             "history_max_abs_diff": {c: float(np.abs(ref_hist[c][:n].to_numpy() - new_hist[c][:n].to_numpy()).max()) for c in cols}}
    repro["reproduced"] = bool(repro["argmax_identical"] and ep == 8 and len(ref_hist) == len(new_hist))
    cms = {k: counts(y, p) for k, p in pred.items()}
    rows = []
    for g in range(5):
        rows.append({"ölçüt": f"evre {g} doğru", **{k: f"{cm[g, g]}/{cm[g].sum()} (%{100 * cm[g, g] / cm[g].sum():.1f})" for k, cm in cms.items()},
                     "ema−normal": int(cms["ema"][g, g] - cms["normal"][g, g]), "ema−referans": int(cms["ema"][g, g] - cms["referans"][g, g])})
    rows.append({"ölçüt": "genel doğruluk", **{k: f"{np.trace(cm)}/{cm.sum()} (%{100 * np.trace(cm) / cm.sum():.1f})" for k, cm in cms.items()},
                 "ema−normal": int(np.trace(cms["ema"]) - np.trace(cms["normal"])), "ema−referans": int(np.trace(cms["ema"]) - np.trace(cms["referans"]))})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "comparison_val.csv", index=False)

    def check(base):
        d = {g: int(cms["ema"][g, g] - cms[base][g, g]) for g in range(5)}
        dacc = int(np.trace(cms["ema"]) - np.trace(cms[base]))
        c = {"evre3_veya_4_iyilesir_digeri_dusmez": (d[3] > 0 and d[4] >= 0) or (d[4] > 0 and d[3] >= 0),
             "evre0_1_2_dusmez": all(d[g] >= 0 for g in (0, 1, 2)), "genel_dogruluk_dusmez": dacc >= 0}
        return {"diff_by_grade": d, "diff_total": dacc, "conditions": c, "ok": all(c.values())}
    res_normal = check("normal")
    res_ref = check("referans")
    switch = res_normal["ok"] and (repro["reproduced"] or res_ref["ok"])
    changed = int((pred["ema"] != pred["normal"]).sum())
    fixed = int(((pred["ema"] == y) & (pred["normal"] != y)).sum())
    broke = int(((pred["ema"] != y) & (pred["normal"] == y)).sum())
    dec = {"decided_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selected_epoch": ep, "reproduction": repro,
           "vs_normal": res_normal, "vs_referans": res_ref,
           "decision": "EMA ADAY" if switch else "MEVCUT MODEL KULLANILMAYA DEVAM",
           "ema_vs_normal_changed": changed, "ema_newly_correct": fixed, "ema_newly_wrong": broke,
           "confusion": {k: cm.tolist() for k, cm in cms.items()},
           "checkpoints_sha256": {"referans": sha256_file(REF_CKPT), "normal": sha256_file(RUN / "best.pt"), "ema": sha256_file(ema_ck)},
           "test_used": False}
    save_json(dec, OUT / "DECISION.json")
    if switch:
        save_json({"candidate": str(ema_ck), "sha256": dec["checkpoints_sha256"]["ema"], "epoch": ep, "rule": "en yüksek skor",
                   "basis": f"doğrulama 352; EMA−normal {changed} tahmin değişti ({fixed} yeni doğru, {broke} yeni yanlış)",
                   "note": "aday; 940 test seçimde kullanılmadı"}, OUT / "CANDIDATE.json")
    pd.set_option("display.width", 220)
    print(tab.to_string(index=False))
    for k, cm in cms.items():
        print(k); print(cm)
    print(json.dumps({k: v for k, v in dec.items() if k != "confusion"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "train", "compare"])
    a = ap.parse_args()
    {"register": cmd_register, "train": cmd_train, "compare": cmd_compare}[a.cmd](a)
