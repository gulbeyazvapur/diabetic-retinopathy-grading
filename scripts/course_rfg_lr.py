"""RETFound-Green ikinci pilot (tohum 42): ViT'e uygun optimizer ayarı; diğer her şey course_rfg ile aynı.

Değişiklik (eğitimden önce PREREGISTRATION.json'a yazılır):
  * AdamW parametre grupları: omurga lr 1e-5, sınıflandırıcı başlık lr 1e-4 (wd 1e-2 ikisinde de)
  * İlk epoch boyunca (adım sayısı = ceil(3.500 / 16) = 219) doğrusal ısınma: lr_g · (k+1)/219
  * Sonrası değişmez: ReduceLROnPlateau (val MAE, 0,5, sabır 2), val_loss erken durdurma (sabır 5), seçim val MAE (eski doğrulama 180)
Alt komutlar: register → sanity → train → evaluate
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_rfg as C  # noqa: E402
import course_res384 as R  # noqa: E402
from course_res384_threshold import five_class, score  # noqa: E402

SEED = 42
LR_BACKBONE, LR_HEAD = 1e-5, 1e-4
OUT = resolve("outputs/course_rfg_lr")
P = [f"prob_{k}" for k in range(5)]


def warm_steps():
    n = int((C.frames()["eyepacs"].split == "train").sum())
    return math.ceil(n / 16)


def make_optimizer_class(model_holder, n_warm):
    import torch
    Base = torch.optim.AdamW

    class GroupWarmAdamW(Base):
        def __init__(self, params, lr=None, weight_decay=0.0, **kw):
            m = model_holder["m"]
            groups = [{"params": list(m.backbone.parameters()), "lr": LR_BACKBONE, "name": "omurga"},
                      {"params": list(m.head.parameters()), "lr": LR_HEAD, "name": "baslik"}]
            super().__init__(groups, lr=LR_HEAD, weight_decay=weight_decay, **kw)
            self._base = [LR_BACKBONE, LR_HEAD]
            self._k = 0
            self._n = n_warm

        def step(self, closure=None):
            if self._k < self._n:
                for g, b in zip(self.param_groups, self._base):
                    g["lr"] = b * (self._k + 1) / self._n
            out = super().step(closure)
            self._k += 1
            return out
    return GroupWarmAdamW


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "runs").exists()
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED, "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,
           "warmup": f"ilk epoch, {warm_steps()} adım, doğrusal (lr·(k+1)/{warm_steps()})", "weight_decay": 1e-2,
           "unchanged": "eğitim (3.500) ve doğrulama listeleri, 392 önbellek, normalizasyon 0,5, Focal γ=2, batch 16, ≤30 epoch, "
                        "plato (val MAE, 0,5, 2), val_loss erken durdurma (sabır 5), seçim val MAE (eski doğrulama 180), artırma, AMP",
           "threshold": "val2 evre 0 gözlerinde FA ≤ %10 (beş evreli eşikli kural)",
           "overlap_note": "AIROGS (RETFound-Green ön eğitimi) EyePACS tarama programından; Kaggle EyePACS ile görüntü çakışması denetlenmedi",
           "weights_sha256": C.WEIGHTS_SHA}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1))


def cmd_sanity(a):
    """Sabit mini batch (16 eğitim görüntüsü, artırmasız): aynı optimizer (ısınma 20 adım) ile 30 adım."""
    import torch

    from drgrade.data import make_loader
    from drgrade.losses import FocalLoss
    from drgrade.utils import set_seed
    set_seed(SEED, True)
    C.patch_norm()
    m = C.make_model_class()(load=True).cuda()
    holder = {"m": m}
    Opt = make_optimizer_class(holder, 20)
    opt = Opt(m.parameters(), lr=1e-4, weight_decay=1e-2)
    crit = FocalLoss(2.0)
    full = C.to392(C.frames()["eyepacs"].query("split == 'train'"))
    tr = pd.concat([full[full.label == g].sample(4 if g < 4 else 4, random_state=0) for g in range(5)]).head(16).reset_index(drop=True)
    cfg = load_config(C.CONFIG, [f"data.img_size={C.SIZE}", "train.num_workers=0"])
    x, y, _ = next(iter(make_loader(tr, cfg, False, 16, SEED)))  # artırmasız, sabit
    x, y = x.cuda(), y.cuda()
    b0 = {k: v.detach().clone() for k, v in m.state_dict().items()}
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    m.train()
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            lo = m(x)
        loss = crit(lo.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
    sd = m.state_dict()
    def rel(prefix):
        num = sum(((sd[k].float() - b0[k].float()) ** 2).sum().item() for k in sd if k.startswith(prefix) and sd[k].dtype.is_floating_point)
        den = sum((b0[k].float() ** 2).sum().item() for k in sd if k.startswith(prefix) and sd[k].dtype.is_floating_point)
        return math.sqrt(num / den)
    res = {"label_counts": tr.label.value_counts().sort_index().to_dict(), "loss_first": losses[0], "loss_last": losses[-1],
           "loss_curve": [round(v, 4) for v in losses], "rel_change_backbone": rel("backbone."), "rel_change_head": rel("head."),
           "final_lrs": [g["lr"] for g in opt.param_groups], "nonfinite_loss": bool(not np.isfinite(losses).all())}
    save_json(res, OUT / "sanity_minibatch.json")
    print(json.dumps(res, indent=1))
    ok = res["loss_last"] < 0.5 * res["loss_first"] and res["rel_change_backbone"] > 0 and res["rel_change_head"] > 0
    print("KONTROL:", "geçti" if ok else "BAŞARISIZ")
    if not ok:
        sys.exit(2)


def cmd_train(a):
    import torch

    import drgrade.train as T
    assert (OUT / "sanity_minibatch.json").exists()
    C.patch_norm()
    RFG = C.make_model_class()
    holder = {}

    def model_factory(backbone, head, pretrained=True):
        holder["m"] = RFG(load=True)
        return holder["m"]
    T.DRModel = model_factory
    torch.optim.AdamW = make_optimizer_class(holder, warm_steps())  # yalnız bu süreçte
    rd = OUT / "runs" / f"rfglr_s{SEED}"
    (rd / "manifests").mkdir(parents=True, exist_ok=True)
    src = C.OUT / "runs" / f"rfg_s{SEED}" / "manifests"
    for f in ("eyepacs_manifest.csv", "aptos_external_manifest.csv"):
        shutil.copyfile(src / f, rd / "manifests" / f)
    cfg = load_config(C.CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", f"data.img_size={C.SIZE}", f"seed={SEED}"])
    print(T.train_condition(cfg, "resnet50", "focal", False, False))


def stats(y, pr):
    from drgrade.metrics import confusion, macro_f1_from_cm
    cm = confusion(y, pr)
    return {"evre1_dogru": int(cm[1, 1]), "n1": int(cm[1].sum()), "evre0_yanlis_alarm": int(cm[0, 1]), "n0": int(cm[0].sum()),
            "FA": cm[0, 1] / max(cm[0].sum(), 1), "evre2_4_to_01": int(cm[2:, :2].sum()), "n2_4": int(cm[2:].sum()),
            "evre1_to_2plus": int(cm[1, 2:].sum()), "macro_f1": macro_f1_from_cm(cm), "mae": float(np.abs(y - pr).mean()), "cm": cm.tolist()}


def thr_val2(o):
    y = o.y_true.to_numpy()
    am = o[P].to_numpy().argmax(1)
    s0 = np.sort(score(o)[(y == 0) & np.isin(am, [0, 1])])[::-1]
    k = int(np.floor(0.10 * (y == 0).sum()))
    return float(np.nextafter(s0[k], np.inf)) if k < len(s0) else float("-inf")


def cmd_evaluate(a):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from drgrade.evaluate import _predict_df
    import course_rfg_probe as PR
    f = C.frames()
    v2 = f["val2"]
    preds = {"ResNet50 (ince ayar)": pd.read_csv(C.OUT / "predictions" / f"resnet50_s{SEED}_val2.csv"),
             "RETFound-Green 1. koşu (lr 1e-4)": pd.read_csv(C.OUT / "predictions" / f"retfound_green_s{SEED}_val2.csv")}
    # dondurulmuş RETFound-Green + lojistik regresyon (tanıdaki ile aynı)
    C.patch_norm()
    bb = C.make_model_class()(load=True).backbone.cuda()
    tr = f["eyepacs"][f["eyepacs"].split == "train"].reset_index(drop=True)
    Xt, yt = PR.feats(bb, C.to392(tr), C.SIZE)
    Xv, yv = PR.feats(bb, C.to392(v2), C.SIZE)
    sc = StandardScaler().fit(Xt)
    clf = LogisticRegression(max_iter=3000, C=0.1).fit(sc.transform(Xt), yt)
    pp = clf.predict_proba(sc.transform(Xv))
    o = pd.DataFrame({"image": v2.image, "y_true": yv, "y_pred": pp.argmax(1), **{f"prob_{k}": pp[:, k] for k in range(5)}})
    preds["RETFound-Green dondurulmuş + doğrusal"] = o
    del bb
    # yeni ince ayar
    cfg = load_config(C.CONFIG, [f"data.img_size={C.SIZE}", "train.num_workers=0"])
    ck = torch.load(OUT / "runs" / f"rfglr_s{SEED}" / "runs/R-FL/best.pt", map_location="cuda", weights_only=False)
    m = C.make_model_class()(load=False).cuda()
    m.load_state_dict(ck["model"])
    d = C.to392(v2)
    preds["RETFound-Green 2. koşu (lr 1e-5/1e-4 + ısınma)"] = _predict_df(m, d, "softmax", cfg, torch.device("cuda"), True).set_index("image").loc[d.image].reset_index()
    (OUT / "predictions").mkdir(exist_ok=True)
    rows, thr = [], {}
    for name, o in preds.items():
        o = o.set_index("image").loc[v2.image].reset_index()
        o.to_csv(OUT / "predictions" / (name.split(" (")[0].replace(" ", "_").replace(".", "") + f"_{len(rows)}_val2.csv"), index=False)
        y = o.y_true.to_numpy()
        assert (y == v2.label.to_numpy()).all()
        m01 = np.isin(y, [0, 1])
        thr[name] = thr_val2(o)
        auc = R.auc(y[m01] == 1, score(o)[m01])
        for rule, p_ in (("en yüksek skor", o.y_pred.to_numpy()), ("doğrulama eşiği (FA %10)", five_class(o, thr[name]))):
            rows.append({"model": name, "kural": rule, "AUC_1v0": auc, **stats(y, p_)})
    res = pd.DataFrame(rows)
    res.drop(columns="cm").to_csv(OUT / "comparison_val2.csv", index=False)
    res[["model", "kural", "cm"]].to_json(OUT / "confusion_val2.json", orient="records", force_ascii=False, indent=1)
    save_json({"thresholds_val2_FA10": thr}, OUT / "thresholds.json")
    pd.set_option("display.width", 250)
    print(res.drop(columns="cm").round(3).to_string(index=False))
    for r in rows:
        if r["model"].startswith("RETFound-Green 2"):
            print(r["kural"], np.array(r["cm"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "sanity", "train", "evaluate"])
    a = ap.parse_args()
    {"register": cmd_register, "sanity": cmd_sanity, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
