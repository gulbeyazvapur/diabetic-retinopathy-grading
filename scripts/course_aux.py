"""Yardımcı ikili hedef deneyi (tohum 42): R-FL 384×384, 3.500 görüntü (course_res384_big ile aynı listeler/ayarlar).

Tek değişiklik: ResNet50 ortak özelliklerinden beslenen ek ikili çıkış (Linear(2048, 1)); hedef 1[y ≥ 2].
Toplam kayıp = Focal(γ=2, beş sınıf) + λ · BCEWithLogits(yardımcı), λ = 0,25 (PREREGISTRATION.json'a eğitimden önce yazılır).
Son tahmin beş sınıflı çıkıştan (argmax). Yardımcı çıkış tahminde KULLANILMAZ.
Eğitim kodu değişmez: drgrade.train içindeki DRModel ve build_loss yalnız bu süreçte sarmalanır.
Doğrulama kaybı (erken durdurma) = eğitimde en aza indirilen toplam kayıp; Focal ve BCE bileşenleri ayrıca kaydedilir.
Seçim: referansla aynı (eski doğrulama 180, val MAE, eşitlikte QWK).

Alt komutlar: register → train → evaluate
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
from course_res384_threshold import five_class, score  # noqa: E402

LAMBDA = 0.25
SEED = 42
BIG = resolve("outputs/course_res384_big")
BIN = resolve("outputs/course_bin01")
RES = resolve("outputs/course_res384")
OUT = resolve("outputs/course_aux")
CONFIG = "configs/course_res384.yaml"
P = [f"prob_{k}" for k in range(5)]


def make_aux_classes():
    import torch
    import torch.nn.functional as F
    from torch import nn

    from drgrade.losses import FocalLoss
    from drgrade.models import DRModel

    class AuxDRModel(DRModel):
        def __init__(self, backbone, head, pretrained=True):
            super().__init__(backbone, head, pretrained)
            d = self.head.in_features
            self.aux = nn.Linear(d, 1)  # beş sınıflı başlıktan SONRA oluşturulur (başlık ilklemesi referansla aynı)
            self._aux = None

        def forward(self, x):
            f = self.backbone(x)
            self._aux = self.aux(f)
            return self.head(f)

    class AuxLoss(nn.Module):
        def __init__(self, model, gamma=2.0, lam=LAMBDA):
            super().__init__()
            self.model, self.focal, self.lam = [model], FocalLoss(gamma=gamma), lam
            self.reset()

        def reset(self):
            self.sum_f = self.sum_b = 0.0
            self.n = 0

        def forward(self, logits, target):
            lf = self.focal(logits, target)
            aux = self.model[0]._aux.float().squeeze(1)
            lb = F.binary_cross_entropy_with_logits(aux, (target >= 2).float())
            if not self.model[0].training:
                self.sum_f += lf.item() * len(target)
                self.sum_b += lb.item() * len(target)
                self.n += len(target)
            return lf + self.lam * lb

    return AuxDRModel, AuxLoss


def run_dir():
    return OUT / "runs" / f"aux_s{SEED}"


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (run_dir() / "runs").exists(), "eğitim başlamış"
    ref = BIG / "runs" / f"r384big_s{SEED}"
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "lambda_aux": LAMBDA, "seed": SEED,
           "aux_target": "gerçek evre 0–1 → 0, gerçek evre 2–4 → 1", "aux_head": "Linear(2048, 1), ResNet50 ortak özellikleri",
           "loss": "Focal(γ=2, beş sınıf) + 0,25 × BCEWithLogits(yardımcı)", "prediction": "beş sınıflı çıkışın argmax'ı (yardımcı çıkış kullanılmaz)",
           "early_stopping": "doğrulama toplam kaybı (Focal + 0,25·BCE), sabır 5 — eğitimde en aza indirilen kayıp; bileşenler ayrıca kaydedilir",
           "selection": "referansla aynı: eski doğrulama (180), val MAE (eşitlikte QWK)",
           "reference": f"course_res384_big r384big_s{SEED} (aynı listeler, ön işleme, artırma, ImageNet ağırlıkları, AdamW, plato, erken durdurma sabrı)",
           "same_FA_thresholds": "her model için val2 (course_bin01) evre 0 gözlerinde FA ≤ %10 (beş evreli eşikli kural); yalnız doğrulama verisi",
           "comparison_sets": "val2 (doğrulama; eşik burada) + daha önce açılmış kümeler (yalnız keşifsel): course_res384_big nihai testi, dev600, "
                              "course_bin01 testi, iç test, Ek A, APTOS 498. Kullanılmamış APTOS görüntüleri kullanılmaz.",
           "preliminary_finding_rule": "benzer FA'da (eşikli kural) daha çok gerçek evre 1 VE evre 2–4 → 0–1 artmıyorsa ön bulgu",
           "reference_manifest_sha256": sha256_file(ref / "manifests/eyepacs_manifest.csv"),
           "reference_best_pt_sha256": sha256_file(ref / "runs/R-FL/best.pt")}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1))


def cmd_train(a):
    import drgrade.train as T
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert reg["lambda_aux"] == LAMBDA
    rd = run_dir()
    (rd / "manifests").mkdir(parents=True, exist_ok=True)
    src = BIG / "runs" / f"r384big_s{SEED}" / "manifests"
    for f in ("eyepacs_manifest.csv", "aptos_external_manifest.csv"):
        shutil.copyfile(src / f, rd / "manifests" / f)
    assert sha256_file(rd / "manifests/eyepacs_manifest.csv") == reg["reference_manifest_sha256"]
    AuxDRModel, AuxLoss = make_aux_classes()
    holder = {}

    def model_factory(backbone, head, pretrained=True):
        m = AuxDRModel(backbone, head, pretrained)
        holder["m"] = m
        return m

    def loss_factory(name, class_weights=None, cfg=None):
        assert name == "focal"
        holder["l"] = AuxLoss(holder["m"], gamma=float((cfg or {}).get("focal_gamma", 2.0)))
        return holder["l"]

    orig_validate = T.validate
    comp = []

    def validate_logged(model, loader, head, criterion, device, amp, limit=None):
        criterion.reset()
        out = orig_validate(model, loader, head, criterion, device, amp, limit)
        comp.append({"epoch": len(comp), "val_focal": criterion.sum_f / max(criterion.n, 1), "val_bce": criterion.sum_b / max(criterion.n, 1),
                     "val_total": out[2]})
        pd.DataFrame(comp).to_csv(rd / "val_loss_components.csv", index=False)
        return out

    T.DRModel, T.build_loss, T.validate = model_factory, loss_factory, validate_logged
    cfg = load_config(CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", "data.img_size=384", f"seed={SEED}"])
    print(T.train_condition(cfg, "resnet50", "focal", False, False))


def load_model(p, device):
    import torch
    AuxDRModel, _ = make_aux_classes()
    from drgrade.models import DRModel
    ck = torch.load(p, map_location=device, weights_only=False)
    aux = any(k.startswith("aux.") for k in ck["model"])
    m = (AuxDRModel if aux else DRModel)("resnet50", ck["head"], pretrained=False).to(device)
    m.load_state_dict(ck["model"])  # strict
    return m, ck["head"]


def stats(y, pr):
    from drgrade.metrics import confusion, macro_f1_from_cm
    cm = confusion(y, pr)
    return {"dogru_1": int(cm[1, 1]), "n1": int(cm[1].sum()), "evre1_to_2plus": int(cm[1, 2:].sum()), "evre1_to_0": int(cm[1, 0]),
            "gercek0_1": int(cm[0, 1]), "n0": int(cm[0].sum()), "FA_0to1": cm[0, 1] / max(cm[0].sum(), 1),
            "evre2_to_01": int(cm[2, :2].sum()), "n2": int(cm[2].sum()), "evre34_to_01": int(cm[3:, :2].sum()), "n34": int(cm[3:].sum()),
            "macro_f1": macro_f1_from_cm(cm), "mae": float(np.abs(y - pr).mean()), "accuracy": float(np.trace(cm) / cm.sum()),
            "cm": cm.tolist()}


def cmd_evaluate(a):
    import torch

    from drgrade.evaluate import _predict_df
    device = torch.device("cuda")
    cfg = load_config(CONFIG, ["data.img_size=384", "train.num_workers=0"])
    models = {"referans": BIG / "runs" / f"r384big_s{SEED}" / "runs/R-FL/best.pt", "yardimci": run_dir() / "runs/R-FL/best.pt"}
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(models["referans"]) == reg["reference_best_pt_sha256"]
    man = pd.read_csv(BIG / "manifests/eyepacs_384.csv")
    b = pd.read_csv(BIN / "manifests/bin01_manifest.csv")
    sets = {"val2": b[b.split == "val2"].reset_index(drop=True),
            "nihai_test_big": pd.read_csv(BIG / "manifests/final_test_384.csv"), "dev600": pd.read_csv(RES / "manifests/dev_384.csv"),
            "bin01_test": b[b.split == "test"].reset_index(drop=True), "ic_test": man[man.split == "test"].reset_index(drop=True),
            "ekA": pd.read_csv(RES / "manifests/ekA_384.csv"), "aptos": pd.read_csv(RES / "manifests/aptos_384.csv")}
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    pr = {}
    for kind, p in models.items():
        m, head = load_model(p, device)
        for sname, df in sets.items():
            o = _predict_df(m, df, head, cfg, device, True).set_index("image").loc[df.image].reset_index()
            o["patient_id"] = df["patient_id"].to_numpy() if "patient_id" in df else np.nan
            o.to_csv(pdir / f"{kind}_s{SEED}_{sname}.csv", index=False)
            pr[(kind, sname)] = o
    # eşikler: yalnız val2 (FA ≤ %10, beş evreli eşikli kural)
    thr = {}
    for kind in models:
        o = pr[(kind, "val2")]
        y = o.y_true.to_numpy()
        am = o[P].to_numpy().argmax(1)
        s0 = np.sort(score(o)[(y == 0) & np.isin(am, [0, 1])])[::-1]
        k = int(np.floor(0.10 * (y == 0).sum()))
        thr[kind] = float(np.nextafter(s0[k], np.inf)) if k < len(s0) else float("-inf")
    save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "thresholds_val2_FA10": thr,
               "checkpoints_sha256": {k: sha256_file(p) for k, p in models.items()}}, OUT / "FROZEN.json")
    rows = []
    for (kind, sname), o in pr.items():
        y = o.y_true.to_numpy()
        m01 = np.isin(y, [0, 1])
        auc = R.auc(y[m01] == 1, score(o)[m01])
        for rule, p_ in (("argmax", o.y_pred.to_numpy()), ("eşik_val2_FA10", five_class(o, thr[kind]))):
            rows.append({"küme": sname, "model": kind, "kural": rule, "AUC_1v0": auc, **stats(y, p_)})
    res = pd.DataFrame(rows)
    res.drop(columns="cm").to_csv(OUT / "results.csv", index=False)
    res[["küme", "model", "kural", "cm"]].to_json(OUT / "confusion_matrices.json", orient="records", force_ascii=False, indent=1)

    # hasta bazlı bootstrap (APTOS görüntü bazlı): yardımcı − referans
    brow = []
    for sname in sets:
        o0 = pr[("referans", sname)]
        y = o0.y_true.to_numpy()
        pid = o0.patient_id.to_numpy()
        g = pid if not pd.isna(pid).all() else np.arange(len(y))
        uniq, inv = np.unique(g, return_inverse=True)
        mem = [np.where(inv == i)[0] for i in range(len(uniq))]
        rng = np.random.default_rng(2026)
        idxs = [np.concatenate([mem[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(2000)]
        for rule in ("argmax", "eşik_val2_FA10"):
            P_ = {k: (pr[(k, sname)].y_pred.to_numpy() if rule == "argmax" else five_class(pr[(k, sname)], thr[k])) for k in models}
            def f(idx):
                out = {}
                for k, p_ in P_.items():
                    yy, pp = y[idx], p_[idx]
                    out[k] = {"dogru_1": ((pp == 1) & (yy == 1)).sum(), "evre1_to_2plus": ((yy == 1) & (pp >= 2)).sum(),
                              "gercek0_1": ((yy == 0) & (pp == 1)).sum(), "evre2_to_01": ((yy == 2) & (pp <= 1)).sum(),
                              "evre34_to_01": ((yy >= 3) & (pp <= 1)).sum(), "mae": np.abs(yy - pp).mean()}
                return out
            pt = f(np.arange(len(y)))
            bs = [f(ix) for ix in idxs]
            for met in ("dogru_1", "evre1_to_2plus", "gercek0_1", "evre2_to_01", "evre34_to_01", "mae"):
                dd = np.array([x["yardimci"][met] - x["referans"][met] for x in bs], float)
                brow.append({"küme": sname, "kural": rule, "ölçüt": met, "referans": pt["referans"][met], "yardimci": pt["yardimci"][met],
                             "fark": pt["yardimci"][met] - pt["referans"][met], "ga_alt": np.quantile(dd, .025), "ga_üst": np.quantile(dd, .975),
                             "birim": "hasta" if not pd.isna(pid).all() else "görüntü"})
    boot = pd.DataFrame(brow)
    boot.to_csv(OUT / "bootstrap_aux_minus_ref.csv", index=False)
    pd.set_option("display.width", 260)
    print("eşikler:", thr)
    c = ["küme", "model", "kural", "AUC_1v0", "dogru_1", "n1", "evre1_to_2plus", "evre1_to_0", "gercek0_1", "FA_0to1", "evre2_to_01", "n2",
         "evre34_to_01", "n34", "macro_f1", "mae", "accuracy"]
    print(res[c].round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "train", "evaluate"])
    a = ap.parse_args()
    {"register": cmd_register, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
