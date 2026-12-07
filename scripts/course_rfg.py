"""Pilot: RETFound-Green (ViT-S/14 reg4, DINOv2 tabanlı; fundus ön eğitimi AIROGS + DDR + ODIR) ile beş evreli R-FL, tohum 42.
Referans: course_res384_big r384big_s42 (ResNet50, ImageNet, 384×384).

Aynı: 3.500 görüntülük eğitim listesi, doğrulama (eski 180) ve seçim kuralı (val MAE), Focal γ=2, AdamW 1e-4 / wd 1e-2,
plato (0,5; 2), batch 16, ≤30 epoch, val_loss erken durdurma (sabır 5), hflip + 15° döndürme, AMP, tohum 42.
Modelin gerektirdiği farklar: girdi 392×392 (patch 14; önbellek orijinalden tek adımda 392), normalizasyon 0,5/0,5,
global ortalama havuzlama + Linear(384, 5).
Ağırlık: github.com/justinengelmann/RETFound_Green releases v0.1 retfoundgreen_statedict.pth (weights_only yükleme).

Alt komutlar: cache → train → evaluate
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

SEED = 42
SIZE = 392
WEIGHTS = Path("C:/dr_data/pretrained/retfoundgreen_statedict.pth")
WEIGHTS_SHA = "431de5dbc1bebbb32f60e2c0bcf8daa4f8bcbf06f7cb1e1dc97ec589713942e1"
BIG = resolve("outputs/course_res384_big")
BIN = resolve("outputs/course_bin01")
RES = resolve("outputs/course_res384")
OUT = resolve("outputs/course_rfg")
CACHE = Path("C:/dr_data/processed/course_rfg")
CONFIG = "configs/course_res384.yaml"
P = [f"prob_{k}" for k in range(5)]


def frames():
    man = pd.read_csv(BIG / "runs" / f"r384big_s{SEED}" / "manifests/eyepacs_manifest.csv")
    b = pd.read_csv(BIN / "manifests/bin01_manifest.csv")
    return {"eyepacs": man, "val2": b[b.split == "val2"].reset_index(drop=True),
            "dev600": pd.read_csv(RES / "manifests/dev_384.csv"), "nihai_test_big": pd.read_csv(BIG / "manifests/final_test_384.csv")}


def to392(df):
    p = df["image"].map(lambda i: str(CACHE / str(SIZE) / f"{i}.png"))
    return df.assign(cached_path=p.to_numpy())


def cmd_cache(a):
    assert sha256_file(WEIGHTS) == WEIGHTS_SHA
    f = frames()
    R.CACHE, R.RES = CACHE, [SIZE]
    allimg = pd.concat([d[["image", "path"]] for d in f.values()]).drop_duplicates("image")
    R.cache_both(allimg)
    rd = OUT / "runs" / f"rfg_s{SEED}" / "manifests"
    rd.mkdir(parents=True, exist_ok=True)
    to392(f["eyepacs"]).to_csv(rd / "eyepacs_manifest.csv", index=False)
    shutil.copyfile(BIG / "runs" / f"r384big_s{SEED}" / "manifests/aptos_external_manifest.csv", rd / "aptos_external_manifest.csv")
    import cv2
    assert {cv2.imread(p).shape for p in to392(f["eyepacs"]).cached_path.sample(20, random_state=0)} == {(SIZE, SIZE, 3)}
    save_json({"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "weights": str(WEIGHTS), "weights_sha256": WEIGHTS_SHA,
               "source": "https://github.com/justinengelmann/RETFound_Green/releases/download/v0.1/retfoundgreen_statedict.pth",
               "license": "Justin's Custom Non-Commercial Research Licence (yalnız ticari olmayan araştırma)",
               "pretraining_data": "AIROGS alt kümesi (53.327) + DDR + ODIR = 75.000 (repo select_image_subset.py / imgs_all.npy); Kaggle EyePACS ve APTOS yok",
               "overlap_risk": "AIROGS görüntüleri EyePACS tarama programından; Kaggle 2015 EyePACS ile çakışma dosya adıyla denetlenemez, yalnız görüntü benzerliğiyle (AIROGS indirilmesi gerekir) — YAPILMADI",
               "same_as_reference": "liste, seçim, kayıp, optimizer, plato, erken durdurma, artırma, batch, tohum",
               "differences": "392×392 (patch 14), normalizasyon 0,5/0,5, ViT-S/14 reg4 + ort. havuz + Linear(384,5)"},
              OUT / "PILOT_SETUP.json")
    print("önbellek hazır:", len(allimg))


def make_model_class():
    import timm
    import torch
    from torch import nn

    class RFGModel(nn.Module):
        def __init__(self, *args, **kw):
            super().__init__()
            self.backbone = timm.create_model("vit_small_patch14_reg4_dinov2", img_size=(SIZE, SIZE), num_classes=0, pretrained=False)
            if kw.get("load", True):
                self.backbone.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
            self.backbone.global_pool = "avg"
            self.head_type = "softmax"
            self.head = nn.Linear(self.backbone.num_features, 5)

        def forward(self, x):
            return self.head(self.backbone(x))
    return RFGModel


def patch_norm():
    import drgrade.data as D
    D.IMAGENET_MEAN, D.IMAGENET_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def cmd_train(a):
    import drgrade.train as T
    assert sha256_file(WEIGHTS) == WEIGHTS_SHA
    patch_norm()
    RFG = make_model_class()
    T.DRModel = lambda backbone, head, pretrained=True: RFG(load=True)
    rd = OUT / "runs" / f"rfg_s{SEED}"
    cfg = load_config(CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", f"data.img_size={SIZE}", f"seed={SEED}"])
    print(T.train_condition(cfg, "resnet50", "focal", False, False))  # 'resnet50' yalnız klasör/kimlik adı; model RFG


def stats(y, pr):
    from drgrade.metrics import confusion, macro_f1_from_cm
    cm = confusion(y, pr)
    return {"dogru_1": int(cm[1, 1]), "n1": int(cm[1].sum()), "recall_1": cm[1, 1] / max(cm[1].sum(), 1), "gercek0_1": int(cm[0, 1]),
            "FA_0to1": cm[0, 1] / max(cm[0].sum(), 1), "evre1_to_2plus": int(cm[1, 2:].sum()), "evre2_4_to_01": int(cm[2:, :2].sum()),
            "n2_4": int(cm[2:].sum()), "evre2_to_1": int(cm[2, 1]), "macro_f1": macro_f1_from_cm(cm), "mae": float(np.abs(y - pr).mean()),
            "cm": cm.tolist()}


def cmd_evaluate(a):
    import torch

    from drgrade.evaluate import _predict_df
    from drgrade.models import DRModel
    device = torch.device("cuda")
    f = frames()
    sets = {k: f[k] for k in ("val2", "dev600", "nihai_test_big")}
    out, pr = OUT / "predictions", {}
    out.mkdir(exist_ok=True)
    # referans ResNet50 (384)
    cfg384 = load_config(CONFIG, ["data.img_size=384", "train.num_workers=0"])
    ck = torch.load(BIG / "runs" / f"r384big_s{SEED}" / "runs/R-FL/best.pt", map_location=device, weights_only=False)
    m = DRModel("resnet50", ck["head"], pretrained=False).to(device)
    m.load_state_dict(ck["model"])
    for s, df in sets.items():
        pr[("resnet50", s)] = _predict_df(m, df, "softmax", cfg384, device, True).set_index("image").loc[df.image].reset_index()
    del m
    # RETFound-Green (392, normalizasyon 0,5)
    patch_norm()
    RFG = make_model_class()
    cfg392 = load_config(CONFIG, [f"data.img_size={SIZE}", "train.num_workers=0"])
    ck = torch.load(OUT / "runs" / f"rfg_s{SEED}" / "runs/R-FL/best.pt", map_location=device, weights_only=False)
    m = RFG(load=False).to(device)
    m.load_state_dict(ck["model"])
    for s, df in sets.items():
        d = to392(df)
        pr[("retfound_green", s)] = _predict_df(m, d, "softmax", cfg392, device, True).set_index("image").loc[d.image].reset_index()
    for k, o in pr.items():
        o.to_csv(out / f"{k[0]}_s{SEED}_{k[1]}.csv", index=False)
    # eşik: val2 evre 0 gözlerinde FA ≤ %10 (beş evreli eşikli kural), her model ayrı
    thr = {}
    for mdl in ("resnet50", "retfound_green"):
        o = pr[(mdl, "val2")]
        y = o.y_true.to_numpy()
        am = o[P].to_numpy().argmax(1)
        s0 = np.sort(score(o)[(y == 0) & np.isin(am, [0, 1])])[::-1]
        k = int(np.floor(0.10 * (y == 0).sum()))
        thr[mdl] = float(np.nextafter(s0[k], np.inf)) if k < len(s0) else float("-inf")
    save_json({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "thresholds_val2_FA10": thr}, OUT / "FROZEN.json")
    rows = []
    newpat = set(f["val2"].loc[f["val2"].stratum.ne("eski_dogrulama"), "image"])
    for (mdl, s), o in pr.items():
        subsets = {s: np.ones(len(o), bool)}
        if s == "val2":
            subsets["val2_yeni100hasta"] = o.image.isin(newpat).to_numpy()
        for sn, msk in subsets.items():
            oo = o[msk].reset_index(drop=True)
            y = oo.y_true.to_numpy()
            m01 = np.isin(y, [0, 1])
            auc = R.auc(y[m01] == 1, score(oo)[m01])
            for rule, p_ in (("argmax", oo.y_pred.to_numpy()), ("eşik_val2_FA10", five_class(oo, thr[mdl]))):
                rows.append({"küme": sn, "model": mdl, "kural": rule, "AUC_1v0": auc, **stats(y, p_)})
    res = pd.DataFrame(rows)
    res.drop(columns="cm").to_csv(OUT / "results.csv", index=False)
    res[["küme", "model", "kural", "cm"]].to_json(OUT / "confusion_matrices.json", orient="records", force_ascii=False, indent=1)
    pd.set_option("display.width", 250)
    print("eşikler:", thr)
    print(res.drop(columns="cm").round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "train", "evaluate"])
    a = ap.parse_args()
    {"cache": cmd_cache, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
