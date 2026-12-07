"""Tanı: dondurulmuş özellikler + doğrusal sınıflandırıcı (RETFound-Green 392 ↔ ImageNet ResNet50 384). Eğitim listesi 3.500; değerlendirme val2."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_rfg as C  # noqa: E402
from drgrade.data import make_loader  # noqa: E402
from drgrade.utils import load_config, save_json  # noqa: E402


def feats(model, df, size):
    cfg = load_config(C.CONFIG, [f"data.img_size={size}", "train.num_workers=0"])
    out, ys = [], []
    model.eval()
    with torch.no_grad():
        for x, y, _ in make_loader(df, cfg, False, 32, 42):
            with torch.autocast("cuda"):
                out.append(model(x.cuda()).float().cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(out), np.concatenate(ys)


def main():
    f = C.frames()
    tr = f["eyepacs"][f["eyepacs"].split == "train"].reset_index(drop=True)
    v2 = f["val2"]
    res = {}
    import torchvision
    rn = torchvision.models.resnet50(weights="IMAGENET1K_V2")
    rn.fc = torch.nn.Identity()
    rn = rn.cuda()
    Xt, yt = feats(rn, tr, 384)
    Xv, yv = feats(rn, v2, 384)
    res["imagenet_resnet50"] = (Xt, yt, Xv, yv)
    C.patch_norm()
    m = C.make_model_class()(load=True).backbone.cuda()
    Xt, yt = feats(m, C.to392(tr), 392)
    Xv, yv = feats(m, C.to392(v2), 392)
    res["retfound_green"] = (Xt, yt, Xv, yv)
    rows = {}
    for k, (Xt, yt, Xv, yv) in res.items():
        sc = StandardScaler().fit(Xt)
        clf = LogisticRegression(max_iter=3000, C=0.1).fit(sc.transform(Xt), yt)
        p = clf.predict_proba(sc.transform(Xv))
        pr = p.argmax(1)
        m01 = np.isin(yv, [0, 1])
        rows[k] = {"val2_macro_f1": f1_score(yv, pr, average="macro", labels=range(5), zero_division=0),
                   "val2_qwk": cohen_kappa_score(yv, pr, weights="quadratic"),
                   "val2_AUC_1v0_s": roc_auc_score(yv[m01] == 1, (p[:, 1] / (p[:, 0] + p[:, 1]))[m01]),
                   "val2_AUC_referable_(>=2)": roc_auc_score(yv >= 2, p[:, 2:].sum(1)),
                   "train_acc": float((clf.predict(sc.transform(Xt)) == yt).mean())}
    print(pd.DataFrame(rows).T.round(3).to_string())
    save_json(rows, C.OUT / "linear_probe_diagnostic.json")


if __name__ == "__main__":
    main()
