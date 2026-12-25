"""MA yama skorunun EyePACS evre 0–1'e aktarımı (KEŞİFSEL; eğitim/test yok). Ön kayıt: outputs/rfg_ma/yama_aktarim/PREREGISTRATION.json"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from drgrade.utils import resolve, save_json, sha256_file  # noqa: E402
import rfg_kd as K  # noqa: E402
import rfg_ma as MA  # noqa: E402

OUT = resolve("outputs/rfg_ma/yama_aktarim")
CK = resolve("outputs/rfg_ma/runs/aday_s42/final.pt")
TOPK = 3


def main():
    import torch
    assert (OUT / "PREREGISTRATION.json").exists()
    sha = sha256_file(CK)
    assert sha == json.load(open(resolve("outputs/rfg_ma/runs/aday_s42/DONE.json"), encoding="utf-8"))["final_sha256"]
    dev = torch.device("cuda")
    st = torch.load(CK, map_location="cpu", weights_only=False)
    K.C.patch_norm()
    m = K.C.make_model_class()(load=False)
    m.load_state_dict(st["model"], strict=True)
    mh = torch.nn.Linear(m.backbone.num_features, 1)
    mh.load_state_dict(st["ma_head"])
    m, mh = m.to(dev).eval(), mh.to(dev).eval()
    d = K.dev_sets()["eyepacs"]
    d = d[d.label.isin([0, 1])].reset_index(drop=True)
    sav = pd.read_csv(resolve("outputs/rfg_ma/runs/aday_s42/gelistirme_eyepacs.csv")).set_index("image").loc[d.image].reset_index()
    rows = []
    with torch.no_grad():
        for i in range(0, len(d), 32):
            ch = d.iloc[i:i + 32]
            imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in ch.cached_path]
            x = torch.stack([torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255 for im in imgs])
            x = ((x - 0.5) / 0.5).to(dev)
            with torch.autocast("cuda"):
                f = m.backbone.forward_features(x)
                ml = mh(f[:, m.backbone.num_prefix_tokens:]).squeeze(-1)
                cl = m.head(m.backbone.forward_head(f))
            pm = torch.sigmoid(ml.float()).cpu().numpy()
            pc = torch.softmax(cl.float(), 1).cpu().numpy()
            for j, im in enumerate(imgs):
                fov = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 10).reshape(MA.GRID, MA.PATCH, MA.GRID, MA.PATCH).mean(axis=(1, 3)).ravel() >= 0.5
                v = np.sort(pm[j][fov])[::-1]
                rows.append({"image": ch.image.iloc[j], "patient_id": int(ch.patient_id.iloc[j]), "y": int(ch.label.iloc[j]),
                             "fov_yama": int(fov.sum()), "yama_skoru": float(v[:TOPK].mean()) if len(v) >= TOPK else np.nan, "p0_yeni": pc[j, 0], "p1_yeni": pc[j, 1]})
    R = pd.DataFrame(rows)
    R["sinif_skoru"] = (sav.prob_1 / (sav.prob_0 + sav.prob_1).clip(lower=1e-12)).to_numpy()
    tut = float(np.abs(R.p1_yeni / (R.p0_yeni + R.p1_yeni) - R.sinif_skoru).max())
    R.drop(columns=["p0_yeni", "p1_yeni"]).to_csv(OUT / "skorlar.csv", index=False)
    auc_sinif_tum = float(roc_auc_score(R.y == 1, R.sinif_skoru))
    cik = R[R.yama_skoru.isna()]
    R = R[R.yama_skoru.notna()].reset_index(drop=True)
    y = (R.y == 1).to_numpy()
    S = {"yama": R.yama_skoru.to_numpy(), "sinif": R.sinif_skoru.to_numpy()}
    pt = {k: float(roc_auc_score(y, s)) for k, s in S.items()}
    g = pd.factorize(R.patient_id)[0]
    ng = g.max() + 1
    rng = np.random.default_rng(2026)
    bs = {k: [] for k in S}
    for _ in range(2000):
        w = np.bincount(rng.integers(0, ng, ng), minlength=ng)[g]
        if not (w[y].sum() and w[~y].sum()):
            continue
        for k, s in S.items():
            bs[k].append(roc_auc_score(y, s, sample_weight=w))
    bs = {k: np.array(v) for k, v in bs.items()}
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    dci = ci(bs["yama"] - bs["sinif"])
    karar = ("ayrı bir geliştirme kümesinde sınanmaya değer (karar sistemine eklenmez)" if dci[0] > 0
             else "fark belirsiz veya olumsuz: yama skoru önerilmeden analiz kapatıldı")
    res = {"model_sha256": sha, "n0": int((~y).sum()), "n1": int(y.sum()), "hasta": int(ng), "fov_yama_min_medyan": [int(R.fov_yama.min()), float(R.fov_yama.median())],
           "sinif_skoru_tutarlilik_max_fark": tut, "cikarilan_fov_yok": {"n": len(cik), "evre": cik.y.value_counts().to_dict()}, "sinif_auc_tum_1307_BILGI": auc_sinif_tum,
           "auc": {k: {"nokta": pt[k], "ga95": ci(bs[k])} for k in S}, "yama_eksi_sinif": {"nokta": pt["yama"] - pt["sinif"], "ga95": dci},
           "karar": karar, "sinir": "EyePACS'te lezyon maskesi yok; ölçülen görüntü düzeyinde evre 0–1 ayrımıdır, MA tespit doğruluğu değildir",
           "not": "keşifsel; eğitim/test yok; ana karar kuralı değişmez"}
    save_json(res, OUT / "sonuc.json")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
