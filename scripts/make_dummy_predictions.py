"""YALNIZCA SENTETİK: model olmadan raporlama/bootstrap akışını sınamak için kural tabanlı
sahte tahminler üretir. Gerçek çıktı klasörüne yazmayı reddeder."""
import argparse

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.conditions import all_conditions, condition_id
from drgrade.utils import load_config, out_dir

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/synthetic.yaml")
ap.add_argument("--n-conditions", type=int, default=12)
a = ap.parse_args()
cfg = load_config(a.config)
if "synthetic" not in cfg["paths"]["output"]:
    raise SystemExit("Sahte tahminler yalnızca sentetik çıktı klasörüne yazılabilir.")
man = pd.read_csv(out_dir(cfg, "manifests") / "eyepacs_manifest.csv")
ext = pd.read_csv(out_dir(cfg, "manifests") / "aptos_external_manifest.csv")
pdir = out_dir(cfg, "predictions")
for k, (b, l) in enumerate(all_conditions()[: a.n_conditions]):
    cid = condition_id(b, l)
    rng = np.random.default_rng(k)
    noise = 0.6 if l == "coral" else 0.9   # yalnızca akış testi; anlamı yok
    for name, df in (("internal", man[man.split == "test"]), ("external", ext)):
        y = df["label"].values
        pred = np.clip(np.rint(y + rng.normal(0, noise, len(y))), 0, 4).astype(int)
        out = pd.DataFrame({"condition": cid, "image": df["image"].values,
                            "patient_id": df["patient_id"].values if "patient_id" in df else pd.NA,
                            "y_true": y, "y_pred": pred})
        out.to_csv(pdir / f"{cid}_{name}.csv", index=False)
(pdir / "DUMMY_PREDICTIONS_README.txt").write_text(
    "Bu klasördeki tahminler make_dummy_predictions.py ile KURAL TABANLI SAHTE üretilmiştir; "
    "model çıktısı değildir.\n", encoding="utf-8")
print("SAHTE tahminler yazıldı:", pdir)
