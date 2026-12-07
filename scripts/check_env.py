"""Ortam ve veri kontrolü: Python, paketler, GPU/CUDA, disk, beklenen veri dosyaları."""
import argparse
import json

import _path  # noqa: F401
from drgrade.utils import environment_info, load_config, out_dir, resolve, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
args = ap.parse_args()
cfg = load_config(args.config)
info = environment_info()
d = cfg["data"]
checks = {}
for k in ("eyepacs_labels", "eyepacs_images", "aptos_labels", "aptos_images"):
    p = resolve(d[k])
    n = sum(1 for _ in p.iterdir()) if p.is_dir() else None
    checks[k] = {"path": str(p), "exists": p.exists(), "n_files": n}
info["data"] = checks
missing = [k for k, v in checks.items() if not v["exists"]]
info["blockers"] = []
if info["packages"]["torch"] is None:
    info["blockers"].append("PyTorch kurulu değil")
if not info.get("cuda_available"):
    info["blockers"].append("CUDA GPU yok (CPU'da 12 koşul pratik değil)")
if missing:
    info["blockers"].append(f"Veri eksik: {missing}")
save_json(info, out_dir(cfg, "env") / "environment_check.json")
print(json.dumps(info, indent=2, ensure_ascii=False))
