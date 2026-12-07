"""Akış doğrulaması için küçük SENTETİK veri üretir (data/synthetic)."""
import argparse
import json

import _path  # noqa: F401
from drgrade.synthetic import make_synthetic
from drgrade.utils import resolve

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/synthetic")
ap.add_argument("--patients", type=int, default=120)
ap.add_argument("--aptos", type=int, default=80)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
print(json.dumps(make_synthetic(resolve(a.root), a.patients, a.aptos, a.seed), indent=2, ensure_ascii=False))
