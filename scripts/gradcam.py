"""Her omurgada CE ve CORAL için önceden tanımlı kuralla Grad-CAM karşılaştırmaları."""
import argparse
import json

import _path  # noqa: F401
from drgrade.utils import load_config, require_torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    require_torch()
    from drgrade.gradcam import run_gradcam

    print(json.dumps(run_gradcam(load_config(a.config, a.overrides)), indent=2, ensure_ascii=False))


if __name__ == "__main__":  # Windows: DataLoader worker'ları betiği yeniden içe aktarır
    main()
