"""Modelleri dondurur ve kilitli EyePACS iç test + APTOS dış test tahminlerini kaydeder."""
import argparse

import _path  # noqa: F401
from drgrade.utils import load_config, require_torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--refreeze", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    require_torch()
    from drgrade.evaluate import evaluate_all

    print(evaluate_all(load_config(a.config, a.overrides), a.refreeze, a.only))


if __name__ == "__main__":  # Windows: DataLoader worker'ları betiği yeniden içe aktarır
    main()
