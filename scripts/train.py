"""Tek koşul eğitimi. Örn: python scripts/train.py --backbone resnet50 --loss coral [--smoke]"""
import argparse

import _path  # noqa: F401
from drgrade.utils import load_config, require_torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--backbone", required=True, choices=["resnet50", "densenet121", "efficientnet_b0"])
    ap.add_argument("--loss", required=True, choices=["ce", "wce", "focal", "coral"])
    ap.add_argument("--smoke", action="store_true", help="kısa uçtan uca kontrol")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    require_torch()
    from drgrade.train import train_condition

    print(train_condition(load_config(a.config, a.overrides), a.backbone, a.loss, a.smoke, not a.no_resume))


if __name__ == "__main__":  # Windows: DataLoader worker'ları betiği yeniden içe aktarır
    main()
