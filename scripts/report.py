"""Tahmin CSV'lerinden metrik tabloları, CE–CORAL bootstrap karşılaştırması, karışıklık matrisleri."""
import argparse
import json

import _path  # noqa: F401
from drgrade.report import build_report
from drgrade.utils import load_config, out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--header-note", default="")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    st = build_report(out_dir(cfg, "predictions"), out_dir(cfg, "metrics"), out_dir(cfg, "figures", "confusion"),
                      n_boot=cfg["report"]["n_boot"], seed=cfg["report"]["boot_seed"], header_note=a.header_note)
    print(json.dumps(st, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
