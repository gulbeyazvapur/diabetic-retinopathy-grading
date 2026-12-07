"""Hasta ID çıkarımı, hasta bazlı bölme, sızıntı denetimi, APTOS kopya taraması, önbellek."""
import argparse
import json
import sys

import _path  # noqa: F401
from drgrade.ids import PatientIdError
from drgrade.prepare import prepare
from drgrade.split import LeakageError
from drgrade.utils import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--skip-cache", action="store_true")
    ap.add_argument("overrides", nargs="*", help="ör. data.workers=4")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    try:
        rep = prepare(cfg, do_cache=not a.skip_cache)
    except (PatientIdError, LeakageError) as e:
        print(f"\n*** DURDURULDU: {e}\n", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({k: rep[k] for k in ("split_summary", "leakage_check", "aptos_external")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":  # Windows: multiprocessing worker'ları betiği yeniden içe aktarır
    main()
