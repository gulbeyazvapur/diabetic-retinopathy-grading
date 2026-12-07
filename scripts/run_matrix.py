"""12 koşulu öncelik sırasıyla (önce CE–CORAL çiftleri) çalıştırır; tamamlananları atlar,
yarım kalanları checkpoint'ten sürdürür. --smoke-first: önce ResNet50 CE+CORAL kısa kontrol."""
import argparse
import time
import traceback

import pandas as pd

import _path  # noqa: F401
from drgrade.conditions import condition_id, priority_order
from drgrade.utils import load_config, out_dir, require_torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--smoke-first", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--only", nargs="*", help="ör. R-CE R-CORAL")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    require_torch()
    from drgrade.train import train_condition

    cfg = load_config(a.config, a.overrides)
    status_csv = out_dir(cfg) / "matrix_status.csv"
    rows = []
    if a.smoke_first or a.smoke_only:
        for loss in ("ce", "coral"):
            s = train_condition(cfg, "resnet50", loss, smoke=True, resume=False)
            print("SMOKE", s)
        if a.smoke_only:
            raise SystemExit(0)
    for b, l in priority_order():
        cid = condition_id(b, l)
        if a.only and cid not in a.only:
            continue
        t0 = time.time()
        try:
            s = train_condition(cfg, b, l)
            rows.append({"condition": cid, "status": "done", "best_epoch": s.get("best_epoch"),
                         "val_mae": (s.get("best_val") or {}).get("mae"), "minutes": round((time.time()-t0)/60, 1)})
        except Exception as e:  # bir koşulun hatası diğerlerini durdurmasın
            traceback.print_exc()
            rows.append({"condition": cid, "status": f"error: {e}", "minutes": round((time.time()-t0)/60, 1)})
        pd.DataFrame(rows).to_csv(status_csv, index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":  # Windows: DataLoader worker'ları betiği yeniden içe aktarır
    main()
