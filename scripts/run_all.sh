#!/usr/bin/env bash
# Gerçek veri ile tüm akış. Kesilirse aynı komutu tekrar çalıştırın: tamamlanan
# koşullar atlanır, yarım kalanlar last.pt'den devam eder.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${CFG:-configs/base.yaml}
python scripts/check_env.py --config "$CFG"
[ -f outputs/real/manifests/eyepacs_manifest.csv ] || python scripts/prepare_data.py --config "$CFG"
[ -f outputs/real/runs/R-CE_smoke/DONE.json ] || python scripts/run_matrix.py --config "$CFG" --smoke-only
python scripts/run_matrix.py --config "$CFG"
python scripts/evaluate.py --config "$CFG"
python scripts/report.py --config "$CFG"
python scripts/gradcam.py --config "$CFG"
