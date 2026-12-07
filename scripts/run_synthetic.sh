#!/usr/bin/env bash
# SENTETİK akış doğrulaması. PyTorch varsa eğitim/değerlendirme/Grad-CAM da çalışır;
# yoksa yalnızca veri hazırlama + sahte tahminlerle raporlama doğrulanır.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/synthetic.yaml
rm -rf outputs/synthetic data/processed/synthetic
python scripts/make_synthetic.py
python scripts/prepare_data.py --config $CFG
if python -c "import torch, torchvision" 2>/dev/null; then
  python scripts/run_matrix.py --config $CFG --smoke-first
  python scripts/evaluate.py --config $CFG --refreeze
  python scripts/gradcam.py --config $CFG
else
  echo "PyTorch yok → sahte tahminlerle yalnızca raporlama akışı sınanıyor"
  python scripts/make_dummy_predictions.py --config $CFG
fi
python scripts/report.py --config $CFG --header-note "**SENTETİK VERİ — bilimsel sonuç değildir.**"
