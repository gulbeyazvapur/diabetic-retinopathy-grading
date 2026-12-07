#!/usr/bin/env bash
# Kaggle verilerini indirir. Önce: kaggle.com hesabında her iki yarışmanın kurallarını
# kabul edin ve ~/.kaggle/kaggle.json API anahtarını yerleştirin (chmod 600).
# EyePACS 2015 eğitim arşivi ~35 GB'tır (çok parçalı 7z); ~90 GB boş disk önerilir.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/eyepacs data/raw/aptos
kaggle competitions download -c diabetic-retinopathy-detection -f trainLabels.csv.zip -p data/raw/eyepacs
kaggle competitions download -c diabetic-retinopathy-detection -p data/raw/eyepacs   # train.zip.001…005
kaggle competitions download -c aptos2019-blindness-detection -p data/raw/aptos
( cd data/raw/eyepacs && unzip -o trainLabels.csv.zip && 7z x -y train.zip.001 )   # → train/*.jpeg
( cd data/raw/aptos && unzip -o aptos2019-blindness-detection.zip train.csv 'train_images/*' )
echo "Beklenen düzen:"
echo "  data/raw/eyepacs/trainLabels.csv, data/raw/eyepacs/train/<id>_<left|right>.jpeg"
echo "  data/raw/aptos/train.csv,        data/raw/aptos/train_images/<id_code>.png"
