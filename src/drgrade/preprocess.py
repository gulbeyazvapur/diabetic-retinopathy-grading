"""Sabit ön işleme ve önbellek (torch gerektirmez).

Her görüntü: siyah kenar kırpma → kareye pad → cache_size'a yeniden boyutlandırma → PNG.
Aynı işlem EyePACS (tüm bölümler) ve APTOS'a birebir uygulanır; veri artırma burada
YAPILMAZ (yalnızca eğitim DataLoader'ında, yalnızca EyePACS eğitim bölümüne).
"""
from __future__ import annotations

import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def crop_pad_resize(img: np.ndarray, size: int, thr: int = 10) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = g > thr
    if mask.sum() > 0.01 * g.size:
        ys, xs = np.where(mask)
        img = img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), dtype=img.dtype)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def _one(args, size: int, out_dir: str) -> str:
    image, path = args
    out = os.path.join(out_dir, f"{image}.png")
    if not os.path.exists(out):
        flag = cv2.IMREAD_REDUCED_COLOR_2 if os.path.getsize(path) > 3 * 1024 * 1024 else cv2.IMREAD_COLOR
        img = cv2.imread(path, flag)
        if img is None:
            raise IOError(f"Okunamadı: {path}")
        cv2.imwrite(out, crop_pad_resize(img, size))
    return out


def cache_images(df: pd.DataFrame, out_dir: Path, size: int = 256, workers: int = 4) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = partial(_one, size=size, out_dir=str(out_dir))
    items = list(zip(df["image"], df["path"]))
    if workers > 1:
        with Pool(workers) as p:
            outs = p.map(fn, items, chunksize=32)
    else:
        outs = [fn(it) for it in items]
    df = df.copy()
    df["cached_path"] = outs
    return df
