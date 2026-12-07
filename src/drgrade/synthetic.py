"""Küçük SENTETİK EyePACS/APTOS benzeri veri üretimi — yalnızca akış doğrulaması içindir.

Üretilen görüntüler gerçek fundus değildir; sonuçlar bilimsel bulgu olarak kullanılamaz.
Gerçek veri ile aynı dizin/CSV düzenini taklit eder ve bilinen (ekilmiş) kopyalar içerir.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .utils import save_json

GRADE_P = [0.60, 0.10, 0.18, 0.06, 0.06]


def synth_fundus(rng: np.random.Generator, grade: int, size: int = 256, tone=(30, 80, 190)) -> np.ndarray:
    img = np.zeros((size, size, 3), np.uint8)
    c = (size // 2 + int(rng.integers(-8, 9)), size // 2 + int(rng.integers(-8, 9)))
    r = int(size * rng.uniform(0.40, 0.46))
    base = np.clip(np.array(tone) + rng.integers(-25, 26, 3), 0, 255).tolist()
    cv2.circle(img, c, r, base, -1)
    # optik disk
    od = (c[0] + int(rng.choice([-1, 1]) * r * 0.45), c[1] + int(rng.integers(-10, 11)))
    cv2.circle(img, od, int(r * 0.13), (150, 210, 245), -1)
    # damarlar
    for _ in range(int(rng.integers(6, 11))):
        ang = rng.uniform(0, 2 * np.pi)
        end = (int(od[0] + np.cos(ang) * r * rng.uniform(0.6, 1.2)),
               int(od[1] + np.sin(ang) * r * rng.uniform(0.6, 1.2)))
        cv2.line(img, od, end, (20, 30, 120), int(rng.integers(1, 4)))
    # lezyonlar: evreyle artan sayı (mikroanevrizma/kanama=koyu kırmızı, eksuda=sarı)
    n_les = [0, 4, 12, 28, 45][grade] + int(rng.integers(0, 4))
    for _ in range(n_les):
        a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0, r * 0.9)
        p = (int(c[0] + np.cos(a) * d), int(c[1] + np.sin(a) * d))
        if rng.random() < 0.6:
            cv2.circle(img, p, int(rng.integers(1, 4)), (10, 10, 110), -1)
        else:
            cv2.circle(img, p, int(rng.integers(1, 4)), (90, 220, 240), -1)
    if grade == 4:  # neovaskülarizasyon benzeri kıvrımlı çizgiler
        for _ in range(4):
            pts = (np.array(od) + rng.normal(0, r * 0.15, (6, 2))).astype(np.int32)
            cv2.polylines(img, [pts], False, (40, 40, 170), 1)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(mask, c, r, 255, -1)
    noise = rng.normal(0, 6, img.shape)
    img = np.clip(img + noise * (mask[..., None] > 0), 0, 255).astype(np.uint8)
    return img


def make_synthetic(root: Path, n_patients: int = 120, n_aptos: int = 80, seed: int = 0,
                   size: int = 256) -> dict:
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    e_dir = root / "eyepacs" / "train"
    a_dir = root / "aptos" / "train_images"
    e_dir.mkdir(parents=True)
    a_dir.mkdir(parents=True)
    rng = np.random.default_rng(seed)

    rows = []
    pids = rng.choice(np.arange(1, 50000), n_patients, replace=False)
    for pid in sorted(pids):
        g = int(rng.choice(5, p=GRADE_P))
        for eye in ("left", "right"):
            ge = int(np.clip(g + rng.choice([-1, 0, 0, 0, 1]), 0, 4)) if eye == "right" else g
            name = f"{pid}_{eye}"
            cv2.imwrite(str(e_dir / f"{name}.jpeg"), synth_fundus(rng, ge, size),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"image": name, "level": ge})
    e_df = pd.DataFrame(rows)
    e_df.to_csv(root / "eyepacs" / "trainLabels.csv", index=False)

    arows = []
    for i in range(n_aptos):
        g = int(rng.choice(5, p=[0.49, 0.10, 0.27, 0.05, 0.09]))
        code = f"{rng.integers(0, 16**12):012x}"
        img = synth_fundus(rng, g, 320, tone=(40, 90, 170))
        cv2.imwrite(str(a_dir / f"{code}.png"), img)
        arows.append({"id_code": code, "diagnosis": g})

    planted = {"exact": [], "near": []}
    src = e_df.sample(4, random_state=seed)
    for k, (_, r) in enumerate(src.iterrows()):
        code = f"dup{k:09x}"
        sp = e_dir / f"{r['image']}.jpeg"
        if k < 2:  # birebir bayt kopyası (uzantı farklı olsa da içerik aynı)
            shutil.copyfile(sp, a_dir / f"{code}.png")
            planted["exact"].append({"aptos": code, "eyepacs": r["image"]})
        else:      # yeniden ölçeklenmiş + parlaklık değişimi + PNG
            im = cv2.imread(str(sp))
            im = cv2.convertScaleAbs(cv2.resize(im, (320, 320)), alpha=1.05, beta=6)
            cv2.imwrite(str(a_dir / f"{code}.png"), im)
            planted["near"].append({"aptos": code, "eyepacs": r["image"]})
        arows.append({"id_code": code, "diagnosis": int(r["level"])})
    pd.DataFrame(arows).to_csv(root / "aptos" / "train.csv", index=False)
    info = {"seed": seed, "n_eyepacs_images": len(e_df), "n_patients": n_patients,
            "n_aptos_images": len(arows), "planted_duplicates": planted,
            "WARNING": "SENTETİK veri — bilimsel sonuç değildir"}
    save_json(info, root / "SYNTHETIC_INFO.json")
    return info
