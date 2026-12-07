"""Orijinal ve 392 px görüntülerin küçük örnek karşılaştırması (keşifsel).

- Örnek tahminlere bakılmadan seçilir: tohum 2026, 6 gerçek evre 1 + 2 gerçek evre 0.
- Her görüntü için: fundus çapı (orijinal, kırpma sonrası) ve 392'ye küçültme oranı.
- Panel: (a) 392 px tam görüntü, (b) orijinalden 512x512 piksel (küçültmesiz; merkez ve\n  merkezin %20 çap altı, önceden sabit), (c) aynı bölgenin 392 px sürümü, en yakın komşu ile büyütülmüş.
- Bu görseller yalnızca iç analiz içindir; sunum/başvuru kopyalarına girmez.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "eyepacs_g01" / "goruntu_karsilastirma"
SPLIT = ROOT / "outputs" / "eyepacs_new_split" / "final_split.csv"
CACHE = Path("C:/dr_data/processed/eyepacs_new_split/392")
SEED, N1, N0, PANEL = 2026, 6, 2, 512


def fundus_crop(img: np.ndarray, thr: int = 10) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = g > thr
    if m.sum() > 0.01 * g.size:
        ys, xs = np.where(m)
        img = img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(SPLIT)
    val = sp[(sp["split"] == "val_new") & sp["label"].isin([0, 1])].sort_values("image")

    # Bütün evre 0-1 doğrulama görüntülerinde küçültme oranı
    scale = []
    for _, r in val.iterrows():
        img = cv2.imread(r["path"], cv2.IMREAD_COLOR)
        h, w = fundus_crop(img).shape[:2]
        scale.append({"image": r["image"], "label": int(r["label"]), "orij_h": img.shape[0],
                      "orij_w": img.shape[1], "fundus_h": h, "fundus_w": w,
                      "kucultme_orani": max(h, w) / 392})
    sc = pd.DataFrame(scale)
    sc.to_csv(OUT / "kucultme_orani.csv", index=False)

    rng = np.random.default_rng(SEED)
    pick = pd.concat([
        val[val["label"] == 1].iloc[rng.choice((val["label"] == 1).sum(), N1, replace=False)],
        val[val["label"] == 0].iloc[rng.choice((val["label"] == 0).sum(), N0, replace=False)],
    ])
    pick[["image", "patient_id", "label"]].to_csv(OUT / "ornek.csv", index=False)

    for _, r in pick.iterrows():
        orig = fundus_crop(cv2.imread(r["path"], cv2.IMREAD_COLOR))
        h, w = orig.shape[:2]
        s = max(h, w)
        canvas = np.zeros((s, s, 3), orig.dtype)  # crop_pad_resize ile aynı geometri
        oy, ox = (s - h) // 2, (s - w) // 2
        canvas[oy:oy + h, ox:ox + w] = orig
        small = cv2.imread(str(CACHE / f"{r['image']}.png"))
        k = s / 392
        half = PANEL // 2  # orijinalden 512x512, küçültmeden
        rows_ = []
        for name, (cy, cx) in {"merkez": (s // 2, s // 2), "alt": (int(s * 0.70), s // 2)}.items():
            reg_o = canvas[cy - half: cy + half, cx - half: cx + half]
            y0, y1 = int(round((cy - half) / k)), int(round((cy + half) / k))
            x0, x1 = int(round((cx - half) / k)), int(round((cx + half) / k))
            reg_s = cv2.resize(small[y0:y1, x0:x1], (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
            rows_.append((name, reg_o, reg_s, (x0, y0, x1, y1)))
        a = cv2.resize(small, (PANEL, PANEL), interpolation=cv2.INTER_AREA)
        for _, _, _, (x0, y0, x1, y1) in rows_:
            f = PANEL / 392
            cv2.rectangle(a, (int(x0 * f), int(y0 * f)), (int(x1 * f), int(y1 * f)), (255, 255, 255), 1)
        sep = np.full((PANEL, 6, 3), 255, np.uint8)
        top = np.hstack([a, sep, rows_[0][1], sep, rows_[0][2]])
        bot = np.hstack([np.zeros_like(a), sep, rows_[1][1], sep, rows_[1][2]])
        panel = np.vstack([top, np.full((6, top.shape[1], 3), 255, np.uint8), bot])
        txt = (f"{r['image']}  etiket {int(r['label'])}  kucultme x{k:.1f}  "
               f"512px orijinal = {y1 - y0}px @392  (ust: merkez, alt: %20 asagi)")
        cv2.putText(panel, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imwrite(str(OUT / f"{int(r['label'])}_{r['image']}.png"), panel)
    summ = {
        "n": len(sc),
        "kucultme_orani_medyan": float(sc["kucultme_orani"].median()),
        "kucultme_orani_min": float(sc["kucultme_orani"].min()),
        "kucultme_orani_max": float(sc["kucultme_orani"].max()),
        "evre1_medyan": float(sc.loc[sc.label == 1, "kucultme_orani"].median()),
        "evre0_medyan": float(sc.loc[sc.label == 0, "kucultme_orani"].median()),
        "fundus_cap_medyan_px": float(sc[["fundus_h", "fundus_w"]].max(axis=1).median()),
        "ornek": pick["image"].tolist(),
    }
    json.dump(summ, open(OUT / "ozet.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    print(sc.groupby("label")["kucultme_orani"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
