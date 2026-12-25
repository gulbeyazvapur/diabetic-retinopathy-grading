"""Ön işleme kontrolü (model yok): Refined IDRiD v2 (Zenodo 10.5281/zenodo.18676805, CC BY 4.0) maskeleri.

Projenin gerçek kırpma + kare dolgusu (drgrade.preprocess.crop_pad_resize ile birebir aynı geometri) fotoğraftan BİR KEZ
hesaplanır, aynı dönüşüm maskeye uygulanır. MA (255) ve HE (127) için:
  (1) işaretli alanın kırpmada dışarıda kalan yüzdesi,
  (2) kırpma içindeki her bağlantılı bölgenin (8-komşuluk) 392 ve 512 px'te kaç piksel ALANA karşılık geldiği:
      bölge maskesi float olarak kare tuvale yerleştirilir ve INTER_AREA ile küçültülür; çıktı toplamı = alan (ikili eşik yok).
Etiket kodlaması: github.com/acidrainpsu1980-byte/RefinedIDRiD README (0 BG, 8 Retina, 16 FV, 24 Vessel, 32 OD, 4 VH,
63 EX, 96 IRMA, 127 HE, 166 NV, 191 CWS, 255 MA).
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drgrade.preprocess import crop_pad_resize  # noqa: E402

D = Path("C:/dr_data/raw/refined_idrid_v2")
OUT = Path("outputs/idrid_preproc")
VIS = Path("C:/dr_data/processed/idrid_preproc_vis")  # fundus görselleri yalnız yerelde, git dışında
LES = {"MA": 255, "HE": 127}
SIZES = (392, 512)
THR = 10


def geometry(img):
    """crop_pad_resize ile aynı: gri > 10 bbox (alan > %1 ise) → kare tuvale ortalı yerleştirme."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = g > THR
    H, W = g.shape
    if m.sum() > 0.01 * g.size:
        ys, xs = np.where(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    else:
        y0, y1, x0, x1 = 0, H, 0, W
    h, w = y1 - y0, x1 - x0
    s = max(h, w)
    return (y0, y1, x0, x1), s, ((s - h) // 2, (s - w) // 2)


def place(arr, box, s, off):
    y0, y1, x0, x1 = box
    c = np.zeros((s, s), np.float32)
    c[off[0]:off[0] + (y1 - y0), off[1]:off[1] + (x1 - x0)] = arr[y0:y1, x0:x1]
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    VIS.mkdir(parents=True, exist_ok=True)
    regs, imgs, checks = [], [], []
    for split in ("Train", "Test"):
        for f in sorted(os.listdir(D / split / "Images")):
            b = f[:-4]
            lab = [x for x in os.listdir(D / split / "Labels") if x.startswith(b)]
            assert len(lab) == 1
            img = cv2.imread(str(D / split / "Images" / f))
            L = cv2.imread(str(D / split / "Labels" / lab[0]), cv2.IMREAD_UNCHANGED)
            assert img.shape[:2] == L.shape
            box, s, off = geometry(img)
            # geometri doğrulaması: kendi yerleştirmemiz + INTER_AREA, projenin crop_pad_resize çıktısıyla birebir aynı mı
            canvas = np.zeros((s, s, 3), img.dtype)
            canvas[off[0]:off[0] + box[1] - box[0], off[1]:off[1] + box[3] - box[2]] = img[box[0]:box[1], box[2]:box[3]]
            same = all(np.array_equal(cv2.resize(canvas, (z, z), interpolation=cv2.INTER_AREA), crop_pad_resize(img, z)) for z in SIZES)
            fov = (L > 0).astype(np.uint8)
            gray_fov = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > THR
            iou = float((gray_fov & (fov > 0)).sum() / (gray_fov | (fov > 0)).sum())
            checks.append({"image": b, "split": split, "geometri_ayni": bool(same), "fov_iou": iou, "kirpma_kutusu": [int(v) for v in box], "kare": int(s)})
            for name, val in LES.items():
                m = (L == val).astype(np.uint8)
                tot = int(m.sum())
                y0, y1, x0, x1 = box
                inside = int(m[y0:y1, x0:x1].sum())
                imgs.append({"image": b, "lezyon": name, "alan_orijinal": tot, "alan_kirpma_ici": inside})
                if tot == 0:
                    continue
                n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
                for k in range(1, n):
                    comp = (cc == k).astype(np.float32)
                    a0 = int(st[k, cv2.CC_STAT_AREA])
                    a_in = float(comp[y0:y1, x0:x1].sum())
                    r = {"image": b, "lezyon": name, "alan_1024": a0, "alan_kirpma_ici": a_in}
                    if a_in > 0:
                        c = place(comp, box, s, off)
                        for z in SIZES:
                            rz = cv2.resize(c, (z, z), interpolation=cv2.INTER_AREA)
                            r[f"alan_{z}"] = float(rz.sum())
                            r[f"tepe_{z}"] = float(rz.max())
                    regs.append(r)
            if b in ("IDRiD_01", "IDRiD_20", "IDRiD_40", "IDRiD_55f055", "IDRiD_70f070"):
                ov = img.copy()
                ov[L == 255] = (0, 255, 255)
                ov[L == 127] = (255, 0, 255)
                edge = cv2.morphologyEx(fov, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
                ov[edge] = (0, 255, 0)
                cv2.imwrite(str(VIS / f"{b}_kaplama.png"), np.hstack([img, ov]))
    R = pd.DataFrame(regs)
    I = pd.DataFrame(imgs)
    C = pd.DataFrame(checks)
    R.to_csv(OUT / "bolgeler.csv", index=False)
    C.to_csv(OUT / "hizalama.csv", index=False)
    rows = []
    for name in LES:
        r = R[R.lezyon == name]
        i = I[I.lezyon == name]
        ri = r[r.alan_kirpma_ici > 0]
        row = {"lezyon": name, "goruntu": int((i.alan_orijinal > 0).sum()), "bolge": len(r),
               "kirpmada_kaybedilen_alan_%": 100 * (1 - i.alan_kirpma_ici.sum() / i.alan_orijinal.sum()),
               "kirpma_ici_bolge": len(ri)}
        for z in SIZES:
            row[f"{z}_1px_alti_bolge_%"] = 100 * float((ri[f"alan_{z}"] < 1).mean())
            row[f"{z}_1px_alti_bolge"] = int((ri[f"alan_{z}"] < 1).sum())
            row[f"{z}_medyan_alan_px"] = float(ri[f"alan_{z}"].median())
        row["medyan_alan_1024"] = float(ri.alan_1024.median())
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "ozet_tablo.csv", index=False)
    rep = {"kaynak": {"zenodo": "10.5281/zenodo.18676805", "baslik": "Refined IDRiD", "surum": "Zenodo kayıt 18676805 (kavram 17615902'nin 2. sürümü, 2026-02-18; önceki 1.0 = 17615903)",
                      "lisans": "CC BY 4.0", "yazarlar": "Intajag S., Bhurayanontachai P.", "dosyalar_md5": {"Test.tar": "47b3e3d51edee912cd05bd61f66307cf", "Train.tar": "e1d19eb415bea20c9d812276499e1f2b"},
                      "etiket_kodlamasi": "github.com/acidrainpsu1980-byte/RefinedIDRiD README"},
           "goruntu_sayisi": len(C), "geometri_proje_ile_ayni_hepsi": bool(C.geometri_ayni.all()),
           "fov_iou_min_medyan": [float(C.fov_iou.min()), float(C.fov_iou.median())], "ozet": rows,
           "not": "Görüntüler kayıtta 1024×1024 hazır gelir (orijinal 4288×2848 değil); ölçek 1024 çerçevesine göredir."}
    json.dump(rep, open(OUT / "sonuc.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 220)
    print(T.round(2).to_string(index=False))
    print(json.dumps({k: rep[k] for k in ("goruntu_sayisi", "geometri_proje_ile_ayni_hepsi", "fov_iou_min_medyan")}))
    print(C.kirpma_kutusu.apply(lambda x: (x[1] - x[0], x[3] - x[2])).value_counts().head())


if __name__ == "__main__":
    main()
