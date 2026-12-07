"""Evre 1 görüntülerinde ön işlemenin etkisi: orijinal ↔ 224 (mevcut girdi) ↔ 384 (aday) karşılaştırması.

Fundus fotoğrafı içerir: yalnızca iç inceleme içindir, teslim kopyalarına/sunuma EKLENMEZ.
Görüntü seçimi tahminlere bakılmadan: doğrulama kümesindeki evre 1 görüntüleri, ada göre sıralı ilk 3.
"""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _path  # noqa: F401,E402
from drgrade.preprocess import crop_pad_resize  # noqa: E402
from drgrade.utils import resolve  # noqa: E402

OUT = resolve("outputs/course_grade1_analysis/figures")
FIELD_MM = 12.0  # 45° fundus alanının yaklaşık genişliği (yalnızca ölçek tahmini için)


def crop_fundus(img, thr=10):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g > thr)
    return img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(resolve("outputs/course_rfl_stage12/manifests/eyepacs_manifest.csv"))
    pick = man[(man.split == "val") & (man.label == 1)].sort_values("image").head(3)
    fig, ax = plt.subplots(len(pick), 5, figsize=(20, 4.3 * len(pick)))
    scale_rows = []
    for i, (_, r) in enumerate(pick.iterrows()):
        orig = crop_fundus(cv2.imread(r.path, cv2.IMREAD_COLOR))  # tam çözünürlük (önbellekte >3 MB dosya yarıya okunur)
        cached = cv2.imread(r.cached_path)  # 256 önbellek
        x224 = cv2.resize(cached, (224, 224), interpolation=cv2.INTER_AREA)  # modelin gördüğüne eşdeğer (T.Resize antialias)
        x384 = crop_pad_resize(cv2.imread(r.path, cv2.IMREAD_COLOR), 384)
        D = max(orig.shape[:2])
        scale_rows.append({"image": r.image, "orijinal_fundus_px": D, "um_per_px_orijinal": FIELD_MM * 1000 / D,
                           "um_per_px_224": FIELD_MM * 1000 / 224, "um_per_px_384": FIELD_MM * 1000 / 384})
        # merkez (makula bölgesi) çevresinde fundus genişliğinin %20'si kadar bir pencere
        f = 0.20
        def win(img):
            h, w = img.shape[:2]
            s = int(f * max(h, w))
            cy, cx = h // 2, w // 2
            return img[cy - s // 2: cy + s // 2, cx - s // 2: cx + s // 2]
        z_o, z_224, z_384 = win(orig), win(x224), win(x384)
        panels = [(orig, f"Orijinal {orig.shape[1]}×{orig.shape[0]} px"),
                  (x224, "Model girdisi 224×224"),
                  (z_o, f"Merkez %20 — orijinal ({z_o.shape[1]} px)"),
                  (z_224, f"Aynı bölge — 224 girdide ({z_224.shape[1]} px)"),
                  (z_384, f"Aynı bölge — 384 girdide ({z_384.shape[1]} px)")]
        for j, (im, t) in enumerate(panels):
            ax[i, j].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), interpolation="nearest")
            ax[i, j].set_title(t, fontsize=10)
            ax[i, j].axis("off")
        ax[i, 0].set_ylabel(r.image)
        ax[i, 0].text(0, -0.08, f"{r.image} (evre 1)", transform=ax[i, 0].transAxes, fontsize=9)
    fig.suptitle("Evre 1 görüntüleri: orijinal ve modele giren sürüm (yalnızca iç inceleme; fundus fotoğrafı içerir)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "grade1_original_vs_224_vs_384.png", dpi=110)
    pd.DataFrame(scale_rows).round(1).to_csv(OUT.parent / "pixel_scale.csv", index=False)
    print(pd.DataFrame(scale_rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
