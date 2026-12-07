"""EyePACS train.zip.001–005'ten yalnızca pilot görüntülerini çıkarır ve doğrular.

* Parçalar SİLİNMEZ ve değiştirilmez; beş parça salt okunur tek bir sanal dosya olarak açılır
  (bölünmüş zip). Arşiv 7z biçimindeyse betik durur (o durumda 7-Zip gerekir).
* Her dosya zip CRC-32 ile doğrulanarak özgün adıyla (<id>_<left|right>.jpeg) yazılır.
* Önceden sabit geçerlilik kuralı (her görüntü):
    - OpenCV ile açılır, en kısa kenar ≥ 256 piksel
    - fundus alanı (gri > 10) görüntünün ≥ %10'u ve fundus içi gri std ≥ 5 (boş/siyah değil)
* Ayrıca: CSV etiketleri bölme dosyasıyla aynı mı, bölümler arası aynı-bayt (MD5) kopya var mı.
Geçersiz görüntülü hastalar <manifests>/pilot1200_excluded.csv'ye yazılır → make_pilot1200.py
--exclude ile aynı tabakadan yedek hasta alınır ve bu betik yeniden çalıştırılır.
"""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ARCH = Path("C:/dr_data/raw/eyepacs/archive")
PARTS = [ARCH / f"train.zip.{i:03d}" for i in range(1, 6)]


class MultiPart(io.RawIOBase):
    """Bölünmüş arşiv parçalarını salt okunur, aranabilir tek dosya gibi sunar."""

    def __init__(self, paths):
        self.fs = [open(p, "rb") for p in paths]
        self.sizes = [p.stat().st_size for p in paths]
        self.starts = list(np.cumsum([0] + self.sizes[:-1]))
        self.total = sum(self.sizes)
        self.pos = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.total + off}[whence]
        return self.pos

    def readinto(self, b):
        n, done = len(b), 0
        while done < n and self.pos < self.total:
            i = bisect_right(self.starts, self.pos) - 1
            f = self.fs[i]
            f.seek(self.pos - self.starts[i])
            chunk = f.read(min(n - done, self.sizes[i] - (self.pos - self.starts[i])))
            if not chunk:
                break
            b[done:done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done

    def close(self):
        for f in self.fs:
            f.close()
        super().close()


def check_image(path: Path) -> dict:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "reason": "açılamadı"}
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (512, int(512 * h / w)), interpolation=cv2.INTER_AREA)
    mask = small > 10
    frac = float(mask.mean())
    std = float(small[mask].std()) if mask.any() else 0.0
    reasons = []
    if min(h, w) < 256:
        reasons.append(f"küçük ({w}x{h})")
    if frac < 0.10:
        reasons.append(f"fundus alanı %{frac * 100:.1f}")
    if std < 5:
        reasons.append(f"fundus std {std:.1f}")
    return {"ok": not reasons, "reason": "; ".join(reasons), "width": w, "height": h,
            "fundus_fraction": round(frac, 4), "fundus_std": round(std, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="outputs/pilot1200/manifests")
    ap.add_argument("--labels", default="C:/dr_data/raw/eyepacs/trainLabels.csv")
    ap.add_argument("--out", default="C:/dr_data/raw/eyepacs/train")
    a = ap.parse_args()
    mdir, out = Path(a.manifests), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(mdir / "pilot1200_split.csv")

    missing = [str(p) for p in PARTS if not p.exists()]
    if missing:
        raise SystemExit(f"Eksik parça: {missing}")
    with open(PARTS[0], "rb") as f:
        sig = f.read(6)
    if sig[:2] != b"PK":
        raise SystemExit(f"Arşiv bölünmüş zip değil (imza {sig!r}); 7-Zip ile çıkarma gerekir")

    mp = MultiPart(PARTS)
    with zipfile.ZipFile(io.BufferedReader(mp, buffer_size=1 << 20)) as z:
        by_base = {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
        info = {"archive_entries": len(by_base),
                "archive_prefix_example": next(iter(by_base.values()))}
        rows = []
        for img in split["image"]:
            name = f"{img}.jpeg"
            dst = out / name
            member = by_base.get(name)
            if member is None:
                rows.append({"image": img, "in_archive": False, "ok": False, "reason": "arşivde yok"})
                continue
            zi = z.getinfo(member)
            if not (dst.exists() and dst.stat().st_size == zi.file_size):
                data = z.read(member)  # CRC-32 burada doğrulanır (hatalıysa BadZipFile)
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
            r = check_image(dst)
            r.update({"image": img, "in_archive": True, "bytes": dst.stat().st_size,
                      "crc_ok": True, "md5": hashlib.md5(dst.read_bytes()).hexdigest()})
            rows.append(r)
    mp.close()

    chk = pd.DataFrame(rows).merge(split, on="image")
    lab = pd.read_csv(a.labels).rename(columns={"level": "csv_level"})
    chk = chk.merge(lab, on="image", how="left")
    label_mismatch = int((chk["label"] != chk["csv_level"]).sum())
    dup = chk[chk.duplicated("md5", keep=False) & chk["md5"].notna()]
    dup_cross = dup.groupby("md5")["split"].nunique()
    n_dup_cross = int((dup_cross > 1).sum())
    chk.to_csv(mdir / "pilot1200_image_check.csv", index=False)

    bad = chk[~chk["ok"].astype(bool)]
    excl_path = mdir / "pilot1200_excluded.csv"
    if len(bad):
        prev = pd.read_csv(excl_path) if excl_path.exists() else pd.DataFrame(columns=["patient_id", "reason"])
        new = bad.groupby("patient_id")["reason"].apply(lambda s: f"{'; '.join(s.astype(str))}").reset_index()
        pd.concat([prev, new]).drop_duplicates("patient_id").to_csv(excl_path, index=False)

    report = {**info, "n_expected": len(split), "n_extracted": int(chk["in_archive"].sum()),
              "n_valid": int(chk["ok"].astype(bool).sum()), "n_invalid": int(len(bad)),
              "invalid_patients": sorted(bad["patient_id"].unique().tolist()),
              "label_mismatch_vs_trainLabels": label_mismatch,
              "exact_duplicate_groups": int(dup["md5"].nunique()), "exact_duplicates_across_splits": n_dup_cross,
              "total_bytes": int(chk["bytes"].sum()),
              "width_range": [int(chk["width"].min()), int(chk["width"].max())],
              "rule": "OpenCV açılır; min kenar ≥256; fundus (gri>10) ≥%10; fundus std ≥5; zip CRC-32"}
    (mdir / "pilot1200_image_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if len(bad):
        print(f"\n{len(bad)} geçersiz görüntü → {excl_path}\n"
              "Sonraki adım: python scripts/make_pilot1200.py --exclude " + str(excl_path) +
              " ve bu betiği yeniden çalıştırın.", file=sys.stderr)
        sys.exit(3)
    if label_mismatch or n_dup_cross:
        sys.exit(4)


if __name__ == "__main__":
    main()
