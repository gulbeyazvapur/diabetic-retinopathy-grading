"""EyePACS hasta kimliği çıkarımı ve APTOS tablo okuma.

EyePACS 2015 adları `<hasta>_<left|right>` biçimindedir (ör. `1_left`, `1_right`).
Hasta kimliği ortak sayısal önektir. Güvenilir çıkarım yapılamazsa
`PatientIdError` fırlatılır ve gerçek eğitim durdurulur (PDF §2.1, R4: görüntü
bazlı B planı yok).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

EYEPACS_RE = re.compile(r"^(?P<pid>\d+)_(?P<eye>left|right)$")
IMG_EXTS = (".jpeg", ".jpg", ".png", ".tif", ".tiff")


class PatientIdError(RuntimeError):
    """Hasta kimliği güvenilir biçimde çıkarılamadı."""


def parse_eyepacs_name(name: str) -> tuple[int, str]:
    stem = Path(str(name)).name
    for ext in IMG_EXTS:
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    m = EYEPACS_RE.match(stem)
    if not m:
        raise ValueError(f"EyePACS adı beklenen '<sayi>_<left|right>' biçiminde değil: {name!r}")
    return int(m.group("pid")), m.group("eye")


def _find_image(image_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = image_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def build_eyepacs_table(labels_csv: str | Path, image_dir: str | Path,
                        require_images: bool = True,
                        min_pair_fraction: float = 0.9) -> tuple[pd.DataFrame, dict]:
    """trainLabels.csv (image, level) → image, patient_id, eye, label, path.

    Doğrulamalar (herhangi biri başarısızsa PatientIdError):
      * tüm adlar `<sayi>_<left|right>` biçiminde
      * yinelenen görüntü adı yok
      * bir hastada aynı göz iki kez yok (hasta başına ≤2 görüntü)
      * etiketler 0–4 tamsayı
      * iki gözü birlikte bulunan hasta oranı ≥ min_pair_fraction
        (önek gerçekten hasta anahtarıysa ~%100 beklenir)
      * require_images=True ise her görüntü dosyası mevcut
    """
    labels_csv, image_dir = Path(labels_csv), Path(image_dir)
    df = pd.read_csv(labels_csv)
    if not {"image", "level"} <= set(df.columns):
        raise PatientIdError(f"{labels_csv} 'image' ve 'level' sütunlarını içermeli; bulunan: {list(df.columns)}")

    problems: list[str] = []
    bad = []
    pids, eyes = [], []
    for name in df["image"].astype(str):
        try:
            pid, eye = parse_eyepacs_name(name)
        except ValueError:
            bad.append(name)
            pid, eye = -1, ""
        pids.append(pid)
        eyes.append(eye)
    if bad:
        problems.append(f"{len(bad)} ad ayrıştırılamadı (örnek: {bad[:5]})")
    df = df.rename(columns={"level": "label"})
    df["image"] = df["image"].astype(str)
    df["patient_id"] = pids
    df["eye"] = eyes

    dups = df["image"][df["image"].duplicated()].tolist()
    if dups:
        problems.append(f"{len(dups)} yinelenen görüntü adı (örnek: {dups[:5]})")
    ok = df[df["patient_id"] >= 0]
    dup_eye = ok.groupby(["patient_id", "eye"]).size()
    dup_eye = dup_eye[dup_eye > 1]
    if len(dup_eye):
        problems.append(f"{len(dup_eye)} hastada aynı göz birden fazla kez var (örnek: {dup_eye.index[:5].tolist()})")
    if not pd.api.types.is_integer_dtype(df["label"]) or not df["label"].between(0, 4).all():
        problems.append("Etiketler 0–4 tamsayı değil")

    per_patient = ok.groupby("patient_id")["eye"].nunique()
    pair_frac = float((per_patient == 2).mean()) if len(per_patient) else 0.0
    if pair_frac < min_pair_fraction:
        problems.append(
            f"İki gözü bulunan hasta oranı {pair_frac:.3f} < {min_pair_fraction}; "
            "önek hasta anahtarı gibi davranmıyor"
        )

    if require_images:
        paths, missing = [], []
        for stem in df["image"]:
            p = _find_image(image_dir, stem)
            paths.append(str(p) if p else None)
            if p is None:
                missing.append(stem)
        if missing:
            problems.append(f"{len(missing)} görüntü dosyası bulunamadı (örnek: {missing[:5]})")
        df["path"] = paths
    else:
        df["path"] = [str(image_dir / f"{s}.jpeg") for s in df["image"]]

    report = {
        "n_images": int(len(df)),
        "n_patients": int(per_patient.size),
        "both_eyes_fraction": round(pair_frac, 4),
        "label_counts": {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "problems": problems,
        "patient_id_rule": "ortak sayısal önek: '<pid>_<left|right>' → pid",
    }
    if problems:
        raise PatientIdError(
            "Hasta kimliği güvenilir biçimde çıkarılamadı; gerçek eğitim durduruldu.\n  - "
            + "\n  - ".join(problems)
        )
    return df[["image", "patient_id", "eye", "label", "path"]].reset_index(drop=True), report


def build_aptos_table(labels_csv: str | Path, image_dir: str | Path,
                      require_images: bool = True) -> pd.DataFrame:
    """APTOS 2019 train.csv (id_code, diagnosis) → image, label, path."""
    labels_csv, image_dir = Path(labels_csv), Path(image_dir)
    df = pd.read_csv(labels_csv)
    if not {"id_code", "diagnosis"} <= set(df.columns):
        raise ValueError(f"{labels_csv} 'id_code' ve 'diagnosis' içermeli")
    df = df.rename(columns={"id_code": "image", "diagnosis": "label"})
    df["image"] = df["image"].astype(str)
    if not df["label"].between(0, 4).all():
        raise ValueError("APTOS etiketleri 0–4 dışında değer içeriyor")
    paths, missing = [], []
    for stem in df["image"]:
        p = _find_image(image_dir, stem)
        paths.append(str(p) if p else None)
        if p is None:
            missing.append(stem)
    if require_images and missing:
        raise FileNotFoundError(f"{len(missing)} APTOS görüntüsü yok (örnek: {missing[:5]})")
    df["path"] = paths
    return df[["image", "label", "path"]].reset_index(drop=True)
