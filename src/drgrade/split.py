"""Hasta bazlı, sınıf dağılımını gözeten EyePACS bölmesi ve sızıntı denetimi.

Tabakalama anahtarı: hastanın iki gözündeki en yüksek DR evresi. Bölme hasta
düzeyinde yapılır; bir hastanın iki gözü daima aynı bölüme düşer.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLITS = ("train", "val", "test")


class LeakageError(RuntimeError):
    """Bölümler arasında hasta/görüntü çakışması bulundu."""


def _merge_rare_strata(key: pd.Series, min_count: int) -> tuple[pd.Series, dict]:
    """Çok küçük tabakaları bir alt evreye birleştirir (train_test_split'in hata vermemesi için)."""
    key = key.copy()
    mapping: dict[int, int] = {int(k): int(k) for k in key.unique()}
    for g in sorted(mapping, reverse=True):
        cnt = int((key == g).sum())
        if 0 < cnt < min_count:
            lower = [h for h in sorted(key.unique()) if h < g]
            if not lower:
                continue
            tgt = int(lower[-1])
            key[key == g] = tgt
            for k, v in mapping.items():
                if v == g:
                    mapping[k] = tgt
    return key, mapping


def patient_split(df: pd.DataFrame, seed: int = 42,
                  fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
                  min_stratum: int = 10) -> tuple[pd.DataFrame, dict]:
    """df: image, patient_id, label, ... → aynı tablo + `split` sütunu."""
    assert abs(sum(fractions) - 1.0) < 1e-9
    f_train, f_val, f_test = fractions
    pat = df.groupby("patient_id")["label"].max().rename("strat").reset_index()
    strat, mapping = _merge_rare_strata(pat["strat"], min_stratum)
    pat["strat"] = strat

    rest_frac = f_val + f_test
    p_train, p_rest = train_test_split(pat, test_size=rest_frac, random_state=seed,
                                       stratify=pat["strat"])
    strat2, _ = _merge_rare_strata(p_rest["strat"], 2)  # ikinci aşamada tekil tabaka kalmasın
    p_val, p_test = train_test_split(p_rest, test_size=f_test / rest_frac, random_state=seed,
                                     stratify=strat2)
    assign = {**{p: "train" for p in p_train["patient_id"]},
              **{p: "val" for p in p_val["patient_id"]},
              **{p: "test" for p in p_test["patient_id"]}}
    out = df.copy()
    out["split"] = out["patient_id"].map(assign)
    out["_o"] = out["split"].map({"train": 0, "val": 1, "test": 2})
    out = out.sort_values(["_o", "patient_id", "eye"]).drop(columns="_o").reset_index(drop=True)
    info = {
        "seed": seed,
        "fractions_target": dict(zip(SPLITS, fractions)),
        "stratification": "hasta düzeyinde max(sol, sağ) evre",
        "strata_merge_map": mapping,
        "min_stratum": min_stratum,
    }
    return out, info


def apply_fixed_split(df: pd.DataFrame, split_csv) -> tuple[pd.DataFrame, dict]:
    """Önceden kaydedilmiş bölme dosyasını (image, patient_id, label, split) birebir uygular.

    Görüntü kümesi, hasta kimliği ve etiketler etiket CSV'siyle tam eşleşmezse LeakageError.
    """
    fx = pd.read_csv(split_csv)
    errs = []
    a, b = set(df["image"]), set(fx["image"])
    if a != b:
        errs.append(f"görüntü kümesi farklı: yalnız etikette {len(a - b)}, yalnız bölmede {len(b - a)}")
    m = df.merge(fx[["image", "patient_id", "label", "split"]], on="image", how="left", suffixes=("", "_fx"))
    if (m["label"] != m["label_fx"]).any():
        errs.append(f"{int((m['label'] != m['label_fx']).sum())} görüntüde etiket bölme dosyasıyla uyuşmuyor")
    if (m["patient_id"] != m["patient_id_fx"]).any():
        errs.append("hasta kimliği bölme dosyasıyla uyuşmuyor")
    if not set(m["split"].dropna()) <= set(SPLITS):
        errs.append(f"bilinmeyen bölüm adı: {set(m['split']) - set(SPLITS)}")
    if errs:
        raise LeakageError("Sabit bölme uygulanamadı: " + "; ".join(errs))
    out = m.drop(columns=["label_fx", "patient_id_fx"])
    out["_o"] = out["split"].map({s: i for i, s in enumerate(SPLITS)})
    out = out.sort_values(["_o", "patient_id", "eye"]).drop(columns="_o").reset_index(drop=True)
    return out, {"mode": "fixed_split_csv", "file": str(split_csv),
                 "file_sha256": hashlib.sha256(open(split_csv, "rb").read()).hexdigest(),
                 "labels_match": True}


def verify_split(df: pd.DataFrame) -> dict:
    """Sıfır çakışmayı otomatik doğrular; ihlalde LeakageError."""
    errs = []
    if df["split"].isna().any():
        errs.append(f"{int(df['split'].isna().sum())} görüntüye bölüm atanmamış")
    if df["image"].duplicated().any():
        errs.append("Yinelenen görüntü adı")
    per_pat = df.groupby("patient_id")["split"].nunique()
    multi = per_pat[per_pat > 1]
    if len(multi):
        errs.append(f"{len(multi)} hasta birden fazla bölümde (örnek: {multi.index[:5].tolist()})")
    sets = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in SPLITS}
    overlaps = {f"{a}∩{b}": len(sets[a] & sets[b])
                for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    img_sets = {s: set(df.loc[df["split"] == s, "image"]) for s in SPLITS}
    img_overlaps = {f"{a}∩{b}": len(img_sets[a] & img_sets[b])
                    for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    if any(overlaps.values()):
        errs.append(f"Hasta çakışması: {overlaps}")
    if any(img_overlaps.values()):
        errs.append(f"Görüntü çakışması: {img_overlaps}")
    result = {"patient_overlap": overlaps, "image_overlap": img_overlaps,
              "patients_in_multiple_splits": int(len(multi)), "passed": not errs, "errors": errs}
    if errs:
        raise LeakageError("; ".join(errs))
    return result


def split_summary(df: pd.DataFrame) -> dict:
    n = len(df)
    summ = {}
    for s in SPLITS:
        d = df[df["split"] == s]
        counts = d["label"].value_counts().reindex(range(5), fill_value=0)
        summ[s] = {
            "n_images": int(len(d)),
            "n_patients": int(d["patient_id"].nunique()),
            "image_fraction": round(len(d) / n, 4) if n else 0.0,
            "label_counts": {int(k): int(v) for k, v in counts.items()},
            "label_fraction": {int(k): round(v / max(len(d), 1), 4) for k, v in counts.items()},
        }
    return summ


def manifest_fingerprint(df: pd.DataFrame) -> str:
    cols = df[["image", "patient_id", "label", "split"]].sort_values("image")
    return hashlib.sha256(cols.to_csv(index=False).encode()).hexdigest()


def assert_split_usage(df: pd.DataFrame, allowed: set[str]) -> None:
    """Eğitim kodunun yalnızca izin verilen bölümlere eriştiğini doğrular."""
    used = set(df["split"].unique())
    if not used <= allowed:
        raise LeakageError(f"İzin verilmeyen bölüm kullanımı: {used - allowed}")


def class_weights(labels: np.ndarray, num_classes: int = 5) -> np.ndarray:
    """w_c = N / (K · n_c); YALNIZCA eğitim bölümünden çağrılmalıdır."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(float)
    if (counts == 0).any():
        raise ValueError(f"Eğitim bölümünde örneği olmayan sınıf var: {counts.tolist()}")
    return counts.sum() / (num_classes * counts)
