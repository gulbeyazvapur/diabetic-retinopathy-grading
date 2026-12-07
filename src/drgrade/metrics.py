"""Değerlendirme ölçütleri (karışıklık matrisinden hızlı hesap; sklearn ile test edilir).

Ölçütler: accuracy, macro-F1, QWK, MAE, ≥2 evre hata oranı, sınıf bazlı recall,
karışıklık matrisi. Tüm hesaplar 0–4 etiket kümesi üzerinden yapılır.
"""
from __future__ import annotations

import numpy as np

K = 5
QWK_WEIGHTS = np.array([[(i - j) ** 2 for j in range(K)] for i in range(K)], dtype=float)


def confusion(y_true, y_pred, k: int = K) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def qwk_from_cm(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return float("nan")
    w = QWK_WEIGHTS[: cm.shape[0], : cm.shape[0]] / (cm.shape[0] - 1) ** 2
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    denom = (w * expected).sum()
    if denom == 0:
        return float("nan")
    return float(1.0 - (w * cm).sum() / denom)


def macro_f1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())  # sklearn zero_division=0, labels=0..4 ile aynı


def recall_from_cm(cm: np.ndarray) -> np.ndarray:
    support = cm.sum(1).astype(float)
    return np.divide(np.diag(cm), support, out=np.full(len(support), np.nan), where=support > 0)


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion(y_true, y_pred)
    err = np.abs(y_true - y_pred)
    rec = recall_from_cm(cm)
    out = {
        "n": int(len(y_true)),
        "accuracy": float((err == 0).mean()) if len(err) else float("nan"),
        "macro_f1": macro_f1_from_cm(cm),
        "qwk": qwk_from_cm(cm),
        "mae": float(err.mean()) if len(err) else float("nan"),
        "severe_error_rate": float((err >= 2).mean()) if len(err) else float("nan"),
    }
    for c in range(K):
        out[f"recall_{c}"] = float(rec[c])
    for c in range(K):
        out[f"support_{c}"] = int(cm[c].sum())
    out["confusion_matrix"] = cm.tolist()
    return out


SCALAR_METRICS = ["accuracy", "macro_f1", "qwk", "mae", "severe_error_rate"] + [f"recall_{c}" for c in range(K)]
LOWER_IS_BETTER = {"mae", "severe_error_rate"}


def fast_metric(name: str, yt: np.ndarray, yp: np.ndarray) -> float:
    """Bootstrap içinde kullanılan hızlı skaler ölçüt."""
    if name == "mae":
        return float(np.abs(yt - yp).mean())
    if name == "severe_error_rate":
        return float((np.abs(yt - yp) >= 2).mean())
    if name == "accuracy":
        return float((yt == yp).mean())
    cm = confusion(yt, yp)
    if name == "qwk":
        return qwk_from_cm(cm)
    if name == "macro_f1":
        return macro_f1_from_cm(cm)
    if name.startswith("recall_"):
        return float(recall_from_cm(cm)[int(name[-1])])
    raise KeyError(name)
