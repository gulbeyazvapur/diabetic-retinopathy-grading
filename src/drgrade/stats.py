"""Eşleştirilmiş bootstrap güven aralıkları.

İç test (EyePACS): yeniden örnekleme birimi HASTA'dır (iki göz birlikte çekilir).
Dış test (APTOS): hasta bilgisi olmadığından birim GÖRÜNTÜ'dür ve raporda belirtilir.
Fark yönü: B − A (ör. CORAL − CE). MAE ve ≥2 hata için negatif fark = B daha iyi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import fast_metric

DEFAULT_METRICS = ["mae", "severe_error_rate", "qwk", "macro_f1", "accuracy",
                   "recall_0", "recall_1", "recall_2", "recall_3", "recall_4"]


def paired_bootstrap(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                     groups: np.ndarray | None = None, metrics=DEFAULT_METRICS,
                     n_boot: int = 2000, seed: int = 2026, alpha: float = 0.05) -> pd.DataFrame:
    y_true = np.asarray(y_true, int)
    pred_a = np.asarray(pred_a, int)
    pred_b = np.asarray(pred_b, int)
    if groups is None:
        groups = np.arange(len(y_true))
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[bounds[i]: bounds[i + 1]] for i in range(len(uniq))]

    rng = np.random.default_rng(seed)
    boots = {m: np.empty((n_boot, 3)) for m in metrics}
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        yt, pa, pb = y_true[idx], pred_a[idx], pred_b[idx]
        for m in metrics:
            va, vb = fast_metric(m, yt, pa), fast_metric(m, yt, pb)
            boots[m][b] = (va, vb, vb - va)

    rows = []
    for m in metrics:
        a_pt = fast_metric(m, y_true, pred_a)
        b_pt = fast_metric(m, y_true, pred_b)
        d = boots[m][:, 2]
        d = d[~np.isnan(d)]
        lo, hi = (np.quantile(d, [alpha / 2, 1 - alpha / 2]) if len(d) else (np.nan, np.nan))
        rows.append({"metric": m, "A": a_pt, "B": b_pt, "diff_B_minus_A": b_pt - a_pt,
                     "ci_low": float(lo), "ci_high": float(hi),
                     "ci_excludes_0": bool(len(d) and (lo > 0 or hi < 0)),
                     "n_valid_boot": int(len(d))})
    df = pd.DataFrame(rows)
    df.attrs.update({"n_boot": n_boot, "seed": seed, "n_units": int(len(uniq)), "alpha": alpha})
    return df


def single_bootstrap_ci(y_true, y_pred, groups=None, metrics=DEFAULT_METRICS,
                        n_boot: int = 2000, seed: int = 2026, alpha: float = 0.05) -> pd.DataFrame:
    """Tek modelin ölçütleri için yüzdelik bootstrap GA."""
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    if groups is None:
        groups = np.arange(len(y_true))
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    vals = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        for m in metrics:
            vals[m].append(fast_metric(m, y_true[idx], y_pred[idx]))
    out = []
    for m in metrics:
        v = np.array(vals[m])
        v = v[~np.isnan(v)]
        lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2]) if len(v) else (np.nan, np.nan)
        out.append({"metric": m, "value": fast_metric(m, y_true, y_pred),
                    "ci_low": float(lo), "ci_high": float(hi)})
    return pd.DataFrame(out)
