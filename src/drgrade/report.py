"""Tahmin CSV'lerinden metrik tabloları, CE–CORAL karşılaştırmaları ve şekiller.

Yalnızca diskte bulunan tahminlerden hesap yapar; eksik koşullar 'not_run' olarak
açıkça işaretlenir — hiçbir değer tahmin edilmez/uydurulmaz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import CLASS_NAMES
from .conditions import BACKBONES, all_conditions, condition_id
from .metrics import SCALAR_METRICS, compute_metrics
from .stats import paired_bootstrap, single_bootstrap_ci
from .utils import save_json

DATASETS = {"internal": "EyePACS kilitli iç test", "external": "APTOS 2019 dış test"}


def load_predictions(pred_dir: Path) -> dict[tuple[str, str], pd.DataFrame]:
    preds = {}
    for b, l in all_conditions():
        cid = condition_id(b, l)
        for ds in DATASETS:
            p = Path(pred_dir) / f"{cid}_{ds}.csv"
            if p.exists():
                preds[(cid, ds)] = pd.read_csv(p)
    return preds


def metrics_tables(preds, out_dir: Path, n_boot: int, seed: int) -> dict[str, pd.DataFrame]:
    tables = {}
    for ds in DATASETS:
        rows, ci_rows = [], []
        for b, l in all_conditions():
            cid = condition_id(b, l)
            df = preds.get((cid, ds))
            if df is None:
                rows.append({"condition": cid, "backbone": b, "loss": l, "status": "not_run"})
                continue
            m = compute_metrics(df["y_true"], df["y_pred"])
            cm = m.pop("confusion_matrix")
            pd.DataFrame(cm, index=[f"true_{c}" for c in range(5)],
                         columns=[f"pred_{c}" for c in range(5)]).to_csv(
                out_dir / "confusion" / f"{cid}_{ds}.csv")
            rows.append({"condition": cid, "backbone": b, "loss": l, "status": "measured", **m})
            groups = df["patient_id"].values if (ds == "internal" and "patient_id" in df) else None
            ci = single_bootstrap_ci(df["y_true"], df["y_pred"], groups, n_boot=n_boot, seed=seed)
            ci.insert(0, "condition", cid)
            ci["resample_unit"] = "patient" if groups is not None else "image"
            ci_rows.append(ci)
        t = pd.DataFrame(rows)
        t.to_csv(out_dir / f"metrics_{ds}.csv", index=False)
        if ci_rows:
            pd.concat(ci_rows).to_csv(out_dir / f"metrics_{ds}_bootstrap_ci.csv", index=False)
        tables[ds] = t
    return tables


def ce_vs_coral(preds, out_dir: Path, n_boot: int, seed: int) -> dict[str, pd.DataFrame]:
    res = {}
    for ds in DATASETS:
        parts = []
        for b in BACKBONES:
            a = preds.get((condition_id(b, "ce"), ds))
            c = preds.get((condition_id(b, "coral"), ds))
            if a is None or c is None:
                continue
            m = a.merge(c, on="image", suffixes=("_ce", "_coral"))
            if len(m) != len(a) or len(m) != len(c) or not (m["y_true_ce"] == m["y_true_coral"]).all():
                raise ValueError(f"{b}/{ds}: CE ve CORAL tahminleri aynı görüntü/etiket kümesinde değil")
            groups = m["patient_id_ce"].values if ds == "internal" and "patient_id_ce" in m else None
            df = paired_bootstrap(m["y_true_ce"], m["y_pred_ce"], m["y_pred_coral"],
                                  groups=groups, n_boot=n_boot, seed=seed)
            df.insert(0, "backbone", b)
            df["primary_endpoint"] = df["metric"].isin(["mae", "severe_error_rate"])
            df["resample_unit"] = "patient" if groups is not None else "image"
            df["n_units"] = df.attrs["n_units"]
            parts.append(df.rename(columns={"A": "CE", "B": "CORAL", "diff_B_minus_A": "CORAL_minus_CE"}))
        if parts:
            t = pd.concat(parts, ignore_index=True)
            t.to_csv(out_dir / f"ce_vs_coral_{ds}.csv", index=False)
            res[ds] = t
    return res


def internal_external_gap(tables, out_dir: Path) -> pd.DataFrame | None:
    i, e = tables.get("internal"), tables.get("external")
    if i is None or e is None or "mae" not in i.columns or "mae" not in e.columns:
        return None
    cols = ["condition"] + SCALAR_METRICS
    i = i[i.status == "measured"][cols]
    e = e[e.status == "measured"][cols]
    if i.empty or e.empty:
        return None
    m = i.merge(e, on="condition", suffixes=("_internal", "_external"))
    for c in SCALAR_METRICS:
        m[f"{c}_ext_minus_int"] = m[f"{c}_external"] - m[f"{c}_internal"]
    m.to_csv(out_dir / "internal_vs_external_gap.csv", index=False)
    rank = pd.DataFrame({
        "condition": i["condition"],
        "rank_mae_internal": i["mae"].rank(method="min"),
    }).merge(pd.DataFrame({"condition": e["condition"], "rank_mae_external": e["mae"].rank(method="min")}),
             on="condition")
    rank.to_csv(out_dir / "model_ranking_mae_internal_vs_external.csv", index=False)
    return m


def plot_confusions(preds, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .metrics import confusion

    for ds, title in DATASETS.items():
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        for ax, (b, l) in zip(axes.flat, all_conditions()):
            cid = condition_id(b, l)
            df = preds.get((cid, ds))
            ax.set_title(cid, fontsize=10)
            if df is None:
                ax.text(0.5, 0.5, "çalıştırılmadı", ha="center", va="center", color="gray")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            cm = confusion(df["y_true"], df["y_pred"])
            norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for r in range(5):
                for c in range(5):
                    ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=8,
                            color="white" if norm[r, c] > 0.5 else "black")
            ax.set_xticks(range(5)); ax.set_yticks(range(5))
            ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
        fig.suptitle(f"Karışıklık matrisleri — {title} (satır-normalize renk, hücre=sayı)")
        fig.tight_layout()
        fig.savefig(fig_dir / f"confusion_grid_{ds}.png", dpi=110)
        plt.close(fig)


def _fmt(v):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def write_markdown(tables, cc, gap, out_path: Path, header_note: str) -> None:
    lines = [f"# Değerlendirme raporu", "", header_note, ""]
    for ds, title in DATASETS.items():
        t = tables.get(ds)
        if t is None:
            continue
        lines += [f"## {title}", "",
                  "| Koşul | Durum | n | Acc | macro-F1 | QWK | MAE | ≥2 hata | R0 | R1 | R2 | R3 | R4 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            if r["status"] != "measured":
                lines.append(f"| {r['condition']} | çalıştırılmadı |" + " — |" * 11)
                continue
            lines.append("| " + " | ".join([r["condition"], "ölçüldü", str(int(r["n"]))] +
                         [_fmt(r[c]) for c in ["accuracy", "macro_f1", "qwk", "mae", "severe_error_rate",
                                               "recall_0", "recall_1", "recall_2", "recall_3", "recall_4"]]) + " |")
        lines.append("")
    for ds, title in DATASETS.items():
        t = cc.get(ds)
        if t is None:
            continue
        unit = "hasta" if ds == "internal" else "görüntü"
        lines += [f"## CE vs CORAL — {title} (eşleştirilmiş bootstrap, birim: {unit})", "",
                  "Fark = CORAL − CE. MAE ve ≥2 hata için negatif fark CORAL lehinedir.", "",
                  "| Omurga | Ölçüt | CE | CORAL | Fark | %95 GA | GA 0'ı dışlar |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in t[t["metric"].isin(["mae", "severe_error_rate", "qwk", "macro_f1"])].iterrows():
            lines.append(f"| {r['backbone']} | {r['metric']}{' (birincil)' if r['primary_endpoint'] else ''} | "
                         f"{_fmt(r['CE'])} | {_fmt(r['CORAL'])} | {_fmt(r['CORAL_minus_CE'])} | "
                         f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}] | {'evet' if r['ci_excludes_0'] else 'hayır'} |")
        lines.append("")
    if gap is not None:
        lines += ["## İç → dış fark (dış − iç)", "", "| Koşul | ΔMAE | Δ≥2 hata | ΔQWK | Δmacro-F1 |",
                  "|---|---|---|---|---|"]
        for _, r in gap.iterrows():
            lines.append(f"| {r['condition']} | {_fmt(r['mae_ext_minus_int'])} | "
                         f"{_fmt(r['severe_error_rate_ext_minus_int'])} | {_fmt(r['qwk_ext_minus_int'])} | "
                         f"{_fmt(r['macro_f1_ext_minus_int'])} |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report(pred_dir: Path, out_dir: Path, fig_dir: Path, n_boot: int = 2000, seed: int = 2026,
                 header_note: str = "") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "confusion").mkdir(exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    preds = load_predictions(pred_dir)
    tables = metrics_tables(preds, out_dir, n_boot, seed)
    cc = ce_vs_coral(preds, out_dir, n_boot, seed)
    gap = internal_external_gap(tables, out_dir)
    plot_confusions(preds, fig_dir)
    write_markdown(tables, cc, gap, out_dir / "REPORT.md", header_note)
    status = {ds: {"measured": int((t.status == "measured").sum()), "total": len(t)}
              for ds, t in tables.items()}
    save_json({"conditions_with_predictions": status, "n_boot": n_boot, "seed": seed,
               "class_names": CLASS_NAMES}, out_dir / "report_status.json")
    return status
