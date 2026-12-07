"""EyePACS yeni doğrulama (427) üzerinde evre 0-1 hatası incelemesi.

Eğitim yok, çıkarım yok: yalnızca kayıtlı olasılık dosyaları okunur.
Bütün modeller aynı 392 px önbellek ve en yüksek skor (argmax) kuralıyla
tahmin üretmiştir.

Çıktı: outputs/eyepacs_g01/
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "eyepacs_g01"
EY = ROOT / "outputs" / "eyepacs_new_split"
MIX = ROOT / "outputs" / "course_mix" / "runs"

MODELS = {
    "RFG ince ayar öncesi": EY / "val_new_predictions_rfg_eyepacs.csv",
    "APTOS referans": EY / "val_new_predictions_referans.csv",
    "Aday s42": MIX / "aday_s42" / "best_val_eyepacs.csv",
    "Aday s43": MIX / "aday_s43" / "best_val_eyepacs.csv",
    "Aday s44": MIX / "aday_s44" / "best_val_eyepacs.csv",
}
# Bağlam için (istenmedi, ayrı tabloda)
EXTRA = {f"Kontrol s{s}": MIX / f"kontrol_s{s}" / "best_val_eyepacs.csv" for s in (42, 43, 44)}

FA_LEVELS = [0.05, 0.10, 0.116, 0.20, 0.30]  # 0.116 = referansın gözlenen 16/138 oranı
N_BOOT, BOOT_SEED = 2000, 2026


def load(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p)
    P = d[[f"prob_{k}" for k in range(5)]].to_numpy(float)
    d["pred"] = P.argmax(1)  # kural yeniden uygulanır, kayıtlı y_pred ile karşılaştırılır
    assert (d["pred"] == d["y_pred"]).all(), p
    return d.sort_values("image").reset_index(drop=True)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC (bağlar 0,5)."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):  # ortalama sıra
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    rp = r[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def scores(d: pd.DataFrame) -> dict[str, np.ndarray]:
    P = d[[f"prob_{k}" for k in range(5)]].to_numpy(float)
    return {
        "1-p0": 1 - P[:, 0],                       # birincil: "evre 0 değil" skoru
        "p1/(p0+p1)": P[:, 1] / (P[:, 0] + P[:, 1] + 1e-12),
    }


def caught_at_fa(y: np.ndarray, s: np.ndarray, fa: float) -> tuple[int, int, float]:
    """Evre 0'ların en fazla fa oranı skoru eşik üstüne çıkacak şekilde
    eşik konur (keşifsel; eşik seçilmez, yalnızca sayım). Döner: yakalanan
    evre 1, gerçekleşen yanlış alarm sayısı, gerçekleşen oran."""
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(fa * len(neg)))          # izin verilen yanlış alarm sayısı
    thr = neg[k] if k < len(neg) else -np.inf  # bu değerin ÜSTÜ pozitif
    fa_n = int((neg > thr).sum())
    return int((s[y == 1] > thr).sum()), fa_n, fa_n / len(neg)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dfs = {m: load(p) for m, p in {**MODELS, **EXTRA}.items()}
    base = dfs["APTOS referans"][["image", "patient_id", "y_true"]]
    for m, d in dfs.items():
        assert d[["image", "patient_id", "y_true"]].equals(base), m

    y = base["y_true"].to_numpy()
    m01 = np.isin(y, [0, 1])
    y01 = (y[m01] == 1).astype(int)
    pid01 = base["patient_id"].to_numpy()[m01]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())

    # Hasta bazlı bootstrap indeksleri (ortak, eşleştirilmiş karşılaştırma için)
    rng = np.random.default_rng(BOOT_SEED)
    upid = np.unique(pid01)
    idx_by_pid = {p: np.where(pid01 == p)[0] for p in upid}
    boots = []
    for _ in range(N_BOOT):
        ps = rng.choice(upid, size=len(upid), replace=True)
        boots.append(np.concatenate([idx_by_pid[p] for p in ps]))

    rows, dest_rows, fa_rows, auc_boot = [], [], [], {}
    for m, d in dfs.items():
        pred = d["pred"].to_numpy()
        tp1 = int(((y == 1) & (pred == 1)).sum())
        pp1 = int((pred == 1).sum())
        fa0 = int(((y == 0) & (pred != 0)).sum())
        sc = scores(d)
        a = {k: auc(y01, v[m01]) for k, v in sc.items()}
        bs = np.array([auc(y01[b], sc["1-p0"][m01][b]) for b in boots])
        auc_boot[m] = bs
        rows.append({
            "model": m, "grup": "istenen" if m in MODELS else "bağlam",
            "evre1_dogru": tp1, "evre1_toplam": n1, "evre1_recall": tp1 / n1,
            "evre1_tahmin_sayisi": pp1, "evre1_precision": tp1 / pp1 if pp1 else float("nan"),
            "evre0_yanlis_alarm": fa0, "evre0_toplam": n0, "evre0_yanlis_alarm_orani": fa0 / n0,
            "evre1_ge1_cagrildi": int(((y == 1) & (pred >= 1)).sum()),
            "auc01_1-p0": a["1-p0"],
            "auc01_1-p0_ga_alt": float(np.percentile(bs, 2.5)),
            "auc01_1-p0_ga_ust": float(np.percentile(bs, 97.5)),
            "auc01_p1_bolu_p0p1": a["p1/(p0+p1)"],
        })
        dest = np.bincount(pred[y == 1], minlength=5)
        dest_rows.append({"model": m, **{f"-> {k}": int(dest[k]) for k in range(5)}})
        for fa in FA_LEVELS:
            c, fn, fr = caught_at_fa(y01, sc["1-p0"][m01], fa)
            fa_rows.append({"model": m, "hedef_yanlis_alarm": fa, "gerceklesen_yanlis_alarm": fn,
                            "gerceklesen_oran": round(fr, 4), "evre1_yakalanan": c,
                            "evre1_toplam": n1})

    # Eşleştirilmiş AUC farkı: her model - ince ayar öncesi
    pre = auc_boot["RFG ince ayar öncesi"]
    pre_auc = [r for r in rows if r["model"] == "RFG ince ayar öncesi"][0]["auc01_1-p0"]
    diff_rows = []
    for r in rows:
        m = r["model"]
        if m == "RFG ince ayar öncesi":
            continue
        dd = auc_boot[m] - pre
        diff_rows.append({"model": m, "auc_farki_oncesi_eksi": r["auc01_1-p0"] - pre_auc,
                          "ga_alt": float(np.percentile(dd, 2.5)),
                          "ga_ust": float(np.percentile(dd, 97.5))})
    # yön: model - öncesi
    pd.DataFrame(rows).to_csv(OUT / "evre01_ozet.csv", index=False)
    pd.DataFrame(dest_rows).to_csv(OUT / "gercek_evre1_dagilimi.csv", index=False)
    pd.DataFrame(fa_rows).to_csv(OUT / "esit_yanlis_alarm_kesifsel.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(OUT / "auc_farki_oncesine_gore.csv", index=False)
    json.dump({"n_goruntu": len(y), "n_evre0": n0, "n_evre1": n1,
               "n_hasta_01": int(len(upid)), "bootstrap": N_BOOT, "tohum": BOOT_SEED,
               "skor_birincil": "1 - p0 (evre 0 olmama olasılığı)",
               "fa_tanimi": "gerçek evre 0 olup skoru eşik üstünde kalan oran"},
              open(OUT / "meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(dest_rows).to_string(index=False))
    print(pd.DataFrame(fa_rows).pivot(index="model", columns="hedef_yanlis_alarm",
                                      values="evre1_yakalanan").to_string())
    print(pd.DataFrame(diff_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
