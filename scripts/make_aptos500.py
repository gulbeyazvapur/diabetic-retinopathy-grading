"""APTOS 2019 train.csv'den 500 görüntülük sabit dış test alt kümesi (yalnızca dış test).

Kural (diskteki dosyalardan bağımsız; yalnızca train.csv):
  * Evre kotası: 500 × (train.csv'deki evre oranı), en büyük kalan yöntemiyle yuvarlanır.
  * Her evrede id_code'lar sıralanıp np.random.default_rng(seed).permutation ile karıştırılır,
    ilk n alınır.
Çıktılar (<out>/manifests/): aptos500_selection.csv (id_code, diagnosis), aptos500_images.txt,
aptos500_selection_report.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="C:/dr_data/raw/aptos/train.csv")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/pilot1200")
    a = ap.parse_args()

    df = pd.read_csv(a.labels)
    counts = df["diagnosis"].value_counts().reindex(range(5), fill_value=0)
    raw = a.n * counts.to_numpy() / counts.sum()
    q = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - q), kind="stable")[: a.n - q.sum()]:
        q[i] += 1
    rng = np.random.default_rng(a.seed)
    picks = []
    for k in range(5):
        ids = np.sort(df.loc[df["diagnosis"] == k, "id_code"].to_numpy())
        picks += list(rng.permutation(ids)[: q[k]])
    sel = df[df["id_code"].isin(picks)].sort_values(["diagnosis", "id_code"]).reset_index(drop=True)
    assert len(sel) == a.n and sel["id_code"].is_unique

    mdir = Path(a.out) / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    sel[["id_code", "diagnosis"]].to_csv(mdir / "aptos500_selection.csv", index=False)
    (mdir / "aptos500_images.txt").write_text("".join(f"{i}.png\n" for i in sel["id_code"]), encoding="ascii")
    rep = {"source": a.labels, "seed": a.seed, "n": a.n,
           "full_counts": {int(k): int(v) for k, v in counts.items()},
           "selected_counts": {int(k): int(v) for k, v in sel["diagnosis"].value_counts().sort_index().items()},
           "rule": "evre kotası = largest remainder(n × tam oran); evre içinde sıralı id → default_rng(seed).permutation",
           "role": "yalnızca bağımsız dış test (eğitim/seçimde kullanılmaz)"}
    (mdir / "aptos500_selection_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
