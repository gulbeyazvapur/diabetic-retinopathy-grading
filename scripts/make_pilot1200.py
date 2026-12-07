"""EyePACS 2015'ten 600 hasta / 1.200 görüntülük sabit pilot alt kümesi ve 420/90/90 hasta bölmesi.

Görüntü gerektirmez (yalnızca trainLabels.csv). Kurallar önceden sabittir:
  * Uygun hasta: adı `<id>_<left|right>` biçiminde, iki gözü de CSV'de, iki etiketi de 0–4.
  * Tabaka: hastanın max(sol, sağ) evresi. Her gözün kendi etiketi korunur.
  * Kota: her bölüm için n_bölüm × (tam EyePACS'teki hasta-tabaka oranı), en büyük kalan
    yöntemiyle yuvarlanır; her tabakada bölüm başına en az --min-per-stratum hasta
    (fark, en kalabalık tabakadan karşılanır).
  * Sıra: her tabakada hasta ID'leri sıralanıp np.random.default_rng(seed) ile karıştırılır.
    Sıradaki ilk n_train → train, sonraki n_val → val, sonraki n_test → test, kalanlar yedek.
  * Yedekle değiştirme: --exclude ile verilen (ör. görüntüsü açılmayan) hastalar sıradan
    çıkarılır; böylece aynı tabakanın sıradaki hastası aynı kurala göre yerine geçer.
Çıktılar (<out>/manifests/):
  pilot1200_split.csv         image, patient_id, eye, label, split  (tek doğruluk kaynağı)
  pilot1200_{train,val,test}.csv
  pilot1200_images.txt        çıkarılacak 1.200 dosya adı
  trainLabels_pilot1200.csv   image, level  (prepare_data.py girdisi)
  pilot1200_reserves.csv      tabaka başına yedek sırası
  pilot1200_selection_report.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.ids import build_eyepacs_table
from drgrade.split import manifest_fingerprint, split_summary, verify_split
from drgrade.utils import save_json

SPLITS = ("train", "val", "test")


def largest_remainder(total: int, props: np.ndarray) -> np.ndarray:
    raw = total * props
    out = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - out), kind="stable")[: total - out.sum()]:
        out[i] += 1
    return out


def quotas(split_sizes: dict, props: np.ndarray, min_per: int) -> dict:
    q = {}
    for s, n in split_sizes.items():
        a = largest_remainder(n, props)
        short = np.maximum(min_per - a, 0)
        a = a + short
        a[np.argmax(props)] -= short.sum()
        q[s] = a
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="C:/dr_data/raw/eyepacs/trainLabels.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=int, default=420)
    ap.add_argument("--val", type=int, default=90)
    ap.add_argument("--test", type=int, default=90)
    ap.add_argument("--min-per-stratum", type=int, default=2)
    ap.add_argument("--exclude", default=None, help="CSV (patient_id, reason): yerine yedek alınacak hastalar")
    ap.add_argument("--out", default="outputs/pilot1200")
    a = ap.parse_args()

    labels = Path(a.labels)
    full, id_report = build_eyepacs_table(labels, labels.parent / "train", require_images=False)
    per = full.groupby("patient_id").agg(n=("eye", "size"), n_eyes=("eye", "nunique"), strat=("label", "max"))
    eligible = per[(per["n"] == 2) & (per["n_eyes"] == 2)].copy()
    props = eligible["strat"].value_counts(normalize=True).reindex(range(5), fill_value=0).to_numpy()

    excluded = pd.DataFrame(columns=["patient_id", "reason"])
    if a.exclude and Path(a.exclude).exists():
        excluded = pd.read_csv(a.exclude)
    excl = set(excluded["patient_id"].astype(int))

    sizes = {"train": a.train, "val": a.val, "test": a.test}
    q = quotas(sizes, props, a.min_per_stratum)
    rng = np.random.default_rng(a.seed)
    assign, reserves = {}, []
    for k in range(5):
        ids = np.sort(eligible.index[eligible["strat"] == k].to_numpy())
        order = [int(p) for p in rng.permutation(ids)]  # tohum + tabaka sırası sabit → aynı sıra
        n_tot = sum(int(q[s][k]) for s in SPLITS)
        reserve = [p for p in order[n_tot:] if p not in excl]
        pos = 0
        for s in SPLITS:
            n = int(q[s][k])
            for p in order[pos:pos + n]:
                if p in excl:  # aynı tabakadaki sıradaki yedek, AYNI bölüme girer
                    if not reserve:
                        raise SystemExit(f"Tabaka {k}: yedek hasta kalmadı")
                    p = reserve.pop(0)
                assign[p] = s
            pos += n
        reserves += [{"stratum": k, "rank": i, "patient_id": p} for i, p in enumerate(reserve[:50])]

    df = full[full["patient_id"].isin(assign)].copy()
    df["split"] = df["patient_id"].map(assign)
    df["_o"] = df["split"].map({s: i for i, s in enumerate(SPLITS)})
    df = df.sort_values(["_o", "patient_id", "eye"]).drop(columns=["_o", "path"]).reset_index(drop=True)

    leak = verify_split(df)
    summ = split_summary(df)
    assert len(df) == 2 * sum(sizes.values()) and df["patient_id"].nunique() == sum(sizes.values())
    assert (df.groupby("patient_id")["split"].nunique() == 1).all()
    missing_grades = {s: [k for k in range(5) if summ[s]["label_counts"][k] == 0] for s in SPLITS}

    mdir = Path(a.out) / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    cols = ["image", "patient_id", "eye", "label", "split"]
    df[cols].to_csv(mdir / "pilot1200_split.csv", index=False)
    for s in SPLITS:
        df.loc[df["split"] == s, cols].to_csv(mdir / f"pilot1200_{s}.csv", index=False)
    (mdir / "pilot1200_images.txt").write_text("".join(f"{i}.jpeg\n" for i in sorted(df["image"])), encoding="ascii")
    raw = pd.read_csv(labels)
    raw[raw["image"].isin(set(df["image"]))].to_csv(mdir / "trainLabels_pilot1200.csv", index=False)
    pd.DataFrame(reserves).to_csv(mdir / "pilot1200_reserves.csv", index=False)

    pat_strata = df.groupby(["split", "patient_id"])["label"].max().reset_index()
    report = {
        "source": str(labels), "seed": a.seed, "split_patients": sizes,
        "eligible_patients": int(len(eligible)), "excluded_patients": excluded.to_dict("records"),
        "full_patient_stratum_fraction": {k: round(float(v), 4) for k, v in enumerate(props)},
        "full_eye_label_counts": id_report["label_counts"],
        "patient_quotas_by_stratum": {s: q[s].tolist() for s in SPLITS},
        "patient_strata_realised": {s: pat_strata[pat_strata["split"] == s]["label"].value_counts()
                                    .reindex(range(5), fill_value=0).tolist() for s in SPLITS},
        "rules": {
            "eligibility": "<id>_<left|right>, iki göz de CSV'de, etiketler 0–4",
            "stratum": "hasta max(sol, sağ) evresi; göz etiketleri değiştirilmez",
            "quota": f"largest remainder, bölüm başına tabaka başına en az {a.min_per_stratum} hasta",
            "order": "tabaka içinde sıralı ID → np.random.default_rng(seed).permutation",
            "replacement": "geçersiz görüntülü hasta --exclude ile çıkarılır, aynı tabakadaki sıradaki hasta girer",
        },
        "split_summary": summ, "leakage_check": leak, "grades_missing_in_split": missing_grades,
        "manifest_sha256": manifest_fingerprint(df),
    }
    save_json(report, mdir / "pilot1200_selection_report.json")

    rows = []
    for s in SPLITS:
        d = summ[s]
        rows.append({"bölüm": s, "hasta": d["n_patients"], "görüntü": d["n_images"],
                     **{f"evre {k}": v for k, v in d["label_counts"].items()}})
    t = pd.DataFrame(rows)
    t.loc[len(t)] = ["toplam", *t.drop(columns="bölüm").sum().tolist()]
    print(t.to_string(index=False))
    print("hasta tabakaları (max evre):", json.dumps(report["patient_strata_realised"]))
    print("çakışma:", json.dumps(leak, ensure_ascii=False))
    print("eksik evre:", missing_grades, "| sha256:", report["manifest_sha256"][:16])


if __name__ == "__main__":
    main()
