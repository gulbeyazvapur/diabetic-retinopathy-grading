"""Evre 1 tanı analizi (eğitim YAPMAZ; yalnızca mevcut tahmin dosyalarını, manifestleri ve görüntüleri okur).

Çıktı: outputs/course_grade1_analysis/
  grade1_confusion.csv      : gerçek evre 1 görüntülerinin tahmin dağılımı (15 model × küme)
  grade1_rank.csv           : gerçek evre 1'de prob_1'in sıra dağılımı (1., 2., 3+), evre 1 precision
  label_checks.json         : y_true ↔ ham etiket dosyası eşlemesi, recall'un bağımsız yeniden hesabı
  train_grade1_diversity.csv: eğitimdeki evre 1 gözlerinin diğer göz evresi ve görüntü boyutu
  pool_grade1.json          : kullanılmamış EyePACS ve APTOS havuzlarında evre 1 sayıları
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

import _path  # noqa: F401
from drgrade.utils import resolve, save_json

OUT = resolve("outputs/course_grade1_analysis")
FULL = resolve("outputs/course_full_matrix")
ST = resolve("outputs/course_rfl_stage12")
EXP = resolve("outputs/course_rfl_expanded")
EXT = resolve("outputs/course_extended_eval")
PILOT = resolve("outputs/pilot1200")
LABELS = Path("C:/dr_data/raw/eyepacs/trainLabels.csv")
APTOS_CSV = Path("C:/dr_data/raw/aptos/train.csv")
APTOS_DIR = Path("C:/dr_data/raw/aptos/train_images")
P = [f"prob_{k}" for k in range(5)]


def load_preds():
    rows = []
    for f in sorted((FULL / "predictions").glob("*_*.csv")):
        cond, kind = f.stem.rsplit("_", 1)
        d = pd.read_csv(f)
        d["model"], d["küme"] = cond, {"internal": "ic_test", "external": "aptos"}[kind]
        rows.append(d)
    for f in sorted((ST / "predictions").glob("R-FL_*.csv")):
        _, tag, sname = f.stem.split("_", 2)
        d = pd.read_csv(f)
        d["model"], d["küme"] = f"R-FL[{tag}]", sname
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pr = load_preds()
    # 1) gerçek evre 1 → tahmin dağılımı, prob_1 sırası, evre 1 precision
    conf, rank = [], []
    for (m, s), d in pr.groupby(["model", "küme"], sort=False):
        g1 = d[d.y_true == 1]
        cnt = g1.y_pred.value_counts().reindex(range(5), fill_value=0)
        conf.append({"model": m, "küme": s, "n_gerçek1": len(g1), **{f"→{k}": int(cnt[k]) for k in range(5)}})
        probs = g1[P].to_numpy()
        r = (probs > probs[:, [1]]).sum(1) + 1  # prob_1'in sırası (1 = en yüksek)
        top_other = np.where(probs[:, 0] >= probs[:, 2], 0, 2)
        pred1 = d[d.y_pred == 1]
        rank.append({"model": m, "küme": s, "n_gerçek1": len(g1), "sıra1": int((r == 1).sum()), "sıra2": int((r == 2).sum()),
                     "sıra3+": int((r >= 3).sum()), "ort_prob1": round(float(probs[:, 1].mean()), 3) if len(g1) else np.nan,
                     "ort_prob1_gerçek0": round(float(d.loc[d.y_true == 0, "prob_1"].mean()), 3),
                     "sıra2_iken_birinci_0": int(((r == 2) & (probs.argmax(1) == 0)).sum()),
                     "sıra2_iken_birinci_2": int(((r == 2) & (probs.argmax(1) == 2)).sum()),
                     "tahmin1_toplam": len(pred1), "tahmin1_doğru": int((pred1.y_true == 1).sum()),
                     "precision1": round(float((pred1.y_true == 1).mean()), 3) if len(pred1) else np.nan,
                     "recall1": round(float((g1.y_pred == 1).mean()), 3) if len(g1) else np.nan})
        _ = top_other
    conf, rank = pd.DataFrame(conf), pd.DataFrame(rank)
    conf.to_csv(OUT / "grade1_confusion.csv", index=False)
    rank.to_csv(OUT / "grade1_rank.csv", index=False)

    # 2) etiket eşlemesi ve sayım kontrolü
    eye = pd.read_csv(LABELS).set_index("image")["level"]
    apt = pd.read_csv(APTOS_CSV).set_index("id_code")["diagnosis"]
    chk = {}
    for (m, s), d in pr.groupby(["model", "küme"], sort=False):
        raw = d.image.map(apt) if s == "aptos" else d.image.map(eye)
        own = d.y_true.to_numpy()
        cm = confusion_matrix(own, d.y_pred, labels=range(5))
        chk[f"{m}|{s}"] = {"y_true_matches_raw_csv": bool((raw.to_numpy() == own).all()), "missing_raw": int(raw.isna().sum()),
                           "sklearn_recall1": float(recall_score(own, d.y_pred, labels=[1], average="macro", zero_division=0)),
                           "own_recall1": float(cm[1, 1] / cm[1].sum()) if cm[1].sum() else None,
                           "pred_equals_argmax": bool((d[P].to_numpy().argmax(1) == d.y_pred.to_numpy()).all()),
                           "probs_sum_to_1": bool(np.allclose(d[P].sum(1), 1, atol=1e-3))}
    summ = {"all_y_true_match_raw": all(v["y_true_matches_raw_csv"] for v in chk.values()),
            "all_recall1_equal_sklearn": all(abs(v["sklearn_recall1"] - (v["own_recall1"] or 0)) < 1e-9 for v in chk.values()),
            "pred_not_argmax_models": sorted({k.split("|")[0] for k, v in chk.items() if not v["pred_equals_argmax"]})}
    save_json({"summary": summ, "per_model_set": chk}, OUT / "label_checks.json")

    # 3) eğitimdeki evre 1 gözlerinin çeşitliliği (diğer göz evresi, kaynak, orijinal boyut)
    lab = pd.read_csv(LABELS)
    lab["pid"] = lab.image.str.split("_").str[0].astype(int)
    partner = {}
    for pid, d in lab.groupby("pid"):
        if len(d) == 2:
            a, b = d.image.tolist()
            la, lb = d.level.tolist()
            partner[a], partner[b] = lb, la
    m840 = pd.read_csv(FULL / "manifests/eyepacs_manifest.csv")
    m1340 = pd.read_csv(EXP / "manifests/eyepacs_manifest.csv")
    m1740 = pd.read_csv(ST / "manifests/eyepacs_manifest.csv")
    src = pd.Series("pilot", index=m840[m840.split == "train"].image)
    src = pd.concat([src, pd.Series("ek1(1340)", index=sorted(set(m1340[m1340.split == "train"].image) - set(src.index))),
                     pd.Series("ek2(1740)", index=sorted(set(m1740[m1740.split == "train"].image) - set(m1340.image)))])
    rows = []
    for _, r in m1740[m1740.label == 1].iterrows():
        h, w = cv2.imread(r.path, cv2.IMREAD_REDUCED_GRAYSCALE_8).shape
        rows.append({"image": r.image, "split": r.split, "kaynak": src.get(r.image, r.split), "diğer_göz": partner.get(r.image),
                     "orijinal_genişlik_px": w * 8, "orijinal_yükseklik_px": h * 8})
    div = pd.DataFrame(rows)
    div.to_csv(OUT / "train_grade1_diversity.csv", index=False)
    # EyePACS genelinde evre 1 gözlerinin diğer göz dağılımı (referans)
    g1all = lab[lab.level == 1].image.map(partner).value_counts().sort_index()

    # 4) kullanılmamış havuzlar
    used = set(m1740.patient_id) | set(pd.read_csv(EXT / "manifest.csv").patient_id)
    for f in (PILOT / "manifests/pilot1200_excluded.csv", EXT / "excluded_patients.csv", EXP / "excluded_patients.csv", ST / "excluded_patients.csv"):
        used |= set(pd.read_csv(f).patient_id)
    free = lab[~lab.pid.isin(used)]
    per = free.groupby("pid").agg(n=("level", "size"), lo=("level", "min"), hi=("level", "max"))
    per = per[per.n == 2]
    free2 = free[free.pid.isin(per.index)]
    apt_all = pd.read_csv(APTOS_CSV)
    apt_used = set(pd.read_csv(ST / "manifests/aptos_external_manifest.csv").image)
    apt_free = apt_all[~apt_all.id_code.isin(apt_used)]
    on_disk = {p.stem for p in APTOS_DIR.glob("*.png")}
    pool = {"eyepacs_unused_two_eye_patients": int(len(per)),
            "eyepacs_unused_images_by_grade": {int(k): int(v) for k, v in free2.level.value_counts().sort_index().items()},
            "eyepacs_unused_patients_with_any_grade1_eye": int(free2[free2.level == 1].pid.nunique()),
            "eyepacs_unused_patients_max_grade": {int(k): int(v) for k, v in per.hi.value_counts().sort_index().items()},
            "aptos_total_by_grade": {int(k): int(v) for k, v in apt_all.diagnosis.value_counts().sort_index().items()},
            "aptos_unused_by_grade": {int(k): int(v) for k, v in apt_free.diagnosis.value_counts().sort_index().items()},
            "aptos_unused_on_disk_by_grade": {int(k): int(v) for k, v in apt_free[apt_free.id_code.isin(on_disk)].diagnosis.value_counts().sort_index().items()},
            "eyepacs_all_grade1_eyes_partner_grade": {int(k): int(v) for k, v in g1all.items()}}
    save_json(pool, OUT / "pool_grade1.json")

    pd.set_option("display.width", 250)
    print(conf.to_string(index=False))
    print(rank.to_string(index=False))
    print(json.dumps(summ, ensure_ascii=False))
    print(div.groupby(["kaynak", "diğer_göz"]).size().unstack(fill_value=0))
    print(div.groupby("kaynak")[["orijinal_genişlik_px"]].describe().round(0))
    print(json.dumps(pool, ensure_ascii=False))


if __name__ == "__main__":
    main()
