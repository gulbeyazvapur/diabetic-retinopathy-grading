"""İleri evre odaklı ek EyePACS değerlendirmesi (ders projesi). Mevcut pilot ağırlıklarıyla, eğitim YOK.

Alt komutlar (sırayla):
  plan     : seçenekleri (tabaka başına 25/50/100 hasta) arşiv dizinindeki gerçek boyutlarla hesaplar
  select   : önceden sabit kuralla ek test hastalarını seçer, kuralı PREREGISTRATION.json'a yazar
  extract  : yalnızca seçilen görüntüleri arşivden çıkarır (parçalar salt okunur) ve doğrular
  prepare  : pilot 1.200 görüntüyle kopya taraması + pilotla aynı ön işleme önbelleği
  lock     : son listeyi ve sayıları tahminden ÖNCE kilitler (LOCK.json, SHA-256)
  evaluate : kilit doğrulanırsa R-CE ve R-CORAL'ı (pilot best.pt, SHA kontrollü) değerlendirir

Önceden sabit kurallar:
  * Havuz: trainLabels.csv'de iki gözü olan, pilot eğitim/doğrulama/iç test bölümlerinde ve pilotta
    dışlanan hastalar listesinde OLMAYAN hastalar (modeller bu hastaları hiç görmedi).
  * Tabaka: hastanın max(sol, sağ) evresi. Her tabakadan eşit sayıda hasta → ileri evreler
    EyePACS'teki oranlarından çok daha fazla temsil edilir. Her göz kendi etiketini korur.
  * Sıra: tabaka içinde sıralı ID → np.random.default_rng(SEED).permutation, ilk n hasta.
  * Değiştirme: görüntüsü pilotla aynı kalite kuralını geçemeyen veya pilot görüntülerinden biriyle
    pilotla aynı kopya kuralına göre eşleşen hasta (iki gözüyle) çıkarılır; aynı tabakadaki sıradaki
    yedek girer. Bu adımlar kilitten önce biter.
  * Birincil çıktı: göz (görüntü) düzeyinde evre başına doğru/toplam/recall (Wilson %95 GA);
    CE–CORAL farkı hasta birimli eşleştirilmiş bootstrap ile.
"""
import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_pilot_images import PARTS, MultiPart, check_image  # noqa: E402

SEED = 2026
OUT = resolve("outputs/course_extended_eval")
PILOT = resolve("outputs/pilot1200")
LABELS = Path("C:/dr_data/raw/eyepacs/trainLabels.csv")
IMG_DIR = Path("C:/dr_data/raw/eyepacs/train")
CACHE = Path("C:/dr_data/processed/course_extended_eval/eyepacs")
CONFIG = "configs/pilot1200.yaml"


def sha_df(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def candidate_order() -> tuple[pd.DataFrame, dict]:
    lab = pd.read_csv(LABELS)
    lab["patient_id"] = lab["image"].str.split("_").str[0].astype(int)
    lab["eye"] = lab["image"].str.split("_").str[1]
    per = lab.groupby("patient_id").agg(n=("eye", "nunique"), stratum=("level", "max"))
    pilot = set(pd.read_csv(PILOT / "manifests/pilot1200_split.csv")["patient_id"])
    pilot |= set(pd.read_csv(PILOT / "manifests/pilot1200_excluded.csv")["patient_id"])
    pool = per[(per["n"] == 2) & ~per.index.isin(pilot)]
    rng = np.random.default_rng(SEED)
    order = {k: [int(p) for p in rng.permutation(np.sort(pool.index[pool["stratum"] == k].to_numpy()))]
             for k in range(5)}
    return lab, {"order": order, "pool_by_stratum": pool["stratum"].value_counts().sort_index().to_dict(),
                 "pilot_patients_excluded_from_pool": len(pilot)}


def pick(order: dict, n: int, excl: set) -> list[int]:
    out = []
    for k in range(5):
        cand = [p for p in order[k] if p not in excl]
        if len(cand) < n:
            raise SystemExit(f"Tabaka {k}: yalnız {len(cand)} aday var")
        out += cand[:n]
    return out


def zip_sizes() -> dict:
    mp = MultiPart(PARTS)
    with zipfile.ZipFile(io.BufferedReader(mp, buffer_size=1 << 20)) as z:
        s = {Path(i.filename).name: i.file_size for i in z.infolist() if not i.is_dir()}
    mp.close()
    return s


def table(df: pd.DataFrame) -> dict:
    return {
        "patients": int(df["patient_id"].nunique()), "images": int(len(df)),
        "eye_label_counts": {int(k): int(v) for k, v in df["level"].value_counts().reindex(range(5), fill_value=0).items()},
        "patients_with_grade3_eye": int(df.loc[df["level"] == 3, "patient_id"].nunique()),
        "patients_with_grade4_eye": int(df.loc[df["level"] == 4, "patient_id"].nunique()),
    }


# ----------------------------------------------------------------------------- komutlar
def cmd_plan(a) -> None:
    lab, info = candidate_order()
    sizes = zip_sizes()
    pilot_test = pd.read_csv(PILOT / "manifests/pilot1200_test.csv")
    rows = [{"seçenek": "mevcut pilot iç test", "hasta": pilot_test["patient_id"].nunique(), "görüntü": len(pilot_test),
             "evre3 göz": int((pilot_test.label == 3).sum()), "evre4 göz": int((pilot_test.label == 4).sum()),
             "evre3 hasta": pilot_test.loc[pilot_test.label == 3, "patient_id"].nunique(),
             "evre4 hasta": pilot_test.loc[pilot_test.label == 4, "patient_id"].nunique(), "çıkarılacak GiB": 0.0}]
    for n in (25, 50, 100):
        d = lab[lab["patient_id"].isin(pick(info["order"], n, set()))]
        t = table(d)
        rows.append({"seçenek": f"tabaka başına {n} hasta", "hasta": t["patients"], "görüntü": t["images"],
                     "evre3 göz": t["eye_label_counts"][3], "evre4 göz": t["eye_label_counts"][4],
                     "evre3 hasta": t["patients_with_grade3_eye"], "evre4 hasta": t["patients_with_grade4_eye"],
                     "çıkarılacak GiB": round(sum(sizes[f"{i}.jpeg"] for i in d["image"]) / 2**30, 3)})
    print("aday havuz (hasta, max evre):", info["pool_by_stratum"])
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_select(a) -> None:
    lab, info = candidate_order()
    excl_f = OUT / "excluded_patients.csv"
    excl = pd.read_csv(excl_f) if excl_f.exists() else pd.DataFrame(columns=["patient_id", "reason"])
    ids = pick(info["order"], a.per_stratum, set(excl["patient_id"].astype(int)))
    stratum = {p: k for k in range(5) for p in info["order"][k]}
    sel = lab[lab["patient_id"].isin(ids)].copy()
    sel["stratum"] = sel["patient_id"].map(stratum)
    sel = sel.rename(columns={"level": "label"})[["image", "patient_id", "eye", "label", "stratum"]]
    sel = sel.sort_values(["stratum", "patient_id", "eye"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "selection.csv", index=False)
    pilot = pd.read_csv(PILOT / "manifests/pilot1200_split.csv")
    overlap = len(set(sel["patient_id"]) & set(pilot["patient_id"]))
    assert overlap == 0
    t = table(sel.rename(columns={"label": "level"}))
    reg = {
        "status": "seçim kuralı ve liste tahmin üretilmeden önce kaydedildi",
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "ileri evre (3–4) odaklı ek değerlendirme; ana pilot sonuçlarının yerine geçmez",
        "seed": SEED, "per_stratum_patients": a.per_stratum,
        "rules": {
            "pool": "iki gözü olan, pilot train/val/test ve pilot-dışlanan listesinde olmayan EyePACS hastaları",
            "stratum": "hasta max(sol, sağ) evresi; her göz kendi etiketiyle değerlendirilir",
            "order": f"tabaka içinde sıralı ID → np.random.default_rng({SEED}).permutation; ilk n hasta",
            "quality": "pilotla aynı: OpenCV açılır, min kenar ≥256, fundus ≥%10, fundus std ≥5, zip CRC-32",
            "duplicates": "pilotla aynı kopya kuralı (MD5 / pHash≤2 / pHash≤12+NCC≥0.90) — pilot 1.200 görüntüye karşı",
            "replacement": "kalite ya da kopya kuralına takılan hasta iki gözüyle çıkarılır; aynı tabakadan sıradaki yedek",
            "models": "pilot R-CE ve R-CORAL best.pt (FROZEN.json SHA-256), yeniden eğitim yok",
            "primary_output": "evre başına doğru/toplam/recall (göz düzeyi, Wilson %95 GA); CE–CORAL hasta-bootstrap",
        },
        "pool_by_stratum": info["pool_by_stratum"],
        "patient_overlap_with_pilot": overlap,
        "excluded_so_far": excl.to_dict("records"),
        "selection": t, "selection_csv_sha256": sha256_file(OUT / "selection.csv"),
    }
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("selection", "patient_overlap_with_pilot", "excluded_so_far")},
                     indent=1, ensure_ascii=False))


def _add_exclusions(new: pd.DataFrame) -> None:
    f = OUT / "excluded_patients.csv"
    prev = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["patient_id", "reason"])
    pd.concat([prev, new]).drop_duplicates("patient_id").to_csv(f, index=False)


def cmd_extract(a) -> None:
    sel = pd.read_csv(OUT / "selection.csv")
    mp = MultiPart(PARTS)
    rows = []
    with zipfile.ZipFile(io.BufferedReader(mp, buffer_size=1 << 20)) as z:
        for img in sel["image"]:
            dst = IMG_DIR / f"{img}.jpeg"
            zi = z.getinfo(f"train/{img}.jpeg")
            if not (dst.exists() and dst.stat().st_size == zi.file_size):
                data = z.read(zi)  # CRC-32 doğrulanır
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
            r = check_image(dst)
            r.update({"image": img, "bytes": dst.stat().st_size, "md5": hashlib.md5(dst.read_bytes()).hexdigest()})
            rows.append(r)
    mp.close()
    chk = pd.DataFrame(rows).merge(sel, on="image")
    chk.to_csv(OUT / "image_check.csv", index=False)
    lab = pd.read_csv(LABELS).set_index("image")["level"]
    mism = int((chk["label"] != chk["image"].map(lab)).sum())
    bad = chk[~chk["ok"].astype(bool)]
    print(f"çıkarılan {len(chk)}, geçerli {len(chk) - len(bad)}, geçersiz {len(bad)}, etiket uyuşmazlığı {mism}, "
          f"toplam {chk['bytes'].sum() / 2**30:.3f} GiB")
    if len(bad):
        _add_exclusions(bad.groupby("patient_id")["reason"].apply(lambda s: "kalite: " + "; ".join(s)).reset_index())
        print(bad[["image", "label", "reason"]].to_string(index=False))
        sys.exit(3)
    if mism:
        sys.exit(4)


def cmd_prepare(a) -> None:
    from drgrade.dedup import scan_cross_dataset
    from drgrade.preprocess import cache_images

    cfg = load_config(CONFIG)
    d = cfg["data"]
    sel = pd.read_csv(OUT / "selection.csv")
    sel["path"] = [str(IMG_DIR / f"{i}.jpeg") for i in sel["image"]]
    pilot = pd.read_csv(PILOT / "manifests/eyepacs_manifest.csv")
    _, rep = scan_cross_dataset(
        pilot[["image", "path", "label", "split", "patient_id"]], sel[["image", "label", "path"]],
        OUT / "dedup_vs_pilot", phash_strict=int(d["dedup"]["phash_strict"]),
        phash_candidate=int(d["dedup"]["phash_candidate"]), ncc_threshold=float(d["dedup"]["ncc_threshold"]),
        top_k=int(d["dedup"]["top_k"]), workers=int(d.get("workers", 4)), internal_check=False)
    removed = pd.read_csv(OUT / "dedup_vs_pilot/aptos_removed.csv")  # dedup modülü adlandırması
    print(f"kopya taraması: {len(removed)} eşleşme")
    if len(removed):
        pid = sel.set_index("image")["patient_id"]
        new = removed.assign(patient_id=removed["aptos_image"].map(pid))
        new["reason"] = "kopya: " + new["reason"] + " ~ pilot " + new["eyepacs_image"] + " (" + new["eyepacs_split"] + ")"
        _add_exclusions(new[["patient_id", "reason"]])
        print(new[["aptos_image", "reason", "hamming", "ncc_highpass"]].to_string(index=False))
        sys.exit(3)
    man = cache_images(sel, CACHE, int(d["cache_size"]), int(d.get("workers", 4)))
    man.to_csv(OUT / "manifest.csv", index=False)
    print(f"önbellek: {len(man)} görüntü → {CACHE}")


def cmd_lock(a) -> None:
    man = pd.read_csv(OUT / "manifest.csv")
    sel = pd.read_csv(OUT / "selection.csv")
    assert set(man["image"]) == set(sel["image"])
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert reg["selection_csv_sha256"] == sha256_file(OUT / "selection.csv"), "seçim kayıttan sonra değişmiş"
    fz = json.load(open(PILOT / "frozen/FROZEN.json"))
    lock = {"locked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "predictions_exist": False,
            "selection_csv_sha256": reg["selection_csv_sha256"],
            "manifest_sha256": sha_df(man[["image", "patient_id", "eye", "label", "stratum"]].sort_values("image")),
            "counts": table(man.rename(columns={"label": "level"})),
            "excluded_patients": pd.read_csv(OUT / "excluded_patients.csv").to_dict("records")
            if (OUT / "excluded_patients.csv").exists() else [],
            "model_checkpoints_sha256": fz["checkpoints"]}
    assert not (OUT / "predictions").exists(), "tahminler kilitten önce üretilmemeli"
    save_json(lock, OUT / "LOCK.json")
    print(json.dumps(lock, indent=1, ensure_ascii=False))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def cmd_evaluate(a) -> None:
    import torch

    from drgrade.evaluate import _predict_df
    from drgrade.metrics import compute_metrics
    from drgrade.models import DRModel
    from drgrade.stats import paired_bootstrap

    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    man = pd.read_csv(OUT / "manifest.csv")
    if sha_df(man[["image", "patient_id", "eye", "label", "stratum"]].sort_values("image")) != lock["manifest_sha256"]:
        raise SystemExit("Liste kilitten sonra değişmiş; değerlendirme reddedildi")
    cfg = load_config(CONFIG, [f"paths.output={OUT.as_posix()}"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and cfg["train"].get("amp", True)
    pdir = OUT / "predictions"
    pdir.mkdir(exist_ok=True)
    preds = {}
    for cid, h in lock["model_checkpoints_sha256"].items():
        p = PILOT / f"runs/{cid}/best.pt"
        if sha256_file(p) != h:
            raise SystemExit(f"{cid} ağırlığı dondurulmuş sürümle aynı değil")
        ck = torch.load(p, map_location=device, weights_only=False)
        m = DRModel(ck["backbone"], ck["head"], pretrained=False).to(device)
        m.load_state_dict(ck["model"])
        out = _predict_df(m, man, ck["head"], cfg, device, amp)
        out.insert(0, "condition", cid)
        out = out.merge(man[["image", "stratum"]], on="image")
        out.to_csv(pdir / f"{cid}_extended.csv", index=False)
        preds[cid] = out.set_index("image").loc[man["image"]].reset_index()
        print(f"[{cid}] {len(out)} tahmin")

    y = man["label"].to_numpy()
    rows = []
    for g in range(5):
        msk = y == g
        r = {"evre": g, "görüntü": int(msk.sum()), "hasta": int(man.loc[msk, "patient_id"].nunique())}
        for cid in ("R-CE", "R-CORAL"):
            k = int((preds[cid]["y_pred"].to_numpy()[msk] == g).sum())
            lo, hi = wilson(k, int(msk.sum()))
            r.update({f"{cid} doğru": k, f"{cid} recall": round(k / msk.sum(), 3) if msk.sum() else np.nan,
                      f"{cid} %95 GA": f"[{lo:.2f}, {hi:.2f}]"})
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "per_grade_recall.csv", index=False)

    summ, cms = [], {}
    for cid in ("R-CE", "R-CORAL"):
        mt = compute_metrics(y, preds[cid]["y_pred"].to_numpy())
        cms[cid] = np.asarray(mt.pop("confusion_matrix"))
        pd.DataFrame(cms[cid], index=[f"true_{i}" for i in range(5)], columns=[f"pred_{i}" for i in range(5)]) \
            .to_csv(OUT / f"confusion_{cid}.csv")
        summ.append({"model": cid, **{k: v for k, v in mt.items() if not isinstance(v, (list, dict))}})
    pd.DataFrame(summ).to_csv(OUT / "metrics_extended.csv", index=False)

    bs = paired_bootstrap(y, preds["R-CE"]["y_pred"], preds["R-CORAL"]["y_pred"], groups=man["patient_id"].to_numpy(),
                          metrics=["mae", "severe_error_rate", "qwk", "recall_0", "recall_1", "recall_2",
                                   "recall_3", "recall_4"], n_boot=int(cfg["report"]["n_boot"]),
                          seed=int(cfg["report"]["boot_seed"]))
    bs.to_csv(OUT / "ce_vs_coral_extended_patient_bootstrap.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for axi, cid in zip(ax, ("R-CE", "R-CORAL")):
        cm = cms[cid]
        axi.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                axi.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=9)
        axi.set_title(cid); axi.set_xlabel("tahmin"); axi.set_ylabel("gerçek")
        axi.set_xticks(range(5)); axi.set_yticks(range(5))
    fig.suptitle("Ek değerlendirme (ileri evre odaklı, EyePACS) — satır normalize renk, hücrede sayı", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_extended.png", dpi=120)
    plt.close(fig)

    lock["predictions_exist"] = True
    lock["evaluated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(lock, OUT / "LOCK.json")
    pd.set_option("display.width", 250)
    print(per.to_string(index=False))
    print(pd.DataFrame(summ).to_string(index=False))
    print(bs.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "select", "extract", "prepare", "lock", "evaluate"])
    ap.add_argument("--per-stratum", type=int, default=50)
    a = ap.parse_args()
    {"plan": cmd_plan, "select": cmd_select, "extract": cmd_extract, "prepare": cmd_prepare,
     "lock": cmd_lock, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
