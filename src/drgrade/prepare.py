"""Veri hazırlama akışı: hasta ID → bölme → sızıntı denetimi → APTOS kopya taraması → önbellek."""
from __future__ import annotations

import time

import pandas as pd

from .dedup import scan_cross_dataset
from .ids import PatientIdError, build_aptos_table, build_eyepacs_table
from .preprocess import cache_images
from .split import apply_fixed_split, manifest_fingerprint, patient_split, split_summary, verify_split
from .utils import out_dir, resolve, save_json


def prepare(cfg: dict, do_cache: bool = True) -> dict:
    d = cfg["data"]
    mdir = out_dir(cfg, "manifests")
    workers = int(d.get("workers", 4))
    t0 = time.time()

    # 1) EyePACS hasta kimliği — güvenilir değilse DUR
    try:
        eye, id_report = build_eyepacs_table(resolve(d["eyepacs_labels"]), resolve(d["eyepacs_images"]),
                                             min_pair_fraction=d.get("min_both_eyes_fraction", 0.9))
    except PatientIdError as e:
        (mdir / "PATIENT_ID_FAILURE.txt").write_text(str(e), encoding="utf-8")
        raise
    save_json(id_report, mdir / "eyepacs_patient_id_report.json")

    # 2) Hasta bazlı, tabakalı bölme + otomatik sıfır-çakışma doğrulaması
    if d.get("fixed_split_csv"):  # önceden kaydedilmiş bölme birebir (ör. pilot1200)
        eye, split_info = apply_fixed_split(eye, resolve(d["fixed_split_csv"]))
    else:
        eye, split_info = patient_split(eye, seed=int(cfg["split_seed"]),
                                        fractions=tuple(d.get("split_fractions", (0.70, 0.15, 0.15))))
    leak = verify_split(eye)  # ihlalde LeakageError
    summ = split_summary(eye)

    # 3) APTOS dış test + EyePACS↔APTOS kopya taraması
    apt = build_aptos_table(resolve(d["aptos_labels"]), resolve(d["aptos_images"]))
    apt.to_csv(mdir / "aptos_raw_manifest.csv", index=False)
    clean, dedup_report = scan_cross_dataset(
        eye, apt, out_dir(cfg, "dedup"), phash_strict=int(d["dedup"]["phash_strict"]),
        phash_candidate=int(d["dedup"]["phash_candidate"]), ncc_threshold=float(d["dedup"]["ncc_threshold"]),
        top_k=int(d["dedup"]["top_k"]), workers=workers, warn_fraction=d.get("dedup_warn_fraction", 0.05))
    save_json(dedup_report, out_dir(cfg, "dedup") / "dedup_report.json")

    # 4) Sabit ön işleme önbelleği (artırma YOK)
    if do_cache:
        cdir = resolve(d["cache_dir"])
        eye = cache_images(eye, cdir / "eyepacs", d["cache_size"], workers)
        clean = cache_images(clean, cdir / "aptos", d["cache_size"], workers)

    eye.to_csv(mdir / "eyepacs_manifest.csv", index=False)
    clean.to_csv(mdir / "aptos_external_manifest.csv", index=False)
    report = {
        "eyepacs_manifest_sha256": manifest_fingerprint(eye),
        "split": split_info, "split_summary": summ, "leakage_check": leak,
        "aptos_external": {"before": dedup_report["n_aptos_before"], "after": dedup_report["n_aptos_after"],
                           "class_counts_before": dedup_report["class_counts_before"],
                           "class_counts_after": dedup_report["class_counts_after"]},
        "cached": do_cache, "seconds": round(time.time() - t0, 1),
        "rules": {"augmentation": "yalnızca EyePACS train (DataLoader içinde)",
                  "class_weights": "yalnızca EyePACS train",
                  "selection": "erken durdurma/checkpoint/hiperparametre: yalnızca EyePACS val",
                  "aptos": "yalnızca nihai dış test"},
    }
    save_json(leak, mdir / "leakage_check.json")
    save_json(report, mdir / "data_prep_report.json")
    return report


def load_external(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(out_dir(cfg, "manifests") / "aptos_external_manifest.csv")
