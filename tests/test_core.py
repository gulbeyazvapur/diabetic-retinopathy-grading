"""Torch gerektirmeyen çekirdek testleri: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drgrade.conditions import all_conditions, priority_order  # noqa: E402
from drgrade.dedup import scan_cross_dataset  # noqa: E402
from drgrade.ids import PatientIdError, build_eyepacs_table, parse_eyepacs_name  # noqa: E402
from drgrade.metrics import compute_metrics  # noqa: E402
from drgrade.ordinal import (cumprobs_to_class_probs, cumprobs_to_label, is_rank_consistent,  # noqa: E402
                             labels_to_levels)
from drgrade.split import LeakageError, class_weights, patient_split, verify_split  # noqa: E402
from drgrade.stats import paired_bootstrap  # noqa: E402
from drgrade.synthetic import make_synthetic  # noqa: E402


# --------------------------------------------------------------------- ids
def test_parse_names():
    assert parse_eyepacs_name("1_left") == (1, "left")
    assert parse_eyepacs_name("10017_right.jpeg") == (10017, "right")
    for bad in ["1-left", "abc_left", "1_up", "1_left_2"]:
        with pytest.raises(ValueError):
            parse_eyepacs_name(bad)


def _labels(tmp_path, names, levels=None):
    df = pd.DataFrame({"image": names, "level": levels or [0] * len(names)})
    p = tmp_path / "trainLabels.csv"
    df.to_csv(p, index=False)
    return p


def test_id_failure_stops(tmp_path):
    p = _labels(tmp_path, ["1_left", "1_right", "img_7"])
    with pytest.raises(PatientIdError):
        build_eyepacs_table(p, tmp_path, require_images=False)


def test_id_duplicate_eye_stops(tmp_path):
    p = _labels(tmp_path, ["1_left", "1_left", "1_right"])
    with pytest.raises(PatientIdError):
        build_eyepacs_table(p, tmp_path, require_images=False)


def test_id_low_pairing_stops(tmp_path):
    p = _labels(tmp_path, [f"{i}_left" for i in range(20)])
    with pytest.raises(PatientIdError):
        build_eyepacs_table(p, tmp_path, require_images=False)


# --------------------------------------------------------------------- split
def _fake_patients(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(1, n + 1):
        g = int(rng.choice(5, p=[0.73, 0.07, 0.15, 0.025, 0.025]))
        rows += [{"image": f"{pid}_left", "patient_id": pid, "eye": "left", "label": g},
                 {"image": f"{pid}_right", "patient_id": pid, "eye": "right",
                  "label": int(np.clip(g + rng.choice([-1, 0, 0, 1]), 0, 4))}]
    return pd.DataFrame(rows)


def test_split_no_overlap_and_deterministic():
    df = _fake_patients()
    a, _ = patient_split(df, seed=7)
    b, _ = patient_split(df, seed=7)
    pd.testing.assert_frame_equal(a, b)
    r = verify_split(a)
    assert r["passed"] and all(v == 0 for v in r["patient_overlap"].values())
    frac = a["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.03 and abs(frac["test"] - 0.15) < 0.03
    assert (a.groupby("patient_id")["split"].nunique() == 1).all()


def test_verify_detects_leak():
    df, _ = patient_split(_fake_patients(), seed=1)
    i = df.index[(df.eye == "left")][0]
    df.loc[i, "split"] = "test" if df.loc[i, "split"] != "test" else "train"
    with pytest.raises(LeakageError):
        verify_split(df)


def test_class_weights():
    w = class_weights(np.array([0, 0, 0, 1, 2, 3, 4, 4]))
    assert w[0] < w[1] and np.isclose((w * np.array([3, 1, 1, 1, 2])).sum(), 8)


# --------------------------------------------------------------------- ordinal / metrics
def test_coral_encoding_roundtrip():
    y = np.arange(5)
    lev = labels_to_levels(y)
    assert lev.tolist()[2] == [1, 1, 0, 0]
    assert (cumprobs_to_label(lev * 0.9 + 0.05) == y).all()
    p = np.array([[0.9, 0.7, 0.3, 0.1]])
    assert cumprobs_to_label(p)[0] == 2 and is_rank_consistent(p)
    assert np.allclose(cumprobs_to_class_probs(p).sum(1), 1)


def test_metrics_match_sklearn():
    rng = np.random.default_rng(3)
    yt = rng.integers(0, 5, 500)
    yp = np.clip(yt + rng.integers(-2, 3, 500), 0, 4)
    m = compute_metrics(yt, yp)
    L = list(range(5))
    assert np.isclose(m["qwk"], cohen_kappa_score(yt, yp, weights="quadratic", labels=L))
    assert np.isclose(m["macro_f1"], f1_score(yt, yp, average="macro", labels=L, zero_division=0))
    rec = recall_score(yt, yp, average=None, labels=L, zero_division=0)
    assert np.allclose([m[f"recall_{c}"] for c in L], rec)
    assert np.isclose(m["mae"], np.abs(yt - yp).mean())
    assert np.isclose(m["severe_error_rate"], (np.abs(yt - yp) >= 2).mean())


def test_paired_bootstrap_identical_models_zero_diff():
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 5, 300)
    yp = np.clip(yt + rng.integers(-1, 2, 300), 0, 4)
    g = np.repeat(np.arange(150), 2)
    df = paired_bootstrap(yt, yp, yp, g, n_boot=200)
    assert np.allclose(df["diff_B_minus_A"], 0) and not df["ci_excludes_0"].any()


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(1)
    yt = rng.integers(0, 5, 600)
    bad = np.clip(yt + rng.integers(-3, 4, 600), 0, 4)
    good = yt.copy()
    df = paired_bootstrap(yt, bad, good, np.repeat(np.arange(300), 2), n_boot=300).set_index("metric")
    assert df.loc["mae", "ci_high"] < 0 and df.loc["mae", "ci_excludes_0"]


def test_condition_matrix():
    assert len(all_conditions()) == 12 and len(set(priority_order())) == 12
    assert priority_order()[:2] == [("resnet50", "ce"), ("resnet50", "coral")]


# --------------------------------------------------------------------- dedup on synthetic
def test_dedup_finds_planted_and_no_false_positive(tmp_path):
    info = make_synthetic(tmp_path / "syn", n_patients=40, n_aptos=30, seed=5)
    eye, _ = build_eyepacs_table(tmp_path / "syn/eyepacs/trainLabels.csv", tmp_path / "syn/eyepacs/train")
    eye, _ = patient_split(eye, seed=0, min_stratum=3)
    from drgrade.ids import build_aptos_table
    apt = build_aptos_table(tmp_path / "syn/aptos/train.csv", tmp_path / "syn/aptos/train_images")
    clean, rep = scan_cross_dataset(eye, apt, tmp_path / "dedup", workers=1)
    planted = {d["aptos"] for v in info["planted_duplicates"].values() for d in v}
    removed = set(pd.read_csv(tmp_path / "dedup/aptos_removed.csv")["aptos_image"])
    assert removed == planted
    assert rep["n_aptos_after"] == rep["n_aptos_before"] - len(planted)


def test_fixed_split_applied_exactly_and_label_mismatch_stops(tmp_path):
    from drgrade.split import apply_fixed_split
    df = _fake_patients(60)
    ref, _ = patient_split(df, seed=3)
    p = tmp_path / "split.csv"
    ref[["image", "patient_id", "eye", "label", "split"]].to_csv(p, index=False)
    out, info = apply_fixed_split(df.sample(frac=1, random_state=0), p)
    assert out.set_index("image")["split"].to_dict() == ref.set_index("image")["split"].to_dict()
    assert info["labels_match"] and verify_split(out)["passed"]
    bad = ref.copy()
    bad.loc[0, "label"] = (bad.loc[0, "label"] + 1) % 5
    bad.to_csv(p, index=False)
    with pytest.raises(LeakageError):
        apply_fixed_split(df, p)
    ref.iloc[:-2].to_csv(p, index=False)  # eksik görüntü
    with pytest.raises(LeakageError):
        apply_fixed_split(df, p)


def test_pilot_quotas_sum_and_minimum():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_pilot1200 import quotas
    props = np.array([0.6921, 0.0821, 0.1721, 0.0284, 0.0253])
    q = quotas({"train": 420, "val": 90, "test": 90}, props, 2)
    assert [int(q[s].sum()) for s in ("train", "val", "test")] == [420, 90, 90]
    assert all((q[s] >= 2).all() for s in q)
    assert q["val"].tolist() == [62, 7, 16, 3, 2]
