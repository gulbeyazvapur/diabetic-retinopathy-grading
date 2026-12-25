"""Düzeltme başlığı, yalnızca APTOS eğitim görüntüleriyle (tohum 42). Mimari, kayıp ve eğitim ayarları
scripts/ref_corr_pilot.py ile aynı; referans skorları oradaki doğrulanmış dosyadan (referans_skorlari.csv) okunur.

  register | train --seed 42 | report --seed 42
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref_corr_pilot as R  # noqa: E402

RP, M = R.RP, R.M
OUT = resolve("outputs/ref_corr_aptos")
SCORES = R.OUT / "referans_skorlari.csv"
ACC = {"e2": 76, "e3": 13, "e4": 15}


def train_idx(plan, ref_prob):
    lab = plan.label.to_numpy()
    return np.where((plan.rol.to_numpy() == "egitim") & (plan.kaynak.to_numpy() == "aptos") & (lab >= 2)
                    & (ref_prob.argmax(1) >= 2))[0]


def accuracy(y, p):
    return float((y == p).mean())


def cmd_register(a):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    R.check_ref()
    inf = json.load(open(R.OUT / "infer_report.json", encoding="utf-8"))
    assert inf["argmax_ayni"] == inf["dogrulama_n"]
    plan, va, y, src, w, rp, base = RP.val_context()
    ref_prob = R.load_scores()
    z = np.load(RP.EMB / "embeddings.npz", allow_pickle=True)
    va_idx = np.where(plan.rol.to_numpy() == "dogrulama")[0]
    torch.manual_seed(42)
    head = R.make_head().eval()
    X, _ = R.feats_tensor(z, ref_prob, 0, va_idx, "cpu")
    with torch.no_grad():
        d0 = head(X).numpy()
    p0 = R.decide(ref_prob[va_idx], d0)
    assert (p0 == rp).all() and np.abs(d0).max() == 0.0
    ap = src == "aptos"
    tr = train_idx(plan, ref_prob)
    ref_acc = accuracy(y[ap], rp[ap])
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "reference": {"path": str(M.REF_CKPT.relative_to(resolve("."))), "sha256": M.REF_SHA, "frozen": True},
           "reference_scores": {"dosya": "outputs/ref_corr_pilot/referans_skorlari.csv", "sha256": sha256_file(SCORES),
                                "dogrulama_birebir": inf},
           "zero_correction_check": {"dogrulama_n": len(rp), "referansla_ayni": int((p0 == rp).sum()), "max_abs_delta": 0.0},
           "head_same_as": "outputs/ref_corr_pilot/PREREGISTRATION.json (771→64→3, son katman sıfır, 49.603 parametre)",
           "training": {"goruntuler": "YALNIZCA APTOS eğitim; gerçek evre 2–4 VE referans 2–4 dedi",
                        "sayim": pd.Series(plan.label.to_numpy()[tr]).value_counts().sort_index().to_dict(),
                        "kayip": "ağırlıksız çapraz entropi", "optimizer": f"AdamW lr {R.LR} wd {R.WD}", "batch": R.BATCH,
                        "epochs": R.EPOCHS, "seed": 42,
                        "risk": "referans bu görüntülerle eğitildi; skorları iyimser, başlık sınırlı ya da yanıltıcı sinyal görebilir"},
           "decision": "referans 0/1 aynen; referans 2–4 → argmax(log p_ref(2..4) + δ)",
           "selection_on_aptos_val": "önceki pilotla aynı: uygun = evre 2 ≥ 76/91 (dönem 1–30); amaç evre 3 + evre 4 doğru en "
                                     "yüksek; eşitlikte evre 2, sonra erken dönem",
           "reference_aptos_val": {**{k: v for k, v in R.grade_stats(y[ap], rp[ap]).items() if k != "cm"}, "dogruluk": ref_acc},
           "acceptance_seed42": {"H1": "evre 3 ≥ 13/17", "H2": "evre 4 ≥ 15/27", "H3": "evre 2 ≥ 76/91",
                                 "H4": f"genel doğruluk (APTOS doğrulama, 352) ≥ referans {ref_acc:.4f}", "hepsi_gerekli": True,
                                 "not": "seçim ve kabul aynı kümede: pilot bulgusu; sonra durulur"},
           "closed": "940 APTOS testi, region_pilot kilitli testi, DeepDRiD"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("zero_correction_check", "training", "acceptance_seed42")}, ensure_ascii=False, indent=1))


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    R.check_ref()
    assert sha256_file(SCORES) == reg["reference_scores"]["sha256"]
    rd = OUT / "runs" / f"s{a.seed}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    plan, va, y, src, w, rp, base = RP.val_context()
    ref_prob = R.load_scores()
    z = np.load(RP.EMB / "embeddings.npz", allow_pickle=True)
    lab = plan.label.to_numpy()
    tr = train_idx(plan, ref_prob)
    va_idx = np.where(plan.rol.to_numpy() == "dogrulama")[0]
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    head = R.make_head()
    opt = torch.optim.AdamW(head.parameters(), lr=R.LR, weight_decay=R.WD)
    Xv, _ = R.feats_tensor(z, ref_prob, 0, va_idx, "cpu")
    ap = src == "aptos"
    hist, best, deltas = [], None, {}

    def evaluate():
        head.eval()
        with torch.no_grad():
            d = head(Xv).numpy()
        p = R.decide(ref_prob[va_idx], d)
        return d, p
    d, p = evaluate()
    assert (p == rp).all()
    hist.append({"epoch": 0, "aptos": R.grade_stats(y[ap], p[ap]), "dogruluk": accuracy(y[ap], p[ap]),
                 "flips_aptos": R.flips(y[ap], rp[ap], p[ap])})
    for ep in range(1, R.EPOCHS + 1):
        head.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for b in range(0, len(perm), R.BATCH):
            idx = perm[b:b + R.BATCH]
            flip = rng.integers(0, 2, len(idx))
            X, lp = R.feats_tensor(z, ref_prob, flip, idx, "cpu")
            loss = F.cross_entropy(lp + head(X), torch.tensor(lab[idx] - 2))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
        d, p = evaluate()
        ra = R.grade_stats(y[ap], p[ap])
        ok = ra["e2_dogru"] >= ACC["e2"]
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "uygun": bool(ok), "aptos": ra, "dogruluk": accuracy(y[ap], p[ap]),
                     "flips_aptos": R.flips(y[ap], rp[ap], p[ap]), "eyepacs": R.grade_stats(y[~ap], p[~ap]),
                     "flips_eyepacs": R.flips(y[~ap], rp[~ap], p[~ap])})
        deltas[ep] = d
        key = (ra["e3_dogru"] + ra["e4_dogru"], ra["e2_dogru"], -ep)
        if ok and (best is None or key > best[0]):
            best = (key, ep)
            torch.save({"head": head.state_dict(), "epoch": ep, "seed": a.seed}, rd / "best.pt")
        fl = hist[-1]["flips_aptos"]
        print(f"[s{a.seed}] ep {ep} kayıp {tl / len(tr):.4f} e2 {ra['e2_dogru']} e3 {ra['e3_dogru']} e4 {ra['e4_dogru']} "
              f"acc {hist[-1]['dogruluk']:.4f} | bozulan e2 {fl['bozulan_dogru_evre2']} düzelen e3-4 {fl['duzelen_evre3_4_hatasi']}",
              flush=True)
    R.check_ref()
    np.savez(rd / "val_delta_all_epochs.npz", **{f"ep{k}": v for k, v in deltas.items()}, image=va.image.to_numpy())
    json.dump(hist, open(rd / "history.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    save_json({"seed": a.seed, "best_epoch": None if best is None else best[1], "n_train": int(len(tr)),
               "feasible_epochs": [h["epoch"] for h in hist[1:] if h["uygun"]],
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")


def cmd_report(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    rd = OUT / "runs" / f"s{a.seed}"
    d = json.load(open(rd / "DONE.json", encoding="utf-8"))
    hist = json.load(open(rd / "history.json", encoding="utf-8"))
    ref_acc = hist[0]["dogruluk"]
    out = {"best_epoch": d["best_epoch"], "feasible_epochs": d["feasible_epochs"],
           "referans": {**{k: v for k, v in hist[0]["aptos"].items() if k != "cm"}, "dogruluk": ref_acc}}
    passed = False
    if d["best_epoch"] is not None:
        h = hist[d["best_epoch"]]
        ra = h["aptos"]
        out.update({"secilen": {**{k: v for k, v in ra.items() if k != "cm"}, "dogruluk": h["dogruluk"]},
                    "flips_aptos": h["flips_aptos"], "flips_eyepacs_bilgi": h["flips_eyepacs"],
                    "H1_e3": [ra["e3_dogru"], ra["e3_dogru"] >= ACC["e3"]], "H2_e4": [ra["e4_dogru"], ra["e4_dogru"] >= ACC["e4"]],
                    "H3_e2": [ra["e2_dogru"], ra["e2_dogru"] >= ACC["e2"]],
                    "H4_dogruluk": [h["dogruluk"], h["dogruluk"] >= ref_acc]})
        passed = all(out[k][1] for k in ("H1_e3", "H2_e4", "H3_e2", "H4_dogruluk"))
    out["karar"] = "PİLOT HEDEFLERİ SAĞLANDI (pilot bulgusu)" if passed else "PİLOT HEDEFLERİ SAĞLANMADI"
    out["sonraki"] = "yeni koşu başlatılmadan durulur"
    out["decided_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(out, OUT / f"PILOT_DECISION_s{a.seed}.json")
    rows = [{"ep": h["epoch"], "e2": h["aptos"]["e2_dogru"], "e3": h["aptos"]["e3_dogru"], "e4": h["aptos"]["e4_dogru"],
             "p3": round(h["aptos"]["e3_precision"], 3), "p4": round(h["aptos"]["e4_precision"], 3),
             "acc": round(h["dogruluk"], 4), **h["flips_aptos"]} for h in hist]
    pd.DataFrame(rows).to_csv(OUT / f"donem_tani_s{a.seed}.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd", choices=["register", "train", "report"])
    ap_.add_argument("--seed", type=int, default=42)
    a = ap_.parse_args()
    {"register": cmd_register, "train": cmd_train, "report": cmd_report}[a.cmd](a)
