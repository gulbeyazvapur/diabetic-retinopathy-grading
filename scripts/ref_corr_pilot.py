"""Referans + evre 2/3/4 skor düzeltme başlığı pilotu (tohum 42).

Referans DONDURULMUŞ: yalnızca çıkarım (skorlar), ağırlık SHA'sı her adımda doğrulanır.
Karar: referans 0/1 → aynen. Referans 2/3/4 → argmax_k∈{2,3,4} [log p_ref(k) + δ_k(x)].
δ: küçük MLP, son katman SIFIR başlatılır (eğitimden önce δ ≡ 0 → referans birebir).
Girdi: [donmuş tam görüntü gömmesi (384), karo gömmelerinin ortalaması (384), log p_ref(2..4) (3)].
Kayıp: ağırlıksız çapraz entropi. Eğitim görüntüleri: veri_plani eğitim satırlarında referansın 2–4 dediği VE gerçek
evresi 2–4 olanlar. Seçim/kabul: APTOS doğrulama. 940 APTOS testi, kilitli test, DeepDRiD açılmaz.

  infer | register | train --seed 42 | report --seed 42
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
import course_mix as M  # noqa: E402
import course_rfg as C  # noqa: E402
import region_pilot as RP  # noqa: E402

OUT = resolve("outputs/ref_corr_pilot")
CACHES = [Path("C:/dr_data/processed/course_res512/392"), Path("C:/dr_data/processed/ref_512_layer/392")]
EPOCHS, BATCH, LR, WD, HID = 30, 64, 1e-3, 1e-2, 64
ACC = {"e2": 76, "e3": 12, "e4": 14}
P = [f"prob_{k}" for k in range(5)]


def check_ref():
    assert sha256_file(M.REF_CKPT) == M.REF_SHA, "referans ağırlıkları değişmiş"


# ---------------------------------------------------------------- referans skorları (yalnız çıkarım)
def cmd_infer(a):
    import torch
    from drgrade.evaluate import _predict_df
    check_ref()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(RP.OUT / "veri_plani.csv")
    lock = pd.read_csv(RP.OUT / "kilitli_test.csv")
    assert not set(plan.image) & set(lock.image)
    cp = []
    for i in plan.image:
        c = [d / f"{i}.png" for d in CACHES if (d / f"{i}.png").exists()]
        assert c, i
        cp.append(str(c[0]))
    df = plan.assign(cached_path=cp)
    C.patch_norm()
    dev = torch.device("cuda")
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(M.REF_CKPT, map_location="cpu", weights_only=False)["model"], strict=True)
    import course_res512 as X
    cfg = X.cfg_for(392, 42, workers=4)
    o = _predict_df(m.to(dev).eval(), df, "softmax", cfg, dev, True).set_index("image").loc[plan.image].reset_index()
    o.to_csv(OUT / "referans_skorlari.csv", index=False)
    check_ref()
    # doğrulama: kayıtlı referans tahminleriyle birebir mi?
    rp_saved_arg, d = RP.ref_val_preds()
    va = plan[plan.rol == "dogrulama"]
    new = o.set_index("image").loc[va.image]
    old = d.loc[va.image]
    arg_same = int((new[P].to_numpy().argmax(1) == old[P].to_numpy().argmax(1)).sum())
    maxdiff = float(np.abs(new[P].to_numpy() - old[P].to_numpy()).max())
    rep = {"n": len(o), "dogrulama_n": len(va), "argmax_ayni": arg_same, "max_olasilik_farki": maxdiff,
           "onbellek": "course_res512/392 ve ref_512_layer/392 (ikisi de orijinalden tek adım 392)"}
    save_json(rep, OUT / "infer_report.json")
    print(rep)


def load_scores():
    o = pd.read_csv(OUT / "referans_skorlari.csv")
    plan = pd.read_csv(RP.OUT / "veri_plani.csv")
    assert (o.image == plan.image).all()
    return o[P].to_numpy()


# ---------------------------------------------------------------- karar
def decide(ref_prob, delta):
    """ref_prob (N,5), delta (N,3) → 5 sınıflı karar."""
    out = ref_prob.argmax(1)
    m = out >= 2
    s = np.log(np.clip(ref_prob[:, 2:], 1e-12, 1)) + delta
    out[m] = s[m].argmax(1) + 2
    return out


def grade_stats(y, p):
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, p), 1)
    r = {"cm": cm.tolist()}
    for g in (2, 3, 4):
        r[f"e{g}_dogru"], r[f"e{g}_toplam"] = int(cm[g, g]), int(cm[g].sum())
        r[f"e{g}_recall"] = float(cm[g, g] / cm[g].sum()) if cm[g].sum() else float("nan")
        r[f"e{g}_tahmin"] = int(cm[:, g].sum())
        r[f"e{g}_precision"] = float(cm[g, g] / cm[:, g].sum()) if cm[:, g].sum() else float("nan")
    for a_, b_ in ((3, 2), (4, 2), (4, 3), (2, 3), (2, 4), (3, 4)):
        r[f"{a_}to{b_}"] = int(cm[a_, b_])
    r["e0_dogru"], r["e1_dogru"] = int(cm[0, 0]), int(cm[1, 1])
    return r


def flips(y, ref, new):
    """Referansa göre değişimler (yalnız referansın 2–4 dediği görüntülerde değişebilir)."""
    ch = ref != new
    return {"degisen_tahmin": int(ch.sum()),
            "bozulan_dogru_evre2": int(((y == 2) & (ref == 2) & (new != 2)).sum()),
            "duzelen_evre3_4_hatasi": int((np.isin(y, [3, 4]) & (ref != y) & (new == y)).sum()),
            "duzelen_evre3": int(((y == 3) & (ref != 3) & (new == 3)).sum()),
            "duzelen_evre4": int(((y == 4) & (ref != 4) & (new == 4)).sum()),
            "bozulan_dogru_evre3_4": int((np.isin(y, [3, 4]) & (ref == y) & (new != y)).sum()),
            "duzelen_evre2_hatasi": int(((y == 2) & (ref != 2) & (new == 2)).sum()),
            "gercek0_1_degisen": int((np.isin(y, [0, 1]) & ch).sum())}


def make_head():
    import torch
    from torch import nn
    h = nn.Sequential(nn.Linear(384 + 384 + 3, HID), nn.ReLU(), nn.Linear(HID, 3))
    nn.init.zeros_(h[2].weight)
    nn.init.zeros_(h[2].bias)
    return h


def feats_tensor(z, ref_prob, flip, idx, dev):
    import torch
    f = torch.tensor(z["full"][idx, flip], dtype=torch.float32, device=dev)
    nt = z["ntile"][idx]
    t = z["tiles"][idx, :, flip] if np.ndim(flip) == 0 else z["tiles"][idx, :, :][np.arange(len(idx)), :, flip]
    tm = np.stack([t[i, :nt[i]].astype(np.float32).mean(0) for i in range(len(idx))])
    lp = np.log(np.clip(ref_prob[idx, 2:], 1e-12, 1))
    return torch.cat([f, torch.tensor(tm, device=dev), torch.tensor(lp, dtype=torch.float32, device=dev)], 1), \
        torch.tensor(lp, dtype=torch.float32, device=dev)


def cmd_register(a):
    import torch
    assert not (OUT / "PREREGISTRATION.json").exists()
    check_ref()
    inf = json.load(open(OUT / "infer_report.json", encoding="utf-8"))
    assert inf["argmax_ayni"] == inf["dogrulama_n"], "yeniden hesaplanan referans kayıtlı tahminlerle aynı değil"
    plan, va, y, src, w, rp, base = RP.val_context()
    ref_prob = load_scores()
    z = np.load(RP.EMB / "embeddings.npz", allow_pickle=True)
    va_idx = np.where(plan.rol.to_numpy() == "dogrulama")[0]
    # sıfır düzeltme ile referansın birebir üretildiğini doğrula (başlığın gerçek çıktısıyla)
    torch.manual_seed(42)
    head = make_head().eval()
    X, _ = feats_tensor(z, ref_prob, 0, va_idx, "cpu")
    with torch.no_grad():
        d0 = head(X).numpy()
    p0 = decide(ref_prob[va_idx], d0)
    same = int((p0 == rp).sum())
    assert same == len(rp) and np.abs(d0).max() == 0.0
    lab = plan.label.to_numpy()
    ref_arg = ref_prob.argmax(1)
    tr = np.where((plan.rol.to_numpy() == "egitim") & (lab >= 2) & (ref_arg >= 2))[0]
    ap = src == "aptos"
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "reference": {"path": str(M.REF_CKPT.relative_to(resolve("."))), "sha256": M.REF_SHA, "frozen": True},
           "reference_scores": inf,
           "zero_correction_check": {"dogrulama_n": len(rp), "referansla_ayni": same, "max_abs_delta": float(np.abs(d0).max())},
           "head": {"girdi": "tam gömme 384 + karo ortalaması 384 + log p_ref(2..4) 3", "gizli": HID,
                    "son_katman": "sıfır başlatma", "parametre": int(sum(p.numel() for p in head.parameters()))},
           "decision": "referans 0/1 aynen; referans 2–4 → argmax(log p_ref(2..4) + δ)",
           "training": {"goruntuler": "eğitim satırları, gerçek evre 2–4 VE referans 2–4 dedi",
                        "sayim": {k: pd.Series(lab[tr][plan.kaynak.to_numpy()[tr] == k]).value_counts().sort_index().to_dict()
                                  for k in ("eyepacs", "aptos")},
                        "kayip": "ağırlıksız çapraz entropi", "optimizer": f"AdamW lr {LR} wd {WD}", "batch": BATCH,
                        "epochs": EPOCHS, "seed": 42,
                        "not": "APTOS eğitim görüntülerinde referans bu görüntülerle eğitildiği için skorları iyimser"},
           "selection_on_aptos_val": {"uygun": "evre 2 ≥ 76/91 (dönem 1–30; dönem 0 = referans, yalnız doğrulama)",
                                      "amac": "evre 3 + evre 4 doğru en yüksek; eşitlikte evre 2 doğru, sonra erken dönem"},
           "reference_aptos_val": grade_stats(y[ap], rp[ap]),
           "acceptance_seed42": {"K1": "evre 2 ≥ 76/91", "K2": "evre 3 ≥ 12/17", "K3": "evre 4 ≥ 14/27", "hepsi_gerekli": True,
                                 "not": "seçim ve kabul aynı kümede: pilot bulgusu; tohum 42'den sonra durulur"},
           "closed": "940 APTOS testi, region_pilot kilitli testi, DeepDRiD"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("zero_correction_check", "head", "training", "acceptance_seed42")},
                     ensure_ascii=False, indent=1))


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    check_ref()
    rd = OUT / "runs" / f"s{a.seed}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    plan, va, y, src, w, rp, base = RP.val_context()
    ref_prob = load_scores()
    z = np.load(RP.EMB / "embeddings.npz", allow_pickle=True)
    lab = plan.label.to_numpy()
    tr = np.where((plan.rol.to_numpy() == "egitim") & (lab >= 2) & (ref_prob.argmax(1) >= 2))[0]
    va_idx = np.where(plan.rol.to_numpy() == "dogrulama")[0]
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    head = make_head()
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    Xv, _ = feats_tensor(z, ref_prob, 0, va_idx, "cpu")
    ap = src == "aptos"
    hist, best, deltas = [], None, {}

    def evaluate(ep):
        head.eval()
        with torch.no_grad():
            d = head(Xv).numpy()
        p = decide(ref_prob[va_idx], d)
        return d, p, grade_stats(y[ap], p[ap]), grade_stats(y[~ap], p[~ap])
    d, p, ra, re_ = evaluate(0)
    assert (p == rp).all()
    hist.append({"epoch": 0, "aptos": ra, "eyepacs": re_, "flips_aptos": flips(y[ap], rp[ap], p[ap])})
    for ep in range(1, EPOCHS + 1):
        head.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            flip = rng.integers(0, 2, len(idx))
            X, lp = feats_tensor(z, ref_prob, flip, idx, "cpu")
            logits = lp + head(X)
            loss = F.cross_entropy(logits, torch.tensor(lab[idx] - 2))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
        d, p, ra, re_ = evaluate(ep)
        ok = ra["e2_dogru"] >= ACC["e2"]
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "uygun": bool(ok), "aptos": ra, "eyepacs": re_,
                     "flips_aptos": flips(y[ap], rp[ap], p[ap]), "flips_eyepacs": flips(y[~ap], rp[~ap], p[~ap])})
        deltas[ep] = d
        key = (ra["e3_dogru"] + ra["e4_dogru"], ra["e2_dogru"], -ep)
        if ok and (best is None or key > best[0]):
            best = (key, ep)
            torch.save({"head": head.state_dict(), "epoch": ep, "seed": a.seed}, rd / "best.pt")
        fl = hist[-1]["flips_aptos"]
        print(f"[s{a.seed}] ep {ep} kayıp {tl / len(tr):.4f} APTOS e2 {ra['e2_dogru']} e3 {ra['e3_dogru']} e4 {ra['e4_dogru']} "
              f"| bozulan e2 {fl['bozulan_dogru_evre2']} düzelen e3-4 {fl['duzelen_evre3_4_hatasi']} uygun {ok}", flush=True)
    check_ref()
    np.savez(rd / "val_delta_all_epochs.npz", **{f"ep{k}": v for k, v in deltas.items()}, image=va.image.to_numpy())
    json.dump(hist, open(rd / "history.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    save_json({"seed": a.seed, "best_epoch": None if best is None else best[1],
               "feasible_epochs": [h["epoch"] for h in hist[1:] if h["uygun"]], "n_train": int(len(tr)),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")


def cmd_report(a):
    rd = OUT / "runs" / f"s{a.seed}"
    d = json.load(open(rd / "DONE.json", encoding="utf-8"))
    hist = json.load(open(rd / "history.json", encoding="utf-8"))
    plan, va, y, src, w, rp, base = RP.val_context()
    ap = src == "aptos"
    unreach = {s: {g: int(((y == g) & mk & (rp <= 1)).sum()) for g in (3, 4)} for s, mk in (("aptos", ap), ("eyepacs", ~ap))}
    out = {"best_epoch": d["best_epoch"], "feasible_epochs": d["feasible_epochs"], "erisilemeyen_gercek_3_4": unreach,
           "referans_aptos": {k: v for k, v in hist[0]["aptos"].items() if k != "cm"}}
    if d["best_epoch"] is not None:
        h = hist[d["best_epoch"]]
        ra = h["aptos"]
        out.update({"secilen_aptos": {k: v for k, v in ra.items() if k != "cm"}, "flips_aptos": h["flips_aptos"],
                    "secilen_eyepacs_bilgi": {k: v for k, v in h["eyepacs"].items() if k != "cm"},
                    "flips_eyepacs_bilgi": h["flips_eyepacs"],
                    "K1_e2": [ra["e2_dogru"], ra["e2_dogru"] >= ACC["e2"]], "K2_e3": [ra["e3_dogru"], ra["e3_dogru"] >= ACC["e3"]],
                    "K3_e4": [ra["e4_dogru"], ra["e4_dogru"] >= ACC["e4"]]})
        passed = all(out[k][1] for k in ("K1_e2", "K2_e3", "K3_e4"))
    else:
        passed = False
    out["karar"] = "PİLOT GEÇTİ (pilot bulgusu; seçim ve kabul aynı kümede)" if passed else "PİLOT GEÇMEDİ"
    out["sonraki"] = "tohum 42'den sonra durulur"
    out["decided_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(out, OUT / f"PILOT_DECISION_s{a.seed}.json")
    rows = [{"ep": h["epoch"], "e2": h["aptos"]["e2_dogru"], "e3": h["aptos"]["e3_dogru"], "e4": h["aptos"]["e4_dogru"],
             "p2": round(h["aptos"]["e2_precision"], 3), "p3": round(h["aptos"]["e3_precision"], 3),
             "p4": round(h["aptos"]["e4_precision"], 3), **h["flips_aptos"]} for h in hist]
    pd.DataFrame(rows).to_csv(OUT / f"donem_tani_s{a.seed}.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd", choices=["infer", "register", "train", "report"])
    ap_.add_argument("--seed", type=int, default=42)
    a = ap_.parse_args()
    {"infer": cmd_infer, "register": cmd_register, "train": cmd_train, "report": cmd_report}[a.cmd](a)
