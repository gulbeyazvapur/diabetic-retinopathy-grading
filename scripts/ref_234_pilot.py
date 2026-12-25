"""Referans + evre 2/3/4 modülü pilotu (tohum 42).

Referans DONDURULMUŞ (kayıtlı doğrulama tahminleri; ağırlıklar okunmaz/yazılmaz).
Referans 0 ya da 1 dediyse tahmin aynen kalır. Referans 2, 3 ya da 4 dediyse modülün {2, 3, 4} arasındaki en yüksek
skorlu sınıfı kullanılır. Modül girdisi: bölge pilotunun donmuş gömmeleri (ince ayar öncesi RETFound-Green; tam görüntü
+ yüksek çözünürlüklü karolar), mimari: gated attention + MLP (bölge pilotundaki aday başlık, 3 çıktı).
Eğitim: outputs/region_pilot/veri_plani.csv içindeki eğitim görüntülerinden gerçek evresi 2–4 olanlar.
Seçim ve kabul: APTOS doğrulama (352). 940 APTOS testi, kilitli test ve DeepDRiD açılmaz.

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
import course_mix as M  # noqa: E402
import region_pilot as RP  # noqa: E402

OUT = resolve("outputs/ref_234_pilot")
EPOCHS, BATCH, LR, WD = 30, 64, 1e-3, 1e-2
REF_APTOS = {2: 81, 3: 11, 4: 13}   # referans, APTOS doğrulama, en yüksek skor kuralı
E2_MIN = 76


def context():
    plan, va, y, src, w, rp, base = RP.val_context()
    return plan, va, y, src, rp


def system_pred(rp, mod):
    """mod: 0/1/2 → evre 2/3/4. Referans 0/1 aynen."""
    out = rp.copy()
    m = rp >= 2
    out[m] = mod[m] + 2
    return out


def grade_stats(y, p):
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, p), 1)
    r = {"cm": cm.tolist()}
    for g in (2, 3, 4):
        r[f"e{g}_dogru"] = int(cm[g, g])
        r[f"e{g}_toplam"] = int(cm[g].sum())
        r[f"e{g}_recall"] = float(cm[g, g] / cm[g].sum()) if cm[g].sum() else float("nan")
        r[f"e{g}_tahmin"] = int(cm[:, g].sum())
        r[f"e{g}_precision"] = float(cm[g, g] / cm[:, g].sum()) if cm[:, g].sum() else float("nan")
    r.update({"3to2": int(cm[3, 2]), "4to2": int(cm[4, 2]), "4to3": int(cm[4, 3]), "2to3": int(cm[2, 3]),
              "2to4": int(cm[2, 4]), "3to4": int(cm[3, 4]), "e0_dogru": int(cm[0, 0]), "e1_dogru": int(cm[1, 1])})
    return r


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    plan, va, y, src, rp = context()
    ap = src == "aptos"
    base = grade_stats(y[ap], rp[ap])
    assert {g: base[f"e{g}_dogru"] for g in (2, 3, 4)} == REF_APTOS, base
    tr = plan[(plan.rol == "egitim") & (plan.label >= 2)]
    head = RP.make_head("aday")
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "reference": {"path": str(M.REF_CKPT.relative_to(resolve("."))), "sha256": M.REF_SHA, "frozen": True,
                         "val_predictions": "kayıtlı dosyalar"},
           "embeddings": {"kaynak": "outputs/region_pilot/embed_report.json", "sha256":
                          json.load(open(RP.OUT / "embed_report.json", encoding="utf-8"))["sha256"],
                          "omurga": "ince ayar öncesi RETFound-Green (donmuş)"},
           "module": {"mimari": "gated attention (tam görüntü + karolar) + MLP, çıktı {2,3,4}",
                      "egitilebilir_parametre": RP.n_params(head)},
           "training": {"veri": "veri_plani.csv eğitim satırlarından gerçek evresi 2–4 olanlar",
                        "sayim": {k: tr[tr.kaynak == k].label.value_counts().sort_index().to_dict() for k in ("eyepacs", "aptos")},
                        "kayip": "CE, sınıf ağırlığı = ters sıklık (ortalaması 1'e normalize)",
                        "optimizer": f"AdamW lr {LR} wd {WD}", "batch": BATCH, "epochs": EPOCHS, "seed": 42,
                        "augment": "önceden hesaplanmış yatay çevirme gömmesi"},
           "decision": "referans 0/1 → aynen; referans 2/3/4 → modül argmax (eşik yok)",
           "selection_on_aptos_val": {"uygun": f"evre 2 doğru ≥ {E2_MIN}/91",
                                      "amac": "evre 3 doğru + evre 4 doğru en yüksek; eşitlikte evre 2 doğru, sonra erken dönem",
                                      "uygun_donem_yoksa": "koşu başarısız"},
           "reference_aptos_val": base,
           "acceptance_seed42": {"K1": "evre 3 doğru > 11/17", "K2": "evre 4 doğru > 13/27", "K3": f"evre 2 doğru ≥ {E2_MIN}/91",
                                 "hepsi_gerekli": True,
                                 "not": "seçim ve kabul aynı APTOS doğrulamasında: pilot bulgusu; geçse de 43/44 öncesi durulur"},
           "reported_not_used": ["evre 2/3/4 recall ve precision", "3→2, 4→2, 4→3 (ve 2→3, 2→4, 3→4)",
                                 "modülün erişemediği gerçek evre 3–4 (referans 0/1 dedi)", "EyePACS doğrulama (bilgi)"],
           "closed": "940 APTOS testi, region_pilot kilitli testi, DeepDRiD"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("module", "training", "acceptance_seed42")}, ensure_ascii=False, indent=1))


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    rd = OUT / "runs" / f"s{a.seed}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    z = np.load(RP.EMB / "embeddings.npz", allow_pickle=True)
    assert sha256_file(RP.EMB / "embeddings.npz") == reg["embeddings"]["sha256"]
    plan, va, y, src, rp = context()
    assert (z["image"] == plan.image.to_numpy()).all()
    lab = plan.label.to_numpy()
    tr_idx = np.where((plan.rol.to_numpy() == "egitim") & (lab >= 2))[0]
    va_idx = np.where(plan.rol.to_numpy() == "dogrulama")[0]
    assert (plan.image.to_numpy()[va_idx] == va.image.to_numpy()).all()
    cnt = np.bincount(lab[tr_idx] - 2, minlength=3).astype(float)
    cw = (1 / cnt) / (1 / cnt).mean()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    FULLt = torch.tensor(z["full"], dtype=torch.float32, device=dev)
    TILEt = torch.tensor(z["tiles"], dtype=torch.float32, device=dev)
    NT = torch.tensor(z["ntile"].astype(np.int64), device=dev)
    Y = torch.tensor(np.clip(lab - 2, 0, 2), device=dev)
    W = torch.tensor(cw, dtype=torch.float32, device=dev)
    head = RP.make_head("aday").to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    ar = torch.arange(RP.MAXT, device=dev)
    ap = src == "aptos"
    hist, best, probs = [], None, {}
    for ep in range(1, EPOCHS + 1):
        head.train()
        tl = 0.0
        perm = rng.permutation(tr_idx)
        for b in range(0, len(perm), BATCH):
            idx = torch.tensor(perm[b:b + BATCH], device=dev)
            flip = torch.tensor(rng.integers(0, 2, len(idx)), device=dev)
            f = FULLt[idx, flip]
            t = TILEt[idx][torch.arange(len(idx), device=dev), :, flip]
            mask = ar.unsqueeze(0) < NT[idx].unsqueeze(1)
            logits, _ = head(f, t, mask)
            loss = F.cross_entropy(logits, Y[idx], weight=W)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            vi = torch.tensor(va_idx, device=dev)
            logits, _ = head(FULLt[vi, 0], TILEt[vi, :, 0], ar.unsqueeze(0) < NT[vi].unsqueeze(1))
            p3 = torch.softmax(logits, 1).cpu().numpy()
        sp = system_pred(rp, p3.argmax(1))
        ra = grade_stats(y[ap], sp[ap])
        re_ = grade_stats(y[~ap], sp[~ap])
        ok = ra["e2_dogru"] >= E2_MIN
        h = {"epoch": ep, "train_loss": tl / len(tr_idx), "uygun": bool(ok), "aptos": ra, "eyepacs": re_}
        hist.append(h)
        probs[ep] = p3
        key = (ra["e3_dogru"] + ra["e4_dogru"], ra["e2_dogru"], -ep)
        if ok and (best is None or key > best[0]):
            best = (key, ep)
            torch.save({"head": head.state_dict(), "epoch": ep, "seed": a.seed}, rd / "best.pt")
        print(f"[s{a.seed}] ep {ep} kayıp {h['train_loss']:.4f} APTOS e2 {ra['e2_dogru']}/91 e3 {ra['e3_dogru']}/17 "
              f"e4 {ra['e4_dogru']}/27 uygun {ok}", flush=True)
    np.savez(rd / "val_probs_all_epochs.npz", **{f"ep{k}": v for k, v in probs.items()}, image=va.image.to_numpy())
    json.dump(hist, open(rd / "history.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    save_json({"seed": a.seed, "best_epoch": None if best is None else best[1],
               "feasible_epochs": [h["epoch"] for h in hist if h["uygun"]], "class_weights": cw.tolist(),
               "train_counts_234": cnt.tolist(), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")


def cmd_report(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    rd = OUT / "runs" / f"s{a.seed}"
    d = json.load(open(rd / "DONE.json", encoding="utf-8"))
    plan, va, y, src, rp = context()
    ap = src == "aptos"
    rows = []
    preds = {"referans": rp}
    if d["best_epoch"] is not None:
        p3 = np.load(rd / "val_probs_all_epochs.npz", allow_pickle=True)[f"ep{d['best_epoch']}"]
        preds["referans + modül"] = system_pred(rp, p3.argmax(1))
    for name, p in preds.items():
        for s, mk in (("APTOS doğrulama", ap), ("EyePACS doğrulama (bilgi)", ~ap)):
            st = grade_stats(y[mk], p[mk])
            rows.append({"küme": s, "kural": name, **{k: v for k, v in st.items() if k != "cm"}})
    unreach = {s: {g: int(((y == g) & mk & (rp <= 1)).sum()) for g in (3, 4)} for s, mk in (("aptos", ap), ("eyepacs", ~ap))}
    out = {"best_epoch": d["best_epoch"], "feasible_epochs": d["feasible_epochs"], "erisilemeyen_gercek_3_4": unreach}
    if "referans + modül" in preds:
        st = grade_stats(y[ap], preds["referans + modül"][ap])
        out.update({"K1_e3": [st["e3_dogru"], st["e3_dogru"] > 11], "K2_e4": [st["e4_dogru"], st["e4_dogru"] > 13],
                    "K3_e2": [st["e2_dogru"], st["e2_dogru"] >= E2_MIN]})
        passed = st["e3_dogru"] > 11 and st["e4_dogru"] > 13 and st["e2_dogru"] >= E2_MIN
    else:
        passed = False
    out["karar"] = "PİLOT GEÇTİ (pilot bulgusu) — 43/44 öncesi durulur" if passed else "PİLOT GEÇMEDİ — durulur"
    out["decided_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(out, OUT / f"PILOT_DECISION_s{a.seed}.json")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"pilot_s{a.seed}_tablo.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(t.round(3).to_string(index=False))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd", choices=["register", "train", "report"])
    ap_.add_argument("--seed", type=int, default=42)
    a = ap_.parse_args()
    {"register": cmd_register, "train": cmd_train, "report": cmd_report}[a.cmd](a)
