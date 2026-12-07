"""İki kaynaklı devam eğitimi: kontrol (yalnız APTOS) ve aday (APTOS + EyePACS), tohum 42/43/44.

Başlangıç: mevcut APTOS ince ayarlı referans (outputs/course_aptos_ft/.../best.pt) — "eğitime devam". Referans dosyaları
yalnızca okunur. İki koşulda AYNI: adım bütçesi, 392 px, normalizasyon 0,5, Focal γ=2 (sınıf ağırlıksız, referansla aynı),
AdamW (omurga 1e-5, başlık 1e-4, wd 1e-2), ısınma, batch 16, hflip+15°, AMP, en yüksek skor kuralı, değerlendirme takvimi.
Tek fark: batch kaynağı. Kontrol: 16 APTOS. Aday: 8 APTOS + 8 EyePACS (her kaynak kendi içinde tohumlu karıştırma, iadesiz;
kaynak tükenince yeniden karıştırılır). EyePACS sınıf oranları havuzdaki doğal oranlar.
Seçim: her değerlendirmede evre başına iki kaynağın recall ortalaması → beş evre içinde en düşük değer (en büyüğü seçilir).
940 görüntülük APTOS testi okunmaz.

  register | cache | train --cond {kontrol,aday} --seed N | decide
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_aptos_ft as F  # noqa: E402
import course_res384 as R  # noqa: E402
import course_rfg as C  # noqa: E402
import course_rfg_lr as L  # noqa: E402

OUT = resolve("outputs/course_mix")
REF_DIR = F.OUT
REF_CKPT = REF_DIR / "runs/aptosft_s42/runs/R-FL/best.pt"
REF_SHA = "bf4829fac23a61a6a85db8d781bf75ab12f454fd393b381d44ddcca9434fc8c2"
EY_DIR = resolve("outputs/eyepacs_new_split")
EY_CACHE = Path("C:/dr_data/processed/eyepacs_new_split")
SEEDS = (42, 43, 44)
STEPS_PER_ROUND = 67          # = ceil(1058/16): referans eğitimin bir APTOS epoch'u
ROUNDS = 10                   # bütçe 670 optimizer adımı, her 67 adımda değerlendirme
WARMUP = 67
BATCH = 16
P = [f"prob_{k}" for k in range(5)]
# Koruma sınırları (KABUL.md §3; referans tohum koşularından, kaynak başına ayrı)
GUARD = {"aptos": {0: 2, 2: 5}, "eyepacs": {0: 6, 2: 4}}
PREC_MARGIN = 0.10


def frames():
    sp = pd.read_csv(REF_DIR / "aptos_split.csv")
    a_tr = sp[sp.split == "train"].reset_index(drop=True)
    a_va = sp[sp.split == "val"].reset_index(drop=True)
    ey = pd.read_csv(EY_DIR / "final_split.csv")
    ey["cached_path"] = [str(EY_CACHE / "392" / f"{i}.png") for i in ey.image]
    e_tr = ey[ey.split == "train_pool"].reset_index(drop=True)
    e_va = ey[ey.split == "val_new"].reset_index(drop=True)
    return a_tr, a_va, e_tr, e_va


def per_source(y, p):
    from drgrade.metrics import confusion
    cm = confusion(y, p)
    rec = [cm[g, g] / cm[g].sum() for g in range(5)]
    prec = [cm[g, g] / cm[:, g].sum() if cm[:, g].sum() else 0.0 for g in range(5)]
    return cm, rec, prec


def score(ya, pa, ye, pe):
    _, ra, _ = per_source(ya, pa)
    _, re_, _ = per_source(ye, pe)
    m = [(ra[g] + re_[g]) / 2 for g in range(5)]
    return min(m), m


def ref_runs():
    """Referans tarifin dört koşusu (42, 42 tekrarı, 43, 44): doğrulama tahminleri diskte."""
    a_dir = resolve("outputs/course_aptos_ft_seeds/predictions")
    out = {}
    for k, fa, fe in (("42_referans", "val_42.csv", "val_new_predictions_seed_42_referans.csv"),
                      ("42_tekrar", "val_42_tekrar.csv", "val_new_predictions_seed_42_tekrarı.csv"),
                      ("43", "val_43.csv", "val_new_predictions_seed_43.csv"),
                      ("44", "val_44.csv", "val_new_predictions_seed_44.csv")):
        oa, oe = pd.read_csv(a_dir / fa), pd.read_csv(EY_DIR / fe)
        out[k] = (oa.y_true.to_numpy(), oa[P].to_numpy().argmax(1), oe.y_true.to_numpy(), oe[P].to_numpy().argmax(1))
    return out


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(REF_CKPT) == REF_SHA
    rr = ref_runs()
    sc = {}
    for k, (ya, pa, ye, pe) in rr.items():
        s, m = score(ya, pa, ye, pe)
        _, ra, pra = per_source(ya, pa)
        cme, rec_e, pre = per_source(ye, pe)
        cma, _, _ = per_source(ya, pa)
        sc[k] = {"min_mean_recall": s, "mean_recall_by_grade": m, "aptos_correct": [int(cma[g, g]) for g in range(5)],
                 "eyepacs_correct": [int(cme[g, g]) for g in range(5)], "aptos_precision": pra, "eyepacs_precision": pre}
    v = np.array([sc[k]["min_mean_recall"] for k in sc])
    thr = float(v.mean() + 2 * v.std(ddof=1))
    ref = sc["42_referans"]
    a_tr, a_va, e_tr, e_va = frames()
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "start_from": {"checkpoint": str(REF_CKPT), "sha256": REF_SHA, "note": "mevcut APTOS ince ayarlı referans; eğitime devam"},
           "conditions": {"kontrol": "her batch 16 APTOS eğitim görüntüsü",
                          "aday": "her batch 8 APTOS + 8 EyePACS eğitim havuzu görüntüsü (sabit oran %50/%50); her kaynak kendi içinde "
                                  "tohumlu iadesiz karıştırma, tükenince yeniden karıştırma; EyePACS sınıf oranları doğal (ağırlık yok)"},
           "same_in_both": {"steps": STEPS_PER_ROUND * ROUNDS, "eval_every_steps": STEPS_PER_ROUND, "warmup_steps": WARMUP,
                            "batch": BATCH, "img_size": C.SIZE, "normalization": "0,5/0,5", "loss": "Focal γ=2, sınıf ağırlığı yok (referansla aynı)",
                            "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; ısınmadan sonra sabit lr; plato ve erken durdurma yok (eşit bütçe)",
                            "augment": "hflip + 15° döndürme", "amp": True, "decision_rule": "en yüksek skorlu evre"},
           "data": {"aptos_train": len(a_tr), "aptos_val": len(a_va), "eyepacs_train_pool": len(e_tr), "eyepacs_val": len(e_va),
                    "eyepacs_train_by_grade": e_tr.label.value_counts().sort_index().to_dict(),
                    "aptos_val_sha256": R.sha_df(a_va[["image", "label"]].sort_values("image")),
                    "eyepacs_val_sha256": R.sha_df(e_va[["image", "label"]].sort_values("image")),
                    "eyepacs_train_sha256": R.sha_df(e_tr[["image", "label"]].sort_values("image"))},
           "selection": "her 67 adımda; evre başına (APTOS recall + EyePACS recall)/2; beş evrenin en düşüğü en büyük olan değerlendirme; "
                        "eşitlikte ortalama recall, sonra erken adım. Adım 0 (referans) yalnızca raporlanır.",
           "reference_runs_score": sc, "threshold": {"formula": "dört referans koşusunun ortalaması + 2 std", "value": thr,
                                                    "mean": float(v.mean()), "std": float(v.std(ddof=1))},
           "acceptance_all_required": [
               f"aday 3 tohum ortalama ölçüt ≥ {thr:.4f}",
               "tutarlılık: her tohumda aday ölçütü > aynı tohumun kontrol ölçütü VE > referans (42) ölçütü "
               f"({ref['min_mean_recall']:.4f})",
               f"evre 0/2 koruma, kaynak başına ayrı, 3 tohum ortalaması: APTOS evre0 ≥ {ref['aptos_correct'][0] - GUARD['aptos'][0]}/183, "
               f"evre2 ≥ {ref['aptos_correct'][2] - GUARD['aptos'][2]}/91; EyePACS evre0 ≥ {ref['eyepacs_correct'][0] - GUARD['eyepacs'][0]}/138, "
               f"evre2 ≥ {ref['eyepacs_correct'][2] - GUARD['eyepacs'][2]}/96",
               f"precision: her evre, her kaynak, 3 tohum ortalaması ≥ referans − {PREC_MARGIN}"],
           "otherwise": "mevcut referans model korunur",
           "test": "açılmış 940 APTOS testi seçimde kullanılmaz; DeepDRiD indirilmez"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("threshold", "acceptance_all_required")}, ensure_ascii=False, indent=1))
    for k, s in sc.items():
        print(k, round(s["min_mean_recall"], 4), [round(x, 3) for x in s["mean_recall_by_grade"]])


def cmd_cache(a):
    _, _, e_tr, e_va = frames()
    R.CACHE, R.RES = EY_CACHE, [392]
    R.cache_both(pd.concat([e_tr, e_va]))
    import os
    miss = [p for p in pd.concat([e_tr, e_va]).cached_path if not os.path.exists(p)]
    print("eksik önbellek", len(miss))


class MixSampler:
    """Her batch: n_a APTOS + n_e EyePACS indeksi (birleşik veri çerçevesinde). Kaynak içi iadesiz tohumlu karıştırma."""

    def __init__(self, n_aptos, n_eye, per_a, per_e, steps, seed):
        self.na, self.ne, self.pa, self.pe, self.steps = n_aptos, n_eye, per_a, per_e, steps
        self.rng = np.random.default_rng(seed)

    def _stream(self, n, offset):
        while True:
            for i in self.rng.permutation(n):
                yield int(i) + offset

    def __iter__(self):
        sa = self._stream(self.na, 0)
        se = self._stream(self.ne, self.na) if self.pe else None
        for _ in range(self.steps):
            b = [next(sa) for _ in range(self.pa)]
            if se is not None:
                b += [next(se) for _ in range(self.pe)]
            yield b

    def __len__(self):
        return self.steps


def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader

    import drgrade.data as D
    from drgrade.evaluate import _predict_df
    from drgrade.losses import build_loss
    from drgrade.utils import set_seed
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(REF_CKPT) == REF_SHA
    cond, seed = a.cond, a.seed
    rd = OUT / "runs" / f"{cond}_s{seed}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    a_tr, a_va, e_tr, e_va = frames()
    assert R.sha_df(e_va[["image", "label"]].sort_values("image")) == reg["data"]["eyepacs_val_sha256"]
    assert R.sha_df(a_va[["image", "label"]].sort_values("image")) == reg["data"]["aptos_val_sha256"]
    C.patch_norm()
    set_seed(seed, True)
    cfg = load_config(C.CONFIG, [f"data.img_size={C.SIZE}", f"seed={seed}", "train.num_workers=4"])
    dev = torch.device("cuda")
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(REF_CKPT, map_location="cpu", weights_only=False)["model"], strict=True)
    m = m.to(dev)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD]
    crit = build_loss("focal", None, cfg["train"]).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    if cond == "kontrol":
        df, per_a, per_e = a_tr[["image", "label", "cached_path"]], BATCH, 0
    else:
        df = pd.concat([a_tr[["image", "label", "cached_path"]], e_tr[["image", "label", "cached_path"]]], ignore_index=True)
        per_a, per_e = BATCH // 2, BATCH // 2
    sampler = MixSampler(len(a_tr), len(e_tr), per_a, per_e, STEPS_PER_ROUND * ROUNDS, seed)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(D.FundusDataset(df, D.build_transform(True, cfg)), batch_sampler=sampler, num_workers=4,
                        pin_memory=True, worker_init_fn=D._seed_worker, generator=g)
    seen = {"aptos": 0, "eyepacs": 0}

    def evaluate(step):
        m.eval()
        oa = _predict_df(m, a_va, "softmax", cfg, dev, True).set_index("image").loc[a_va.image].reset_index()
        oe = _predict_df(m, e_va, "softmax", cfg, dev, True).set_index("image").loc[e_va.image].reset_index()
        m.train()
        pa, pe = oa[P].to_numpy().argmax(1), oe[P].to_numpy().argmax(1)
        s, mr = score(a_va.label.to_numpy(), pa, e_va.label.to_numpy(), pe)
        cma, ra, pra = per_source(a_va.label.to_numpy(), pa)
        cme, re_, pre = per_source(e_va.label.to_numpy(), pe)
        return {"step": step, "score": s, "mean_recall": mr, "macro_mean_recall": float(np.mean(mr)),
                "aptos_recall": ra, "eyepacs_recall": re_, "aptos_precision": pra, "eyepacs_precision": pre,
                "aptos_cm": cma.tolist(), "eyepacs_cm": cme.tolist(), **{f"seen_{k}": v for k, v in seen.items()}}, oa, oe
    hist = []
    h0, _, _ = evaluate(0)
    hist.append(h0)
    best = None
    m.train()
    step, run_loss, t0 = 0, 0.0, time.time()
    for x, y, idx in loader:
        if step < WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / WARMUP
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            logits = m(x)
        loss = crit(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        run_loss += loss.item()
        seen["aptos"] += int((idx < len(a_tr)).sum())
        seen["eyepacs"] += int((idx >= len(a_tr)).sum())
        step += 1
        if step % STEPS_PER_ROUND == 0:
            h, oa, oe = evaluate(step)
            h["train_loss"] = run_loss / STEPS_PER_ROUND
            run_loss = 0.0
            hist.append(h)
            key = (h["score"], h["macro_mean_recall"], -step)
            if best is None or key > best[0]:
                best = (key, step)
                torch.save({"model": m.state_dict(), "step": step, "cond": cond, "seed": seed}, rd / "best.pt")
                oa.to_csv(rd / "best_val_aptos.csv", index=False)
                oe.to_csv(rd / "best_val_eyepacs.csv", index=False)
            print(f"[{cond} s{seed}] adım {step} kayıp {h['train_loss']:.4f} ölçüt {h['score']:.3f} "
                  f"ort.recall {[round(v, 2) for v in h['mean_recall']]} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    save_json({"cond": cond, "seed": seed, "best_step": best[1], "best_score": best[0][0], "steps": step, "seen": seen,
               "sha256": sha256_file(rd / "best.pt"), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")


def cmd_decide(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(REF_CKPT) == REF_SHA
    ref = reg["reference_runs_score"]["42_referans"]
    rows, res = [], {}
    for cond in ("kontrol", "aday"):
        for s in SEEDS:
            rd = OUT / "runs" / f"{cond}_s{s}"
            done = json.load(open(rd / "DONE.json", encoding="utf-8"))
            h = [x for x in json.load(open(rd / "history.json", encoding="utf-8")) if x["step"] == done["best_step"]][0]
            res[(cond, s)] = h
            r = {"koşul": cond, "tohum": s, "seçilen adım": h["step"], "ölçüt": round(h["score"], 4)}
            for src, cmk in (("APTOS", "aptos_cm"), ("EyePACS", "eyepacs_cm")):
                cm = np.array(h[cmk])
                for g in range(5):
                    r[f"{src} e{g}"] = f"{cm[g, g]}/{cm[g].sum()}"
                    r[f"{src} e{g} prec"] = round(cm[g, g] / cm[:, g].sum(), 3) if cm[:, g].sum() else 0.0
            rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "results_by_run.csv", index=False)

    def mean_of(cond, key, g=None):
        return float(np.mean([res[(cond, s)][key] if g is None else res[(cond, s)][key][g] for s in SEEDS]))

    def mean_correct(cond, cmk, g):
        return float(np.mean([np.array(res[(cond, s)][cmk])[g, g] for s in SEEDS]))
    thr = reg["threshold"]["value"]
    c1 = mean_of("aday", "score") >= thr
    c2 = all(res[("aday", s)]["score"] > res[("kontrol", s)]["score"] and res[("aday", s)]["score"] > ref["min_mean_recall"] for s in SEEDS)
    guards = {"aptos_e0": mean_correct("aday", "aptos_cm", 0) >= ref["aptos_correct"][0] - GUARD["aptos"][0],
              "aptos_e2": mean_correct("aday", "aptos_cm", 2) >= ref["aptos_correct"][2] - GUARD["aptos"][2],
              "eyepacs_e0": mean_correct("aday", "eyepacs_cm", 0) >= ref["eyepacs_correct"][0] - GUARD["eyepacs"][0],
              "eyepacs_e2": mean_correct("aday", "eyepacs_cm", 2) >= ref["eyepacs_correct"][2] - GUARD["eyepacs"][2]}
    prec = {f"{src}_e{g}": mean_of("aday", f"{src}_precision", g) >= ref[f"{src}_precision"][g] - PREC_MARGIN
            for src in ("aptos", "eyepacs") for g in range(5)}
    ok = bool(c1 and c2 and all(guards.values()) and all(prec.values()))
    summ = {"threshold": thr, "aday_mean_score": mean_of("aday", "score"), "kontrol_mean_score": mean_of("kontrol", "score"),
            "scores": {f"{c}_s{s}": res[(c, s)]["score"] for c in ("kontrol", "aday") for s in SEEDS},
            "reference_score": ref["min_mean_recall"],
            "c1_threshold": c1, "c2_consistent_3_seeds": c2, "guards": guards, "precision": prec,
            "means": {c: {"aptos_correct": [mean_correct(c, "aptos_cm", g) for g in range(5)],
                          "eyepacs_correct": [mean_correct(c, "eyepacs_cm", g) for g in range(5)],
                          "aptos_precision": [mean_of(c, "aptos_precision", g) for g in range(5)],
                          "eyepacs_precision": [mean_of(c, "eyepacs_precision", g) for g in range(5)],
                          "mean_recall": [mean_of(c, "mean_recall", g) for g in range(5)]} for c in ("kontrol", "aday")},
            "reference": ref,
            "decision": "ADAY KABUL (aday olarak kaydedilir)" if ok else "MEVCUT REFERANS MODEL KORUNUR",
            "test_used": False, "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(summ, OUT / "DECISION.json")
    if ok:
        best_s = max(SEEDS, key=lambda s: res[("aday", s)]["score"])
        rd = OUT / "runs" / f"aday_s{best_s}"
        save_json({"candidate_runs": [str(OUT / "runs" / f"aday_s{s}" / "best.pt") for s in SEEDS],
                   "sha256": {s: sha256_file(OUT / "runs" / f"aday_s{s}" / "best.pt") for s in SEEDS},
                   "note": "aday; bağımsız testte henüz değerlendirilmedi"}, OUT / "CANDIDATE.json")
    pd.set_option("display.width", 300)
    print(tab.to_string(index=False))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("means", "reference")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "cache", "train", "decide"])
    ap.add_argument("--cond", choices=["kontrol", "aday"])
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"register": cmd_register, "cache": cmd_cache, "train": cmd_train, "decide": cmd_decide}[a.cmd](a)
