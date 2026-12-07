"""Bölge pilotu: donmuş omurga + evre 0/1/≥2 modülü, referansın 0/1 kararları üzerinde basamaklı.

Plan: outputs/region_pilot/PLAN.md. Kilitli test (kilitli_test.csv) bu betikte OKUNMAZ.
Referans ağırlıkları dokunulmaz (referansın kayıtlı doğrulama tahminleri kullanılır). DeepDRiD / 940 APTOS testi açılmaz.

  register | embed | train --cond {kontrol,aday} --seed N | pilot
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.preprocess import crop_pad_resize
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import course_rfg as C  # noqa: E402

OUT = resolve("outputs/region_pilot")
EMB = Path("C:/dr_data/processed/region_pilot")
BACKBONE = resolve("outputs/course_rfg_lr/runs/rfglr_s42/runs/R-FL/best.pt")
BACKBONE_SHA = "6db1a159ccf8ef48aeb7fdde880c3eae42b2f8872e133acf489f8e9aa3104dea"
FULL, BIG, TILE, GRID, MASK_FRAC, MAXT = 392, 1568, 392, 4, 0.5, 16
PI_NAT5 = None  # register'da trainLabels.csv'den
E0_MARGIN, PREC_FLOOR, MIN_GAIN = 6 / 138, 0.30, 0.05
EPOCHS, BATCH, LR, WD = 30, 64, 1e-3, 1e-2
P = [f"prob_{k}" for k in range(5)]


# ---------------------------------------------------------------- modüller
def make_head(cond):
    import torch
    from torch import nn

    class Control(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(384, 509), nn.ReLU(), nn.Linear(509, 3))

        def forward(self, full, tiles=None, mask=None):
            return self.mlp(full), None

    class Candidate(nn.Module):
        """Gated attention MIL (Ilse ve ark. 2018) + tam görüntü gömmesiyle birleştirme."""

        def __init__(self):
            super().__init__()
            self.V, self.U, self.w = nn.Linear(384, 128), nn.Linear(384, 128), nn.Linear(128, 1)
            self.mlp = nn.Sequential(nn.Linear(768, 128), nn.ReLU(), nn.Linear(128, 3))

        def forward(self, full, tiles, mask):
            a = self.w(torch.tanh(self.V(tiles)) * torch.sigmoid(self.U(tiles))).squeeze(-1)
            a = torch.softmax(a.masked_fill(~mask, -1e4), 1)
            z = (a.unsqueeze(-1) * tiles).sum(1)
            return self.mlp(torch.cat([full, z], 1)), a
    return Control() if cond == "kontrol" else Candidate()


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


# ---------------------------------------------------------------- register
def cmd_register(a):
    assert not (OUT / "PREREGISTRATION.json").exists()
    s = json.load(open(OUT / "split_summary.json", encoding="utf-8"))
    assert sha256_file(OUT / "veri_plani.csv") == s["veri_plani_sha256"]
    assert sha256_file(OUT / "kilitli_test.csv") == s["kilitli_test"]["sha256"]
    assert sha256_file(BACKBONE) == BACKBONE_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    lab = pd.read_csv("C:/dr_data/raw/eyepacs/trainLabels.csv")
    nat5 = lab.level.value_counts(normalize=True).sort_index()
    pk, pa = make_head("kontrol"), make_head("aday")
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": "outputs/region_pilot/PLAN.md",
           "plan_sha256": sha256_file(OUT / "PLAN.md"), "veri_plani_sha256": s["veri_plani_sha256"],
           "kilitli_test_sha256": s["kilitli_test"]["sha256"], "kilitli_test": "bu pilotta okunmaz",
           "backbone": {"path": str(BACKBONE), "sha256": BACKBONE_SHA, "frozen": True},
           "reference": {"path": str(M.REF_CKPT), "sha256": M.REF_SHA, "frozen": True,
                         "val_predictions": "kayıtlı dosyalar (yeniden çıkarım yok)"},
           "trainable_params": {"kontrol": n_params(pk), "aday": n_params(pa),
                                "aday_dikkat": n_params(pa.V) + n_params(pa.U) + n_params(pa.w), "aday_mlp": n_params(pa.mlp)},
           "regions": {"fundus_cap": BIG, "karo": TILE, "izgara": f"{GRID}x{GRID}", "maske_esik": "gri > 10",
                       "min_fundus_orani": MASK_FRAC, "kaynak": "orijinal dosya, tam çözünürlük"},
           "training": {"loss": "CE", "optimizer": f"AdamW lr {LR} wd {WD}", "batch": BATCH, "epochs": EPOCHS,
                        "sampling": "doğal sıklık, sınıf ağırlığı yok", "augment": "yatay çevirme (önceden hesaplanmış gömme)"},
           "prior_correction": "logit + log(π_doğal3 / π_eğitim3); π_doğal3 = EyePACS trainLabels {0, 1, ≥2}",
           "pi_nat5": {int(k): float(v) for k, v in nat5.items()},
           "decision": "referans 2–4 → aynen; referans 0/1 → modül argmax: 0→0, 1→1, ≥2→referansın 0/1'i",
           "selection": {"kisitlar": [f"EyePACS doğrulama evre 1 precision (doğal ağırlıklı) ≥ {PREC_FLOOR}", "APTOS evre 0 ≥ 181/183",
                                      "APTOS evre 2 ≥ 76/91", "APTOS evre 1 precision ≥ 0,74",
                                      "EyePACS evre 0 doğru oranı ≥ referans oranı − 6/138"],
                         "amac": "EyePACS doğrulama evre 1 recall en yüksek; eşitlikte precision, sonra erken dönem",
                         "uygun_donem_yoksa": "koşu başarısız"},
           "pilot_seed42": {"P1": "adayın uygun dönemi var",
                            "P2": "aday EyePACS evre 1 doğru ≥ 76/563 (referans 47/563 + 0,05)",
                            "P3": f"aday − kontrol EyePACS evre 1 recall ≥ +{MIN_GAIN}; kontrolün uygun dönemi yoksa referansla "
                                  "karşılaştırılır ve bölge katkısı için doğrulayıcı sonuç ÇIKARILMAZ",
                            "P4": "P3 farkının hasta bazlı eşleştirilmiş bootstrap %95 GA alt sınırı > 0 (2.000, tohum 2026); "
                                  "seçim ve karşılaştırma aynı doğrulama kümesinde olduğundan PİLOT BULGUSU olarak raporlanır",
                            "gecerse": "tohum 43/44'e geçmeden önce sonuçlar paylaşılır"}}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps(reg["trainable_params"], indent=1))


# ---------------------------------------------------------------- embed
class RegionDS:
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        import torch
        r = self.df.iloc[i]
        img = cv2.imread(r["path"], cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(r["path"])
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = g > 10
        if m.sum() > 0.01 * g.size:
            ys, xs = np.where(m)
            d = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
        else:
            d = max(img.shape[:2])
        full = cv2.cvtColor(crop_pad_resize(img, FULL), cv2.COLOR_BGR2RGB)
        big = cv2.cvtColor(crop_pad_resize(img, BIG), cv2.COLOR_BGR2RGB)
        bm = cv2.cvtColor(big, cv2.COLOR_RGB2GRAY) > 10
        tiles, fr = [], []
        for rr in range(GRID):
            for cc in range(GRID):
                sl = (slice(rr * TILE, (rr + 1) * TILE), slice(cc * TILE, (cc + 1) * TILE))
                fr.append((bm[sl].mean(), sl))
                if bm[sl].mean() >= MASK_FRAC:
                    tiles.append(big[sl])
        fallback = 0
        if not tiles:  # değişiklik 1 (eğitimden önce): eşiği geçen karo yoksa fundus oranı en yüksek tek karo
            tiles, fallback = [big[max(fr, key=lambda x: x[0])[1]]], 1
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)  # noqa: E731
        return t(full), torch.stack([t(x) for x in tiles]), int(d < BIG) + 2 * fallback, i


def cmd_embed(a):
    import torch
    from torch.utils.data import DataLoader
    assert sha256_file(BACKBONE) == BACKBONE_SHA
    plan = pd.read_csv(OUT / "veri_plani.csv")
    lock = pd.read_csv(OUT / "kilitli_test.csv")
    assert not set(plan.image) & set(lock.image)
    EMB.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(BACKBONE, map_location="cpu", weights_only=False)["model"], strict=True)
    bb = m.backbone.to(dev).eval().half()
    n = len(plan)
    full = np.zeros((n, 2, 384), np.float16)
    tiles = np.zeros((n, MAXT, 2, 384), np.float16)
    ntile = np.zeros(n, np.int16)
    up = np.zeros(n, np.int8)
    fb = np.zeros(n, np.int8)
    dl =DataLoader(RegionDS(plan), batch_size=None, num_workers=6, prefetch_factor=4)
    t0 = time.time()

    def enc(x):
        x = (x.to(dev, non_blocking=True).half() / 255.0 - 0.5) / 0.5
        return torch.stack([bb(x), bb(torch.flip(x, dims=[3]))], 1).float().cpu().numpy()
    with torch.no_grad():
        for k, (f, ts, u, i) in enumerate(dl):
            e = enc(torch.cat([f.unsqueeze(0), ts], 0))
            full[i], ntile[i], up[i], fb[i] = e[0], len(ts), u & 1, u >> 1
            tiles[i, :len(ts)] = e[1:]
            if k % 500 == 0:
                print(f"{k}/{n} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(EMB / "embeddings.npz", full=full, tiles=tiles, ntile=ntile, upscaled=up, fallback=fb, image=plan.image.to_numpy())
    plan.assign(karo=ntile, buyutuldu=up, yedek_karo=fb)[["image", "kaynak", "rol", "label", "karo", "buyutuldu", "yedek_karo"]] \
        .to_csv(OUT / "karo_sayilari.csv", index=False)
    s = {"n": n, "seconds": round(time.time() - t0),
         "karo_sayisi": {src: pd.Series(ntile[(plan.kaynak == src).to_numpy()]).describe().round(2).to_dict()
                         for src in ("eyepacs", "aptos")},
         "buyutulen_goruntu": {src: int(up[(plan.kaynak == src).to_numpy()].sum()) for src in ("eyepacs", "aptos")},
         "yedek_karo_goruntu": {"n": int(fb.sum()), "evre": plan.label[fb == 1].value_counts().sort_index().to_dict(),
                                "kaynak": plan.kaynak[fb == 1].value_counts().to_dict(),
                                "rol": plan.rol[fb == 1].value_counts().to_dict(), "image": plan.image[fb == 1].tolist()},
         "sha256": sha256_file(EMB / "embeddings.npz")}
    save_json(s, OUT / "embed_report.json")
    print(json.dumps(s, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- değerlendirme yardımcıları
def ref_val_preds():
    """Referansın kayıtlı doğrulama tahminleri: image → argmax."""
    k = pd.read_csv(resolve("outputs/ref_512_layer/tahmin_referans.csv"))
    vn = pd.read_csv(M.EY_DIR / "val_new_predictions_referans.csv")
    av = pd.read_csv(resolve("outputs/course_aptos_ft_seeds/predictions/val_42.csv"))
    d = pd.concat([x[["image", "y_true"] + P] for x in (k, vn, av)]).drop_duplicates("image").set_index("image")
    return d[P].to_numpy().argmax(1), d


def system_pred(ref, mod3):
    out = ref.copy()
    m = np.isin(ref, [0, 1])
    out[m & (mod3 == 0)] = 0
    out[m & (mod3 == 1)] = 1
    return out


def eval_sets(y, pred, src, w):
    res = {}
    for s in ("eyepacs", "aptos"):
        mk = src == s
        yy, pp, ww = y[mk], pred[mk], w[mk]
        tp, pr = (yy == 1) & (pp == 1), pp == 1
        cm = np.zeros((5, 5), int)
        np.add.at(cm, (yy, pp), 1)
        res[s] = {"cm": cm.tolist(), "e1_dogru": int(tp.sum()), "e1_toplam": int((yy == 1).sum()),
                  "e1_recall": float(tp.sum() / (yy == 1).sum()), "e1_tahmin": int(pr.sum()),
                  "e1_precision": float(tp.sum() / pr.sum()) if pr.sum() else float("nan"),
                  "e1_precision_dogal": float((ww * tp).sum() / (ww * pr).sum()) if pr.sum() else float("nan"),
                  "e0_dogru": int(cm[0, 0]), "e0_toplam": int(cm[0].sum()), "e2_dogru": int(cm[2, 2]),
                  "gercek0_to_1": int(cm[0, 1]), "gercek2_4_to_1": int(cm[2:, 1].sum()),
                  "e2_4_dogru": int(sum(cm[g, g] for g in (2, 3, 4)))}
    return res


def feasible(r, ref_e0_rate):
    e, ap = r["eyepacs"], r["aptos"]
    c = {"eyepacs_prec_dogal>=0.30": bool(e["e1_precision_dogal"] >= PREC_FLOOR),
         "aptos_e0>=181": ap["e0_dogru"] >= 181, "aptos_e2>=76": ap["e2_dogru"] >= 76,
         "aptos_e1_prec>=0.74": bool(ap["e1_precision"] >= 0.74),
         "eyepacs_e0_oran": bool(e["e0_dogru"] / e["e0_toplam"] >= ref_e0_rate - E0_MARGIN)}
    return all(c.values()), c


def val_context():
    plan = pd.read_csv(OUT / "veri_plani.csv")
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    va = plan[plan.rol == "dogrulama"].reset_index(drop=True)
    rp_all, d = ref_val_preds()
    rp = pd.Series(rp_all, index=d.index).loc[va.image].to_numpy()
    assert (d.loc[va.image].y_true.to_numpy() == va.label.to_numpy()).all()
    y, src = va.label.to_numpy(), va.kaynak.to_numpy()
    nat = {int(k): v for k, v in reg["pi_nat5"].items()}
    ey = va[va.kaynak == "eyepacs"].label.value_counts(normalize=True)
    w = np.array([nat[g] / ey[g] if s == "eyepacs" else 1.0 for g, s in zip(y, src)])
    base = eval_sets(y, rp, src, w)
    return plan, va, y, src, w, rp, base


# ---------------------------------------------------------------- train
def cmd_train(a):
    import torch
    import torch.nn.functional as F
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(BACKBONE) == BACKBONE_SHA
    rd = OUT / "runs" / f"{a.cond}_s{a.seed}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    z = np.load(EMB / "embeddings.npz", allow_pickle=True)
    plan, va, y, src, w, rp, base = val_context()
    assert (z["image"] == plan.image.to_numpy()).all()
    tr_idx = np.where(plan.rol.to_numpy() == "egitim")[0]
    va_idx = np.where(plan.rol.to_numpy() == "dogrulama")[0]
    assert (plan.image.to_numpy()[va_idx] == va.image.to_numpy()).all()
    y3 = np.minimum(plan.label.to_numpy(), 2)
    nat = {int(k): v for k, v in reg["pi_nat5"].items()}
    pi_nat3 = np.array([nat[0], nat[1], 1 - nat[0] - nat[1]])
    pi_tr3 = np.bincount(y3[tr_idx], minlength=3) / len(tr_idx)
    adj = torch.tensor(np.log(pi_nat3 / pi_tr3), dtype=torch.float32)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    FULLt = torch.tensor(z["full"], dtype=torch.float32, device=dev)
    TILEt = torch.tensor(z["tiles"], dtype=torch.float32, device=dev)
    NT = torch.tensor(z["ntile"].astype(np.int64), device=dev)
    Y = torch.tensor(y3, device=dev)
    head = make_head(a.cond).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    rng = np.random.default_rng(a.seed)
    ref_e0_rate = base["eyepacs"]["e0_dogru"] / base["eyepacs"]["e0_toplam"]
    ar = torch.arange(MAXT, device=dev)

    hist, best, probs_all = [], None, {}
    for ep in range(1, EPOCHS + 1):
        head.train()
        perm = rng.permutation(tr_idx)
        tl = 0.0
        for b in range(0, len(perm), BATCH):
            idx = torch.tensor(perm[b:b + BATCH], device=dev)
            flip = torch.tensor(rng.integers(0, 2, len(idx)), device=dev)
            f = FULLt[idx, flip]
            t = TILEt[idx][torch.arange(len(idx), device=dev), :, flip]
            mask = ar.unsqueeze(0) < NT[idx].unsqueeze(1)
            logits, _ = head(f, t, mask)
            loss = F.cross_entropy(logits, Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            vi = torch.tensor(va_idx, device=dev)
            logits, att = head(FULLt[vi, 0], TILEt[vi, :, 0], ar.unsqueeze(0) < NT[vi].unsqueeze(1))
            p3 = torch.softmax(logits.cpu() + adj, 1).numpy()
        mod3 = p3.argmax(1)
        r = eval_sets(y, system_pred(rp, mod3), src, w)
        ok, cons = feasible(r, ref_e0_rate)
        h = {"epoch": ep, "train_loss": tl / len(tr_idx), "uygun": ok, "kisitlar": cons, **r}
        hist.append(h)
        probs_all[ep] = p3
        key = (r["eyepacs"]["e1_dogru"], r["eyepacs"]["e1_precision_dogal"], -ep)
        if ok and (best is None or key > best[0]):
            best = (key, ep)
            torch.save({"head": head.state_dict(), "epoch": ep, "cond": a.cond, "seed": a.seed, "adj": adj}, rd / "best.pt")
        print(f"[{a.cond} s{a.seed}] ep {ep} kayıp {h['train_loss']:.4f} uygun {ok} EyePACS e1 {r['eyepacs']['e1_dogru']}/"
              f"{r['eyepacs']['e1_toplam']} p_doğal {r['eyepacs']['e1_precision_dogal']:.3f} APTOS e0 {r['aptos']['e0_dogru']} "
              f"e1p {r['aptos']['e1_precision']:.3f}", flush=True)
    np.savez(rd / "val_probs_all_epochs.npz", **{f"ep{k}": v for k, v in probs_all.items()}, image=va.image.to_numpy())
    json.dump(hist, open(rd / "history.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    save_json({"cond": a.cond, "seed": a.seed, "best_epoch": None if best is None else best[1],
               "feasible_epochs": [h["epoch"] for h in hist if h["uygun"]],
               "trainable_params": n_params(head), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")


# ---------------------------------------------------------------- pilot kararı
def cmd_pilot(a):
    plan, va, y, src, w, rp, base = val_context()
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    res, preds = {}, {"referans": rp}
    for cond in ("kontrol", "aday"):
        rd = OUT / "runs" / f"{cond}_s{a.seed}"
        d = json.load(open(rd / "DONE.json", encoding="utf-8"))
        hist = json.load(open(rd / "history.json", encoding="utf-8"))
        res[cond] = {"done": d, "secilen": None if d["best_epoch"] is None else hist[d["best_epoch"] - 1]}
        if d["best_epoch"] is not None:
            p3 = np.load(rd / "val_probs_all_epochs.npz", allow_pickle=True)[f"ep{d['best_epoch']}"]
            preds[cond] = system_pred(rp, p3.argmax(1))
    # erişilemeyen gerçek evre 1 (referans 2–4 dedi)
    unreach = {s: {"n": int(((y == 1) & (src == s) & ~np.isin(rp, [0, 1])).sum()), "toplam": int(((y == 1) & (src == s)).sum())}
               for s in ("eyepacs", "aptos")}
    rows = []
    for name, p in preds.items():
        r = eval_sets(y, p, src, w)
        for s in ("eyepacs", "aptos"):
            e = r[s]
            rows.append({"kural": name, "kaynak": s, "evre1": f"{e['e1_dogru']}/{e['e1_toplam']}", "recall": e["e1_recall"],
                         "precision_ham": e["e1_precision"], "precision_dogal": e["e1_precision_dogal"] if s == "eyepacs" else None,
                         "e1_tahmin": e["e1_tahmin"], "gercek0_to_1": e["gercek0_to_1"], "gercek2_4_to_1": e["gercek2_4_to_1"],
                         "e0": f"{e['e0_dogru']}/{e['e0_toplam']}", "e2": e["e2_dogru"], "e2_4_dogru": e["e2_4_dogru"],
                         "erisilemeyen_e1": f"{unreach[s]['n']}/{unreach[s]['toplam']}"})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / f"pilot_s{a.seed}_tablo.csv", index=False)
    # P1–P4
    ey = (src == "eyepacs")
    cand_ok = "aday" in preds
    ctrl_ok = "kontrol" in preds
    comp = "kontrol" if ctrl_ok else "referans"
    out = {"P1_aday_uygun_donem": cand_ok, "kontrol_uygun_donem": ctrl_ok, "karsilastirma": comp}
    if cand_ok:
        c1 = int(((y == 1) & ey & (preds["aday"] == 1)).sum())
        out["P2_aday_e1"] = f"{c1}/563"
        out["P2"] = c1 >= 76
        n1 = int(((y == 1) & ey).sum())
        r_c = ((y == 1) & ey & (preds["aday"] == 1)).sum() / n1
        r_k = ((y == 1) & ey & (preds[comp] == 1)).sum() / n1
        out["P3_fark"] = float(r_c - r_k)
        out["P3"] = bool(r_c - r_k >= MIN_GAIN)
        pid = va.patient_id.to_numpy()
        e_pid = np.unique(pid[ey])
        by = {p: np.where(ey & (pid == p))[0] for p in e_pid}
        rng = np.random.default_rng(2026)
        diffs = []
        for _ in range(2000):
            ix = np.concatenate([by[p] for p in rng.choice(e_pid, len(e_pid), replace=True)])
            m1 = y[ix] == 1
            if m1.sum() == 0:
                continue
            diffs.append(((preds["aday"][ix] == 1) & m1).sum() / m1.sum() - ((preds[comp][ix] == 1) & m1).sum() / m1.sum())
        out["P4_GA"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        out["P4"] = out["P4_GA"][0] > 0
        out["P4_not"] = "seçim ve karşılaştırma aynı doğrulama kümesinde: pilot bulgusu, doğrulayıcı değil"
    passed = bool(cand_ok and ctrl_ok and out.get("P2") and out.get("P3") and out.get("P4"))
    out["bolge_katkisi_dogrulayici_sonuc"] = "çıkarılamaz (kontrolün uygun dönemi yok)" if not ctrl_ok else "yalnızca pilot bulgusu"
    out["karar"] = ("PİLOT GEÇTİ — 43/44 öncesi sonuçlar paylaşılır" if passed else "PİLOT GEÇMEDİ — durulur")
    out["erisilemeyen_e1"] = unreach
    out["params"] = reg["trainable_params"]
    out["decided_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(out, OUT / f"PILOT_DECISION_s{a.seed}.json")
    pd.set_option("display.width", 300)
    print(tab.round(3).to_string(index=False))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "embed", "train", "pilot"])
    ap.add_argument("--cond", choices=["kontrol", "aday"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    {"register": cmd_register, "embed": cmd_embed, "train": cmd_train, "pilot": cmd_pilot}[a.cmd](a)
