"""Çözünürlük deneyi: ince ayar öncesi RETFound-Green'den iki kaynaklı eğitim, 392 px (kontrol) ↔ 512 px (aday).

Başlangıç: outputs/course_rfg_lr/runs/rfglr_s42/runs/R-FL/best.pt (EyePACS ile eğitilmiş, APTOS ince ayarından ÖNCE).
İki koşulda AYNI: APTOS eğitim (1.058) + EyePACS eğitim havuzu (8.310) listeleri; her batch 8 APTOS + 8 EyePACS;
MixSampler tohumu; 670 optimizer adımı; ısınma 67; her 67 adımda değerlendirme; Focal γ=2 (sınıf ağırlıksız);
AdamW omurga 1e-5 / başlık 1e-4 / wd 1e-2; hflip+15°; AMP; 0,5 normalizasyon; en yüksek skor kuralı;
seçim kuralı (iki kaynağın evre başına recall ortalaması → beş evrenin en düşüğü; eşitlikte ortalama, sonra erken adım);
mikro-batch / gradient accumulation düzeni (bellek testine göre, iki koşulda aynı).
Tek fark: giriş çözünürlüğü. İkisi de orijinal dosyalardan tek adımda (kırp → kare dolgu → INTER_AREA) hazırlanır.
Model: timm vit_small_patch14_reg4_dinov2, dynamic_img_size + dynamic_img_pad (iki koşulda aynı sınıf).
392 = 28×14 (konum gömmesi aynen). 512 → sağ/alt 6 px siyah (−1) dolgu ile 518 = 37×14; konum gömmesi çalışma anında
bikübik enterpolasyon. 940 APTOS testi ve DeepDRiD okunmaz. Referans ağırlıklarına dokunulmaz.

  register | cache | memtest | train --res {392,512} --seed N | pilot | decide | report
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import course_res384 as R  # noqa: E402
import course_rfg as C  # noqa: E402
import course_rfg_lr as L  # noqa: E402

OUT = resolve("outputs/course_res512")
CACHE = Path("C:/dr_data/processed/course_res512")
INIT = resolve("outputs/course_rfg_lr/runs/rfglr_s42/runs/R-FL/best.pt")
INIT_SHA = "6db1a159ccf8ef48aeb7fdde880c3eae42b2f8872e133acf489f8e9aa3104dea"
RESES = (392, 512)
SEEDS = (42, 43, 44)
STEPS, EVAL_EVERY, WARMUP, BATCH = 670, 67, 67, 16
P = M.P


def frames(res):
    sp = pd.read_csv(M.REF_DIR / "aptos_split.csv")
    ey = pd.read_csv(M.EY_DIR / "final_split.csv")
    out = []
    for d, tr, va in ((sp, "train", "val"), (ey, "train_pool", "val_new")):
        d = d.copy()
        d["cached_path"] = [str(CACHE / str(res) / f"{i}.png") for i in d.image]
        out += [d[d.split == tr].reset_index(drop=True), d[d.split == va].reset_index(drop=True)]
    return out  # a_tr, a_va, e_tr, e_va


def make_model(res):
    import timm
    import torch

    class RFGDyn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("vit_small_patch14_reg4_dinov2", img_size=(392, 392), num_classes=0,
                                              pretrained=False, dynamic_img_size=True, dynamic_img_pad=True)
            self.backbone.global_pool = "avg"   # course_rfg.RFGModel ile aynı
            self.head_type = "softmax"
            self.head = torch.nn.Linear(self.backbone.num_features, 5)

        def forward(self, x):
            # 14'ün katına sağ/alt dolgu, değer −1 (0,5 normalizasyonunda siyah; görüntülerin kendi kenarıyla aynı)
            ph, pw = (-x.shape[2]) % 14, (-x.shape[3]) % 14
            if ph or pw:
                x = torch.nn.functional.pad(x, (0, pw, 0, ph), value=-1.0)
            return self.head(self.backbone(x))
    m = RFGDyn()
    sd = torch.load(INIT, map_location="cpu", weights_only=False)["model"]
    m.load_state_dict(sd, strict=True)
    return m


def cfg_for(res, seed, workers=4):
    return load_config(C.CONFIG, [f"data.img_size={res}", f"seed={seed}", f"train.num_workers={workers}"])


def ref42():
    reg = json.load(open(M.OUT / "PREREGISTRATION.json", encoding="utf-8"))
    return reg["reference_runs_score"]["42_referans"]


def guard_limits():
    r = ref42()
    return {"aptos_e0": r["aptos_correct"][0] - M.GUARD["aptos"][0], "aptos_e2": r["aptos_correct"][2] - M.GUARD["aptos"][2],
            "eyepacs_e0": r["eyepacs_correct"][0] - M.GUARD["eyepacs"][0],
            "eyepacs_e2": r["eyepacs_correct"][2] - M.GUARD["eyepacs"][2],
            "precision_min": {f"{s}_e{g}": r[f"{s}_precision"][g] - M.PREC_MARGIN for s in ("aptos", "eyepacs") for g in range(5)}}


# ---------------------------------------------------------------- register / cache / memtest
def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(INIT) == INIT_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    mem = json.load(open(OUT / "memtest.json", encoding="utf-8"))
    a_tr, a_va, e_tr, e_va = frames(392)
    g = guard_limits()
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "start_from": {"checkpoint": str(INIT), "sha256": INIT_SHA, "note": "RETFound-Green EyePACS 2. koşu; APTOS ince ayarından önce"},
        "reference_untouched": {"checkpoint": str(M.REF_CKPT), "sha256": M.REF_SHA},
        "conditions": {"kontrol_392": "392 px", "aday_512": "512 px (ViT girişinde 518'e sağ/alt −1 [siyah] dolgu, 37×37 yama; konum gömmesi bikübik)"},
        "same_in_both": {"steps": STEPS, "eval_every": EVAL_EVERY, "warmup": WARMUP, "effective_batch": BATCH,
                         "micro_batch": mem["micro_batch"], "accum": mem["accum"],
                         "batch_composition": "8 APTOS + 8 EyePACS (MixSampler, kaynak içi tohumlu iadesiz karıştırma)",
                         "loss": "Focal γ=2, sınıf ağırlıksız", "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; ısınma sonrası sabit",
                         "augment": "hflip + 15°", "amp": True, "norm": "0,5/0,5", "decision_rule": "en yüksek skorlu evre",
                         "preprocess": "orijinal tam çözünürlük → siyah kenar kırpma → kare dolgu → INTER_AREA tek adım S×S",
                         "model": "timm vit_small_patch14_reg4_dinov2 dynamic_img_size+dynamic_img_pad (iki koşulda aynı)"},
        "data": {"aptos_train": len(a_tr), "aptos_val": len(a_va), "eyepacs_train_pool": len(e_tr), "eyepacs_val": len(e_va),
                 "aptos_val_sha256": R.sha_df(a_va[["image", "label"]].sort_values("image")),
                 "eyepacs_val_sha256": R.sha_df(e_va[["image", "label"]].sort_values("image")),
                 "eyepacs_train_sha256": R.sha_df(e_tr[["image", "label"]].sort_values("image")),
                 "aptos_train_sha256": R.sha_df(a_tr[["image", "label"]].sort_values("image"))},
        "selection": "her 67 adımda; evre başına (APTOS recall + EyePACS recall)/2 → beş evrenin en düşüğü en büyük; eşitlikte "
                     "ortalama recall, sonra erken adım. Adım 0 yalnızca raporlanır.",
        "guards_from": "outputs/course_mix/PREREGISTRATION.json (KABUL.md §3) — önceden belirlenmiş, değiştirilmedi",
        "guards": g,
        "pilot_rule_seed42": {
            "evre1_artis": "512'nin EyePACS evre 1 doğru sayısı > 392'ninki VE iki kaynağın evre 1 recall ortalaması 512'de > 392'de",
            "koruma": f"512 koşusunda APTOS evre0 ≥ {g['aptos_e0']}/183, evre2 ≥ {g['aptos_e2']}/91; EyePACS evre0 ≥ {g['eyepacs_e0']}/138, "
                      f"evre2 ≥ {g['eyepacs_e2']}/96; her kaynak ve evrede precision ≥ referans − {M.PREC_MARGIN}",
            "sonuc": "ikisi de sağlanırsa tohum 43 ve 44 (iki çözünürlük) koşulur; değilse durulur ve raporlanır"},
        "final_rule_3_seeds": {
            "aday_kaydi": "her tohumda 512 EyePACS evre 1 doğru > aynı tohumun 392'si; 3 tohum ortalamasında koruma sınırları sağlanır; "
                          "3 tohum ortalama ölçüt 512 > 392",
            "not": "sağlansa bile mevcut referans model değiştirilmez; 512 yalnızca bağımsız teste götürülecek aday olarak kaydedilir"},
        "secondary_reported_not_used": ["EyePACS evre 0–1 AUC (1 − p0)", "eşit evre 0 yanlış alarmda yakalanan evre 1 (keşifsel)",
                                        "evre 1 kazanımına karşı ek yanlış alarm", "evre 3–4 değişimi"],
        "test": "açılmış 940 APTOS testi ve DeepDRiD kullanılmaz"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1))


def cmd_cache(a):
    R.CACHE, R.RES = CACHE, list(RESES)
    a_tr, a_va, e_tr, e_va = frames(392)
    allimg = pd.concat([d[["image", "path"]] for d in (a_tr, a_va, e_tr, e_va)]).drop_duplicates("image")
    t0 = time.time()
    R.cache_both(allimg)
    import cv2
    miss = {s: sum(not os.path.exists(CACHE / str(s) / f"{i}.png") for i in allimg.image) for s in RESES}
    shp = {s: sorted({cv2.imread(str(CACHE / str(s) / f"{i}.png")).shape for i in allimg.image.sample(50, random_state=0)})
           for s in RESES}
    rep = {"n_images": len(allimg), "missing": miss, "shapes": {s: [list(x) for x in v] for s, v in shp.items()},
           "seconds": round(time.time() - t0)}
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(rep, OUT / "cache_report.json")
    print(rep)


def cmd_memtest(a):
    """Yalnızca bellek: rastgele girdiyle ileri+geri; ağırlıklar kaydedilmez."""
    import torch
    dev = torch.device("cuda")
    res = {}
    for mb in (16, 8):
        ok = {}
        for s in RESES:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            m = make_model(s).to(dev).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-6)
            try:
                for _ in range(3):
                    with torch.autocast("cuda"):
                        out = m(torch.randn(mb, 3, s, s, device=dev))
                    out.float().sum().backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                ok[s] = round(torch.cuda.max_memory_allocated() / 2**20)
            except torch.OutOfMemoryError:
                ok[s] = None
            del m, opt
            torch.cuda.empty_cache()
        res[mb] = ok
        print(mb, ok)
    # 7,0 GB üstü sınırda sayılır (8 GB kart, DataLoader ve değerlendirme payı)
    mb = 16 if all(v is not None and v < 7000 for v in res[16].values()) else 8
    # ayrıca 392'de dinamik model = sabit model (aynı ağırlık, aynı çıktı)
    m1 = make_model(392).to(dev).eval()
    m0 = C.make_model_class()(load=False)
    m0.load_state_dict(torch.load(INIT, map_location="cpu", weights_only=False)["model"], strict=True)
    m0 = m0.to(dev).eval()
    x = torch.randn(2, 3, 392, 392, device=dev)
    with torch.no_grad():
        diff = float((m1(x) - m0(x)).abs().max())
    save_json({"peak_mib": res, "micro_batch": mb, "accum": BATCH // mb, "dyn_vs_fixed_392_maxabs": diff,
               "gpu": torch.cuda.get_device_name(0)}, OUT / "memtest.json")
    print("mikro-batch", mb, "accum", BATCH // mb, "392 dinamik-sabit fark", diff)


# ---------------------------------------------------------------- train
def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader

    import drgrade.data as D
    from drgrade.evaluate import _predict_df
    from drgrade.losses import build_loss
    from drgrade.utils import set_seed
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(INIT) == INIT_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    res, seed = a.res, a.seed
    mb, acc = reg["same_in_both"]["micro_batch"], reg["same_in_both"]["accum"]
    rd = OUT / "runs" / f"r{res}_s{seed}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    a_tr, a_va, e_tr, e_va = frames(res)
    for k, d in (("aptos_val_sha256", a_va), ("eyepacs_val_sha256", e_va), ("eyepacs_train_sha256", e_tr), ("aptos_train_sha256", a_tr)):
        assert R.sha_df(d[["image", "label"]].sort_values("image")) == reg["data"][k], k
    C.patch_norm()
    set_seed(seed, True)
    cfg = cfg_for(res, seed)
    dev = torch.device("cuda")
    m = make_model(res).to(dev)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD]
    crit = build_loss("focal", None, cfg["train"]).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    df = pd.concat([a_tr[["image", "label", "cached_path"]], e_tr[["image", "label", "cached_path"]]], ignore_index=True)
    sampler = M.MixSampler(len(a_tr), len(e_tr), BATCH // 2, BATCH // 2, STEPS, seed)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(D.FundusDataset(df, D.build_transform(True, cfg)), batch_sampler=sampler, num_workers=4,
                        pin_memory=True, worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)
    seen = {"aptos": 0, "eyepacs": 0}
    # batch içeriği kaydı (eğitim öncesi örnekleyiciden; aynı tohumla aynı sıra)
    comp = [b for b in M.MixSampler(len(a_tr), len(e_tr), BATCH // 2, BATCH // 2, STEPS, seed)]
    save_json({"first_batch": [df.image[i] for i in comp[0]], "n_batches": len(comp),
               "label_counts": pd.Series(df.label.to_numpy()[np.concatenate(comp)]).value_counts().sort_index().to_dict()},
              rd / "batch_composition.json")

    def evaluate(step):
        m.eval()
        oa = _predict_df(m, a_va, "softmax", cfg, dev, True).set_index("image").loc[a_va.image].reset_index()
        oe = _predict_df(m, e_va, "softmax", cfg, dev, True).set_index("image").loc[e_va.image].reset_index()
        m.train()
        pa, pe = oa[P].to_numpy().argmax(1), oe[P].to_numpy().argmax(1)
        s, mr = M.score(a_va.label.to_numpy(), pa, e_va.label.to_numpy(), pe)
        cma, ra, pra = M.per_source(a_va.label.to_numpy(), pa)
        cme, re_, pre = M.per_source(e_va.label.to_numpy(), pe)
        return {"step": step, "score": s, "mean_recall": mr, "macro_mean_recall": float(np.mean(mr)),
                "aptos_recall": ra, "eyepacs_recall": re_, "aptos_precision": pra, "eyepacs_precision": pre,
                "aptos_cm": cma.tolist(), "eyepacs_cm": cme.tolist(), **{f"seen_{k}": v for k, v in seen.items()}}, oa, oe
    hist = []
    h0, oa0, oe0 = evaluate(0)
    hist.append(h0)
    oa0.to_csv(rd / "step0_val_aptos.csv", index=False)
    oe0.to_csv(rd / "step0_val_eyepacs.csv", index=False)
    best, step, run_loss, t0 = None, 0, 0.0, time.time()
    m.train()
    for x, y, idx in loader:
        if step < WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / WARMUP
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for xs, ys in zip(x.split(mb), y.split(mb)):
            xs, ys = xs.to(dev, non_blocking=True), ys.to(dev, non_blocking=True)
            with torch.autocast("cuda"):
                logits = m(xs)
            # Focal ortalama kayıp; mikro-batch ağırlığı = boyut/BATCH → tam batch ortalamasıyla aynı
            loss = crit(logits.float(), ys) * (len(ys) / len(y))
            scaler.scale(loss).backward()
            tot += loss.item()
        scaler.step(opt)
        scaler.update()
        run_loss += tot
        seen["aptos"] += int((idx < len(a_tr)).sum())
        seen["eyepacs"] += int((idx >= len(a_tr)).sum())
        step += 1
        if step % EVAL_EVERY == 0:
            h, oa, oe = evaluate(step)
            h["train_loss"] = run_loss / EVAL_EVERY
            run_loss = 0.0
            hist.append(h)
            key = (h["score"], h["macro_mean_recall"], -step)
            if best is None or key > best[0]:
                best = (key, step)
                torch.save({"model": m.state_dict(), "step": step, "res": res, "seed": seed}, rd / "best.pt")
                oa.to_csv(rd / "best_val_aptos.csv", index=False)
                oe.to_csv(rd / "best_val_eyepacs.csv", index=False)
            print(f"[{res} s{seed}] adım {step} kayıp {h['train_loss']:.4f} ölçüt {h['score']:.3f} "
                  f"ort.recall {[round(v, 2) for v in h['mean_recall']]} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    save_json({"res": res, "seed": seed, "best_step": best[1], "best_score": best[0][0], "steps": step, "seen": seen,
               "sha256": sha256_file(rd / "best.pt"), "seconds": round(time.time() - t0),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")


# ---------------------------------------------------------------- analysis
def best_hist(res, seed):
    rd = OUT / "runs" / f"r{res}_s{seed}"
    done = json.load(open(rd / "DONE.json", encoding="utf-8"))
    return [x for x in json.load(open(rd / "history.json", encoding="utf-8")) if x["step"] == done["best_step"]][0]


def check_guards(h):
    g = guard_limits()
    ca, ce = np.array(h["aptos_cm"]), np.array(h["eyepacs_cm"])
    out = {"aptos_e0": bool(ca[0, 0] >= g["aptos_e0"]), "aptos_e2": bool(ca[2, 2] >= g["aptos_e2"]),
           "eyepacs_e0": bool(ce[0, 0] >= g["eyepacs_e0"]), "eyepacs_e2": bool(ce[2, 2] >= g["eyepacs_e2"])}
    for k, v in g["precision_min"].items():
        src, gr = k.split("_e")
        out[f"prec_{k}"] = bool(h[f"{src}_precision"][int(gr)] >= v)
    return out


def cmd_pilot(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    h392, h512 = best_hist(392, 42), best_hist(512, 42)
    e1 = (np.array(h512["eyepacs_cm"])[1, 1], np.array(h392["eyepacs_cm"])[1, 1])
    m1 = ((h512["aptos_recall"][1] + h512["eyepacs_recall"][1]) / 2, (h392["aptos_recall"][1] + h392["eyepacs_recall"][1]) / 2)
    inc = bool(e1[0] > e1[1] and m1[0] > m1[1])
    gd = check_guards(h512)
    go = bool(inc and all(gd.values()))
    d = {"rule": reg["pilot_rule_seed42"], "eyepacs_e1_correct_512_392": [int(e1[0]), int(e1[1])],
         "mean_e1_recall_512_392": list(m1), "evre1_artis": inc, "guards_512": gd, "guards_392_info": check_guards(h392),
         "decision": "TOHUM 43 ve 44 KOŞULUR" if go else "DURULUR (pilot şartı sağlanmadı)",
         "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(d, OUT / "PILOT_DECISION.json")
    print(json.dumps(d, ensure_ascii=False, indent=1))


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def caught_at_fa(y01, s, fa):
    neg = np.sort(s[y01 == 0])[::-1]
    k = int(np.floor(fa * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf
    return int((s[y01 == 1] > thr).sum()), int((neg > thr).sum())


def cmd_report(a):
    """Seçilen adımlar için ayrıntılı tablolar (birincil: argmax; ek: AUC, eşit yanlış alarm — keşifsel)."""
    rows, extra, fa_rows = [], [], []
    for res in RESES:
        for seed in SEEDS:
            rd = OUT / "runs" / f"r{res}_s{seed}"
            if not (rd / "DONE.json").exists():
                continue
            h = best_hist(res, seed)
            for src in ("aptos", "eyepacs"):
                cm = np.array(h[f"{src}_cm"])
                for g in range(5):
                    rows.append({"çözünürlük": res, "tohum": seed, "adım": h["step"], "kaynak": src, "evre": g,
                                 "doğru": int(cm[g, g]), "toplam": int(cm[g].sum()), "recall": cm[g, g] / cm[g].sum(),
                                 "tahmin": int(cm[:, g].sum()), "precision": cm[g, g] / cm[:, g].sum() if cm[:, g].sum() else np.nan})
            oe = pd.read_csv(rd / "best_val_eyepacs.csv")
            oa = pd.read_csv(rd / "best_val_aptos.csv")
            y = oe.y_true.to_numpy()
            mk = np.isin(y, [0, 1])
            s = 1 - oe["prob_0"].to_numpy()
            cme, cma = np.array(h["eyepacs_cm"]), np.array(h["aptos_cm"])
            extra.append({"çözünürlük": res, "tohum": seed, "ölçüt": h["score"],
                          "EyePACS AUC01 (1-p0)": _auc((y[mk] == 1).astype(int), s[mk]),
                          "EyePACS e1 doğru": int(cme[1, 1]),
                          "EyePACS gerçek0→≠0 (yanlış alarm)": int(cme[0].sum() - cme[0, 0]),
                          "EyePACS gerçek0→1": int(cme[0, 1]),
                          "EyePACS gerçek1→0": int(cme[1, 0]),
                          "APTOS e1 doğru": int(cma[1, 1]), "APTOS gerçek0→≠0": int(cma[0].sum() - cma[0, 0]),
                          "APTOS gerçek0→1": int(cma[0, 1]),
                          "APTOS e2 doğru": int(cma[2, 2]),
                          "APTOS e3 doğru": int(cma[3, 3]), "APTOS e4 doğru": int(cma[4, 4]),
                          "EyePACS e3 doğru": int(cme[3, 3]), "EyePACS e4 doğru": int(cme[4, 4]),
                          "APTOS 3→2": int(cma[3, 2]), "APTOS 4→2": int(cma[4, 2]), "APTOS 4→3": int(cma[4, 3]),
                          "EyePACS 3→2": int(cme[3, 2]), "EyePACS 4→2": int(cme[4, 2]), "EyePACS 4→3": int(cme[4, 3]),
                          "APTOS AUC01 (1-p0)": _auc((oa.y_true[np.isin(oa.y_true, [0, 1])] == 1).astype(int),
                                                     1 - oa["prob_0"][np.isin(oa.y_true, [0, 1])])})
            for fa in (0.05, 0.10, 0.20, 0.30):
                c, n = caught_at_fa((y[mk] == 1).astype(int), s[mk], fa)
                fa_rows.append({"çözünürlük": res, "tohum": seed, "hedef_yanlis_alarm": fa, "gerceklesen": n,
                                "evre1_yakalanan_/61": c})
    pd.DataFrame(rows).to_csv(OUT / "per_grade.csv", index=False)
    pd.DataFrame(extra).to_csv(OUT / "ek_analiz.csv", index=False)
    pd.DataFrame(fa_rows).to_csv(OUT / "esit_yanlis_alarm_kesifsel.csv", index=False)
    pd.set_option("display.width", 300)
    t = pd.DataFrame(rows)
    t["s"] = t.apply(lambda r: f"{r.doğru}/{r.toplam} r{r.recall:.2f} p{r.precision:.2f}", axis=1)
    print(t.pivot_table(index=["kaynak", "evre"], columns=["çözünürlük", "tohum"], values="s", aggfunc="first").to_string())
    print(pd.DataFrame(extra).T.to_string())
    print(pd.DataFrame(fa_rows).pivot_table(index=["çözünürlük", "tohum"], columns="hedef_yanlis_alarm",
                                            values="evre1_yakalanan_/61").to_string())


def cmd_decide(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    H = {(r, s): best_hist(r, s) for r in RESES for s in SEEDS}
    each = all(np.array(H[(512, s)]["eyepacs_cm"])[1, 1] > np.array(H[(392, s)]["eyepacs_cm"])[1, 1] for s in SEEDS)
    g = guard_limits()

    def mc(src, gr):
        return float(np.mean([np.array(H[(512, s)][f"{src}_cm"])[gr, gr] for s in SEEDS]))
    guards = {"aptos_e0": mc("aptos", 0) >= g["aptos_e0"], "aptos_e2": mc("aptos", 2) >= g["aptos_e2"],
              "eyepacs_e0": mc("eyepacs", 0) >= g["eyepacs_e0"], "eyepacs_e2": mc("eyepacs", 2) >= g["eyepacs_e2"]}
    for k, v in g["precision_min"].items():
        src, gr = k.split("_e")
        guards[f"prec_{k}"] = float(np.mean([H[(512, s)][f"{src}_precision"][int(gr)] for s in SEEDS])) >= v
    sc = {r: float(np.mean([H[(r, s)]["score"] for s in SEEDS])) for r in RESES}
    ok = bool(each and all(guards.values()) and sc[512] > sc[392])
    d = {"rule": reg["final_rule_3_seeds"], "eyepacs_e1_each_seed_512_gt_392": each, "guards_512_mean": guards,
         "mean_score": sc, "decision": "512 ADAY OLARAK KAYDEDİLİR (referans değişmez)" if ok else "512 ADAY DEĞİL; MEVCUT REFERANS KORUNUR",
         "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(d, OUT / "DECISION.json")
    print(json.dumps(d, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "cache", "memtest", "train", "pilot", "decide", "report"])
    ap.add_argument("--res", type=int, choices=list(RESES))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"register": cmd_register, "cache": cmd_cache, "memtest": cmd_memtest, "train": cmd_train, "pilot": cmd_pilot,
     "decide": cmd_decide, "report": cmd_report}[a.cmd](a)
