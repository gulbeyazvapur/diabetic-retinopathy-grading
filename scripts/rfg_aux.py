"""Evre ≥2 yardımcı kaybı pilotu (tohum 42). TEK fark: adayda beş sınıflı softmax'tan h = p2+p3+p4 hesaplanır ve
gerçek 1[evre ≥ 2] etiketiyle ikili çapraz entropi eklenir: kayıp = Focal γ=2 + λ · BCE(h, 1[y≥2]). Ek başlık yok,
tahmin kuralı değişmez (sabit five_class t = 0,12896332).

Kontrol yeniden eğitilmez: outputs/rfg_kd/runs/kontrol_s42 (öğretmen kayıpsız). Aday, kontrolle aynı başlangıç (bdec3295…),
aynı eğitim görüntüleri (EyePACS 4.800 + APTOS 1.201), aynı kayıtlı batch dizisi (rfg_kd/batch_dizisi.npy), aynı veri artırma
tohumu, aynı optimizer/ısınma, 3.000 adım, son adım checkpoint'i. Eğitim döngüsü rfg_kd kontrol koşusunun birebir kopyasıdır
(tek model yüklemesi, aynı RNG tüketimi); yalnız kayıp satırı farklıdır.

Karar: EyePACS 1.899 + APTOS 352 geliştirme doğrulaması. Testler kullanılmaz. Sonuçtan sonra λ veya eşik taraması yapılmaz.

  register | train | report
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
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import course_rfg_lr as L  # noqa: E402
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/rfg_aux")
SEED = K.SEED
THR = K.THR
LAM = 0.25  # course_aux ön kaydındaki değer; bu pilot için ayarlanmadı
STEPS, BATCH, WARMUP, EVAL_EVERY = K.STEPS, K.BATCH, K.WARMUP, K.EVAL_EVERY
CTRL = K.OUT / f"runs/kontrol_s{SEED}"
CTRL_SHA = "dc28792769cd9f55ee07ad424d184e7274201374a21f9b16ad8222185761ac16"
SEQ = K.OUT / "batch_dizisi.npy"
GUARD = K.GUARD
MARGIN = 0.05
P = K.P


def ctrl_counts():
    """Kontrolün sabit kurallı EyePACS evre 1/2 doğruları (kayıtlı tahminlerden) → sayısal kabul sınırları."""
    from course_res384_threshold import five_class
    o = pd.read_csv(CTRL / "gelistirme_eyepacs.csv")
    y, p = o.y_true.to_numpy(), five_class(o, THR)
    n1, n2 = int((y == 1).sum()), int((y == 2).sum())
    c1, c2 = int(((y == 1) & (p == 1)).sum()), int(((y == 2) & (p == 2)).sum())
    return {"n1": n1, "n2": n2, "kontrol_e1": c1, "kontrol_e2": c2,
            "aday_e2_en_az": math.ceil(round((c2 / n2 + MARGIN) * n2, 9)),
            "aday_e1_en_az": math.ceil(round((c1 / n1 - MARGIN) * n1, 9))}


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(K.TEACH) == K.TEACH_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    kreg = json.load(open(K.OUT / "PREREGISTRATION.json", encoding="utf-8"))
    kdone = json.load(open(CTRL / "DONE.json", encoding="utf-8"))
    assert sha256_file(SEQ) == kreg["iki_kosulda_ayni"]["batch_dizisi_sha256"]
    assert kdone["final_sha256"] == CTRL_SHA == sha256_file(CTRL / "final.pt") and kdone["steps"] == STEPS and kdone["ilk_batch_dizi_ile_ayni"]
    cc = ctrl_counts()
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "onceki_deney_taramasi": {
            "sonuc": "eşdeğer deney yok",
            "course_aux": "ResNet50 (ImageNet) 384, yalnız EyePACS 3.500, AYRI ikili başlık Linear(2048,1) + λ=0,25 BCEWithLogits, "
                          "val MAE seçimi, model başına val2 eşiği. Bulgu: evre 2 → 0–1 hatası altı kümenin altısında arttı (+1…+5, tek tek anlamsız).",
            "course_full_matrix CORAL": "CNN omurgaları (ResNet50/DenseNet121/EfficientNet-B0), 1.200 EyePACS; CORAL beş sınıflı softmax'ın yerine geçer, yardımcı kayıp değil.",
            "course_twostage": "eğitimsiz karar kuralı (h = p2+p3+p4 ≥ 0,5); kayıp değil.",
            "fark": "RETFound-Green bdec3295 başlangıcı, EyePACS+APTOS karma eğitim ve beş sınıflı çıkıştan türetilen h ile hiçbiri ölçülmedi."},
        "kontrol": {"kosu": str(CTRL.relative_to(resolve("."))), "final_sha256": CTRL_SHA, "yeniden_egitilmez": True,
                    "eslesme": "aynı başlangıç bdec3295…, aynı 6.001 görüntü, aynı batch_dizisi.npy (SHA kontrol edildi), aynı artırma tohumu, "
                               "AdamW omurga/başlık lr, 150 adım ısınma, Focal γ=2, AMP, 3.000 adım, son adım; eğitim döngüsü kontrolünkiyle aynı kod "
                               "(tek model yüklemesi, KD yok)."},
        "tek_fark": f"aday kaybı = Focal γ=2 (5 sınıf, gerçek etiket) + λ · BCE(h, 1[y ≥ 2]), h = p2+p3+p4 = softmax(logit)[2:].sum; "
                    f"λ = {LAM}; tüm batch (EyePACS + APTOS) üzerinde ortalama; log h = logsumexp(z2..4) − logsumexp(z), "
                    "log(1−h) = logsumexp(z0..1) − logsumexp(z) (sayısal kararlılık; tanım aynı).",
        "lambda_gerekce": "course_aux ön kaydındaki değer; bu pilot için seçilmedi/ayarlanmadı.",
        "checkpoint_secimi": f"son adım ({STEPS}); seçim yok; ara ölçümler yalnız bilgi.",
        "karar_verisi": "EyePACS doğrulama 1.899 + APTOS doğrulama 352 (geliştirme doğrulaması); sabit five_class t=0,12896332",
        "ilerleme_sarti": {
            "P1_birincil": f"EyePACS gerçek evre 2 tam 2 tahmini: aday recall ≥ kontrol + {MARGIN} → aday ≥ {cc['aday_e2_en_az']}/{cc['n2']} "
                           f"(kontrol {cc['kontrol_e2']}/{cc['n2']})",
            "P2_evre1_koruma": f"EyePACS evre 1 recall düşüşü ≤ {MARGIN}: aday ≥ {cc['aday_e1_en_az']}/{cc['n1']} (kontrol {cc['kontrol_e1']}/{cc['n1']})",
            "P3_APTOS_koruma": f"aday APTOS evre 0 ≥ {GUARD['aptos_e0']}/183 ve evre 2 ≥ {GUARD['aptos_e2']}/91",
            "gecis": "P1 ∧ P2 ∧ P3; yalnız pilot ilerleme şartı. Not: kontrolün APTOS evre 0'ı 114/183, yani P3 kontrolün de çok üstünde bir koşul.",
            "sayisal": cc},
        "ek_rapor": "EyePACS: evre 2 → 0/1, → 3/4 ve evre 1 → 2/3/4 sayıları (aday, kontrol, referans); yardımcı görev bilgisi: h ile ≥2 vs 0–1 AUC "
                    "(yalnız bilgi; kazanç beş evreli tahminde görülmeli); her iki kaynakta on hücre doğru/toplam; her evrede %80 hedefi ayrı.",
        "sonra": "tohum 42 sonrası durulur; λ veya eşik taraması yapılmaz",
        "referans": {"sha256": M.REF_SHA, "uzerine_yazilmaz": True},
        "kapali": "APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662; yeni veri indirilmez"}
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps(reg["ilerleme_sarti"], ensure_ascii=False, indent=1))


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    import course_res512 as X
    import drgrade.data as D
    from drgrade.losses import build_loss
    from drgrade.utils import set_seed
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    kreg = json.load(open(K.OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(K.TEACH) == K.TEACH_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    assert sha256_file(SEQ) == kreg["iki_kosulda_ayni"]["batch_dizisi_sha256"]
    rd = OUT / "runs" / f"aday_s{SEED}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    df = K.train_df()
    seq = np.load(SEQ)
    set_seed(SEED, True)
    cfg = X.cfg_for(392, SEED, 4)
    dev = torch.device("cuda")
    m = K.load_model(K.TEACH, dev)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD]
    crit = build_loss("focal", None, cfg["train"]).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(D.FundusDataset(df[["image", "label", "cached_path"]], D.build_transform(True, cfg)), batch_sampler=[list(b) for b in seq],
                        num_workers=4, pin_memory=True, worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)
    ds = K.dev_sets()
    from drgrade.evaluate import _predict_df
    from course_res384_threshold import five_class

    def evaluate(step):
        m.eval()
        out = {}
        for k, d in ds.items():
            o = _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[d.image].reset_index()
            out[k] = o
        m.train()
        h = {"step": step}
        for k, o in out.items():
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            h[f"{k}_dogru"] = [int(((y == c) & (p == c)).sum()) for c in range(5)]
        return h, out
    hist, step, rl, ra, t0 = [], 0, 0.0, 0.0, time.time()
    seen_idx = []
    m.train()
    for x, y, idx in loader:
        if step < WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / WARMUP
        if step < 3:
            seen_idx.append(idx.tolist())
        opt.zero_grad(set_to_none=True)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda"):
            logits = m(x)
        loss = crit(logits.float(), y)
        z = logits.float()
        lz = torch.logsumexp(z, 1)
        log_h = torch.logsumexp(z[:, 2:], 1) - lz
        log_1mh = torch.logsumexp(z[:, :2], 1) - lz
        t = (y >= 2).float()
        aux = -(t * log_h + (1 - t) * log_1mh).mean()
        total = loss + LAM * aux
        scaler.scale(total).backward()
        scaler.step(opt)
        scaler.update()
        rl += loss.item()
        ra += aux.item()
        step += 1
        if step % EVAL_EVERY == 0:
            h, _ = evaluate(step)
            h.update({"focal": rl / EVAL_EVERY, "bce_aux": ra / EVAL_EVERY})
            rl, ra = 0.0, 0.0
            hist.append(h)
            print(f"[aux] adım {step} focal {h['focal']:.4f} bce {h['bce_aux']:.4f} EyePACS {h['eyepacs_dogru']} APTOS {h['aptos_dogru']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    assert step == STEPS
    torch.save({"model": m.state_dict(), "step": step, "cond": "aux", "seed": SEED}, rd / "final.pt")
    _, out = evaluate(step)
    for k, o in out.items():
        o.to_csv(rd / f"gelistirme_{k}.csv", index=False)
    assert seen_idx[0] == [int(i) for i in seq[0]]
    save_json({"cond": "aux", "lambda": LAM, "steps": step, "ilk_batch_dizi_ile_ayni": True, "final_sha256": sha256_file(rd / "final.pt"),
               "seconds": round(time.time() - t0), "referans_sha256_sonra": sha256_file(M.REF_CKPT),
               "baslangic_sha256_sonra": sha256_file(K.TEACH), "kontrol_sha256_sonra": sha256_file(CTRL / "final.pt"),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(K.TEACH) == K.TEACH_SHA


def cmd_report(a):
    from sklearn.metrics import roc_auc_score

    from course_res384_threshold import five_class
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    cc = reg["ilerleme_sarti"]["sayisal"]
    ds = K.dev_sets()
    src = {"aday": {k: OUT / f"runs/aday_s{SEED}/gelistirme_{k}.csv" for k in ds},
           "kontrol": {k: CTRL / f"gelistirme_{k}.csv" for k in ds},
           "referans": {k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv") for k in ds}}
    res, rows, auc = {}, [], {}
    for mn, fs in src.items():
        res[mn], auc[mn] = {}, {}
        for k, f in fs.items():
            o = pd.read_csv(f).set_index("image").loc[ds[k].image].reset_index()
            assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            cm = np.zeros((5, 5), int)
            np.add.at(cm, (y, p), 1)
            res[mn][k] = cm
            auc[mn][k] = float(roc_auc_score(y >= 2, o[P[2:]].sum(1)))
            for c in range(5):
                n, d = int(cm[c].sum()), int(cm[c, c])
                rows.append({"model": mn, "kaynak": k, "evre": c, "dogru": d, "toplam": n, "recall": d / n,
                             "precision": d / cm[:, c].sum() if cm[:, c].sum() else None, "yuzde80e_kalan": max(0, math.ceil(0.8 * n) - d)})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    ae, aa = res["aday"]["eyepacs"], res["aday"]["aptos"]
    assert int(res["kontrol"]["eyepacs"][2, 2]) == cc["kontrol_e2"] and int(res["kontrol"]["eyepacs"][1, 1]) == cc["kontrol_e1"]
    P1 = bool(ae[2, 2] >= cc["aday_e2_en_az"])
    P2 = bool(ae[1, 1] >= cc["aday_e1_en_az"])
    P3 = bool(aa[0, 0] >= GUARD["aptos_e0"] and aa[2, 2] >= GUARD["aptos_e2"])
    yon = {mn: {"e2_tam2": int(res[mn]["eyepacs"][2, 2]), "e2_to_0_1": int(res[mn]["eyepacs"][2, :2].sum()),
                "e2_to_3_4": int(res[mn]["eyepacs"][2, 3:].sum()), "e1_to_2_3_4": int(res[mn]["eyepacs"][1, 2:].sum()),
                "e1_tam1": int(res[mn]["eyepacs"][1, 1])} for mn in src}
    dec = {"seed": SEED, "lambda": LAM, "P1_evre2": P1, "P2_evre1_koruma": P2, "P3_APTOS_koruma": P3, "ilerleme_sarti_gecti": P1 and P2 and P3,
           "esikler": cc, "eyepacs_yonler": yon, "yardimci_gorev_auc_h_ge2_BILGI": auc,
           "her_evre_80": {mn: {k: bool(all(res[mn][k][c, c] >= math.ceil(0.8 * res[mn][k][c].sum()) for c in range(5))) for k in ds} for mn in src},
           "cm": {mn: {k: res[mn][k].tolist() for k in ds} for mn in src},
           "referans_sha256": sha256_file(M.REF_CKPT), "kontrol_sha256": sha256_file(CTRL / "final.pt"),
           "not": "geliştirme doğrulaması; testler kullanılmadı; tohum 42 sonrası durulur; λ/eşik taraması yapılmaz",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=int)), OUT / "KARAR_s42.json")
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="dogru").astype(int).astype(str)
          + "/" + T.pivot_table(index=["kaynak", "evre"], columns="model", values="toplam").astype(int).astype(str))
    print(json.dumps({k: v for k, v in dec.items() if k != "cm"}, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("register")
    sp.add_parser("train")
    sp.add_parser("report")
    a = ap.parse_args()
    {"register": cmd_register, "train": cmd_train, "report": cmd_report}[a.cmd](a)
