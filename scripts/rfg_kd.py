"""Öğretmen koruma pilotu (tohum 42): TEK fark = adayda, öğretmenin doğru sınıflandırdığı EyePACS eğitim görüntülerinde
öğretmen olasılıklarını korumaya yönelik ek kayıp (sıcaklıklı KL).

Öğretmen: sabit bdec3295… (ek veri pilotunun 1. aşama checkpoint'i; eval modu, gradyan yok).
Kontrol ve aday: aynı başlangıç (bdec3295…), aynı eğitim görüntüleri (EyePACS 4.800 = rfg_addata 1. aşama eğitim listesi;
APTOS 1.201 = rfg_addata 2. aşama eğitim listesi), aynı sabit batch dizisi, aynı veri artırma tohumu, aynı adım bütçesi,
gerçek evre etiketleriyle Focal γ=2 (sınıf ağırlığı yok). Referans bf4829fa… ve 0,12896332 kuralı değişmez.
Karar: EyePACS 1.899 + APTOS 352 geliştirme doğrulaması, sabit kural. Testler kullanılmaz.

  teacher | register | train --cond {kontrol,aday} | report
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
import course_rfg as C  # noqa: E402
import course_rfg_lr as L  # noqa: E402
import rfg_addata as AD  # noqa: E402

OUT = resolve("outputs/rfg_kd")
SEED = 42
THR = 0.12896332144737244
TEACH = resolve("outputs/rfg_addata/runs/s42/asama1/runs/R-FL/best.pt")
TEACH_SHA = "bdec329532ca00fe52d929344e915a368556cf17cdfd5609ca3e81199d31efc9"
STEPS, BATCH, WARMUP, EVAL_EVERY = 3000, 16, 150, 300
KD_W, KD_T = 1.0, 2.0
MIN_TEACH = 50  # bir evrede öğretmen örneği bundan azsa eğitim başlamaz
GUARD = {"aptos_e0": 181, "aptos_e2": 76}
MARGIN = 0.05
P = [f"prob_{k}" for k in range(5)]
DEVC = Path("C:/dr_data/processed/rfg_eyemix/392")


def train_df():
    m1, m2 = AD.manifests()
    e = m1[m1.split == "train"][["image", "label", "cached_path", "patient_id"]].assign(kaynak="eyepacs")
    a = m2[m2.split == "train"][["image", "label", "cached_path", "patient_id"]].assign(kaynak="aptos")
    return pd.concat([e, a], ignore_index=True)


def dev_sets():
    v = pd.read_csv(resolve("outputs/rfg_eyemix/veri.csv"))
    v = v[v.rol == "dogrulama"].copy()
    v["cached_path"] = [str(DEVC / f"{i}.png") for i in v.image]
    v["patient_id"] = v.patient_id.fillna(-1).astype(int)
    return {k: v[v.kaynak == k].reset_index(drop=True) for k in ("eyepacs", "aptos")}


def load_model(path, dev):
    import torch
    C.patch_norm()
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    return m.to(dev)


def cmd_teacher(a):
    """Öğretmenin EyePACS eğitim görüntülerindeki (artırmasız) olasılıkları; doğru kuralı: argmax == gerçek evre."""
    import torch

    from drgrade.evaluate import _predict_df
    import course_res512 as X
    OUT.mkdir(parents=True, exist_ok=True)
    assert sha256_file(TEACH) == TEACH_SHA
    df = train_df()
    e = df[df.kaynak == "eyepacs"]
    dev = torch.device("cuda")
    m = load_model(TEACH, dev).eval()
    o = _predict_df(m, e[["image", "label", "cached_path", "patient_id"]], "softmax", X.cfg_for(392, 42, 4), dev, True)
    o = o.set_index("image").loc[e.image].reset_index()
    o["ogretmen_dogru"] = o[P].to_numpy().argmax(1) == o.y_true.to_numpy()
    o.to_csv(OUT / "ogretmen_eyepacs_egitim.csv", index=False)
    print(o.groupby("y_true").ogretmen_dogru.agg(["sum", "count"]))


def batch_sequence(n):
    rng = np.random.default_rng(SEED)
    need = STEPS * BATCH
    seq = np.concatenate([rng.permutation(n) for _ in range(math.ceil(need / n))])[:need]
    return seq.reshape(STEPS, BATCH)


def cmd_register(a):
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(TEACH) == TEACH_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    df = train_df()
    t = pd.read_csv(OUT / "ogretmen_eyepacs_egitim.csv")
    e = df[df.kaynak == "eyepacs"].reset_index(drop=True)
    assert (t.image == e.image).all()
    cnt = {int(g): {"egitim_goruntu": int((t.y_true == g).sum()), "ogretmen_dogru": int(t[t.y_true == g].ogretmen_dogru.sum())} for g in range(5)}
    yetersiz = [g for g, c in cnt.items() if c["ogretmen_dogru"] < MIN_TEACH]
    seq = batch_sequence(len(df))
    np.save(OUT / "batch_dizisi.npy", seq)
    kd_mask = np.zeros(len(df), bool)
    kd_mask[: len(e)] = t.ogretmen_dogru.to_numpy()
    np.save(OUT / "kd_maske.npy", kd_mask)
    flat = seq.ravel()
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "onceki_kayit_taramasi": "scripts/, src/, outputs/ (json, md), configs/ içinde distil/öğretmen/teacher/KD/KL/LwF araması: eşleşme yok → karşılaştırma yeni",
        "ogretmen": {"checkpoint": str(TEACH.relative_to(resolve("."))), "sha256": TEACH_SHA, "mod": "eval, gradyan yok, aynı artırılmış girdi üzerinde"},
        "baslangic": "kontrol ve aday aynı: bdec3295…",
        "tek_fark": f"aday kaybı = Focal(gerçek etiket) + {KD_W} · T² · KL(softmax(öğretmen/T) ‖ softmax(öğrenci/T)), T = {KD_T}; "
                    "KL yalnızca maskeli örneklerde (EyePACS ve öğretmen doğru), toplamı batch boyutuna (16) bölünür. Kontrolde ek kayıp 0.",
        "ogretmen_dogru_kurali": "öğretmenin artırmasız 392 önbellek görüntüsündeki argmax tahmini == gerçek evre (eğitimden önce bir kez hesaplanır)",
        "ogretmen_ornek_sayilari": cnt, "yeterlilik_esigi": MIN_TEACH, "yetersiz_evreler": yetersiz,
        "egitim_verisi": {"eyepacs": int(len(e)), "aptos": int((df.kaynak == "aptos").sum()),
                          "eyepacs_evre": e.label.value_counts().sort_index().to_dict(),
                          "aptos_evre": df[df.kaynak == "aptos"].label.value_counts().sort_index().to_dict(),
                          "kaynak": "rfg_addata manifestleri (1. aşama EyePACS eğitim 4.800, 2. aşama APTOS eğitim 1.201)"},
        "iki_kosulda_ayni": {"adim": STEPS, "batch": BATCH, "batch_dizisi": "tohum 42 ile birleşik listenin art arda permütasyonları (doğal oran, ağırlıklı örnekleme yok)",
                             "batch_dizisi_sha256": sha256_file(OUT / "batch_dizisi.npy"),
                             "cekilen_eyepacs_oran": float((flat < len(e)).mean()), "kd_maske_sha256": sha256_file(OUT / "kd_maske.npy"),
                             "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; {WARMUP} adım doğrusal ısınma, sonra sabit",
                             "kayip": "Focal γ=2, sınıf ağırlığı yok", "artirma": "hflip + 15°, aynı tohumlu DataLoader", "amp": True},
        "checkpoint_secimi": f"son adım ({STEPS}); seçim yok. Her {EVAL_EVERY} adımdaki geliştirme ölçümleri yalnızca bilgi için kaydedilir.",
        "karar_verisi": "EyePACS doğrulama 1.899 + APTOS doğrulama 352 (geliştirme doğrulaması); sabit five_class t=0,12896332",
        "ilerleme_sarti": {
            "S1_birincil": f"on kaynak–evre çiftindeki en düşük recall: aday ≥ kontrol + {MARGIN} VE aday ≥ referans + {MARGIN}",
            "S2_APTOS_koruma": f"aday APTOS evre 0 ≥ {GUARD['aptos_e0']}/183 ve evre 2 ≥ {GUARD['aptos_e2']}/91",
            "gecis": "S1 ∧ S2; geçse de geçmese de tohum 42 sonrası durulur"},
        "ek_rapor": "EyePACS evre 3: recall, precision, 2→3 ve 4→3 sayıları (aday, kontrol, referans); her iki kaynakta on hücre doğru/toplam",
        "hedef_ayri": "her evrede %80 hedefi ayrı raporlanır; ilerleme şartını geçmek hedefe ulaşmak demek değildir",
        "referans": {"sha256": M.REF_SHA, "uzerine_yazilmaz": True},
        "kapali": "APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662; yeni veri indirilmez"}
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("ogretmen_ornek_sayilari", "yetersiz_evreler")}, ensure_ascii=False, indent=1, default=int))
    if yetersiz:
        print("YETERSİZ ÖĞRETMEN ÖRNEĞİ: eğitim başlatılmaz")
        sys.exit(3)


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    import course_res512 as X
    import drgrade.data as D
    from drgrade.losses import build_loss
    from drgrade.utils import set_seed
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert not reg["yetersiz_evreler"]
    assert sha256_file(TEACH) == TEACH_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    assert sha256_file(OUT / "batch_dizisi.npy") == reg["iki_kosulda_ayni"]["batch_dizisi_sha256"]
    assert sha256_file(OUT / "kd_maske.npy") == reg["iki_kosulda_ayni"]["kd_maske_sha256"]
    cond = a.cond
    rd = OUT / "runs" / f"{cond}_s{SEED}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    df = train_df()
    seq = np.load(OUT / "batch_dizisi.npy")
    kd_mask = torch.from_numpy(np.load(OUT / "kd_maske.npy"))
    set_seed(SEED, True)
    cfg = X.cfg_for(392, SEED, 4)
    dev = torch.device("cuda")
    m = load_model(TEACH, dev)
    teacher = load_model(TEACH, dev).eval() if cond == "aday" else None
    if teacher is not None:
        for p in teacher.parameters():
            p.requires_grad_(False)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD]
    crit = build_loss("focal", None, cfg["train"]).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(D.FundusDataset(df[["image", "label", "cached_path"]], D.build_transform(True, cfg)), batch_sampler=[list(b) for b in seq],
                        num_workers=4, pin_memory=True, worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)
    ds = dev_sets()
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
    hist, step, rl, rk, nk, t0 = [], 0, 0.0, 0.0, 0, time.time()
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
        kd = torch.zeros((), device=dev)
        msk = kd_mask[idx].to(dev)
        if teacher is not None and bool(msk.any()):
            with torch.no_grad(), torch.autocast("cuda"):
                tl = teacher(x)
            tl, sl = tl.float()[msk], logits.float()[msk]
            kl = F.kl_div(F.log_softmax(sl / KD_T, 1), F.softmax(tl / KD_T, 1), reduction="none").sum(1)
            kd = KD_W * KD_T ** 2 * kl.sum() / x.shape[0]
        total = loss + kd
        scaler.scale(total).backward()
        scaler.step(opt)
        scaler.update()
        rl += loss.item()
        rk += float(kd)
        nk += int(msk.sum())
        step += 1
        if step % EVAL_EVERY == 0:
            h, _ = evaluate(step)
            h.update({"focal": rl / EVAL_EVERY, "kd": rk / EVAL_EVERY, "kd_ornek": nk})
            rl, rk, nk = 0.0, 0.0, 0
            hist.append(h)
            print(f"[{cond}] adım {step} focal {h['focal']:.4f} kd {h['kd']:.4f} EyePACS {h['eyepacs_dogru']} APTOS {h['aptos_dogru']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    assert step == STEPS
    torch.save({"model": m.state_dict(), "step": step, "cond": cond, "seed": SEED}, rd / "final.pt")
    _, out = evaluate(step)
    for k, o in out.items():
        o.to_csv(rd / f"gelistirme_{k}.csv", index=False)
    assert seen_idx[0] == [int(i) for i in seq[0]]
    save_json({"cond": cond, "steps": step, "ilk_batch_dizi_ile_ayni": True, "final_sha256": sha256_file(rd / "final.pt"),
               "seconds": round(time.time() - t0), "referans_sha256_sonra": sha256_file(M.REF_CKPT), "ogretmen_sha256_sonra": sha256_file(TEACH),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(TEACH) == TEACH_SHA


def cmd_report(a):
    from course_res384_threshold import five_class
    ds = dev_sets()
    src = {"aday": {k: OUT / f"runs/aday_s{SEED}/gelistirme_{k}.csv" for k in ds},
           "kontrol": {k: OUT / f"runs/kontrol_s{SEED}/gelistirme_{k}.csv" for k in ds},
           "referans": {k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv") for k in ds}}
    res, rows = {}, []
    for mn, fs in src.items():
        res[mn] = {}
        for k, f in fs.items():
            o = pd.read_csv(f).set_index("image").loc[ds[k].image].reset_index()
            assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            cm = np.zeros((5, 5), int)
            np.add.at(cm, (y, p), 1)
            res[mn][k] = cm
            for c in range(5):
                n, d = int(cm[c].sum()), int(cm[c, c])
                rows.append({"model": mn, "kaynak": k, "evre": c, "dogru": d, "toplam": n, "recall": d / n,
                             "precision": d / cm[:, c].sum() if cm[:, c].sum() else None, "yuzde80e_kalan": max(0, math.ceil(0.8 * n) - d)})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    mins = {mn: T[T.model == mn].sort_values("recall").iloc[0] for mn in src}
    acm = res["aday"]["aptos"]
    S1 = bool(mins["aday"].recall >= mins["kontrol"].recall + MARGIN and mins["aday"].recall >= mins["referans"].recall + MARGIN)
    S2 = bool(acm[0, 0] >= GUARD["aptos_e0"] and acm[2, 2] >= GUARD["aptos_e2"])
    e3 = {mn: {"recall": float(res[mn]["eyepacs"][3, 3] / res[mn]["eyepacs"][3].sum()),
               "precision": float(res[mn]["eyepacs"][3, 3] / max(res[mn]["eyepacs"][:, 3].sum(), 1)),
               "evre3_tahmin_toplam": int(res[mn]["eyepacs"][:, 3].sum()),
               "2_to_3": int(res[mn]["eyepacs"][2, 3]), "4_to_3": int(res[mn]["eyepacs"][4, 3])} for mn in src}
    hedef80 = {mn: {k: bool(all(T[(T.model == mn) & (T.kaynak == k)].recall >= 0.8)) for k in ds} for mn in src}
    dec = {"seed": SEED, "S1_birincil": S1, "S2_APTOS_koruma": S2, "ilerleme_sarti_gecti": S1 and S2,
           "en_dusuk": {mn: {"recall": float(r.recall), "yer": f"{r.kaynak} evre {r.evre}"} for mn, r in mins.items()},
           "eyepacs_evre3": e3, "her_evre_80": hedef80, "cm": {mn: {k: v.tolist() for k, v in d.items()} for mn, d in res.items()},
           "referans_sha256": sha256_file(M.REF_CKPT), "ogretmen_sha256": sha256_file(TEACH),
           "not": "geliştirme doğrulaması; testler kullanılmadı; tohum 42 sonrası durulur", "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    T["s"] = T.dogru.astype(str) + "/" + T.toplam.astype(str)
    pd.set_option("display.width", 220)
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first").to_string())
    print(json.dumps({k: dec[k] for k in ("S1_birincil", "S2_APTOS_koruma", "ilerleme_sarti_gecti", "en_dusuk", "eyepacs_evre3", "her_evre_80")},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher", "register", "train", "report"])
    ap.add_argument("--cond", choices=["kontrol", "aday"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
