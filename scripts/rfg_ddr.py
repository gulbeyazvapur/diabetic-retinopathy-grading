"""DDR görüntü kaynağı pilotu (tohum 42): TEK fark = adayda önceden seçilmiş bazı EyePACS evre 1 / evre 3 batch yerlerinde
aynı evreden DDR görüntüsü kullanılır. Adım başına evre dizisi iki koşulda birebir aynıdır.

Kontrol ve aday: referansın (bf4829fa…) bir KOPYASINDAN başlar; EyePACS 4.800 + APTOS 1.201 eğitim listeleri (rfg_addata manifestleri),
kayıtlı batch dizisi rfg_kd/batch_dizisi.npy (3.000 × 16), 392 ön işleme (crop_pad_resize), artırma hflip + 15° (aynı tohumlu DataLoader),
AdamW omurga 1e-5 / başlık 1e-4, wd 1e-2, 150 adım ısınma, Focal γ=2 beş sınıf, AMP, 3.000 adım, son adım değerlendirmesi.
Karar: EyePACS 1.899 + APTOS 352 geliştirme doğrulaması, sabit five_class t = 0,12896332. Test tahmini alınmaz.

  prepare | register | train --cond {kontrol,aday} | report
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import course_rfg_lr as L  # noqa: E402
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/rfg_ddr")
CACHE = Path("C:/dr_data/processed/rfg_ddr")
START = CACHE / "baslangic_referans_kopya.pt"
DDR_LIST = resolve("outputs/ddr_hazirlik/ddr_g13_egitim_listesi.csv")
SEED, THR, SIZE = 42, K.THR, 392
STEPS, BATCH, WARMUP, EVAL_EVERY = K.STEPS, K.BATCH, K.WARMUP, K.EVAL_EVERY
SEQ = K.OUT / "batch_dizisi.npy"
SEQ_SHA = json.load(open(K.OUT / "PREREGISTRATION.json", encoding="utf-8"))["iki_kosulda_ayni"]["batch_dizisi_sha256"]
FRAC = {1: (306, 1922), 3: (115, 743)}  # DDR net / (EyePACS havuzu + DDR net)
MARGIN = 0.05
E0_MIN = 410  # EyePACS evre 0: referans 442/744; koruma payı 6/138 aynı ölçekte → 442 − round(744·6/138) = 410
GUARD = K.GUARD  # APTOS evre 0 ≥ 181/183, evre 2 ≥ 76/91
P = K.P
BOOT, BOOT_SEED = 2000, 2026


def ddr_df():
    d = pd.read_csv(DDR_LIST)
    d["cached_path"] = [str(CACHE / str(SIZE) / f"{i}.png") for i in d.image]
    d["patient_id"] = -1
    return d.assign(kaynak="ddr")[["image", "label", "cached_path", "patient_id", "kaynak"]]


def full_df():
    """Kontrol listesi (EyePACS 4.800 + APTOS 1.201) + sona eklenen DDR; kontrol DDR indekslerine hiç erişmez."""
    return pd.concat([K.train_df(), ddr_df()], ignore_index=True)


def cmd_prepare(a):
    from drgrade.preprocess import crop_pad_resize
    OUT.mkdir(parents=True, exist_ok=True)
    (CACHE / str(SIZE)).mkdir(parents=True, exist_ok=True)
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    if not START.exists():
        shutil.copyfile(M.REF_CKPT, START)
    assert sha256_file(START) == M.REF_SHA
    d = pd.read_csv(DDR_LIST)
    for i, p in zip(d.image, d.path):
        o = CACHE / str(SIZE) / f"{i}.png"
        if not o.exists():
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            assert img is not None, p
            cv2.imwrite(str(o), crop_pad_resize(img, SIZE))
    print("DDR önbellek:", len(d), d.label.value_counts().to_dict())


def cmd_register(a):
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(START) == M.REF_SHA
    assert sha256_file(SEQ) == SEQ_SHA
    df = full_df()
    n0 = len(K.train_df())
    assert all(Path(p).exists() for p in df.cached_path)
    seq = np.load(SEQ)
    assert seq.max() < n0
    lab, src = df.label.to_numpy(), df.kaynak.to_numpy()
    flat = seq.ravel().copy()
    rng = np.random.default_rng(SEED)
    sec = {}
    for g in (1, 3):
        pos = np.where((src[flat] == "eyepacs") & (lab[flat] == g))[0]
        num, den = FRAC[g]
        k = int(round(len(pos) * num / den))
        chosen = np.sort(rng.choice(pos, k, replace=False))
        pool = np.where((src == "ddr") & (lab == g))[0]
        assert len(pool) == num, (g, len(pool))
        fill = np.concatenate([rng.permutation(pool) for _ in range(math.ceil(k / len(pool)))])[:k]
        flat[chosen] = fill
        sec[g] = {"eyepacs_yer_sayisi": int(len(pos)), "oran": f"{num}/{den}", "degisen_yer": int(k),
                  "farkli_ddr_goruntu_planlanan": int(len(np.unique(fill))), "ddr_havuzu": int(len(pool)),
                  "goruntu_basina_kullanim": {"min": int(np.bincount(fill - pool.min(), minlength=len(pool)).min()),
                                              "max": int(np.bincount(fill - pool.min(), minlength=len(pool)).max())}}
    aseq = flat.reshape(seq.shape)
    assert (lab[aseq] == lab[seq]).all()  # her adımda evre dizisi aynı
    assert ((src[seq] == "aptos") == (src[aseq] == "aptos")).all() and (aseq[src[seq] == "aptos"] == seq[src[seq] == "aptos"]).all()
    diff = aseq != seq
    assert set(lab[seq][diff]) <= {1, 3}
    np.save(OUT / "aday_batch_dizisi.npy", aseq)
    df.to_csv(OUT / "egitim_listesi_birlesik.csv", index=False)
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "soru": "Aynı tarif ve aynı adım evre dizisinde, EyePACS evre 1/3 görüntülerinin bir kısmının yerine DDR evre 1/3 görüntüsü kullanmak "
                "EyePACS doğrulamasında evre 1 ve 3 recall'unu artırıyor mu?",
        "kontrol_yeniden_kullanimi": {
            "karar": "yeni kontrol çalıştırılır",
            "rfg_kd_kontrol_s42": "başlangıç bdec3295… (referans değil) → eşleşmez",
            "rfg_aux": "kontrolü rfg_kd kontrol_s42 → eşleşmez",
            "rfg_ma_kontrol_s42": "başlangıç referans kopyası ama her adımda 4 IDRiD görüntüsü ileri geçiş + MA başlığı (λ=0) → veri listesi ve eğitim ayarı farklı → eşleşmez"},
        "baslangic": {"dosya": str(START), "sha256": M.REF_SHA, "not": "referans kopyası; referans dosyasının üzerine yazılmaz"},
        "egitim_verisi": {"kontrol": "EyePACS 4.800 (evre 1: 1.616, evre 3: 628) + APTOS 1.201 (rfg_addata manifestleri)",
                          "ddr": {"liste": "outputs/ddr_hazirlik/ddr_g13_egitim_listesi.csv", "sha256": sha256_file(DDR_LIST),
                                  "evre1": int(((src == "ddr") & (lab == 1)).sum()), "evre3": int(((src == "ddr") & (lab == 3)).sum()),
                                  "on_isleme": "crop_pad_resize 392 (projeyle aynı), PNG önbellek"},
                          "birlesik_liste_sha256": sha256_file(OUT / "egitim_listesi_birlesik.csv")},
        "tek_fark": "adayın batch dizisinde önceden seçilmiş EyePACS evre 1 ve evre 3 yerleri aynı evreden DDR görüntüsüyle değiştirilir; "
                    "APTOS yerleri ve diğer evreler aynı; her adımın evre dizisi birebir aynı; kayıp, optimizer, artırma tohumu, adım bütçesi aynı",
        "secim": {"kural": "tohum 42 rng: her evrede EyePACS yerlerinden round(n · oran) yer yerine konmadan seçilir; "
                           "DDR görüntüleri art arda permütasyonlarla dağıtılır (her görüntü eşit sıklığa yakın)",
                  "evre": sec, "kontrol_batch_dizisi_sha256": SEQ_SHA, "aday_batch_dizisi_sha256": sha256_file(OUT / "aday_batch_dizisi.npy"),
                  "degisen_yer_toplam": int(diff.sum())},
        "iki_kosulda_ayni": {"adim": STEPS, "batch": BATCH, "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; {WARMUP} adım ısınma",
                             "kayip": "Focal γ=2 beş sınıf, sınıf ağırlığı yok", "artirma": "hflip + 15°, aynı tohumlu DataLoader", "amp": True,
                             "cozunurluk": SIZE},
        "checkpoint_secimi": f"son adım ({STEPS}); her {EVAL_EVERY} adımdaki ölçümler yalnız bilgi",
        "karar_verisi": "EyePACS doğrulama 1.899 (965 hasta) + APTOS doğrulama 352; sabit five_class t = 0,12896332144737244",
        "ilerleme_sarti": {
            "P1_birincil": f"EyePACS doğrulamada min(evre 1 recall, evre 3 recall): aday ≥ kontrol + {MARGIN}",
            "P2_EyePACS_evre0_koruma": f"aday EyePACS evre 0 doğru ≥ {E0_MIN}/744 (referans 442/744; koruma payı 6/138 aynı ölçekte = 32)",
            "P3_APTOS_koruma": f"aday APTOS evre 0 ≥ {GUARD['aptos_e0']}/183 ve evre 2 ≥ {GUARD['aptos_e2']}/91",
            "gecis": "P1 ∧ P2 ∧ P3. Tek tohumluk geçiş yalnızca tekrar denemeye gerekçedir; tohum 42 sonucu çıkınca durulur."},
        "ek_rapor": "evre 1 ve 3 farkı ayrı (aday − kontrol), hasta düzeyinde eşleştirilmiş bootstrap %95 GA (2.000, tohum 2026, yalnız bilgi); "
                    "aday/kontrol/referans on hücre doğru/toplam + recall; EyePACS evre 1 ve 3 precision; kullanılan farklı DDR görüntü sayısı",
        "hedef_ayri": "her kaynağın beş evresinde %80 recall hedefi ayrı soru olarak raporlanır",
        "referans": {"sha256": M.REF_SHA, "uzerine_yazilmaz": True},
        "kapali": "APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662: tahmin alınmaz; DDR yalnız eğitim kaynağı"}
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps(reg["secim"], ensure_ascii=False, indent=1, default=int))


def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader

    import course_res512 as X
    import drgrade.data as D
    from drgrade.evaluate import _predict_df
    from drgrade.losses import build_loss
    from drgrade.utils import set_seed
    from course_res384_threshold import five_class
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(START) == M.REF_SHA
    assert sha256_file(SEQ) == reg["secim"]["kontrol_batch_dizisi_sha256"]
    assert sha256_file(OUT / "aday_batch_dizisi.npy") == reg["secim"]["aday_batch_dizisi_sha256"]
    assert sha256_file(OUT / "egitim_listesi_birlesik.csv") == reg["egitim_verisi"]["birlesik_liste_sha256"]
    cond = a.cond
    rd = OUT / "runs" / f"{cond}_s{SEED}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "egitim_listesi_birlesik.csv")
    seq = np.load(SEQ if cond == "kontrol" else OUT / "aday_batch_dizisi.npy")
    set_seed(SEED, True)
    cfg = X.cfg_for(SIZE, SEED, 4)
    dev = torch.device("cuda")
    m = K.load_model(START, dev)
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

    def evaluate(step):
        m.eval()
        out = {k: _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[d.image].reset_index()
               for k, d in ds.items()}
        m.train()
        h = {"step": step}
        for k, o in out.items():
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            h[f"{k}_dogru"] = [int(((y == c) & (p == c)).sum()) for c in range(5)]
        return h, out
    hist, step, rl, t0 = [], 0, 0.0, time.time()
    seen = np.zeros(len(df), np.int64)
    ok_labels = True
    lab = df.label.to_numpy()
    m.train()
    for x, y, idx in loader:
        if step < WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / WARMUP
        ii = idx.numpy()
        ok_labels &= bool((ii == seq[step]).all()) and bool((y.numpy() == lab[seq[step]]).all())
        np.add.at(seen, ii, 1)
        opt.zero_grad(set_to_none=True)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda"):
            logits = m(x)
        loss = crit(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        rl += loss.item()
        step += 1
        if step % EVAL_EVERY == 0:
            h, _ = evaluate(step)
            h["focal"] = rl / EVAL_EVERY
            rl = 0.0
            hist.append(h)
            print(f"[{cond}] adım {step} focal {h['focal']:.4f} EyePACS {h['eyepacs_dogru']} APTOS {h['aptos_dogru']} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    assert step == STEPS and ok_labels
    torch.save({"model": m.state_dict(), "step": step, "cond": cond, "seed": SEED}, rd / "final.pt")
    _, out = evaluate(step)
    for k, o in out.items():
        o.to_csv(rd / f"gelistirme_{k}.csv", index=False)
    src = df.kaynak.to_numpy()
    used = {f"evre{g}": int(((seen > 0) & (src == "ddr") & (lab == g)).sum()) for g in (1, 3)}
    save_json({"cond": cond, "steps": step, "batch_dizisi_ve_etiketler_birebir": ok_labels, "final_sha256": sha256_file(rd / "final.pt"),
               "kullanilan_farkli_ddr_goruntu": used, "ddr_ornek_cekimi": int(seen[src == "ddr"].sum()),
               "kullanilan_farkli_eyepacs": int(((seen > 0) & (src == "eyepacs")).sum()),
               "seconds": round(time.time() - t0), "referans_sha256_sonra": sha256_file(M.REF_CKPT), "baslangic_kopya_sha256_sonra": sha256_file(START),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA


def cmd_report(a):
    from course_res384_threshold import five_class
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    ds = K.dev_sets()
    src = {"aday": {k: OUT / f"runs/aday_s{SEED}/gelistirme_{k}.csv" for k in ds},
           "kontrol": {k: OUT / f"runs/kontrol_s{SEED}/gelistirme_{k}.csv" for k in ds},
           "referans": {k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv") for k in ds}}
    res, pred, rows = {}, {}, []
    for mn, fs in src.items():
        res[mn], pred[mn] = {}, {}
        for k, f in fs.items():
            o = pd.read_csv(f).set_index("image").loc[ds[k].image].reset_index()
            assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            pred[mn][k] = p
            cm = np.zeros((5, 5), int)
            np.add.at(cm, (y, p), 1)
            res[mn][k] = cm
            for c in range(5):
                n, d = int(cm[c].sum()), int(cm[c, c])
                rows.append({"model": mn, "kaynak": k, "evre": c, "dogru": d, "toplam": n, "recall": d / n,
                             "precision": d / cm[:, c].sum() if cm[:, c].sum() else None, "yuzde80e_kalan": max(0, math.ceil(0.8 * n) - d)})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    rec = lambda mn, g: res[mn]["eyepacs"][g, g] / res[mn]["eyepacs"][g].sum()  # noqa: E731
    mins = {mn: min(rec(mn, 1), rec(mn, 3)) for mn in src}
    acm, ecm = res["aday"]["aptos"], res["aday"]["eyepacs"]
    P1 = bool(mins["aday"] >= mins["kontrol"] + MARGIN)
    P2 = bool(ecm[0, 0] >= E0_MIN)
    P3 = bool(acm[0, 0] >= GUARD["aptos_e0"] and acm[2, 2] >= GUARD["aptos_e2"])
    # hasta düzeyinde eşleştirilmiş bootstrap (bilgi)
    e = ds["eyepacs"]
    y = e.label.to_numpy()
    pid = pd.factorize(e.patient_id)[0]
    npat = pid.max() + 1
    rng = np.random.default_rng(BOOT_SEED)
    hit = {mn: (pred[mn]["eyepacs"] == y) for mn in ("aday", "kontrol")}
    B = {"evre1": [], "evre3": [], "min13": []}
    for _ in range(BOOT):
        w = np.bincount(rng.integers(0, npat, npat), minlength=npat)[pid]
        r = {mn: {g: (w * hit[mn] * (y == g)).sum() / max((w * (y == g)).sum(), 1) for g in (1, 3)} for mn in hit}
        B["evre1"].append(r["aday"][1] - r["kontrol"][1])
        B["evre3"].append(r["aday"][3] - r["kontrol"][3])
        B["min13"].append(min(r["aday"][1], r["aday"][3]) - min(r["kontrol"][1], r["kontrol"][3]))
    ci = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in B.items()}
    fark = {"evre1": float(rec("aday", 1) - rec("kontrol", 1)), "evre3": float(rec("aday", 3) - rec("kontrol", 3)),
            "min13": float(mins["aday"] - mins["kontrol"])}
    prec = {mn: {f"evre{g}": float(res[mn]["eyepacs"][g, g] / max(res[mn]["eyepacs"][:, g].sum(), 1)) for g in (1, 3)} for mn in src}
    hedef80 = {mn: {k: bool(all(T[(T.model == mn) & (T.kaynak == k)].recall >= 0.8)) for k in ds} for mn in src}
    done = json.load(open(OUT / f"runs/aday_s{SEED}/DONE.json", encoding="utf-8"))
    dec = {"seed": SEED, "P1_birincil": P1, "P2_EyePACS_evre0": P2, "P3_APTOS_koruma": P3, "ilerleme_sarti_gecti": P1 and P2 and P3,
           "min_evre13_recall": {mn: float(v) for mn, v in mins.items()}, "aday_eksi_kontrol": fark, "bootstrap_95GA_bilgi": ci,
           "eyepacs_precision": prec, "her_evre_80": hedef80, "kullanilan_farkli_ddr": done["kullanilan_farkli_ddr_goruntu"],
           "cm": {mn: {k: v.tolist() for k, v in d.items()} for mn, d in res.items()},
           "referans_sha256": sha256_file(M.REF_CKPT), "on_kayit_zamani": reg["registered_at"],
           "not": "geliştirme doğrulaması; test tahmini alınmadı; tek tohum: geçiş yalnız tekrar denemeye gerekçe; tohum 42 sonrası durulur",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    T["s"] = T.dogru.astype(str) + "/" + T.toplam.astype(str) + " (" + (100 * T.recall).round(1).astype(str) + ")"
    pd.set_option("display.width", 220)
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first")[["aday", "kontrol", "referans"]].to_string())
    print(json.dumps({k: dec[k] for k in ("P1_birincil", "P2_EyePACS_evre0", "P3_APTOS_koruma", "ilerleme_sarti_gecti", "min_evre13_recall",
                                          "aday_eksi_kontrol", "bootstrap_95GA_bilgi", "eyepacs_precision", "her_evre_80", "kullanilan_farkli_ddr")},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "register", "train", "report"])
    ap.add_argument("--cond", choices=["kontrol", "aday"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
