"""Evre 3/4 veri eklemesi pilotu (tohum 42): 58 IDRiD evre 3 + 451 DDR evre 4 eğitim havuzuna katılır.

TEK fark: adayın batch dizisinde, önceden seçilmiş evre 3 ve evre 4 yerlerinde yeni görüntüler kullanılır. Yerler, yeni
görüntülerin genişletilmiş havuzdaki payıyla (evre 3: 58/791, evre 4: 451/883) kaynaktan bağımsız rastgele seçilir;
kontrol bu yerlerde mevcut havuzdan aynı evrede görüntü görür (kayıtlı dizi). Evre 0/1/2 yerleri ve diğer bütün yerler aynı.
Kontrol: rfg_ddr kontrol_s42 (aynı başlangıç bf4829fa…, aynı kayıtlı dizi 58f89d9c…, aynı tarif, aynı eğitim kodu, son adım)
→ eşleşme doğrulanıp yeniden kullanılır; yalnız aday eğitilir.
Değerlendirme: EyePACS 1.899 + APTOS 352 geliştirme; sabit five_class t = 0,12896332144737244, son adım. Test yok.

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

OUT = resolve("outputs/rfg_g34")
START = Path("C:/dr_data/processed/rfg_ddr/baslangic_referans_kopya.pt")
LIST = resolve("outputs/idrid_hazirlik_g3/egitim_listesi_kopya_ddr_g4_idrid_g3_YEREL.csv")
CTRL = resolve("outputs/rfg_ddr")
CTRL_RUN = CTRL / "runs/kontrol_s42"
SEED, THR, SIZE = 42, K.THR, 392
STEPS, BATCH, WARMUP, EVAL_EVERY = K.STEPS, K.BATCH, K.WARMUP, K.EVAL_EVERY
SEQ = K.OUT / "batch_dizisi.npy"
SEQ_SHA = "58f89d9c58b3b6ec5c3a4c3d024f810586fbe65aff8244d454cdfaaabc831939"
NEW = {3: "idrid", 4: "ddr"}
MARGIN = 0.05
CELLS4 = [("eyepacs", 3), ("eyepacs", 4), ("aptos", 3), ("aptos", 4)]
GUARD = K.GUARD
BOOT, BOOT_SEED = 2000, 2026
CTRL_FINAL_SHA = "f9ac1b067e9bccf91bf366adb7b5e78d8fb2615af9932e58d99f77d37bd4278d"


def control_match():
    """Kontrol yeniden kullanımı için tarif ve dizi eşleşmesini gerçekten doğrula."""
    reg = json.load(open(CTRL / "PREREGISTRATION.json", encoding="utf-8"))
    done = json.load(open(CTRL_RUN / "DONE.json", encoding="utf-8"))
    tr = K.train_df()
    b = pd.read_csv(CTRL / "egitim_listesi_birlesik.csv")
    c = pd.read_csv(LIST)
    cols = ["image", "label", "cached_path"]
    chk = {
        "baslangic_sha": reg["baslangic"]["sha256"] == M.REF_SHA and sha256_file(START) == M.REF_SHA,
        "batch_dizisi_sha": reg["secim"]["kontrol_batch_dizisi_sha256"] == SEQ_SHA and sha256_file(SEQ) == SEQ_SHA,
        "tarif": reg["iki_kosulda_ayni"] == {"adim": STEPS, "batch": BATCH,
                                             "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; {WARMUP} adım ısınma",
                                             "kayip": "Focal γ=2 beş sınıf, sınıf ağırlığı yok", "artirma": "hflip + 15°, aynı tohumlu DataLoader",
                                             "amp": True, "cozunurluk": SIZE},
        "checkpoint": reg["checkpoint_secimi"].startswith(f"son adım ({STEPS})"),
        "kontrol_dizisi_birebir_izlendi": bool(done["batch_dizisi_ve_etiketler_birebir"]) and done["steps"] == STEPS,
        "kontrol_yeni_goruntuye_erismedi": done["ddr_ornek_cekimi"] == 0,
        "kontrol_final_sha": sha256_file(CTRL_RUN / "final.pt") == CTRL_FINAL_SHA == done["final_sha256"],
        "kontrol_listesi_ilk_6001_ayni": b[cols].iloc[:6001].reset_index(drop=True).astype(str).equals(tr[cols].reset_index(drop=True).astype(str)),
        "aday_listesi_ilk_6001_ayni": c[cols].iloc[:6001].reset_index(drop=True).astype(str).equals(tr[cols].reset_index(drop=True).astype(str)),
        "egitim_kodu": "rfg_g34.cmd_train, rfg_ddr.cmd_train gövdesinin aynısı (yalnız liste/dizi yolları farklı)"}
    return chk


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    chk = control_match()
    assert all(v for k, v in chk.items() if k != "egitim_kodu"), chk
    tr = K.train_df()
    df = pd.read_csv(LIST)
    assert len(tr) == 6001 and len(df) == 6510 and df.image.is_unique
    fark = df.iloc[6001:]
    assert set(df.image) - set(tr.image) == set(fark.image) and set(tr.image) <= set(df.image) and len(fark) == 509
    assert (fark[fark.kaynak == "ddr"].label == 4).all() and (fark.kaynak == "ddr").sum() == 451
    assert (fark[fark.kaynak == "idrid"].label == 3).all() and (fark.kaynak == "idrid").sum() == 58
    assert all(Path(p).exists() for p in df.cached_path)
    seq = np.load(SEQ)
    assert seq.max() < 6001
    lab, src = df.label.to_numpy(), df.kaynak.to_numpy()
    flat = seq.ravel().copy()
    rng = np.random.default_rng(SEED)
    sec = {}
    for g in (3, 4):
        pos = np.where(lab[flat] == g)[0]
        pool = np.where(src == NEW[g])[0]
        mevcut = int(((lab == g) & np.isin(src, ["eyepacs", "aptos"])).sum())
        k = int(round(len(pos) * len(pool) / (mevcut + len(pool))))
        chosen = np.sort(rng.choice(pos, k, replace=False))
        fill = np.concatenate([rng.permutation(pool) for _ in range(math.ceil(k / len(pool)))])[:k]
        old_src = src[flat[chosen]]
        flat[chosen] = fill
        cnt = np.bincount(fill - pool.min(), minlength=len(pool))
        sec[g] = {"yeni_kaynak": NEW[g], "evre_yer_sayisi": int(len(pos)), "oran": f"{len(pool)}/{mevcut + len(pool)}",
                  "degisen_yer": int(k), "degisen_yerin_kontroldeki_kaynagi": {s: int((old_src == s).sum()) for s in ("eyepacs", "aptos")},
                  "farkli_yeni_goruntu_planlanan": int((cnt > 0).sum()), "yeni_havuz": int(len(pool)),
                  "goruntu_basina_gosterim": {"min": int(cnt.min()), "max": int(cnt.max())}}
    aseq = flat.reshape(seq.shape)
    assert (lab[aseq] == lab[seq]).all()
    diff = aseq != seq
    assert set(lab[seq][diff]) <= {3, 4} and (seq[lab[seq] <= 2] == aseq[lab[seq] <= 2]).all()
    np.save(OUT / "aday_batch_dizisi.npy", aseq)
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "soru": "Aynı eğitim bütçesi ve aynı evre sıklıklarında, 58 IDRiD evre 3 ve 451 DDR evre 4 görüntüsünün eğitim havuzuna katılması "
                "EyePACS ve APTOS geliştirme kümelerinde evre 3 ve 4 tanınmasını iyileştiriyor mu? (iki eklemenin ORTAK etkisi)",
        "listeler": {"kontrol": "rfg_kd.train_df 6.001 (EyePACS 4.800 + APTOS 1.201)", "aday": str(LIST.relative_to(resolve("."))),
                     "aday_sha256": sha256_file(LIST), "fark_dogrulandi": "aday − kontrol = tam 509 (451 DDR evre 4 + 58 IDRiD evre 3); ilk 6.001 satır birebir"},
        "kontrol_yeniden_kullanimi": {"kosu": "outputs/rfg_ddr/runs/kontrol_s42", "denetim": chk, "karar": "eşleşiyor → yeniden kullanılır; yalnız aday eğitilir"},
        "baslangic": {"dosya": str(START), "sha256": M.REF_SHA, "not": "referans kopyası; referans dosyasının üzerine yazılmaz"},
        "tek_fark": "adayın batch dizisinde seçilmiş evre 3 / evre 4 yerlerinde yeni görüntü; kontrol aynı yerde mevcut havuzdan aynı evre görüntüsü görür. "
                    "Evre 0/1/2 yerleri birebir aynı; her adımın evre dizisi aynı; kayıp, optimizer, artırma tohumu, adım bütçesi aynı",
        "secim": {"kural": "tohum 42 rng: her evrede o evrenin TÜM yerlerinden (EyePACS ve APTOS) round(n · yeni/(mevcut+yeni)) yer "
                           "yerine konmadan seçilir (genişletilmiş havuzdan düzgün çekime karşılık); yeni görüntüler art arda permütasyonlarla dağıtılır",
                  "evre": sec, "kontrol_batch_dizisi_sha256": SEQ_SHA, "aday_batch_dizisi_sha256": sha256_file(OUT / "aday_batch_dizisi.npy"),
                  "degisen_yer_toplam": int(diff.sum()),
                  "not": "değişen yerlerin bir kısmı kontrolde APTOS görüntüsüdür; adayda APTOS evre 3/4 gösterimi buna göre azalır (havuz büyümesinin doğal sonucu)"},
        "iki_kosulda_ayni": {"adim": STEPS, "batch": BATCH, "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; {WARMUP} adım ısınma",
                             "kayip": "Focal γ=2 beş sınıf, sınıf ağırlığı yok", "artirma": "hflip + 15°, aynı tohumlu DataLoader", "amp": True,
                             "cozunurluk": SIZE},
        "checkpoint_secimi": f"son adım ({STEPS}); her {EVAL_EVERY} adımdaki ölçümler yalnız bilgi; sonradan checkpoint veya eşik seçilmez",
        "karar_kurali": "sabit five_class t = 0,12896332144737244 (referansın kuralı); argmax yalnız bilgi değil, kullanılmaz",
        "karar_verisi": "EyePACS geliştirme 1.899 (965 hasta) + APTOS geliştirme 352",
        "ilerleme_sarti": {
            "S1": f"dört evre 3–4 hücresinin (EyePACS 3, EyePACS 4, APTOS 3, APTOS 4) en düşük recall'u: aday ≥ kontrol + {MARGIN}",
            "S2": "dört hücrenin hiçbirinde aday recall'u kontrolden düşük değil",
            "S3": "on hücredeki en düşük recall: aday ≥ kontrol ve aday ≥ referans",
            "gecis": "S1 ∧ S2 ∧ S3. Tek tohumluk geçiş yalnız tekrar denemeye gerekçedir; tohum 42 sonrası otomatik koşu yok."},
        "hedef_ayri": "on hücrenin tamamında ≥ %80 recall ayrı soru; APTOS evre 0 ≥ 181/183 ve evre 2 ≥ 76/91 korumaları ayrıca gösterilir",
        "ek_rapor": "on hücre doğru/toplam, recall, %80'e kalan; 3→4 ve 4→3 hataları; eşleştirilmiş bootstrap %95 GA (2.000, tohum 2026; "
                    "EyePACS hasta düzeyinde, APTOS görüntü düzeyinde — hasta kimliği yok); yeni görüntülerin farklı örnek ve gösterim sayısı",
        "etiket_kaynagi_notlari": ["IDRiD evre 3 etiketleri HF aynasından (amin-nejad/idrid-disease-grading @6dc04fe3); resmî CSV ile karşılaştırılamadı.",
                                   "DDR: 'seven graders' (makale özeti); değerlendiricilerin mesleği, okuyucu sayısı ve uzlaşma doğrulanamadı.",
                                   "DDR, RETFound-Green ön eğitim verisinde yer alıyor. DDR ve IDRiD'de hasta kimliği yok."],
        "referans": {"sha256": M.REF_SHA, "uzerine_yazilmaz": True},
        "kapali": "APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662: tahmin alınmaz"}
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps(reg["secim"], ensure_ascii=False, indent=1, default=int))
    print(json.dumps(chk, ensure_ascii=False, indent=1))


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
    assert sha256_file(LIST) == reg["listeler"]["aday_sha256"]
    cond = "aday"
    rd = OUT / "runs" / f"{cond}_s{SEED}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(LIST)
    seq = np.load(OUT / "aday_batch_dizisi.npy")
    # --- aşağısı rfg_ddr.cmd_train ile aynı ---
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
    yeni = {f"evre{gr}_{NEW[gr]}": {"farkli_ornek": int(((seen > 0) & (src == NEW[gr])).sum()), "havuz": int((src == NEW[gr]).sum()),
                                     "toplam_gosterim": int(seen[src == NEW[gr]].sum())} for gr in (3, 4)}
    save_json({"cond": cond, "steps": step, "batch_dizisi_ve_etiketler_birebir": ok_labels, "final_sha256": sha256_file(rd / "final.pt"),
               "yeni_goruntu_kullanimi": yeni, "kullanilan_farkli_eyepacs": int(((seen > 0) & (src == "eyepacs")).sum()),
               "kullanilan_farkli_aptos": int(((seen > 0) & (src == "aptos")).sum()),
               "seconds": round(time.time() - t0), "referans_sha256_sonra": sha256_file(M.REF_CKPT), "baslangic_kopya_sha256_sonra": sha256_file(START),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA


def cmd_report(a):
    from course_res384_threshold import five_class
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    ds = K.dev_sets()
    src = {"aday": {k: OUT / f"runs/aday_s{SEED}/gelistirme_{k}.csv" for k in ds},
           "kontrol": {k: CTRL_RUN / f"gelistirme_{k}.csv" for k in ds},
           "referans": {k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv") for k in ds}}
    assert sha256_file(CTRL_RUN / "final.pt") == CTRL_FINAL_SHA
    res, hit, rows = {}, {}, []
    for mn, fs in src.items():
        res[mn], hit[mn] = {}, {}
        for k, f in fs.items():
            o = pd.read_csv(f).set_index("image").loc[ds[k].image].reset_index()
            assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            hit[mn][k] = p == y
            cm = np.zeros((5, 5), int)
            np.add.at(cm, (y, p), 1)
            res[mn][k] = cm
            for c in range(5):
                n, d = int(cm[c].sum()), int(cm[c, c])
                rows.append({"model": mn, "kaynak": k, "evre": c, "dogru": d, "toplam": n, "recall": d / n,
                             "yuzde80e_kalan": max(0, math.ceil(0.8 * n) - d)})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    rec = lambda mn, k, g: res[mn][k][g, g] / res[mn][k][g].sum()  # noqa: E731
    min4 = {mn: min(rec(mn, k, g) for k, g in CELLS4) for mn in src}
    min10 = {mn: min(rec(mn, k, g) for k in ds for g in range(5)) for mn in src}
    S1 = bool(min4["aday"] >= min4["kontrol"] + MARGIN)
    S2 = bool(all(rec("aday", k, g) >= rec("kontrol", k, g) for k, g in CELLS4))
    S3 = bool(min10["aday"] >= min10["kontrol"] and min10["aday"] >= min10["referans"])
    hedef80 = {mn: bool((T[T.model == mn].recall >= 0.8).all()) for mn in src}
    guard = {mn: {"aptos_e0": f"{res[mn]['aptos'][0, 0]}/183", "aptos_e2": f"{res[mn]['aptos'][2, 2]}/91",
                  "gecti": bool(res[mn]["aptos"][0, 0] >= GUARD["aptos_e0"] and res[mn]["aptos"][2, 2] >= GUARD["aptos_e2"])} for mn in src}
    hata34 = {mn: {k: {"3->4": int(res[mn][k][3, 4]), "4->3": int(res[mn][k][4, 3])} for k in ds} for mn in src}
    # eşleştirilmiş bootstrap: EyePACS hasta düzeyinde, APTOS görüntü düzeyinde; iki kaynak bağımsız yeniden örneklenir
    rng = np.random.default_rng(BOOT_SEED)
    ids = {"eyepacs": pd.factorize(ds["eyepacs"].patient_id)[0], "aptos": np.arange(len(ds["aptos"]))}
    ys = {k: ds[k].label.to_numpy() for k in ds}
    B = {f"{k}{g}_aday-kontrol": [] for k, g in CELLS4}
    B.update({"min4_aday-kontrol": [], "min10_aday-kontrol": [], "min10_aday-referans": []})
    for _ in range(BOOT):
        w = {k: np.bincount(rng.integers(0, ids[k].max() + 1, ids[k].max() + 1), minlength=ids[k].max() + 1)[ids[k]] for k in ds}
        r = {mn: {(k, g): (w[k] * hit[mn][k] * (ys[k] == g)).sum() / max((w[k] * (ys[k] == g)).sum(), 1) for k in ds for g in range(5)} for mn in src}
        for k, g in CELLS4:
            B[f"{k}{g}_aday-kontrol"].append(r["aday"][(k, g)] - r["kontrol"][(k, g)])
        m4 = {mn: min(r[mn][c] for c in CELLS4) for mn in src}
        m10 = {mn: min(r[mn].values()) for mn in src}
        B["min4_aday-kontrol"].append(m4["aday"] - m4["kontrol"])
        B["min10_aday-kontrol"].append(m10["aday"] - m10["kontrol"])
        B["min10_aday-referans"].append(m10["aday"] - m10["referans"])
    nokta = {f"{k}{g}_aday-kontrol": float(rec("aday", k, g) - rec("kontrol", k, g)) for k, g in CELLS4}
    nokta.update({"min4_aday-kontrol": float(min4["aday"] - min4["kontrol"]), "min10_aday-kontrol": float(min10["aday"] - min10["kontrol"]),
                  "min10_aday-referans": float(min10["aday"] - min10["referans"])})
    ci = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in B.items()}
    done = json.load(open(OUT / f"runs/aday_s{SEED}/DONE.json", encoding="utf-8"))
    dec = {"seed": SEED, "S1": S1, "S2": S2, "S3": S3, "pilot_ilerledi": S1 and S2 and S3, "on_hucre_80": hedef80,
           "min4_recall": {k: float(v) for k, v in min4.items()}, "min10_recall": {k: float(v) for k, v in min10.items()},
           "fark_nokta": nokta, "bootstrap_95GA": ci, "hata_3_4": hata34, "aptos_korumalari_ayri": guard,
           "yeni_goruntu_kullanimi": done["yeni_goruntu_kullanimi"], "secim": reg["secim"]["evre"],
           "cm": {mn: {k: v.tolist() for k, v in d.items()} for mn, d in res.items()},
           "yorum": "iki veri eklemesinin (IDRiD evre 3 + DDR evre 4) ORTAK etkisi; ayrıştırılamaz",
           "etiket_kaynagi_notlari": reg["etiket_kaynagi_notlari"],
           "referans_sha256": sha256_file(M.REF_CKPT), "on_kayit_zamani": reg["registered_at"],
           "not": "geliştirme doğrulaması; test tahmini alınmadı; tek tohum; tohum 42 sonrası otomatik koşu yok",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    T["s"] = (T.dogru.astype(str) + "/" + T.toplam.astype(str) + " (" + (100 * T.recall).round(1).astype(str) + ") kalan " + T.yuzde80e_kalan.astype(str))
    pd.set_option("display.width", 250)
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first")[["aday", "kontrol", "referans"]].to_string())
    print(json.dumps({k: dec[k] for k in ("S1", "S2", "S3", "pilot_ilerledi", "on_hucre_80", "min4_recall", "min10_recall", "fark_nokta",
                                          "bootstrap_95GA", "hata_3_4", "aptos_korumalari_ayri", "yeni_goruntu_kullanimi")},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "train", "report"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
