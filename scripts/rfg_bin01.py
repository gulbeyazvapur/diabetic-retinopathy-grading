"""EyePACS evre 0–1 doğrudan ikili sınıflandırma fizibilite pilotu (tohum 42).

Soru: Yalnızca gerçek evre 0 ve 1 EyePACS görüntüleriyle doğrudan ikili eğitim, iki evrenin aynı anda tanınmasını
(min(recall0, recall1)) DDR adayına (rfg_ddr aday_s42) göre iyileştiriyor mu?

Önceki çalışmalar (eşdeğer koşu yok):
  course_bin01   : görüntüden doğrudan 0–1 öğrenildi; ama ResNet50 (ImageNet), 1.008 görüntü, 384 px, eşik = val2 evre 0 FA ≤ %10.
  ref_512_layer  : yalnız kayıtlı skorlara eşik / lojistik karar katmanı (eğitimsiz).
  eyepacs_g01, rfg_aux_ikili, rfg_ddr/tani : yalnız kayıtlı olasılıklar (eğitimsiz).

Kurulum (sonuç görülmeden kayıtlı):
  Eğitim  : EyePACS 4.800 eğitim listesindeki (rfg_addata manifesti) gerçek evre 0 (1.440) ve 1 (1.616) görüntüleri; 1.861 hasta.
  Başlangıç: referans kopyası (bf4829fa…) omurgası; ikili başlık = referans başlığının evre 0 ve 1 satırları (rastgele başlatma yok;
             başlangıçta p1 = referansın p1/(p0+p1)'i).
  Bütçe   : 3.000 adım × batch 16 (tohum 42 art arda permütasyonlar), AdamW omurga 1e-5 / başlık 1e-4, wd 1e-2, 150 adım ısınma,
            Focal γ=2 (iki sınıf), hflip + 15°, AMP, 392 px. Checkpoint = son adım (seçim yok, eğitim sırasında geliştirme ölçümü yok).
  Değerlendirme verisi: daha önce incelenen "EyePACS geliştirme doğrulaması" (1.899 görüntü, 965 hasta) içindeki gerçek evre 0/1
            görüntüleri (1.307; 715 hasta). Hasta bazında, tabakalı (hastanın 0/1 gözlerinde evre 1 var mı), tohum 2037 ile ikiye:
            SECIM (karar noktası) ve OLCUM (sonuç). Aynı hasta iki yarıda olmaz.
  Karar noktası: her model için SECIM'de aynı yöntem: gözlenen skor değerleri eşik adayı, s ≥ t → 1, min(recall0, recall1) en yüksek
            (eşitlikte diğer recall büyük olan; rfg_aux_ikili.best ile aynı). OLCUM'a sabit uygulanır.
            İkili model skoru p1; DDR adayı skoru p1/(p0+p1) (kayıtlı geliştirme olasılıkları).
  Ana ölçü: OLCUM'da min(recall0, recall1). Fark (ikili − DDR adayı) hasta bazlı eşleştirilmiş bootstrap %95 GA (2.000, tohum 2026).

  register | train | report
"""
import argparse
import json
import math
import shutil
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

OUT = resolve("outputs/rfg_bin01")
CACHE = Path("C:/dr_data/processed/rfg_bin01")
START = CACHE / "baslangic_referans_kopya.pt"
SEED, SPLIT_SEED, BOOT, BOOT_SEED = 42, 2037, 2000, 2026
STEPS, BATCH, WARMUP, LOG_EVERY = 3000, 16, 150, 300
DDR_CAND = resolve("outputs/rfg_ddr/runs/aday_s42/gelistirme_eyepacs.csv")
CONTEXT_626 = 0.6263  # rfg_ddr/tani: DDR adayı, 1.307 görüntünün tümünde iyimser max-min (keşifsel bağlam)


def train01():
    df = K.train_df()
    return df[(df.kaynak == "eyepacs") & df.label.isin([0, 1])].reset_index(drop=True)


def eval01():
    d = K.dev_sets()["eyepacs"]
    return d[d.label.isin([0, 1])].reset_index(drop=True)


def best(y1, s):  # rfg_aux_ikili.best ile aynı yöntem; eşik değerini de döndürür
    n1, n0 = int(y1.sum()), int((~y1).sum())
    br = None
    for t in np.concatenate([np.unique(s), [np.inf]]):
        up = s >= t
        r1, r0 = (up & y1).sum() / n1, (~up & ~y1).sum() / n0
        r = (min(r0, r1), max(r0, r1), float(t))
        if br is None or r[:2] > br[:2]:
            br = r
    return br[2], br[0]


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    if not START.exists():
        shutil.copyfile(M.REF_CKPT, START)
    assert sha256_file(START) == M.REF_SHA
    tr, ev = train01(), eval01()
    assert not set(tr.patient_id) & set(ev.patient_id)
    # hasta bazında SECIM / OLCUM
    pt = ev.groupby("patient_id").label.max().rename("evre1_var").reset_index().sort_values("patient_id")
    rng = np.random.default_rng(SPLIT_SEED)
    half = {}
    for v in (0, 1):
        ids = pt[pt.evre1_var == v].patient_id.to_numpy()
        ids = ids[rng.permutation(len(ids))]
        k = len(ids) // 2
        half.update({int(i): "SECIM" for i in ids[:k]})
        half.update({int(i): "OLCUM" for i in ids[k:]})
    ev["yari"] = ev.patient_id.map(half)
    ev[["image", "patient_id", "label", "yari"]].to_csv(OUT / "degerlendirme_bolme.csv", index=False)
    rng = np.random.default_rng(SEED)
    seq = np.concatenate([rng.permutation(len(tr)) for _ in range(math.ceil(STEPS * BATCH / len(tr)))])[: STEPS * BATCH].reshape(STEPS, BATCH)
    np.save(OUT / "batch_dizisi.npy", seq)
    tr.to_csv(OUT / "egitim_listesi.csv", index=False)
    cnt = {y: {"goruntu": ev[ev.yari == y].label.value_counts().sort_index().to_dict(), "hasta": int(ev[ev.yari == y].patient_id.nunique())}
           for y in ("SECIM", "OLCUM")}
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "soru": "EyePACS'te yalnız gerçek evre 0 ve 1 görüntüleriyle doğrudan ikili eğitim, iki evrenin aynı anda tanınmasını iyileştiriyor mu?",
        "onceki_calismalar": {
            "course_bin01": "görüntüden doğrudan 0–1 öğrenildi (ResNet50 ImageNet, 384, 1.008 görüntü, eşik = val2 FA ≤ %10) → eşdeğer değil",
            "ref_512_layer": "yalnız kayıtlı skorlara eşik / lojistik karar katmanı (eğitimsiz)",
            "eyepacs_g01": "yalnız kayıtlı olasılıklar (eğitimsiz)", "rfg_aux_ikili, rfg_ddr/tani": "yalnız kayıtlı skorlar (eğitimsiz)",
            "karar": "eşdeğer koşu yok → tek tohumlu pilot"},
        "egitim": {"veri": "EyePACS 4.800 eğitim listesi (rfg_addata) içindeki gerçek evre 0/1 görüntüleri", "goruntu": tr.label.value_counts().sort_index().to_dict(),
                   "hasta": int(tr.patient_id.nunique()), "liste_sha256": sha256_file(OUT / "egitim_listesi.csv"),
                   "baslangic": f"referans kopyası {M.REF_SHA[:8]}… omurgası; ikili başlık = referans başlığının 0 ve 1 satırları",
                   "butce": f"{STEPS} adım × batch {BATCH}; batch dizisi tohum {SEED} art arda permütasyonlar (sha256 {sha256_file(OUT / 'batch_dizisi.npy')})",
                   "ayarlar": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; {WARMUP} adım ısınma; Focal γ=2 (iki sınıf); hflip + 15°; AMP; 392 px",
                   "checkpoint": "son adım; eğitim sırasında geliştirme ölçümü yok"},
        "degerlendirme": {"veri_adi": "EyePACS geliştirme doğrulaması (daha önce incelenmiş): yalnız gerçek evre 0/1 görüntüleri",
                          "bolme": f"hasta bazında, 'hastanın 0/1 gözlerinde evre 1 var mı' tabakalı, tohum {SPLIT_SEED}; her tabakada ilk yarı SECIM",
                          "sayilar": cnt, "bolme_sha256": sha256_file(OUT / "degerlendirme_bolme.csv")},
        "karar_noktasi": "her model için SECIM'de: gözlenen skor değerleri eşik adayı; s ≥ t → evre 1; max min(recall0, recall1), eşitlikte diğer recall; "
                         "OLCUM'a sabit uygulanır. İkili: p1; DDR adayı: p1/(p0+p1) (outputs/rfg_ddr/runs/aday_s42/gelistirme_eyepacs.csv)",
        "ana_olcu": "OLCUM'da min(recall0, recall1)",
        "soru1_daha_iyi_ayirdi": "ikili − DDR adayı min recall farkının hasta bazlı eşleştirilmiş bootstrap %95 GA alt sınırı > 0 ise EVET",
        "soru2_yuzde80": "OLCUM'da ikili modelin evre 0 ve evre 1 recall'unun ikisi de ≥ %80 (doğru ≥ ceil(0,8·n))",
        "ek_rapor": "evre başına doğru/toplam, recall, 0–1 AUC (+ fark GA), SECIM eşikleri; %62,6 yalnız keşifsel bağlam",
        "kapsam": "yalnız gerçek evre 0/1 görüntüleri; olumlu çıkarsa beş evreli sistemde evre 2–4'e etkisi ayrıca sınanmalı",
        "referans": {"sha256": M.REF_SHA, "uzerine_yazilmaz": True, "ana_sonuc": "referans + sabit 0,12896332 kuralı değişmez"},
        "kapali": "APTOS 940, EyePACS ek 1.000, bölge kilitli 1.662: açılmaz; tek pilotla durulur"}
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("egitim", "degerlendirme")}, ensure_ascii=False, indent=1, default=int))


def make_binary(dev):
    import torch
    m = K.load_model(START, dev)
    w, b = m.head.weight.data[:2].clone(), m.head.bias.data[:2].clone()
    m.head = torch.nn.Linear(w.shape[1], 2).to(dev)
    m.head.weight.data.copy_(w)
    m.head.bias.data.copy_(b)
    return m


def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader

    import course_res512 as X
    import drgrade.data as D
    from drgrade.evaluate import _predict_df
    from drgrade.losses import build_loss
    from drgrade.utils import set_seed
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(START) == M.REF_SHA
    assert sha256_file(OUT / "egitim_listesi.csv") == reg["egitim"]["liste_sha256"]
    assert sha256_file(OUT / "degerlendirme_bolme.csv") == reg["degerlendirme"]["bolme_sha256"]
    rd = OUT / "runs/ikili_s42"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(OUT / "egitim_listesi.csv")
    seq = np.load(OUT / "batch_dizisi.npy")
    set_seed(SEED, True)
    cfg = X.cfg_for(392, SEED, 4)
    dev = torch.device("cuda")
    m = make_binary(dev)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD]
    crit = build_loss("focal", None, cfg["train"]).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(D.FundusDataset(tr[["image", "label", "cached_path"]], D.build_transform(True, cfg)), batch_sampler=[list(b) for b in seq],
                        num_workers=4, pin_memory=True, worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)
    step, rl, t0, ok, hist = 0, 0.0, time.time(), True, []
    lab = tr.label.to_numpy()
    m.train()
    for x, y, idx in loader:
        if step < WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / WARMUP
        ok &= bool((idx.numpy() == seq[step]).all()) and bool((y.numpy() == lab[seq[step]]).all())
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
        if step % LOG_EVERY == 0:
            hist.append({"step": step, "focal": rl / LOG_EVERY})
            print(f"adım {step} focal {rl / LOG_EVERY:.4f} ({time.time() - t0:.0f}s)", flush=True)
            rl = 0.0
    assert step == STEPS and ok
    torch.save({"model": m.state_dict(), "step": step, "seed": SEED}, rd / "final.pt")
    pd.DataFrame(hist).to_json(rd / "history.json", orient="records", indent=1)
    ev = eval01()
    m.eval()
    o = _predict_df(m, ev[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[ev.image].reset_index()
    o.to_csv(rd / "gelistirme_eyepacs01.csv", index=False)
    save_json({"steps": step, "batch_dizisi_ve_etiketler_birebir": ok, "final_sha256": sha256_file(rd / "final.pt"), "seconds": round(time.time() - t0),
               "referans_sha256_sonra": sha256_file(M.REF_CKPT), "baslangic_kopya_sha256_sonra": sha256_file(START),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA


def auc(y1, s):
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y1.sum(), (~y1).sum()
    return float((r[y1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cmd_report(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    sp = pd.read_csv(OUT / "degerlendirme_bolme.csv")
    b = pd.read_csv(OUT / "runs/ikili_s42/gelistirme_eyepacs01.csv").set_index("image").loc[sp.image]
    c = pd.read_csv(DDR_CAND).set_index("image").loc[sp.image]
    assert (b.y_true.to_numpy() == sp.label.to_numpy()).all() and (c.y_true.to_numpy() == sp.label.to_numpy()).all()
    S = {"ikili": b.prob_1.to_numpy(), "ddr_aday": (c.prob_1 / (c.prob_0 + c.prob_1).clip(lower=1e-12)).to_numpy()}
    y1 = sp.label.to_numpy() == 1
    sel, mes = (sp.yari == "SECIM").to_numpy(), (sp.yari == "OLCUM").to_numpy()
    thr, rows, hit = {}, [], {}
    for mn, s in S.items():
        t, secim_min = best(y1[sel], s[sel])
        thr[mn] = {"esik": t, "secim_min_recall": float(secim_min)}
        p1 = s >= t
        hit[mn] = p1 == y1
        ym = y1[mes]
        for g in (0, 1):
            mk = ym == bool(g)
            d = int(hit[mn][mes][mk].sum())
            rows.append({"model": mn, "evre": g, "dogru": d, "toplam": int(mk.sum()), "recall": d / mk.sum()})
        rows.append({"model": mn, "evre": "AUC01", "dogru": None, "toplam": int(mes.sum()), "recall": auc(ym, s[mes])})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_OLCUM.csv", index=False)
    rec = {mn: {g: float(T[(T.model == mn) & (T.evre == g)].recall.iloc[0]) for g in (0, 1)} for mn in S}
    mins = {mn: min(r.values()) for mn, r in rec.items()}
    # hasta bazlı eşleştirilmiş bootstrap (OLCUM)
    pm = sp[mes].reset_index(drop=True)
    pid = pd.factorize(pm.patient_id)[0]
    npat = pid.max() + 1
    ym = y1[mes]
    sm = {mn: s[mes] for mn, s in S.items()}
    hm = {mn: h[mes] for mn, h in hit.items()}
    rng = np.random.default_rng(BOOT_SEED)
    dmin, dauc, d0, d1 = [], [], [], []
    for _ in range(BOOT):
        cnt = np.bincount(rng.integers(0, npat, npat), minlength=npat)
        w = cnt[pid]
        r = {mn: [(w * hm[mn] * (ym == g)).sum() / (w * (ym == g)).sum() for g in (False, True)] for mn in S}
        dmin.append(min(r["ikili"]) - min(r["ddr_aday"]))
        d0.append(r["ikili"][0] - r["ddr_aday"][0])
        d1.append(r["ikili"][1] - r["ddr_aday"][1])
        ii = np.repeat(np.arange(len(pid)), w)
        if ym[ii].all() or (~ym[ii]).all():
            continue
        dauc.append(auc(ym[ii], sm["ikili"][ii]) - auc(ym[ii], sm["ddr_aday"][ii]))
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]  # noqa: E731
    aucs = {mn: float(T[(T.model == mn) & (T.evre == "AUC01")].recall.iloc[0]) for mn in S}
    n0, n1 = int((~ym).sum()), int(ym.sum())
    ib = T[T.model == "ikili"]
    q2 = bool(ib[ib.evre == 0].dogru.iloc[0] >= math.ceil(0.8 * n0) and ib[ib.evre == 1].dogru.iloc[0] >= math.ceil(0.8 * n1))
    dec = {"seed": SEED, "esikler_SECIM": thr, "OLCUM_recall": rec, "OLCUM_min_recall": mins,
           "fark_min_recall": float(mins["ikili"] - mins["ddr_aday"]), "fark_min_recall_95GA": q(dmin),
           "fark_evre0_95GA": q(d0), "fark_evre1_95GA": q(d1),
           "AUC01": aucs, "fark_AUC_95GA": q(dauc),
           "soru1_daha_iyi_ayirdi": bool(q(dmin)[0] > 0), "soru2_ikili_iki_evre_80": q2,
           "baglam_kesifsel_62_6": f"DDR adayı, 1.307 görüntünün tümünde, etiketlere bakılarak bulunan iyimser max-min = {CONTEXT_626} (uygulanabilir eşik değil)",
           "kapsam": reg["kapsam"], "referans_sha256": sha256_file(M.REF_CKPT), "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    print(T.to_string(index=False))
    print(json.dumps(dec, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "train", "report"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
