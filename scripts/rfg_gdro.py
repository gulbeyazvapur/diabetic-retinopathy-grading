"""GroupDRO pilotu (tohum 42): 10 kaynak–evre grubu (EyePACS 0–4, APTOS 0–4).

Kontrol ve aday aynı: referans KOPYASI başlangıç (bf4829fa…), EyePACS 4.800 + APTOS 1.201 eğitim listesi (rfg_addata manifestleri),
grup dengeli batch dizisi (her adımda her gruptan 2 görüntü, batch 20), artırma hflip + 15° (aynı tohumlu DataLoader), 392 önbellek,
AdamW omurga 1e-5 / başlık 1e-4, wd 1e-2, 150 adım ısınma, AMP, 3.000 adım, son adım checkpoint'i.
Grup kaybı: grubun batch içindeki örneklerinin Focal γ=2 (sınıf ağırlıksız) ortalaması.
  kontrol: L = (1/10) Σ_g L_g
  aday   : GroupDRO (Sagawa vd. 2020, üstel ağırlık güncellemesi): q_g ← q_g · exp(η · L_g) (yalnız eğitim batch kaybı, detach),
           normalize; L = 10 · Σ_g q_g L_g (q eşitken kontrolle birebir aynı ölçek). η = 0,01, q_0 = 1/10, genelleme ayarı yok.
Karar: EyePACS 1.899 + APTOS 352 geliştirme doğrulaması, sabit five_class t = 0,12896332. Test yok, eşik taraması yok.

  register | train --cond {kontrol,aday} | report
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

OUT = resolve("outputs/rfg_gdro")
START = Path("C:/dr_data/processed/rfg_ddr/baslangic_referans_kopya.pt")
SEED, THR, SIZE = 42, K.THR, 392
STEPS, PER_GROUP, WARMUP, EVAL_EVERY = 3000, 2, 150, 300
SRC = ("eyepacs", "aptos")
G = 10
BATCH = G * PER_GROUP
ETA, GAMMA = 0.01, 2.0
MARGIN = 0.05
TOTAL = {"eyepacs": [744, 563, 327, 137, 128], "aptos": [183, 34, 91, 17, 27]}
NEED80 = {"eyepacs": [596, 451, 262, 110, 103], "aptos": [147, 28, 73, 14, 22]}
assert all(NEED80[k][c] == math.ceil(0.8 * TOTAL[k][c] - 1e-9) for k in SRC for c in range(5))
STRICT = K.GUARD  # önceki pilotların ek korumaları: APTOS evre 0 ≥ 181/183, evre 2 ≥ 76/91 (yalnız ayrıca gösterilir)


def group_of(src, lab):
    return np.array([SRC.index(s) * 5 + int(c) for s, c in zip(src, lab)])


def build_sequence(gid):
    rng = np.random.default_rng(SEED)
    cols = []
    for g in range(G):
        pool = np.where(gid == g)[0]
        need = STEPS * PER_GROUP
        s = np.concatenate([rng.permutation(pool) for _ in range(math.ceil(need / len(pool)))])[:need]
        cols.append(s.reshape(STEPS, PER_GROUP))
    return np.concatenate(cols, axis=1)  # (STEPS, 20): sütun 2g, 2g+1 = grup g


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(START) == M.REF_SHA
    df = K.train_df()
    gid = group_of(df.kaynak, df.label)
    seq = build_sequence(gid)
    assert (gid[seq] == np.repeat(np.arange(G), PER_GROUP)[None, :]).all()
    np.save(OUT / "batch_dizisi.npy", seq)
    df.to_csv(OUT / "egitim_listesi.csv", index=False)
    ds = K.dev_sets()
    for k in SRC:
        assert ds[k].label.value_counts().sort_index().tolist() == TOTAL[k]
    ref_min = None
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "tekrar_kontrolu": "Önceki koşularda GroupDRO veya kayba göre dinamik grup ağırlığı yok (kod taraması: group dro/worst-group/üstel ağırlık yok). "
                           "Var olanlar farklı yöntem: sabit sınıf ağırlığı / w34 örnekleme ağırlığı (course_aptos_ft_w34), karma eğitim (rfg_eyemix, rfg_addata), "
                           "checkpoint seçiminde min recall. → yeni pilot.",
        "baslangic": {"dosya": str(START), "sha256": M.REF_SHA, "not": "referans kopyası; referans dosyasının üzerine yazılmaz"},
        "egitim_verisi": {"liste": "EyePACS 4.800 + APTOS 1.201 (rfg_addata manifestleri)", "sha256": sha256_file(OUT / "egitim_listesi.csv"),
                          "grup_boyutlari": {f"{s}_{c}": int(((df.kaynak == s) & (df.label == c)).sum()) for s in SRC for c in range(5)}},
        "batch_dizisi": {"kural": f"tohum {SEED}: her grup için art arda permütasyonlar; her adımda her gruptan {PER_GROUP} görüntü (batch {BATCH})",
                         "sha256": sha256_file(OUT / "batch_dizisi.npy"), "adim": STEPS},
        "grup_kaybi": "grup g'nin batch içindeki örneklerinin Focal γ=2 (sınıf ağırlıksız) ortalaması",
        "kontrol": "L = (1/10) Σ_g L_g (eşit ağırlık)",
        "aday": {"yontem": "GroupDRO, üstel ağırlık güncellemesi (Sagawa vd. 2020, Algoritma 1)",
                 "guncelleme": "her adımda, aynı eğitim batch'inin grup kayıpları (detach) ile: q_g ← q_g·exp(η·L_g); q ← q/Σq; ardından L = 10·Σ_g q_g·L_g",
                 "eta": ETA, "q0": "1/10", "genelleme_ayari": "yok (C = 0)",
                 "agirlik_verisi": "yalnız eğitim batch'leri; geliştirme verisi q'yu etkilemez"},
        "iki_kosulda_ayni": {"optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; {WARMUP} adım doğrusal ısınma, sonra sabit",
                             "artirma": "hflip + 15°, aynı tohumlu DataLoader", "amp": True, "cozunurluk": SIZE, "adim": STEPS, "batch": BATCH},
        "checkpoint_secimi": f"son adım ({STEPS}); her {EVAL_EVERY} adımdaki geliştirme ölçümleri yalnız bilgi",
        "karar_kurali": "sabit five_class t = 0,12896332144737244 (her iki koşul ve referans); eşik taraması yok",
        "birincil_olcut": "10 kaynak–evre hücresindeki en düşük recall; ikincil: doğruluk, QWK, makro AUC (kaynak başına)",
        "yuzde80_asgari_dogru": NEED80, "toplam": TOTAL,
        "referans_min_recall": "EyePACS evre 3 19/137 = %13,87 (sabit kural, outputs/rfg_eyemix/referans_val_*.csv)",
        "ilerleme_sarti": {
            "S1": f"aday min recall ≥ kontrol min recall + {MARGIN}",
            "S2": f"aday min recall ≥ referans min recall + {MARGIN} (≥ %18,87)",
            "S3": "aday APTOS evre 0 ≥ 147/183 ve evre 2 ≥ 73/91 (%80)",
            "gecis": "S1 ∧ S2 ∧ S3 → tohum 43 ve 44 ile tekrara değer; aksi hâlde yöntem kapatılır"},
        "ayri_karar": "10 hücrenin tamamı %80'e ulaştı mı (pilot ilerlemesinden bağımsız)",
        "ek_koruma_yalniz_bilgi": f"önceki pilotların APTOS evre 0 ≥ {STRICT['aptos_e0']}/183, evre 2 ≥ {STRICT['aptos_e2']}/91 korumaları; %80 hedefiyle karıştırılmaz",
        "referans": {"sha256": M.REF_SHA, "uzerine_yazilmaz": True},
        "kapali": "APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662: tahmin alınmaz"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps(reg["egitim_verisi"]["grup_boyutlari"], indent=1), reg["batch_dizisi"]["sha256"])


def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader

    import course_res512 as X
    import drgrade.data as D
    from drgrade.evaluate import _predict_df
    from drgrade.utils import set_seed
    from course_res384_threshold import five_class
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(START) == M.REF_SHA
    assert sha256_file(OUT / "batch_dizisi.npy") == reg["batch_dizisi"]["sha256"]
    assert sha256_file(OUT / "egitim_listesi.csv") == reg["egitim_verisi"]["sha256"]
    cond = a.cond
    rd = OUT / "runs" / f"{cond}_s{SEED}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "egitim_listesi.csv")
    seq = np.load(OUT / "batch_dizisi.npy")
    gid_all = group_of(df.kaynak, df.label)
    set_seed(SEED, True)
    cfg = X.cfg_for(SIZE, SEED, 4)
    dev = torch.device("cuda")
    m = K.load_model(START, dev)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD]
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(D.FundusDataset(df[["image", "label", "cached_path"]], D.build_transform(True, cfg)), batch_sampler=[list(b) for b in seq],
                        num_workers=4, pin_memory=True, worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)
    ds = K.dev_sets()
    q = torch.full((G,), 1.0 / G, device=dev)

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
    hist, step, t0 = [], 0, time.time()
    acc_gl = torch.zeros(G, device=dev)
    ok = True
    lab = df.label.to_numpy()
    m.train()
    for x, y, idx in loader:
        if step < WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / WARMUP
        ii = idx.numpy()
        ok &= bool((ii == seq[step]).all()) and bool((y.numpy() == lab[seq[step]]).all())
        gid = torch.as_tensor(gid_all[ii], device=dev)
        opt.zero_grad(set_to_none=True)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda"):
            logits = m(x)
        logp = torch.log_softmax(logits.float(), 1).gather(1, y[:, None]).squeeze(1)
        per = -((1 - logp.exp()) ** GAMMA) * logp
        gl = torch.zeros(G, device=dev).index_add(0, gid, per) / torch.bincount(gid, minlength=G).float()
        if cond == "aday":
            with torch.no_grad():
                q = q * torch.exp(ETA * gl.detach())
                q = q / q.sum()
            loss = G * (q * gl).sum()
        else:
            loss = gl.mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        acc_gl += gl.detach()
        step += 1
        if step % EVAL_EVERY == 0:
            h, _ = evaluate(step)
            h["grup_kaybi_ort"] = (acc_gl / EVAL_EVERY).tolist()
            h["q"] = q.tolist()
            acc_gl.zero_()
            hist.append(h)
            print(f"[{cond}] adım {step} EyePACS {h['eyepacs_dogru']} APTOS {h['aptos_dogru']} q_maks {max(h['q']):.3f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    assert step == STEPS and ok
    torch.save({"model": m.state_dict(), "step": step, "cond": cond, "seed": SEED, "q": q.cpu()}, rd / "final.pt")
    _, out = evaluate(step)
    for k, o in out.items():
        o.to_csv(rd / f"gelistirme_{k}.csv", index=False)
    save_json({"cond": cond, "steps": step, "batch_dizisi_ve_etiketler_birebir": ok, "final_sha256": sha256_file(rd / "final.pt"),
               "q_son": q.tolist(), "seconds": round(time.time() - t0), "referans_sha256_sonra": sha256_file(M.REF_CKPT),
               "baslangic_kopya_sha256_sonra": sha256_file(START), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA


def cmd_report(a):
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    from course_res384_threshold import five_class
    ds = K.dev_sets()
    src = {mn: {k: OUT / f"runs/{mn}_s{SEED}/gelistirme_{k}.csv" for k in SRC} for mn in ("aday", "kontrol")}
    src["referans"] = {k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv") for k in SRC}
    rows, sec, mins = [], {}, {}
    for mn, fs in src.items():
        sec[mn] = {}
        for k, f in fs.items():
            o = pd.read_csv(f).set_index("image").loc[ds[k].image].reset_index()
            assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            for c in range(5):
                n, d = int((y == c).sum()), int(((y == c) & (p == c)).sum())
                assert n == TOTAL[k][c]
                rows.append({"model": mn, "kaynak": k, "evre": c, "dogru": d, "toplam": n, "recall": d / n,
                             "gerekli80": NEED80[k][c], "yuzde80e_kalan": max(0, NEED80[k][c] - d)})
            sec[mn][k] = {"dogruluk": float((y == p).mean()), "QWK": float(cohen_kappa_score(y, p, weights="quadratic")),
                          "makro_AUC_ovr": float(roc_auc_score(y, o[K.P].to_numpy(), multi_class="ovr", average="macro"))}
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    for mn in src:
        t = T[T.model == mn]
        w = t.loc[t.recall.idxmin()]
        mins[mn] = {"min_recall": float(w.recall), "hucre": f"{w.kaynak} evre {int(w.evre)}", "dogru": f"{int(w.dogru)}/{int(w.toplam)}",
                    "yuzde80e_kalan": int(w.yuzde80e_kalan), "toplam_kalan": int(t.yuzde80e_kalan.sum()), "hucre80": int((t.recall >= 0.8).sum())}
    ad = T[(T.model == "aday") & (T.kaynak == "aptos")].set_index("evre").dogru
    S1 = mins["aday"]["min_recall"] >= mins["kontrol"]["min_recall"] + MARGIN - 1e-12
    S2 = mins["aday"]["min_recall"] >= mins["referans"]["min_recall"] + MARGIN - 1e-12
    S3 = bool(ad[0] >= NEED80["aptos"][0] and ad[2] >= NEED80["aptos"][2])
    strict = {mn: {"aptos_e0": int(T[(T.model == mn) & (T.kaynak == "aptos") & (T.evre == 0)].dogru.iloc[0]),
                   "aptos_e2": int(T[(T.model == mn) & (T.kaynak == "aptos") & (T.evre == 2)].dogru.iloc[0])} for mn in src}
    strict = {mn: {**v, "gecti": v["aptos_e0"] >= STRICT["aptos_e0"] and v["aptos_e2"] >= STRICT["aptos_e2"]} for mn, v in strict.items()}
    done = {mn: json.load(open(OUT / f"runs/{mn}_s{SEED}/DONE.json", encoding="utf-8")) for mn in ("aday", "kontrol")}
    dec = {"seed": SEED, "S1_aday_vs_kontrol": bool(S1), "S2_aday_vs_referans": bool(S2), "S3_APTOS_e0_e2_80": S3,
           "pilot_ilerledi": bool(S1 and S2 and S3), "on_hucre_80": {mn: mins[mn]["hucre80"] == 10 for mn in src},
           "en_zayif": mins, "ikincil": sec, "ek_koruma_181_76_yalniz_bilgi": strict, "q_son_aday": done["aday"]["q_son"],
           "not": "geliştirme doğrulaması; test tahmini yok; eşik taraması yok; tek tohum",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    T["s"] = T.dogru.astype(str) + "/" + T.toplam.astype(str) + " (" + (100 * T.recall).round(1).astype(str) + "; kalan " + T.yuzde80e_kalan.astype(str) + ")"
    pd.set_option("display.width", 250)
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first")[["aday", "kontrol", "referans"]].to_string())
    print(json.dumps({k: v for k, v in dec.items() if k != "decided_at"}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "train", "report"])
    ap.add_argument("--cond", choices=["kontrol", "aday"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
