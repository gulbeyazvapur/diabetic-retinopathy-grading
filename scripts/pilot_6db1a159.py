"""Adaya özgü beş sınıflı kural pilotu — başlangıç 6db1a159 (course_rfg_lr best.pt). Bu dosya YALNIZ ön kayıt yapar (register).

Başlangıç zinciri: RETFound-Green 431de5db → EyePACS eğitim 3.500 / seçim 180 (val MAE) / eşik val2 380; APTOS görmedi.
Ayar kümesi: outputs/aday_kural/bolme_plani_6db1a159 (on hücre ≥ 30, EyePACS ≥ 15 hasta). Ayara giden eğitim görüntüleri
eğitimden çıkarılır; kayıtlı batch dizisinde (58f89d9c…) bu yerler aynı kaynak + aynı evreden kalan görüntülerle doldurulur.
Tarif rfg_ddr kontrol_s42 ile aynı (3.000 adım, batch 16, Focal γ=2, AdamW 1e-5/1e-4, wd 1e-2, 150 ısınma, AMP, hflip+15°, 392).
Eğitim, çıkarım, indirme, test YOK.
"""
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
import course_rfg_lr as L  # noqa: E402
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/aday_kural/pilot_6db1a159")
PLAN = resolve("outputs/aday_kural/bolme_plani_6db1a159")
START_SRC = resolve("outputs/course_rfg_lr/runs/rfglr_s42/runs/R-FL/best.pt")
START_SHA = "6db1a159ccf8ef48aeb7fdde880c3eae42b2f8872e133acf489f8e9aa3104dea"
START = Path("C:/dr_data/processed/aday_kural_6db1a159/baslangic_6db1a159_kopya.pt")
SEQ = K.OUT / "batch_dizisi.npy"
SEQ_SHA = "58f89d9c58b3b6ec5c3a4c3d024f810586fbe65aff8244d454cdfaaabc831939"
SEED = 42


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(START_SRC) == START_SHA and sha256_file(SEQ) == SEQ_SHA
    START.parent.mkdir(parents=True, exist_ok=True)
    if not START.exists():
        shutil.copyfile(START_SRC, START)
    assert sha256_file(START) == START_SHA
    # ağırlık yapısı denetimi (CPU, çıkarım yok)
    m = K.load_model(START, "cpu")
    n_par = sum(p.numel() for p in m.parameters())
    del m
    tr = K.train_df().reset_index(drop=True)
    ae = pd.read_csv(PLAN / "ayar_eyepacs_YEREL.csv")
    aa = pd.read_csv(PLAN / "ayar_aptos_YEREL.csv")
    ayar_img = set(ae.image.astype(str)) | set(aa.image.astype(str))
    out = tr.image.astype(str).isin(ayar_img).to_numpy()
    lab, src = tr.label.to_numpy(), tr.kaynak.to_numpy()
    # dondurulmuş listeler
    ayar = pd.concat([ae[["image", "label"]].assign(kaynak="eyepacs", patient_id=ae.patient_id), aa[["image", "label"]].assign(kaynak="aptos", patient_id=-1)])
    ayar.to_csv(OUT / "ayar_listesi_YEREL.csv", index=False)
    egit = tr[~out]
    egit.to_csv(OUT / "egitim_listesi_YEREL.csv", index=False)
    assert not set(egit.image.astype(str)) & ayar_img
    e_pid_ayar = set(ae.patient_id.astype(str))
    assert not set(egit[egit.kaynak == "eyepacs"].patient_id.astype(str)) & e_pid_ayar, "EyePACS hasta ayrıklığı"
    # batch dizisi: ayara giden yerleri aynı kaynak + evreden kalanlarla doldur
    seq = np.load(SEQ)
    flat = seq.ravel().copy()
    rng = np.random.default_rng(SEED)
    deg = {}
    for s in ("eyepacs", "aptos"):
        for g in range(5):
            pos = np.where(out[flat] & (src[flat] == s) & (lab[flat] == g))[0]
            if not len(pos):
                continue
            pool = np.where(~out & (src == s) & (lab == g))[0]
            fill = np.concatenate([rng.permutation(pool) for _ in range(math.ceil(len(pos) / len(pool)))])[:len(pos)]
            flat[pos] = fill
            deg[f"{s}_{g}"] = int(len(pos))
    aseq = flat.reshape(seq.shape)
    assert (lab[aseq] == lab[seq]).all() and (src[aseq] == src[seq]).all() and not out[aseq].any()
    np.save(OUT / "aday_batch_dizisi.npy", aseq)
    plan = pd.read_csv(PLAN / "bolme_tablosu.csv")
    on = json.load(open(resolve("outputs/aday_kural/ON_KAYIT.json"), encoding="utf-8"))
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "soru": "6db1a159'dan aynı tarifle eğitilen tek adayda, ayar kümesinde sabitlenen ortak beş sınıflı kural; aynı ağırlıklarda sabit 0,12896332 ve argmax'a göre geliştirme kümelerinde en düşük recall'u artırıyor mu?",
        "baslangic": {"kaynak": str(START_SRC.relative_to(resolve("."))), "sha256": START_SHA, "kopya": str(START),
                      "zincir": "RETFound-Green retfoundgreen_statedict.pth (GitHub justinengelmann/RETFound_Green v0.1, 431de5db…) → EyePACS eğitim 3.500, seçim val MAE 180, eşik val2 380 (course_rfg_lr); APTOS yok",
                      "parametre": int(n_par), "yukleme": "strict=True, CPU denetimi geçti"},
        "listeler": {"ayar": {"dosya": "ayar_listesi_YEREL.csv", "sha256": sha256_file(OUT / "ayar_listesi_YEREL.csv"), "goruntu": len(ayar),
                              "hucre": plan[["kaynak", "evre", "ayar_toplam"]].to_dict(orient="records")},
                     "egitim": {"dosya": "egitim_listesi_YEREL.csv", "sha256": sha256_file(OUT / "egitim_listesi_YEREL.csv"), "goruntu": len(egit),
                                "evre": {f"{s}_{g}": int(((egit.kaynak == s) & (egit.label == g)).sum()) for s in ("eyepacs", "aptos") for g in range(5)}},
                     "ayara_tasinan_egitim_goruntusu": int(out.sum()),
                     "aptos_hasta": "APTOS'ta hasta kimliği yok: ayar/eğitim ayrıklığı yalnız görüntü adı ve bilinen kopya listeleriyle denetlendi"},
        "batch_dizisi": {"kaynak_sha256": SEQ_SHA, "aday_sha256": sha256_file(OUT / "aday_batch_dizisi.npy"), "degisen_yer": deg,
                         "kural": "ayara giden görüntülerin yerleri aynı kaynak + aynı evreden kalan görüntülerle (tohum 42 permütasyon) doldurulur; evre ve kaynak dizisi birebir aynı"},
        "tarif": {"adim": K.STEPS, "batch": K.BATCH, "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; {K.WARMUP} adım ısınma",
                  "kayip": "Focal γ=2 beş sınıf", "artirma": "hflip + 15°, aynı tohumlu DataLoader", "amp": True, "cozunurluk": 392,
                  "checkpoint": f"son adım ({K.STEPS}); ara ölçümler yalnız bilgi; sonradan checkpoint seçimi yok",
                  "kod": "rfg_ddr.cmd_train gövdesi (yalnız başlangıç, liste ve dizi yolları farklı)"},
        "karar_kurallari": {"K1": "sabit 0,12896332 (referansın kuralı)", "K2": "argmax",
                            "K3": {"bicim": on["kural"]["bicim"], "arama": on["kural"]["arama"], "olcut": on["kural"]["olcut"], "esitlik": on["kural"]["esitlik"],
                                   "veri": "yalnız ayar kümesi; aynı yeni ağırlıkların artırmasız olasılıkları",
                                   "dondurma": "b ve ayar olasılıkları SHA ile kaydedilir; ancak ondan SONRA geliştirme kümeleri tahmin edilir"}},
        "degerlendirme": {"veri": "EyePACS geliştirme 1.899 + APTOS geliştirme 352 (daha önce incelendi → geliştirme bulgusu)",
                          "tablo": "on hücre × K1/K2/K3: doğru/toplam, recall, %80'e eksik; EyePACS evre 0 kazancının evre 1 ve 2 doğrusuna bedeli; 4→2 ve 3↔4 hataları",
                          "baglam": "referans bf4829fa (K1) ve rfg_ddr kontrol_s42 (K1) ayrı sütunda; başlangıç farklı olduğu için eski referansla fark yalnız kurala bağlanmaz"},
        "ilerleme_sarti": {"P1": "K3 on hücre min recall ≥ 0,239", "P2": "K3 min recall ≥ K1 min recall (aynı ağırlık) + 0,10",
                           "P3": "ayar min recall (K3) − geliştirme min recall (K3) ≤ 0,10", "gecis": "P1 ∧ P2 ∧ P3",
                           "ek": "K3 min recall > K2 min recall mi (ayrı bildirilir)", "durma": "geçmezse kapanır; ek tohum, yeni arama, checkpoint seçimi yok"},
        "hedef_ayri": "aynı model + K3 ile on hücrenin tamamı ≥ %80; APTOS korumaları (evre 0 ≥ 181/183, evre 2 ≥ 76/91) ayrıca",
        "sabit_kalan": {"referans": "bf4829fa…; APTOS 940 testi sabit eşikle 740/940, QWK 0,8851, evre 3 19/45, evre 4 32/73 — ayrı kayıt",
                        "cnn_dis_test_498": "ayrı kayıt; ayara ve eğitime değerlendirme amacıyla girmez",
                        "kapali": "APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662 açılmaz"}}
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("baslangic", "batch_dizisi")}, ensure_ascii=False, indent=1))
    print(json.dumps(reg["listeler"]["egitim"], ensure_ascii=False))


RD = OUT / "runs" / f"aday_s{SEED}"
CACHE = Path("C:/dr_data/processed/aday_kural_6db1a159/392")
THR = 0.12896332144737244


def _reg():
    return json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))


def _cfg():
    import course_res512 as X
    return X.cfg_for(392, SEED, 4)


def cmd_train():
    """rfg_ddr.cmd_train gövdesi; fark: başlangıç 6db1a159, aday dizisi, ve ara geliştirme ölçümü YOK (K3 dondurulmadan geliştirme tahmini alınmaz)."""
    import torch
    from torch.utils.data import DataLoader

    import drgrade.data as D
    from drgrade.losses import build_loss
    from drgrade.utils import set_seed
    reg = _reg()
    assert sha256_file(START) == START_SHA and sha256_file(OUT / "aday_batch_dizisi.npy") == reg["batch_dizisi"]["aday_sha256"]
    assert sha256_file(OUT / "egitim_listesi_YEREL.csv") == reg["listeler"]["egitim"]["sha256"]
    assert not (RD / "DONE.json").exists()
    RD.mkdir(parents=True, exist_ok=True)
    df = K.train_df().reset_index(drop=True)
    seq = np.load(OUT / "aday_batch_dizisi.npy")
    ayar = set(pd.read_csv(OUT / "ayar_listesi_YEREL.csv").image.astype(str))
    assert not df.image.astype(str).iloc[np.unique(seq)].isin(ayar).any()
    set_seed(SEED, True)
    cfg = _cfg()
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
    step, rl, t0, ok_labels, hist = 0, 0.0, time.time(), True, []
    seen = np.zeros(len(df), np.int64)
    lab = df.label.to_numpy()
    m.train()
    for x, y, idx in loader:
        if step < K.WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / K.WARMUP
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
        if step % K.EVAL_EVERY == 0:
            hist.append({"step": step, "focal": rl / K.EVAL_EVERY})
            rl = 0.0
            print(f"adım {step} focal {hist[-1]['focal']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(RD / "history.json", orient="records", indent=1)
    assert step == K.STEPS and ok_labels
    torch.save({"model": m.state_dict(), "step": step, "cond": "aday", "seed": SEED}, RD / "final.pt")
    save_json({"steps": step, "batch_dizisi_ve_etiketler_birebir": ok_labels, "final_sha256": sha256_file(RD / "final.pt"),
               "farkli_goruntu": int((seen > 0).sum()), "ayar_goruntusu_goruldu": 0, "seconds": round(time.time() - t0),
               "baslangic_kopya_sha256_sonra": sha256_file(START), "referans_sha256_sonra": sha256_file(resolve("outputs/course_aptos_ft/runs/aptosft_s42/runs/R-FL/best.pt")),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, RD / "DONE.json")


def _predict(df):
    import torch

    from drgrade.evaluate import _predict_df
    done = json.load(open(RD / "DONE.json", encoding="utf-8"))
    assert sha256_file(RD / "final.pt") == done["final_sha256"]
    m = K.load_model(RD / "final.pt", torch.device("cuda"))
    m.eval()
    return _predict_df(m, df[["image", "label", "cached_path", "patient_id"]], "softmax", _cfg(), torch.device("cuda"), True).set_index("image").loc[df.image].reset_index()


def _ayar_df():
    import cv2

    from drgrade.preprocess import crop_pad_resize
    a = pd.read_csv(OUT / "ayar_listesi_YEREL.csv")
    a["image"] = a.image.astype(str)
    tr = K.train_df().assign(image=lambda d: d.image.astype(str)).set_index("image")
    paths = {**dict(zip(pd.read_csv(resolve("outputs/ref_512_layer/kume.csv")).image.astype(str), pd.read_csv(resolve("outputs/ref_512_layer/kume.csv")).path)),
             **dict(zip(pd.read_csv(resolve("outputs/course_aptos_reserve/reserve_final.csv")).image.astype(str), pd.read_csv(resolve("outputs/course_aptos_reserve/reserve_final.csv")).path))}
    CACHE.mkdir(parents=True, exist_ok=True)
    cps = []
    for i in a.image:
        if i in tr.index:
            cps.append(tr.at[i, "cached_path"])
            continue
        o = CACHE / f"{i}.png"
        if not o.exists():
            img = cv2.imread(paths[i], cv2.IMREAD_COLOR)
            assert img is not None, i
            cv2.imwrite(str(o), crop_pad_resize(img, 392))
        cps.append(str(o))
    a["cached_path"] = cps
    a["patient_id"] = a.patient_id.fillna(-1)
    return a


def _recalls(P, y, src, b):
    p = (np.log(P + 1e-12) + b).argmax(1)
    return np.array([((p == g) & (y == g) & (src == s)).sum() / max(((y == g) & (src == s)).sum(), 1) for s in ("eyepacs", "aptos") for g in range(5)])


def cmd_fit():
    """K3: yalnız 783 ayar görüntüsünde; koordinat yükselişi (ON_KAYIT), sonra dondur. Geliştirme tahmini bu adımda YOK."""
    assert not (OUT / "K3_FROZEN.json").exists()
    a = _ayar_df()
    o = _predict(a)
    o["kaynak"] = a.kaynak.values
    o.to_csv(OUT / "ayar_olasiliklari_YEREL.csv", index=False)
    P, y, src = o[[f"prob_{i}" for i in range(5)]].to_numpy(), o.y_true.to_numpy(), o.kaynak.to_numpy()
    grid = np.round(np.arange(-4, 4.0001, 0.05), 2)

    def key(b):
        r = _recalls(P, y, src, b)
        return (round(r.min(), 12), round(r.mean(), 12), -round(np.abs(b).sum(), 6))
    b = np.zeros(5)
    best = key(b)
    tur = 0
    for tur in range(1, 51):
        changed = False
        for k in (1, 2, 3, 4):
            cands = []
            for v in grid:
                c = b.copy()
                c[k] = v
                cands.append((key(c), tuple(-c), c))
            cands.sort(key=lambda t: (t[0], t[1]), reverse=True)  # büyük ölçüt; eşitlikte sözlük sırası küçük b
            if cands[0][0] > best or (cands[0][0] == best and not np.array_equal(cands[0][2], b) and tuple(cands[0][2]) < tuple(b)):
                if not np.array_equal(cands[0][2], b):
                    b, best, changed = cands[0][2], cands[0][0], True
        if not changed:
            break
    r = _recalls(P, y, src, b)
    save_json({"b": [float(x) for x in b], "tur": tur, "ayar_recall": {f"{s}_{g}": float(r[i]) for i, (s, g) in enumerate((s, g) for s in ("eyepacs", "aptos") for g in range(5))},
               "ayar_min_recall": float(r.min()), "ayar_olasiliklari_sha256": sha256_file(OUT / "ayar_olasiliklari_YEREL.csv"),
               "final_sha256": sha256_file(RD / "final.pt"), "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "not": "K3 dondu; geliştirme tahminleri bundan sonra alınır"}, OUT / "K3_FROZEN.json")
    print(open(OUT / "K3_FROZEN.json", encoding="utf-8").read())


def cmd_report():
    from course_res384_threshold import five_class
    k3 = json.load(open(OUT / "K3_FROZEN.json", encoding="utf-8"))
    b = np.array(k3["b"])
    ds = K.dev_sets()
    pred, rows, cms = {}, [], {}
    for k, d in ds.items():
        f = RD / f"gelistirme_{k}.csv"
        if not f.exists():
            _predict(d).to_csv(f, index=False)
        o = pd.read_csv(f).set_index("image").loc[d.image].reset_index()
        assert (o.y_true.to_numpy() == d.label.to_numpy()).all()
        P, y = o[[f"prob_{i}" for i in range(5)]].to_numpy(), o.y_true.to_numpy()
        ctx = {"referans_K1": resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv"), "rfg_ddr_kontrol_K1": resolve(f"outputs/rfg_ddr/runs/kontrol_s42/gelistirme_{k}.csv")}
        pr = {"K1": five_class(o, THR), "K2": P.argmax(1), "K3": (np.log(P + 1e-12) + b).argmax(1)}
        for n, fpath in ctx.items():
            c = pd.read_csv(fpath).set_index("image").loc[d.image].reset_index()
            pr[n] = five_class(c, THR)
        for n, p in pr.items():
            cm = np.zeros((5, 5), int)
            np.add.at(cm, (y, p), 1)
            cms[(n, k)] = cm
            for g in range(5):
                nn, c = int(cm[g].sum()), int(cm[g, g])
                rows.append({"kural": n, "kaynak": k, "evre": g, "dogru": c, "toplam": nn, "recall": c / nn, "yuzde80e_eksik": max(0, math.ceil(0.8 * nn) - c)})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    mn = {n: float(T[T.kural == n].recall.min()) for n in T.kural.unique()}
    P1 = mn["K3"] >= 0.239
    P2 = mn["K3"] >= mn["K1"] + 0.10
    P3 = k3["ayar_min_recall"] - mn["K3"] <= 0.10
    hata = {n: {k: {"4->2": int(cms[(n, k)][4, 2]), "4->3": int(cms[(n, k)][4, 3]), "3->4": int(cms[(n, k)][3, 4]),
                    "0->1": int(cms[(n, k)][0, 1]), "1->0": int(cms[(n, k)][1, 0])} for k in ds} for n in ("K1", "K2", "K3", "referans_K1", "rfg_ddr_kontrol_K1")}
    guard = {n: {"aptos_e0": int(cms[(n, "aptos")][0, 0]), "aptos_e2": int(cms[(n, "aptos")][2, 2]),
                 "gecti": bool(cms[(n, "aptos")][0, 0] >= 181 and cms[(n, "aptos")][2, 2] >= 76)} for n in ("K1", "K2", "K3")}
    imin = T[T.kural == "K3"].recall.idxmin()
    dec = {"P1": bool(P1), "P2": bool(P2), "P3": bool(P3), "pilot_ilerledi": bool(P1 and P2 and P3), "min_recall": mn,
           "K3_en_dusuk_hucre": f"{T.kaynak[imin]} {T.evre[imin]}", "K3_eksi_K2_min_yp": 100 * (mn["K3"] - mn["K2"]),
           "ayar_min_recall_K3": k3["ayar_min_recall"], "ayar_gelistirme_dusus_yp": 100 * (k3["ayar_min_recall"] - mn["K3"]),
           "on_hucre_80": {n: bool((T[T.kural == n].recall >= 0.8).all()) for n in ("K1", "K2", "K3")}, "hatalar": hata, "aptos_korumalari": guard,
           "b": k3["b"], "not": "geliştirme bulgusu (EyePACS 1.899 + APTOS 352 daha önce incelendi); test açılmadı; başlangıç farklı olduğundan referansla fark yalnız kurala bağlanmaz",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    T["s"] = T.dogru.astype(str) + "/" + T.toplam.astype(str)
    pv = T.pivot_table(index=["kaynak", "evre"], columns="kural", values="s", aggfunc="first")
    k3t = T[T.kural == "K3"].set_index(["kaynak", "evre"])
    pv["K3_recall"] = (100 * k3t.recall).round(1)
    pv["K3_eksik"] = k3t.yuzde80e_eksik
    pd.set_option("display.width", 250)
    print(pv[["K1", "K2", "K3", "K3_recall", "K3_eksik", "referans_K1", "rfg_ddr_kontrol_K1"]].to_string())
    print(json.dumps({k: v for k, v in dec.items() if k != "hatalar"}, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(hata, ensure_ascii=False))


if __name__ == "__main__":
    {"register": main, "train": cmd_train, "fit": cmd_fit, "report": cmd_report}[sys.argv[1] if len(sys.argv) > 1 else "register"]()
