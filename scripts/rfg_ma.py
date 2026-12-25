"""Mikroanevrizma (MA) konum kaybı pilotu (tohum 42).

Soru: eğitimde MA konumlarını göstermek, aynı modelin EyePACS evre 0–1 ayrımını geliştiriyor mu?

Kontrol ve aday: referansın (bf4829fa…) bir KOPYASINDAN başlar; aynı EyePACS 4.800 + APTOS 1.201 eğitim görüntüleri, aynı kayıtlı
batch dizisi (rfg_kd/batch_dizisi.npy), aynı 392 ön işleme, aynı artırma (hflip + 15°), Focal γ=2 beş evreli kayıp, 3.000 adım,
son adım değerlendirmesi. Her adımda iki koşul da aynı 4 Refined IDRiD eğitim görüntüsünü (kayıtlı IDRiD dizisi) omurgadan geçirir
ve MA konum kaybını hesaplar; TEK fark katsayı: aday λ = LAM, kontrol λ = 0. IDRiD görüntülerine evre etiketi atanmaz;
sınıflandırma kaybına girmezler. MA başlığı: yama belirteçleri (28×28) → Linear(384, 1); hedef = yamada MA pikseli var mı.
Tahminde yalnız fundus fotoğrafı ve beş sınıflı başlık kullanılır.

  data | register | check | train --cond {kontrol,aday} | report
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
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import course_rfg_lr as L  # noqa: E402
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/rfg_ma")
IDR = Path("C:/dr_data/raw/refined_idrid_v2")
CACHE = Path("C:/dr_data/processed/rfg_ma")
START = CACHE / "baslangic_referans_kopya.pt"
SEED, THR, SIZE, PATCH = 42, K.THR, 392, 14
GRID = SIZE // PATCH
STEPS, BATCH, WARMUP, EVAL_EVERY = K.STEPS, K.BATCH, K.WARMUP, K.EVAL_EVERY
IB = 4  # adım başına IDRiD görüntüsü
LAM = 0.25
MA_VAL = 255  # Refined IDRiD README: 255 = MA
AUC_MARGIN = 0.03
GUARD = K.GUARD
SEQ = K.OUT / "batch_dizisi.npy"
P = K.P


# ------------------------------------------------------------------ geometri (crop_pad_resize ile birebir)
def geom(img, extra=None, size=SIZE, thr=10):
    """crop_pad_resize ile aynı kırpma/dolgu/INTER_AREA; aynı dönüşüm `extra` (float maske) için de uygulanır."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = g > thr
    y0, y1, x0, x1 = 0, img.shape[0], 0, img.shape[1]
    if mask.sum() > 0.01 * g.size:
        ys, xs = np.where(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    def one(a):
        a = a[y0:y1, x0:x1]
        h, w = a.shape[:2]
        s = max(h, w)
        c = np.zeros((s, s) + a.shape[2:], dtype=a.dtype)
        c[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
        return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
    return one(img), (one(extra) if extra is not None else None)


def idrid_list(split="Train"):
    ims = sorted(f for f in (IDR / split / "Images").iterdir() if f.suffix.lower() in (".jpg", ".png"))  # IDRiD_27 .png
    rows = []
    for f in ims:
        lab = IDR / split / "Labels" / (f"{f.stem}_vessel.png" if split == "Train" else f"{f.stem}.png")
        assert lab.exists(), lab
        rows.append({"image": f"idrid_{f.stem}", "path": str(f), "label_path": str(lab), "label": -1})
    return pd.DataFrame(rows)


def cmd_data(a):
    from drgrade.dedup import scan_cross_dataset
    from drgrade.preprocess import crop_pad_resize
    OUT.mkdir(parents=True, exist_ok=True)
    (CACHE / "392").mkdir(parents=True, exist_ok=True)
    assert not (OUT / "idrid_egitim.csv").exists()
    tr = idrid_list("Train")
    # girdi denetimi: işaretsiz fundus fotoğrafı (3 kanal, maske/kaplama değil)
    chk = []
    for _, r in tr.iterrows():
        im = cv2.imread(r.path, cv2.IMREAD_UNCHANGED)
        lab = cv2.imread(r.label_path, cv2.IMREAD_UNCHANGED)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        chk.append({"image": r.image, "kanal": im.shape[2] if im.ndim == 3 else 1, "boyut": f"{im.shape[1]}x{im.shape[0]}",
                    "doygun_parlak_oran": float(((hsv[..., 1] > 250) & (hsv[..., 2] > 250)).mean()),
                    "benzersiz_renk_sayisi_ust": int(len(np.unique(im.reshape(-1, 3)[::97], axis=0))),
                    "etiket_tek_kanal": lab.ndim == 2, "etiket_MA_piksel": int((lab == MA_VAL).sum())})
    C = pd.DataFrame(chk)
    C.to_csv(OUT / "idrid_girdi_denetimi.csv", index=False)
    # kopya denetimi: IDRiD eğitim ↔ projedeki tüm EyePACS/APTOS görüntüleri (eğitim, geliştirme, kapalı test listeleri; yalnız hash)
    v = pd.read_csv(resolve("outputs/rfg_eyemix/veri.csv"))
    ap = pd.read_csv(resolve("outputs/course_aptos_ft/aptos_split.csv"))
    lk = pd.read_csv(resolve("outputs/region_pilot/kilitli_test.csv"))
    ex = pd.read_csv(resolve("outputs/eyepacs_test_extra/kilitli_ek_test.csv"))
    ex["path"] = [str(Path("C:/dr_data/raw/eyepacs_test_selected") / f"{i}.jpeg") for i in ex.image]
    ex = ex[[Path(p).exists() for p in ex.path]]
    m1, m2 = K.AD.manifests()
    held = pd.concat([v[["image", "path", "label", "patient_id"]], ap[["image", "path", "label", "patient_id"]],
                      lk[["image", "path", "label", "patient_id"]], ex.rename(columns={"evre": "label"})[["image", "path", "label", "patient_id"]],
                      m1[["image", "path", "label", "patient_id"]], m2[["image", "path", "label", "patient_id"]]]).drop_duplicates("image")
    held["split"] = "held"
    held["patient_id"] = held.patient_id.fillna(-1).astype(int)
    d = load_config("configs/course_res384.yaml")["data"]["dedup"]
    kw = dict(phash_strict=int(d["phash_strict"]), phash_candidate=int(d["phash_candidate"]), ncc_threshold=float(d["ncc_threshold"]),
              top_k=int(d["top_k"]), workers=8, internal_check=False)
    scan_cross_dataset(held[["image", "path", "label", "split", "patient_id"]], tr[["image", "label", "path"]], OUT / "kopya_tarama", **kw)
    rm = pd.read_csv(OUT / "kopya_tarama/aptos_removed.csv")
    tr = tr[~tr.image.isin(set(rm.aptos_image))].reset_index(drop=True)
    # önbellek: görüntü 392 PNG (crop_pad_resize), MA maskesi aynı geometriyle float16 .npy
    pos = neg = 0
    for _, r in tr.iterrows():
        im = cv2.imread(r.path, cv2.IMREAD_COLOR)
        lab = cv2.imread(r.label_path, cv2.IMREAD_UNCHANGED)
        ma = (lab == MA_VAL).astype(np.float32)
        gi, gm = geom(im, ma)
        assert np.array_equal(gi, crop_pad_resize(im, SIZE))
        cv2.imwrite(str(CACHE / "392" / f"{r.image}.png"), gi)
        np.save(CACHE / "392" / f"{r.image}_ma.npy", gm.astype(np.float16))
        t = gm.reshape(GRID, PATCH, GRID, PATCH).max(axis=(1, 3)) > 0
        pos += int(t.sum())
        neg += int((~t).sum())
    tr["cached_path"] = [str(CACHE / "392" / f"{i}.png") for i in tr.image]
    tr["mask_path"] = [str(CACHE / "392" / f"{i}_ma.npy") for i in tr.image]
    tr.to_csv(OUT / "idrid_egitim.csv", index=False)
    save_json({"idrid_egitim": len(tr), "kopya_cikarilan": sorted(rm.aptos_image.tolist()), "taranan_proje_goruntu": len(held),
               "kapali_test_ek_bulunan": int(len(ex)), "pozitif_yama": pos, "negatif_yama": neg, "pos_weight": neg / pos,
               "girdi_denetimi": {"kanal": C.kanal.value_counts().to_dict(), "boyut": C.boyut.value_counts().to_dict(),
                                  "doygun_parlak_oran_max": float(C.doygun_parlak_oran.max()),
                                  "etiket_tek_kanal_hepsi": bool(C.etiket_tek_kanal.all()), "MA_iceren": int((C.etiket_MA_piksel > 0).sum())}},
              OUT / "veri.json")
    print(json.load(open(OUT / "veri.json", encoding="utf-8")))


# ------------------------------------------------------------------ veri kümesi + ortak artırma
class IdridDS:
    def __init__(self, df, train=True, rot=15.0):
        import torchvision.transforms as T
        self.df, self.train = df.reset_index(drop=True), train
        self.flip, self.rotate = T.RandomHorizontalFlip(0.5), T.RandomRotation(rot)  # ana boru hattıyla aynı sınıflar (NEAREST)

    def __len__(self):
        return len(self.df)

    def joint(self, img_rgb, m):
        import torch
        import torchvision.transforms.functional as TF
        x = TF.to_tensor(img_rgb)
        t = torch.cat([x, torch.from_numpy(m.astype(np.float32))[None]], 0)
        if self.train:
            t = self.rotate(self.flip(t))  # görüntü ve maske TEK tensörde → aynı çevirme ve açı
        x, mm = t[:3], t[3]
        x = TF.normalize(x, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        tgt = (mm.reshape(GRID, PATCH, GRID, PATCH).amax(dim=(1, 3)) > 0).float().reshape(-1)
        return x, tgt, mm

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.cvtColor(cv2.imread(r.cached_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x, tgt, _ = self.joint(img, np.load(r.mask_path).astype(np.float32))
        return x, tgt, i


def build(dev, start=START):
    import torch
    from torch import nn
    m = K.load_model(start, dev)
    torch.manual_seed(SEED)
    ma_head = nn.Linear(m.backbone.num_features, 1).to(dev)
    return m, ma_head


def ma_logits(m, ma_head, x):
    f = m.backbone.forward_features(x)
    return ma_head(f[:, m.backbone.num_prefix_tokens:]).squeeze(-1)  # (B, 784)


def idrid_sequence(n):
    rng = np.random.default_rng(SEED + 1000)
    need = STEPS * IB
    return np.concatenate([rng.permutation(n) for _ in range(math.ceil(need / n))])[:need].reshape(STEPS, IB)


def cmd_register(a):
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    vj = json.load(open(OUT / "veri.json", encoding="utf-8"))
    tr = pd.read_csv(OUT / "idrid_egitim.csv")
    kreg = json.load(open(K.OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(SEQ) == kreg["iki_kosulda_ayni"]["batch_dizisi_sha256"]
    shutil.copyfile(M.REF_CKPT, START)
    assert sha256_file(START) == M.REF_SHA
    np.save(OUT / "idrid_dizisi.npy", idrid_sequence(len(tr)))
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "soru": "Eğitimde MA konumlarını göstermek aynı modelin EyePACS evre 0–1 ayrımını geliştiriyor mu?",
        "baslangic": {"kaynak": "referans bf4829fa… kopyası (orijinal değişmez)", "kopya": str(START), "sha256": M.REF_SHA},
        "idrid": {"veri": "Refined IDRiD v2 (Zenodo 18676805, CC BY 4.0) yalnız Train bölümü", "goruntu": len(tr),
                  "kopya_cikarilan": vj["kopya_cikarilan"], "evre_etiketi": "atanmaz; sınıflandırma kaybına girmez",
                  "girdi": "işaretsiz fundus fotoğrafı (1024×1024 RGB); maske yalnız hedef", "maske": "etiket == 255 (MA)",
                  "on_isleme": "crop_pad_resize 392 (aynı geometri maskeye; INTER_AREA)", "dizi_sha256": sha256_file(OUT / "idrid_dizisi.npy"),
                  "adim_basina": IB},
        "iki_kosulda_ayni": {"egitim": "EyePACS 4.800 + APTOS 1.201 (rfg_kd ile aynı)", "batch_dizisi_sha256": sha256_file(SEQ),
                             "adim": STEPS, "batch": BATCH, "kayip": "Focal γ=2 beş evre (sınıf ağırlığı yok)",
                             "artirma": "hflip 0,5 + RandomRotation 15° (ana ve IDRiD; IDRiD'de görüntü+maske tek tensörde)",
                             "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık ve MA başlığı {L.LR_HEAD}, wd 1e-2; {WARMUP} adım ısınma",
                             "idrid_ileri_gecis": "her adımda iki koşulda da hesaplanır (aynı RNG tüketimi)"},
        "tek_fark": f"aday kaybı = Focal + λ · BCEWithLogits(MA yama logitleri, yama hedefi; pos_weight = {vj['pos_weight']:.4f}), λ = {LAM}; kontrolde λ = 0",
        "ma_basligi": f"timm forward_features yama belirteçleri ({GRID}×{GRID}) → Linear(384, 1); hedef: {PATCH}×{PATCH} yamada MA pikseli > 0",
        "lambda_gerekce": "önceki yardımcı kayıp pilotlarıyla aynı değer; ayarlanmadı",
        "pos_weight_gerekce": "IDRiD eğitim maskelerinden artırmasız negatif/pozitif yama oranı (eğitimden önce sabit)",
        "checkpoint": f"son adım ({STEPS}); seçim yok",
        "on_dogrulama": "eğitimden önce `check`: MA kaybının omurgaya gradyan ilettiği ve görüntü–maske dönüşüm hizası",
        "karar_verisi": "EyePACS doğrulama 1.899 + APTOS doğrulama 352 (geliştirme doğrulaması)",
        "pilot_sarti": {"S_AUC": f"EyePACS 0–1 AUC (yalnız gerçek 0/1; s = p1/(p0+p1)): aday ≥ kontrol + {AUC_MARGIN}; "
                                 "aday−kontrol farkı için hasta bazlı eşleştirilmiş bootstrap %95 GA (2.000, tohum 2026)",
                        "not": "0,03 pilot için seçilen ilerleme payıdır"},
        "asil_hedef_ayri": {"kural": "sabit five_class t=0,12896332", "rapor": "on kaynak–evre çifti doğru/toplam (aday, kontrol, referans); "
                            "EyePACS evre 0 ve 1'de kontrole ve referansa göre görüntü bazında kazanılan/kaybedilen; APTOS korumaları "
                            f"(evre 0 ≥ {GUARD['aptos_e0']}/183, evre 2 ≥ {GUARD['aptos_e2']}/91) raporlanır; her evrede %80 ayrı",
                            "yorum_kurali": "S_AUC geçer ama EyePACS min(recall0, recall1) kontrole göre artmazsa: "
                                            "'sıralama iyileşti, sabit kuralla tanıma kazanımı gösterilemedi'"},
        "bilgi": "IDRiD Test (27) üzerinde MA yama AUC'si yalnız bilgi (konum öğrenildi mi)",
        "sonra": "tohum 42 sonrası durulur",
        "referans": {"sha256": M.REF_SHA, "uzerine_yazilmaz": True},
        "kapali": "APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662 (kopya taramasında yalnız hash)"}
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1, default=int))


def cmd_check(a):
    """Eğitimden önce: (1) MA kaybı omurgaya gradyan iletir; sınıflandırma başlığına iletmez. (2) Görüntü–maske hizası."""
    import torch
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    vj = json.load(open(OUT / "veri.json", encoding="utf-8"))
    tr = pd.read_csv(OUT / "idrid_egitim.csv")
    dev = torch.device("cuda")
    m, mh = build(dev)
    ds = IdridDS(tr, train=True)
    torch.manual_seed(0)
    xs, ts = zip(*[ds[i][:2] for i in range(IB)])
    x, t = torch.stack(xs).to(dev), torch.stack(ts).to(dev)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(vj["pos_weight"], device=dev))
    m.train()
    loss = crit(ma_logits(m, mh, x), t)
    loss.backward()
    gn = {"blok0": float(sum(p.grad.norm() ** 2 for p in m.backbone.blocks[0].parameters() if p.grad is not None) ** 0.5),
          "blok_son": float(sum(p.grad.norm() ** 2 for p in m.backbone.blocks[-1].parameters() if p.grad is not None) ** 0.5),
          "patch_embed": float(m.backbone.patch_embed.proj.weight.grad.norm()),
          "ma_basligi": float(mh.weight.grad.norm()),
          "siniflandirma_basligi_grad_yok": m.head.weight.grad is None}
    # hiza: görüntünün kendi gri kanalı 4. kanal olarak verilir → dönüştürülmüş görüntünün gri kanalıyla birebir aynı olmalı
    hz = []
    for i in range(6):
        r = tr.iloc[i]
        img = cv2.cvtColor(cv2.imread(r.cached_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        gray = img.mean(2) / 255.0
        for fp, ang in [(1.0, 15.0), (0.0, -15.0), (1.0, 7.0)]:
            d = IdridDS(tr.iloc[[i]], train=True)
            d.flip.p = fp
            d.rotate.degrees = [ang, ang]
            x1, _, g1 = d.joint(img, gray)
            xr = (x1 * 0.5 + 0.5).mean(0)
            ma = np.load(r.mask_path).astype(np.float32)
            _, _, m1 = d.joint(img, ma)
            hz.append({"image": r.image, "flip": fp, "aci": ang, "gri_max_fark": float((xr - g1).abs().max()),
                       "ma_piksel_once": int((ma > 0).sum()), "ma_piksel_sonra": int((m1 > 0).sum())})
    H = pd.DataFrame(hz)
    H.to_csv(OUT / "on_dogrulama_hiza.csv", index=False)
    ok = {"gradyan_omurgaya": gn["blok0"] > 0 and gn["blok_son"] > 0 and gn["patch_embed"] > 0, "siniflandirma_basligi_etkilenmez": gn["siniflandirma_basligi_grad_yok"],
          "hiza_birebir": bool(H.gri_max_fark.max() < 1e-5)}
    save_json({"gradyan_normlari": gn, "hiza_gri_max_fark": float(H.gri_max_fark.max()),
               "ma_piksel_orani_sonra_once_min": float((H.ma_piksel_sonra / H.ma_piksel_once.clip(lower=1)).min()),
               "sonuc": ok, "gecti": all(ok.values()), "zaman": time.strftime("%Y-%m-%d %H:%M:%S")}, OUT / "on_dogrulama.json")
    print(json.load(open(OUT / "on_dogrulama.json", encoding="utf-8")))
    assert all(ok.values())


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
    assert json.load(open(OUT / "on_dogrulama.json", encoding="utf-8"))["gecti"]
    vj = json.load(open(OUT / "veri.json", encoding="utf-8"))
    assert sha256_file(SEQ) == reg["iki_kosulda_ayni"]["batch_dizisi_sha256"]
    assert sha256_file(OUT / "idrid_dizisi.npy") == reg["idrid"]["dizi_sha256"]
    assert sha256_file(START) == M.REF_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    cond = a.cond
    lam = LAM if cond == "aday" else 0.0
    rd = OUT / "runs" / f"{cond}_s{SEED}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    df = K.train_df()
    seq = np.load(SEQ)
    iseq = np.load(OUT / "idrid_dizisi.npy")
    tr = pd.read_csv(OUT / "idrid_egitim.csv")
    set_seed(SEED, True)
    cfg = X.cfg_for(392, SEED, 4)
    dev = torch.device("cuda")
    m, mh = build(dev)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD},
              {"params": list(mh.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD, L.LR_HEAD]
    crit = build_loss("focal", None, cfg["train"]).to(dev)
    mcrit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(vj["pos_weight"], device=dev))
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(D.FundusDataset(df[["image", "label", "cached_path"]], D.build_transform(True, cfg)), batch_sampler=[list(b) for b in seq],
                        num_workers=4, pin_memory=True, worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)
    gi = torch.Generator()
    gi.manual_seed(SEED + 1000)
    iloader = DataLoader(IdridDS(tr, train=True), batch_sampler=[list(b) for b in iseq], num_workers=2, pin_memory=True,
                         worker_init_fn=D._seed_worker, generator=gi, persistent_workers=True)
    ds = K.dev_sets()

    def evaluate(step):
        m.eval()
        out = {}
        for k, d in ds.items():
            out[k] = _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[d.image].reset_index()
        m.train()
        h = {"step": step}
        for k, o in out.items():
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            h[f"{k}_dogru"] = [int(((y == c) & (p == c)).sum()) for c in range(5)]
        return h, out
    hist, step, rl, rm_, t0 = [], 0, 0.0, 0.0, time.time()
    seen = []
    m.train()
    mh.train()
    for (x, y, idx), (xi, ti, ii) in zip(loader, iloader):
        if step < WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / WARMUP
        if step < 3:
            seen.append((idx.tolist(), ii.tolist()))
        opt.zero_grad(set_to_none=True)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        xi, ti = xi.to(dev, non_blocking=True), ti.to(dev, non_blocking=True)
        with torch.autocast("cuda"):
            logits = m(x)
            ml = ma_logits(m, mh, xi)
        loss = crit(logits.float(), y)
        mloss = mcrit(ml.float(), ti)
        total = loss + lam * mloss
        scaler.scale(total).backward()
        scaler.step(opt)
        scaler.update()
        rl += loss.item()
        rm_ += mloss.item()
        step += 1
        if step % EVAL_EVERY == 0:
            h, _ = evaluate(step)
            h.update({"focal": rl / EVAL_EVERY, "ma_bce": rm_ / EVAL_EVERY})
            rl, rm_ = 0.0, 0.0
            hist.append(h)
            print(f"[{cond}] adım {step} focal {h['focal']:.4f} ma {h['ma_bce']:.4f} EyePACS {h['eyepacs_dogru']} APTOS {h['aptos_dogru']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    assert step == STEPS
    torch.save({"model": m.state_dict(), "ma_head": mh.state_dict(), "step": step, "cond": cond, "seed": SEED, "lambda": lam}, rd / "final.pt")
    _, out = evaluate(step)
    for k, o in out.items():
        o.to_csv(rd / f"gelistirme_{k}.csv", index=False)
    assert seen[0][0] == [int(i) for i in seq[0]] and seen[0][1] == [int(i) for i in iseq[0]]
    # bilgi: IDRiD Test (27) MA yama AUC'si
    from sklearn.metrics import roc_auc_score
    te = idrid_list("Test")
    m.eval()
    mh.eval()
    ys, ss = [], []
    with torch.no_grad():
        for _, r in te.iterrows():
            im = cv2.imread(r.path, cv2.IMREAD_COLOR)
            lab = cv2.imread(r.label_path, cv2.IMREAD_UNCHANGED)
            gi_, gm = geom(im, (lab == MA_VAL).astype(np.float32))
            xx, tt, _ = IdridDS(te, train=False).joint(cv2.cvtColor(gi_, cv2.COLOR_BGR2RGB), gm)
            with torch.autocast("cuda"):
                s = ma_logits(m, mh, xx[None].to(dev)).float().cpu().numpy().ravel()
            ys.append(tt.numpy())
            ss.append(s)
    ma_auc = float(roc_auc_score(np.concatenate(ys), np.concatenate(ss)))
    save_json({"cond": cond, "lambda": lam, "steps": step, "ilk_batch_dizi_ile_ayni": True, "final_sha256": sha256_file(rd / "final.pt"),
               "seconds": round(time.time() - t0), "idrid_test_ma_yama_auc_BILGI": ma_auc,
               "referans_sha256_sonra": sha256_file(M.REF_CKPT), "baslangic_kopya_sha256_sonra": sha256_file(START),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA


def auc01(o):
    from sklearn.metrics import roc_auc_score
    m = o.y_true.isin([0, 1]).to_numpy()
    s = (o.prob_1 / (o.prob_0 + o.prob_1).clip(lower=1e-12)).to_numpy()
    return m, s


def cmd_report(a):
    from sklearn.metrics import roc_auc_score

    from course_res384_threshold import five_class
    ds = K.dev_sets()
    src = {"aday": {k: OUT / f"runs/aday_s{SEED}/gelistirme_{k}.csv" for k in ds},
           "kontrol": {k: OUT / f"runs/kontrol_s{SEED}/gelistirme_{k}.csv" for k in ds},
           "referans": {k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv") for k in ds}}
    O, res, rows, pred = {}, {}, [], {}
    for mn, fs in src.items():
        O[mn], res[mn], pred[mn] = {}, {}, {}
        for k, f in fs.items():
            o = pd.read_csv(f).set_index("image").loc[ds[k].image].reset_index()
            assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
            O[mn][k] = o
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
    # AUC + hasta bazlı eşleştirilmiş bootstrap
    e = {mn: O[mn]["eyepacs"] for mn in src}
    msk, _ = auc01(e["aday"])
    y01 = (e["aday"].y_true.to_numpy()[msk] == 1)
    sc = {mn: auc01(e[mn])[1][msk] for mn in src}
    pid = ds["eyepacs"].patient_id.to_numpy()[msk]
    gidx = pd.factorize(pid)[0]
    ng = gidx.max() + 1
    pt = {mn: float(roc_auc_score(y01, sc[mn])) for mn in src}
    rng = np.random.default_rng(2026)
    bs = {mn: [] for mn in src}
    for _ in range(2000):
        w = np.bincount(rng.integers(0, ng, ng), minlength=ng)[gidx]
        if not (w[y01].sum() and w[~y01].sum()):
            continue
        for mn in src:
            bs[mn].append(roc_auc_score(y01, sc[mn], sample_weight=w))
    bs = {mn: np.array(v) for mn, v in bs.items()}
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    aucr = {"nokta": pt, "ga95": {mn: ci(bs[mn]) for mn in src},
            "aday_eksi_kontrol": {"nokta": pt["aday"] - pt["kontrol"], "ga95": ci(bs["aday"] - bs["kontrol"])},
            "aday_eksi_referans": {"nokta": pt["aday"] - pt["referans"], "ga95": ci(bs["aday"] - bs["referans"])},
            "n0": int((~y01).sum()), "n1": int(y01.sum()), "hasta": int(ng)}
    S_AUC = bool(pt["aday"] >= pt["kontrol"] + AUC_MARGIN)
    # EyePACS evre 0/1: görüntü bazında kazanılan / kaybedilen
    ye = ds["eyepacs"].label.to_numpy()
    gk = {}
    for other in ("kontrol", "referans"):
        gk[other] = {}
        for c in (0, 1):
            mm = ye == c
            a_ok, o_ok = pred["aday"]["eyepacs"][mm] == c, pred[other]["eyepacs"][mm] == c
            gk[other][f"evre{c}"] = {"kazanilan": int((a_ok & ~o_ok).sum()), "kaybedilen": int((~a_ok & o_ok).sum()),
                                     "net": int(a_ok.sum() - o_ok.sum())}
    rec = {mn: {c: float(res[mn]["eyepacs"][c, c] / res[mn]["eyepacs"][c].sum()) for c in (0, 1)} for mn in src}
    min01 = {mn: min(rec[mn].values()) for mn in src}
    aa = res["aday"]["aptos"]
    koruma = {mn: {"e0": f"{res[mn]['aptos'][0, 0]}/183", "e2": f"{res[mn]['aptos'][2, 2]}/91",
                   "gecti": bool(res[mn]["aptos"][0, 0] >= GUARD["aptos_e0"] and res[mn]["aptos"][2, 2] >= GUARD["aptos_e2"])} for mn in src}
    yorum = None
    if S_AUC and not (min01["aday"] > min01["kontrol"]):
        yorum = "sıralama iyileşti, sabit kuralla tanıma kazanımı gösterilemedi"
    dec = {"seed": SEED, "lambda": LAM, "S_AUC_gecti": S_AUC, "auc01_eyepacs": aucr, "yorum": yorum,
           "eyepacs_min_recall_0_1": min01, "eyepacs_evre01_gecis": gk, "aptos_koruma": koruma,
           "her_evre_80": {mn: {k: bool(all(res[mn][k][c, c] >= math.ceil(0.8 * res[mn][k][c].sum()) for c in range(5))) for k in ds} for mn in src},
           "cm": {mn: {k: res[mn][k].tolist() for k in ds} for mn in src},
           "idrid_test_ma_auc_BILGI": {c: json.load(open(OUT / f"runs/{c}_s{SEED}/DONE.json", encoding="utf-8"))["idrid_test_ma_yama_auc_BILGI"] for c in ("kontrol", "aday")},
           "referans_sha256": sha256_file(M.REF_CKPT),
           "not": "geliştirme doğrulaması; testler kullanılmadı; tohum 42 sonrası durulur", "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=int)), OUT / "KARAR_s42.json")
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="dogru").astype(int).astype(str)
          + "/" + T.pivot_table(index=["kaynak", "evre"], columns="model", values="toplam").astype(int).astype(str))
    print(json.dumps({k: v for k, v in dec.items() if k != "cm"}, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("data", "register", "check", "report"):
        sp.add_parser(c)
    t = sp.add_parser("train")
    t.add_argument("--cond", choices=["kontrol", "aday"], required=True)
    a = ap.parse_args()
    {"data": cmd_data, "register": cmd_register, "check": cmd_check, "train": cmd_train, "report": cmd_report}[a.cmd](a)
