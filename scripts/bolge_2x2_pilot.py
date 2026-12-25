"""Eğitilebilir yüksek çözünürlüklü bölge pilotu (2×2 kadran + tam görüntü, dikkatli havuzlama), tohum 42.

Kontrol: 31ff8d07… (pilot_6db1a159 aday_s42), yeniden eğitilmez.
Aday: aynı başlangıç 6db1a159…, aynı 5.894 eğitim görüntüsü, aynı kayıtlı batch dizisi (f7ab82a8…), 3.000 optimizer adımı,
etkin batch 16 (mikro-batch × biriktirme), aynı optimizer/ısınma/kayıp/artırma; K3 aynı yöntemle yalnız 783 ayar görüntüsünde.
Girdi: orijinal fotoğraftan tek adımda crop_pad_resize(·, 784). Artırma 784'te (hflip + 15°, kontrolle aynı sınıflar ve sıra);
ardından GPU'da tam görüntü = 784→392 (antialias), karolar = 784'ün dört 392'lik kadranı.

Komutlar: register | cache | verify | memtest | train | fit | report. Test kümeleri KULLANILMAZ.
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.preprocess import crop_pad_resize
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_rfg_lr as L  # noqa: E402
import rfg_kd as K  # noqa: E402

SEED = 42
P6 = resolve("outputs/aday_kural/pilot_6db1a159")
OUT = resolve("outputs/aday_kural/bolge_2x2")
RD = OUT / "runs" / f"aday_s{SEED}"
CTRL = P6 / "runs/aday_s42"
CTRL_SHA = "31ff8d07fc6e1cfef960bc681768a9ca8b7534a7550b735f540afdb9c6c041e9"
START = Path("C:/dr_data/processed/aday_kural_6db1a159/baslangic_6db1a159_kopya.pt")
START_SHA = "6db1a159ccf8ef48aeb7fdde880c3eae42b2f8872e133acf489f8e9aa3104dea"
REF = resolve("outputs/course_aptos_ft/runs/aptosft_s42/runs/R-FL/best.pt")
REF_SHA_PREFIX = "bf4829fa"
CACHE = Path("C:/dr_data/processed/bolge_2x2/784")
BIG, SMALL = 784, 392
CTRL_B = [0.0, 0.45, 0.55, 0.6, -0.9]
PC = [f"prob_{k}" for k in range(5)]
CELLS = [(s, g) for s in ("eyepacs", "aptos") for g in range(5)]


# ----------------------------------------------------------------------------- listeler
def train_frame():
    """K.train_df() ile aynı satır sırası + orijinal yol."""
    m1, m2 = K.AD.manifests()
    e = m1[m1.split == "train"][["image", "label", "cached_path", "patient_id", "path"]].assign(kaynak="eyepacs")
    a = m2[m2.split == "train"][["image", "label", "cached_path", "patient_id", "path"]].assign(kaynak="aptos")
    df = pd.concat([e, a], ignore_index=True)
    ref = K.train_df().reset_index(drop=True)
    assert (df.image.astype(str).to_numpy() == ref.image.astype(str).to_numpy()).all()
    return df


def ayar_frame():
    a = pd.read_csv(P6 / "ayar_listesi_YEREL.csv", dtype={"image": str})
    a["image"] = a.image.astype(str)
    tr = train_frame().assign(image=lambda d: d.image.astype(str)).set_index("image")
    k = pd.read_csv(resolve("outputs/ref_512_layer/kume.csv"))
    r = pd.read_csv(resolve("outputs/course_aptos_reserve/reserve_final.csv"))
    paths = {**dict(zip(k.image.astype(str), k.path)), **dict(zip(r.image.astype(str), r.path))}
    a["path"] = [tr.at[i, "path"] if i in tr.index else paths[i] for i in a.image]
    a["patient_id"] = a.patient_id.fillna(-1)
    return a


def dev_frames():
    return K.dev_sets()


def big_path(img):
    return str(CACHE / f"{img}.png")


# ----------------------------------------------------------------------------- register
def cmd_register():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    p6 = json.load(open(P6 / "PREREGISTRATION.json", encoding="utf-8"))
    done = json.load(open(CTRL / "DONE.json", encoding="utf-8"))
    assert sha256_file(CTRL / "final.pt") == CTRL_SHA == done["final_sha256"]
    assert sha256_file(START) == START_SHA
    assert sha256_file(P6 / "aday_batch_dizisi.npy") == p6["batch_dizisi"]["aday_sha256"]
    assert sha256_file(P6 / "egitim_listesi_YEREL.csv") == p6["listeler"]["egitim"]["sha256"]
    assert sha256_file(P6 / "ayar_listesi_YEREL.csv") == p6["listeler"]["ayar"]["sha256"]
    k3c = json.load(open(P6 / "K3_FROZEN.json", encoding="utf-8"))
    ctrl_min = 128 / 327
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "soru": "Aynı başlangıç, liste, örnek sırası ve tarifle; dört yüksek çözünürlüklü kadran + tam görüntünün eğitilebilir omurga ve dikkatli havuzlamayla birlikte kullanılması, K3 altında on hücrenin en düşük recall'unu ve EyePACS 0–1 ayrımını kontrole göre iyileştiriyor mu?",
        "kapsam": "Karşılaştırma dört yüksek çözünürlüklü karo ile dikkatli havuzlamanın BİRLİKTE katkısını ölçer (tam görüntü kolunun 784→392 üretimi dahil). Karoların ve havuzlamanın ayrı katkısı bu pilotla ayrılamaz. Tek tohum; geliştirme bulgusu.",
        "kontrol": {"model": "pilot_6db1a159 aday_s42 final.pt", "sha256": CTRL_SHA, "yeniden_egitim": False,
                    "K3_b": k3c["b"], "K3_ayar_olasiliklari_sha256": k3c["ayar_olasiliklari_sha256"],
                    "gelistirme_tahminleri": {k: sha256_file(CTRL / f"gelistirme_{k}.csv") for k in ("eyepacs", "aptos")},
                    "K3_min_recall_gelistirme": "128/327 (EyePACS evre 2)"},
        "aday": {
            "baslangic": {"sha256": START_SHA, "kopya": str(START)},
            "egitim_listesi": {"dosya": "pilot_6db1a159/egitim_listesi_YEREL.csv", "sha256": p6["listeler"]["egitim"]["sha256"], "goruntu": 5894},
            "batch_dizisi": {"dosya": "pilot_6db1a159/aday_batch_dizisi.npy", "sha256": p6["batch_dizisi"]["aday_sha256"]},
            "ayar_listesi": {"dosya": "pilot_6db1a159/ayar_listesi_YEREL.csv", "sha256": p6["listeler"]["ayar"]["sha256"], "goruntu": 783},
            "girdi": {"onbellek": f"orijinal fotoğraftan tek adımda crop_pad_resize(·, {BIG}) (kontrolün 392 önbelleğiyle aynı fonksiyon, IMREAD_COLOR tam çözünürlük)",
                      "artirma": "784 px uint8 üzerinde RandomHorizontalFlip(0,5) → RandomRotation(15°) (kontrolle aynı sınıflar, aynı sıra, aynı DataLoader tohumu ve worker sayısı)",
                      "tam_goruntu_kolu": "artırılmış 784 → 392 (torchvision resize, bilinear, antialias)",
                      "karolar": "artırılmış 784'ün dört örtüşmeyen 392×392 kadranı (sol üst, sağ üst, sol alt, sağ alt)",
                      "normalizasyon": "0,5 / 0,5 (kontrolle aynı)"},
            "mimari": {"omurga": "ViT-S/14 reg4, beş girdi için ortak ve eğitilebilir (başlangıç 6db1a159)",
                       "havuzlama": "gated attention (Ilse ve ark. 2018): V 384→128 tanh, U 384→128 sigmoid, w 128→1; w sıfırla başlar (ilk adımda eşit ağırlık = ortalama)",
                       "baslik": "Linear(384,5), başlangıcın başlığından"},
            "tarif": {"optimizer_adimi": K.STEPS, "etkin_batch": K.BATCH, "biriktirme": "mikro-batch m (bellek denemesiyle), biriktirme 16/m; kayıp 16/m'ye bölünür",
                      "optimizer": f"AdamW omurga {L.LR_BACKBONE}; başlık + dikkat {L.LR_HEAD}; wd 1e-2",
                      "zamanlayici": f"{K.WARMUP} optimizer adımı doğrusal ısınma, sonra sabit; her optimizer adımında bir kez ilerler (mikro-batch başına değil)",
                      "kayip": "Focal γ=2", "amp": True, "checkpoint": "son adım (3.000); ara geliştirme ölçümü yok; checkpoint seçimi yok"},
            "bellek_denemesi": "Gerçek eğitim batch'leriyle 2 tam optimizer adımı (ileri + geri + AdamW). Sıra: mikro-batch 4 → 2 → 2 + gradient checkpointing. Geçiş: OOM yok ve tepe ayrılmış bellek ≤ 7,0 GiB. İlk geçen ayar kullanılır; eğitim ağırlıklarını etkilemez (ayrı süreç)."},
        "K3": {"yontem": "pilot_6db1a159 ile aynı: argmax_k[log p_k + b_k], b_0=0; koordinat yükselişi b1..b4, ızgara [-4,4] adım 0,05, en çok 50 tur; ölçüt on ayar recall'unun en küçüğü; eşitlikte ortalama recall, sonra küçük L1, sonra sözlük sırası küçük b",
               "veri": "yalnız 783 ayar görüntüsü, artırmasız", "dogrulama": "aynı kod kontrolün kayıtlı ayar olasılıklarından kontrolün b'sini yeniden üretmeli",
               "dondurma": "b ve ayar olasılıkları SHA ile K3_FROZEN.json'a yazılır; ancak SONRA geliştirme tahmini alınır"},
        "degerlendirme": {"veri": "EyePACS geliştirme 1.899 (965 hasta) + APTOS geliştirme 352; daha önce incelendi → geliştirme bulgusu",
                          "tablo": "on hücre × (aday, kontrol) K3: doğru/toplam, recall, %80'e eksik",
                          "hata_gecisleri": "EyePACS 0→1, 1→0, 2→1: aynı görüntülerde kontrolde var/adayda yok (düzelen) ve kontrolde yok/adayda var (yeni); evre 4 kaybı ve 4→2, 4→3"},
        "gecis_sartlari": {
            "A1": {"tanim": "aday K3 on hücre en düşük geliştirme recall'u ≥ 128/327 + 0,05", "esik": ctrl_min + 0.05},
            "A2": {"tanim": "EyePACS 0–1 AUC (skor p1/(p0+p1), gerçek evre 0 ve 1 görüntüleri): aday − kontrol ≥ +0,05 VE hasta düzeyinde eşleştirilmiş bootstrap %95 GA alt sınırı > 0",
                   "bootstrap": "2.000 tekrar, tohum 2026, hasta yeniden örnekleme, aynı örneklemde iki model", "esik_fark": 0.05},
            "A3": {"tanim": "APTOS K3: evre 0 ≥ 178/183 ve evre 2 ≥ 72/91"},
            "A4": {"tanim": "aday ayar en düşük recall'u (K3) − aday geliştirme en düşük recall'u (K3) ≤ 0,10"},
            "gecis": "A1 ∧ A2 ∧ A3 ∧ A4",
            "ayrica": "APTOS sıkı korumaları (evre 0 ≥ 181/183, evre 2 ≥ 76/91) ve on hücrenin her birinin ≥ %80 olup olmadığı ayrı bildirilir; geçiş şartı değildir",
            "durma": "geçmezse kapanır; ek tohum, yeni arama, checkpoint seçimi yok. Geçerse tohum 43/44 yalnız kullanıcı onayıyla"},
        "sabit_kalan": {"referans": "bf4829fa…; APTOS 940 sabit eşikli ana sonuç (740/940, QWK 0,8851) ayrı kayıt",
                        "cnn_498": "ayrı kayıt; bu pilotta kullanılmaz",
                        "kapali": "APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662 açılmaz"}}
    save_json(json.loads(json.dumps(reg, default=float)), OUT / "PREREGISTRATION.json")
    print("ön kayıt yazıldı", reg["registered_at"], "A1 eşiği", ctrl_min + 0.05)


# ----------------------------------------------------------------------------- cache
def _cache_one(item):
    img, path = item
    o = big_path(img)
    if Path(o).exists():
        return o, None
    x = cv2.imread(path, cv2.IMREAD_COLOR)
    if x is None:
        return o, "okunamadı"
    cv2.imwrite(o, crop_pad_resize(x, BIG))
    return o, None


def cmd_cache():
    assert (OUT / "PREREGISTRATION.json").exists()
    CACHE.mkdir(parents=True, exist_ok=True)
    tr = train_frame()
    egit = set(pd.read_csv(P6 / "egitim_listesi_YEREL.csv").image.astype(str))
    tr = tr[tr.image.astype(str).isin(egit)]
    assert len(tr) == 5894
    ay = ayar_frame()
    dv = pd.concat(dev_frames().values())
    allimg = pd.concat([tr[["image", "path"]], ay[["image", "path"]], dv[["image", "path"]]]).assign(image=lambda d: d.image.astype(str)).drop_duplicates("image")
    t0 = time.time()
    with Pool(6) as p:
        res = p.map(_cache_one, list(zip(allimg.image, allimg.path)), chunksize=16)
    bad = [o for o, e in res if e]
    shapes = {cv2.imread(o).shape for o in pd.Series([o for o, _ in res]).sample(30, random_state=0)}
    rep = {"goruntu": len(allimg), "egitim": len(tr), "ayar": len(ay), "gelistirme": len(dv), "hata": len(bad), "ornek_boyut": [list(s) for s in shapes],
           "saniye": round(time.time() - t0), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(rep, OUT / "onbellek_raporu.json")
    print(rep)
    assert not bad and shapes == {(BIG, BIG, 3)}


# ----------------------------------------------------------------------------- dataset / model
class BigDS:
    """784 uint8 döndürür; artırma kontrolle aynı sınıflar ve sırayla."""

    def __init__(self, paths, labels, train):
        from torchvision import transforms as T
        self.p, self.y = list(paths), np.asarray(labels)
        self.aug = T.Compose([T.RandomHorizontalFlip(0.5), T.RandomRotation(15)]) if train else None

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        import torch
        x = cv2.imread(self.p[i], cv2.IMREAD_COLOR)
        if x is None:
            raise IOError(self.p[i])
        x = torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous()
        if self.aug is not None:
            x = self.aug(x)
        return x, int(self.y[i]), i


def make_crops(u8):
    """u8: B×3×784×784 (GPU) → B×5×3×392×392 normalize (0,5/0,5). Sıra: tam, sol üst, sağ üst, sol alt, sağ alt."""
    import torch
    from torchvision.transforms import functional as F
    x = u8.float() / 255.0
    full = F.resize(x, [SMALL, SMALL], antialias=True)
    t = [x[..., :SMALL, :SMALL], x[..., :SMALL, SMALL:], x[..., SMALL:, :SMALL], x[..., SMALL:, SMALL:]]
    return (torch.stack([full] + t, 1) - 0.5) / 0.5


def build_model(base):
    import torch
    from torch import nn

    class QuadModel(nn.Module):
        def __init__(self, b):
            super().__init__()
            self.backbone, self.head = b.backbone, b.head
            d = self.backbone.num_features
            self.att_V, self.att_U, self.att_w = nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1)
            nn.init.zeros_(self.att_w.weight)
            nn.init.zeros_(self.att_w.bias)

        def forward(self, x, return_att=False):
            B, Kc = x.shape[:2]
            h = self.backbone(x.flatten(0, 1)).view(B, Kc, -1).float()
            a = torch.softmax(self.att_w(torch.tanh(self.att_V(h)) * torch.sigmoid(self.att_U(h))), dim=1)
            out = self.head((a * h).sum(1))
            return (out, a.squeeze(-1)) if return_att else out
    return QuadModel(base)


def new_model(dev, load_start=True):
    import torch

    from drgrade.utils import set_seed
    set_seed(SEED, True)
    K.C.patch_norm()
    base = K.load_model(START, "cpu") if load_start else K.C.make_model_class()(load=False)
    m = build_model(base)
    return m.to(dev)


def _train_seq():
    df = train_frame()
    seq = np.load(P6 / "aday_batch_dizisi.npy")
    return df, seq


def _optimizer(m):
    import torch
    head = list(m.head.parameters()) + list(m.att_V.parameters()) + list(m.att_U.parameters()) + list(m.att_w.parameters())
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": head, "lr": L.LR_HEAD}]
    return torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2), [L.LR_BACKBONE, L.LR_HEAD]


# ----------------------------------------------------------------------------- verify
def cmd_verify():
    import torch
    from torchvision import transforms as T
    from torchvision.transforms import functional as F
    K.C.patch_norm()
    df, seq = _train_seq()
    rng = np.random.default_rng(0)
    pick = rng.choice(np.unique(seq), 32, replace=False)
    rep = {"ornek": int(len(pick))}
    # (a) artırma kapalı: tam görüntü kolu vs kontrolün 392 girdisi
    diffs, ious = [], []
    full_in, ctrl_in = [], []
    for i in pick:
        b = torch.from_numpy(cv2.cvtColor(cv2.imread(big_path(df.image[i])), cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        c = T.ToTensor()(cv2.cvtColor(cv2.imread(df.cached_path[i]), cv2.COLOR_BGR2RGB))
        c = T.Resize((SMALL, SMALL), antialias=True)(c)
        f = make_crops(b[None])[0, 0] * 0.5 + 0.5
        d = (f - c).abs() * 255
        diffs.append([float(d.mean()), float(d.max()), float(np.percentile(d.numpy(), 99))])
        mf, mc = f.mean(0) > 10 / 255, c.mean(0) > 10 / 255
        ious.append(float((mf & mc).sum() / (mf | mc).sum()))
        full_in.append((f - 0.5) / 0.5)
        ctrl_in.append((c - 0.5) / 0.5)
    D = np.array(diffs)
    rep["artirmasiz_tam_kol_vs_kontrol_392"] = {"ort_mutlak_fark_0_255": float(D[:, 0].mean()), "en_kotu_ornek_ort": float(D[:, 0].max()),
                                                 "p99_fark_ort": float(D[:, 2].mean()), "fundus_maske_iou_min": float(min(ious))}
    # kontrol modelinin iki girdideki olasılıkları
    dev = torch.device("cuda")
    cm = K.load_model(CTRL / "final.pt", dev).eval()
    with torch.no_grad(), torch.autocast("cuda"):
        pa = torch.softmax(cm(torch.stack(full_in).to(dev)).float(), 1).cpu().numpy()
        pb = torch.softmax(cm(torch.stack(ctrl_in).to(dev)).float(), 1).cpu().numpy()
    rep["kontrol_modeli_olasilik_farki"] = {"max_mutlak": float(np.abs(pa - pb).max()), "ort_mutlak": float(np.abs(pa - pb).mean()),
                                           "argmax_uyusma": f"{int((pa.argmax(1) == pb.argmax(1)).sum())}/{len(pa)}"}
    del cm
    # (b) artırma açık, aynı tohum: karolar ve tam görüntü aynı dönüşümlü 784'ten mi; kontrol artırmasıyla aynı parametreler mi
    chk = []
    for s, i in enumerate(pick[:6]):
        b = torch.from_numpy(cv2.cvtColor(cv2.imread(big_path(df.image[i])), cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        torch.manual_seed(1000 + s)
        ab = T.Compose([T.RandomHorizontalFlip(0.5), T.RandomRotation(15)])(b)
        cr = make_crops(ab[None])[0] * 0.5 + 0.5
        top = torch.cat([cr[1], cr[2]], 2)
        bot = torch.cat([cr[3], cr[4]], 2)
        re = torch.cat([top, bot], 1)
        r_err = float((re - ab.float() / 255).abs().max())
        f_err = float((F.resize(re, [SMALL, SMALL], antialias=True) - cr[0]).abs().max())
        torch.manual_seed(1000 + s)
        c = T.ToTensor()(cv2.cvtColor(cv2.imread(df.cached_path[i]), cv2.COLOR_BGR2RGB))
        ca = T.Compose([T.Resize((SMALL, SMALL), antialias=True), T.RandomHorizontalFlip(0.5), T.RandomRotation(15)])(c)
        same = float(((cr[0] - ca).abs() * 255).mean())
        torch.manual_seed(1000 + s + 500)
        cb = T.Compose([T.Resize((SMALL, SMALL), antialias=True), T.RandomHorizontalFlip(0.5), T.RandomRotation(15)])(c)
        other = float(((cr[0] - cb).abs() * 255).mean())
        fund = [float((cr[k].mean(0) > 10 / 255).float().mean()) for k in range(1, 5)]
        chk.append({"karolar_birlesince_784_max_hata": r_err, "birlesik_784_kucultulunce_tam_kol_max_hata": f_err,
                    "tam_kol_vs_kontrol_ayni_tohum_ort_fark": same, "tam_kol_vs_kontrol_farkli_tohum_ort_fark": other,
                    "karo_fundus_orani": fund})
        if s < 2:
            row = torch.cat([F.resize(cr[0], [196, 196], antialias=True)] + [F.resize(cr[k], [196, 196], antialias=True) for k in range(1, 5)], 2)
            cv2.imwrite(str(OUT / f"dogrulama_ornek{s}_YEREL.png"), cv2.cvtColor((row.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    rep["artirmali_tutarlilik"] = chk
    rep["gecti"] = bool(all(c["karolar_birlesince_784_max_hata"] < 1e-6 and c["birlesik_784_kucultulunce_tam_kol_max_hata"] < 1e-6 for c in chk)
                        and rep["artirmasiz_tam_kol_vs_kontrol_392"]["fundus_maske_iou_min"] > 0.98)
    save_json(rep, OUT / "dogrulama.json")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    assert rep["gecti"]


# ----------------------------------------------------------------------------- memtest
def _steps(m, opt, base, crit, scaler, loader, seq, lab, mb, n_steps, log_every=None, t0=None, hist=None, seen=None):
    import torch
    dev = torch.device("cuda")
    acc = K.BATCH // mb
    step, rl, ok = 0, 0.0, True
    for xb, y, idx in loader:
        if step < K.WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / K.WARMUP
        ii = idx.numpy()
        ok &= bool((ii == seq[step]).all()) and bool((y.numpy() == lab[seq[step]]).all())
        if seen is not None:
            np.add.at(seen, ii, 1)
        opt.zero_grad(set_to_none=True)
        xb, y = xb.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        tot = 0.0
        for c in range(acc):
            x = make_crops(xb[c * mb:(c + 1) * mb])
            with torch.autocast("cuda"):
                logits = m(x)
            loss = crit(logits.float(), y[c * mb:(c + 1) * mb]) / acc
            scaler.scale(loss).backward()
            tot += loss.item()
        scaler.step(opt)
        scaler.update()
        rl += tot
        step += 1
        if log_every and step % log_every == 0:
            hist.append({"step": step, "focal": rl / log_every})
            rl = 0.0
            print(f"adım {step} focal {hist[-1]['focal']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(RD / "history.json", orient="records", indent=1)
        if step >= n_steps:
            break
    return step, ok


def _loader(df, seq):
    import torch
    from torch.utils.data import DataLoader

    import drgrade.data as D
    g = torch.Generator()
    g.manual_seed(SEED)
    ds = BigDS([big_path(i) for i in df.image.astype(str)], df.label.to_numpy(), True)
    return DataLoader(ds, batch_sampler=[list(b) for b in seq], num_workers=4, pin_memory=True,
                      worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)


def cmd_memtest():
    import torch

    from drgrade.losses import build_loss
    import course_res512 as X
    df, seq = _train_seq()
    lab = df.label.to_numpy()
    res = []
    chosen = None
    for mb, ckpt in ((4, False), (2, False), (2, True)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            m = new_model(torch.device("cuda"))
            if ckpt:
                m.backbone.set_grad_checkpointing(True)
            m.train()
            opt, base = _optimizer(m)
            crit = build_loss("focal", None, X.cfg_for(392, SEED, 4)["train"]).cuda()
            scaler = torch.amp.GradScaler("cuda")
            t = time.time()
            n, ok = _steps(m, opt, base, crit, scaler, _loader(df, seq[:3]), seq, lab, mb, 2)
            torch.cuda.synchronize()
            r = {"mikro_batch": mb, "checkpointing": ckpt, "adim": n, "dizi_uyumu": ok, "saniye_2_adim": round(time.time() - t, 1),
                 "tepe_ayrilmis_GiB": torch.cuda.max_memory_reserved() / 2**30, "tepe_tahsis_GiB": torch.cuda.max_memory_allocated() / 2**30, "oom": False}
        except torch.cuda.OutOfMemoryError:
            r = {"mikro_batch": mb, "checkpointing": ckpt, "oom": True}
        res.append(r)
        print(r, flush=True)
        m = opt = scaler = crit = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        if not r["oom"] and r["tepe_ayrilmis_GiB"] <= 7.0:
            chosen = r
            break
    save_json({"denemeler": res, "secilen": chosen, "gecti": chosen is not None, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, OUT / "bellek_denemesi.json")
    assert chosen is not None


# ----------------------------------------------------------------------------- train
def cmd_train():
    import torch

    from drgrade.losses import build_loss
    import course_res512 as X
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    mem = json.load(open(OUT / "bellek_denemesi.json", encoding="utf-8"))
    ver = json.load(open(OUT / "dogrulama.json", encoding="utf-8"))
    assert mem["gecti"] and ver["gecti"]
    mb, ckpt = mem["secilen"]["mikro_batch"], mem["secilen"]["checkpointing"]
    assert sha256_file(START) == START_SHA and sha256_file(P6 / "aday_batch_dizisi.npy") == reg["aday"]["batch_dizisi"]["sha256"]
    assert sha256_file(P6 / "egitim_listesi_YEREL.csv") == reg["aday"]["egitim_listesi"]["sha256"]
    assert not (RD / "DONE.json").exists()
    RD.mkdir(parents=True, exist_ok=True)
    df, seq = _train_seq()
    ayar = set(pd.read_csv(P6 / "ayar_listesi_YEREL.csv").image.astype(str))
    assert not df.image.astype(str).iloc[np.unique(seq)].isin(ayar).any()
    lab = df.label.to_numpy()
    dev = torch.device("cuda")
    m = new_model(dev)
    if ckpt:
        m.backbone.set_grad_checkpointing(True)
    m.train()
    opt, base = _optimizer(m)
    crit = build_loss("focal", None, X.cfg_for(392, SEED, 4)["train"]).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    seen = np.zeros(len(df), np.int64)
    t0, hist = time.time(), []
    n, ok = _steps(m, opt, base, crit, scaler, _loader(df, seq), seq, lab, mb, K.STEPS, log_every=50, t0=t0, hist=hist, seen=seen)
    assert n == K.STEPS and ok
    torch.save({"model": m.state_dict(), "step": n, "cond": "bolge_2x2", "seed": SEED, "mikro_batch": mb, "checkpointing": ckpt}, RD / "final.pt")
    save_json({"optimizer_adimi": n, "etkin_batch": K.BATCH, "mikro_batch": mb, "biriktirme": K.BATCH // mb, "checkpointing": ckpt,
               "batch_dizisi_ve_etiketler_birebir": ok, "final_sha256": sha256_file(RD / "final.pt"),
               "farkli_goruntu": int((seen > 0).sum()), "ayar_goruntusu_goruldu": int(df.image.astype(str)[seen > 0].isin(ayar).sum()),
               "seconds": round(time.time() - t0), "baslangic_sha256_sonra": sha256_file(START), "kontrol_sha256_sonra": sha256_file(CTRL / "final.pt"),
               "referans_sha256_sonra": sha256_file(REF), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, RD / "DONE.json")
    print(open(RD / "DONE.json", encoding="utf-8").read())


# ----------------------------------------------------------------------------- predict / fit / report
def _predict(df):
    import torch
    from torch.utils.data import DataLoader
    done = json.load(open(RD / "DONE.json", encoding="utf-8"))
    assert sha256_file(RD / "final.pt") == done["final_sha256"]
    dev = torch.device("cuda")
    m = new_model(dev, load_start=False)
    m.load_state_dict(torch.load(RD / "final.pt", map_location="cpu", weights_only=False)["model"], strict=True)
    m.eval()
    ds = BigDS([big_path(i) for i in df.image.astype(str)], df.label.to_numpy(), False)
    probs, atts = [], []
    with torch.no_grad():
        for x, _, _ in DataLoader(ds, batch_size=8, num_workers=4, shuffle=False):
            with torch.autocast("cuda"):
                lo, a = m(make_crops(x.to(dev)), return_att=True)
            probs.append(torch.softmax(lo.float(), 1).cpu().numpy())
            atts.append(a.float().cpu().numpy())
    P, A = np.concatenate(probs), np.concatenate(atts)
    o = pd.DataFrame({"image": df.image.astype(str).to_numpy(), "patient_id": df.patient_id.to_numpy(), "y_true": df.label.to_numpy(), "y_pred": P.argmax(1)})
    for k in range(5):
        o[f"prob_{k}"] = P[:, k]
    for k, n in enumerate(("tam", "sol_ust", "sag_ust", "sol_alt", "sag_alt")):
        o[f"att_{n}"] = A[:, k]
    return o


def _recalls(P, y, src, b):
    p = (np.log(P + 1e-12) + b).argmax(1)
    return np.array([((p == g) & (y == g) & (src == s)).sum() / max(((y == g) & (src == s)).sum(), 1) for s, g in CELLS])


def k3_search(P, y, src):
    """pilot_6db1a159.cmd_fit ile birebir aynı arama."""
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
            cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
            if cands[0][0] > best or (cands[0][0] == best and not np.array_equal(cands[0][2], b) and tuple(cands[0][2]) < tuple(b)):
                if not np.array_equal(cands[0][2], b):
                    b, best, changed = cands[0][2], cands[0][0], True
        if not changed:
            break
    return b, tur


def cmd_fit():
    assert not (OUT / "K3_FROZEN.json").exists()
    c = pd.read_csv(P6 / "ayar_olasiliklari_YEREL.csv", dtype={"image": str})
    bc, _ = k3_search(c[PC].to_numpy(), c.y_true.to_numpy(), c.kaynak.to_numpy())
    assert np.allclose(bc, CTRL_B), f"K3 kodu kontrolün b'sini üretmedi: {bc}"
    a = ayar_frame()
    o = _predict(a)
    o["kaynak"] = a.kaynak.values
    assert (o.image.to_numpy() == c.image.astype(str).to_numpy()).all()
    o.to_csv(OUT / "ayar_olasiliklari_YEREL.csv", index=False)
    P, y, src = o[PC].to_numpy(), o.y_true.to_numpy(), o.kaynak.to_numpy()
    b, tur = k3_search(P, y, src)
    r = _recalls(P, y, src, b)
    save_json({"b": [float(x) for x in b], "tur": tur, "ayar_recall": {f"{s}_{g}": float(r[i]) for i, (s, g) in enumerate(CELLS)},
               "ayar_min_recall": float(r.min()), "ayar_olasiliklari_sha256": sha256_file(OUT / "ayar_olasiliklari_YEREL.csv"),
               "final_sha256": sha256_file(RD / "final.pt"), "kontrol_b_yeniden_uretildi": True, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "not": "K3 dondu; geliştirme tahminleri bundan sonra alınır"}, OUT / "K3_FROZEN.json")
    print(open(OUT / "K3_FROZEN.json", encoding="utf-8").read())


def _auc(s, y):
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cmd_report():
    k3 = json.load(open(OUT / "K3_FROZEN.json", encoding="utf-8"))
    k3c = json.load(open(P6 / "K3_FROZEN.json", encoding="utf-8"))
    ba, bc = np.array(k3["b"]), np.array(k3c["b"])
    ds = dev_frames()
    rows, cms, pr = [], {}, {}
    for k, d in ds.items():
        f = RD / f"gelistirme_{k}.csv"
        if not f.exists():
            _predict(d).to_csv(f, index=False)
        oa = pd.read_csv(f, dtype={"image": str}).set_index("image").loc[d.image.astype(str)].reset_index()
        oc = pd.read_csv(CTRL / f"gelistirme_{k}.csv", dtype={"image": str}).assign(image=lambda x: x.image.astype(str)).set_index("image").loc[d.image.astype(str)].reset_index()
        assert (oa.y_true.to_numpy() == d.label.to_numpy()).all() and (oc.y_true.to_numpy() == d.label.to_numpy()).all()
        y = d.label.to_numpy()
        for n, o, b in (("aday", oa, ba), ("kontrol", oc, bc)):
            p = (np.log(o[PC].to_numpy() + 1e-12) + b).argmax(1)
            pr[(n, k)] = (o, p)
            cm = np.zeros((5, 5), int)
            np.add.at(cm, (y, p), 1)
            cms[(n, k)] = cm
            for g in range(5):
                nn, c = int(cm[g].sum()), int(cm[g, g])
                rows.append({"model": n, "kaynak": k, "evre": g, "dogru": c, "toplam": nn, "recall": c / nn, "yuzde80e_eksik": max(0, math.ceil(0.8 * nn) - c)})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    mn = {n: float(T[T.model == n].recall.min()) for n in ("aday", "kontrol")}
    # A2: EyePACS 0–1 AUC, hasta düzeyinde eşleştirilmiş bootstrap
    e = ds["eyepacs"]
    mask = e.label.isin([0, 1]).to_numpy()
    yy = (e.label.to_numpy()[mask] == 1)
    sc = {}
    for n in ("aday", "kontrol"):
        o = pr[(n, "eyepacs")][0]
        sc[n] = (o.prob_1 / (o.prob_0 + o.prob_1)).to_numpy()[mask]
    pats = e.patient_id.to_numpy()[mask]
    up = np.unique(pats)
    idx = {p: np.where(pats == p)[0] for p in up}
    auc_a, auc_c = _auc(sc["aday"], yy), _auc(sc["kontrol"], yy)
    rng = np.random.default_rng(2026)
    bs = []
    for _ in range(2000):
        ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if yy[ii].all() or (~yy[ii]).all():
            continue
        bs.append(_auc(sc["aday"][ii], yy[ii]) - _auc(sc["kontrol"][ii], yy[ii]))
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    A1 = mn["aday"] >= 128 / 327 + 0.05
    A2 = (auc_a - auc_c) >= 0.05 and ci[0] > 0
    ca = cms[("aday", "aptos")]
    A3 = ca[0, 0] >= 178 and ca[2, 2] >= 72
    A4 = k3["ayar_min_recall"] - mn["aday"] <= 0.10
    # hata geçişleri (aynı görüntüler)
    gec = {}
    ye = ds["eyepacs"].label.to_numpy()
    pa_, pc_ = pr[("aday", "eyepacs")][1], pr[("kontrol", "eyepacs")][1]
    for t, w in ((0, 1), (1, 0), (2, 1)):
        sel = ye == t
        gec[f"{t}->{w}"] = {"kontrol": int((pc_[sel] == w).sum()), "aday": int((pa_[sel] == w).sum()),
                            "duzelen": int(((pc_[sel] == w) & (pa_[sel] != w)).sum()), "yeni": int(((pc_[sel] != w) & (pa_[sel] == w)).sum())}
    e4 = {}
    for k in ds:
        for n in ("aday", "kontrol"):
            cm = cms[(n, k)]
            e4[f"{k}_{n}"] = {"4_dogru": int(cm[4, 4]), "4->2": int(cm[4, 2]), "4->3": int(cm[4, 3]), "4->0/1": int(cm[4, 0] + cm[4, 1])}
    att = pr[("aday", "eyepacs")][0].groupby("y_true")[[c for c in pr[("aday", "eyepacs")][0].columns if c.startswith("att_")]].mean().round(3).to_dict(orient="index")
    dec = {"A1": bool(A1), "A1_esik": 128 / 327 + 0.05, "A2": bool(A2), "A3": bool(A3), "A4": bool(A4), "pilot_gecti": bool(A1 and A2 and A3 and A4),
           "min_recall": mn, "en_dusuk_hucre": {n: "{} {}".format(*T[T.model == n].loc[T[T.model == n].recall.idxmin(), ["kaynak", "evre"]].tolist()) for n in mn},
           "eyepacs_01_auc": {"aday": float(auc_a), "kontrol": float(auc_c), "fark": float(auc_a - auc_c), "ci95": ci, "bootstrap_n": len(bs)},
           "aptos_K3": {n: {"e0": int(cms[(n, "aptos")][0, 0]), "e2": int(cms[(n, "aptos")][2, 2])} for n in mn},
           "sik_koruma_181_76": {n: bool(cms[(n, "aptos")][0, 0] >= 181 and cms[(n, "aptos")][2, 2] >= 76) for n in mn},
           "on_hucre_80": {n: bool((T[T.model == n].recall >= 0.8).all()) for n in mn},
           "ayar_min_recall_aday": k3["ayar_min_recall"], "ayar_gelistirme_dusus_yp": 100 * (k3["ayar_min_recall"] - mn["aday"]),
           "hata_gecisleri_eyepacs": gec, "evre4": e4, "dikkat_ort_eyepacs_evre": att, "b_aday": k3["b"], "b_kontrol": k3c["b"],
           "kapsam": "dört yüksek çözünürlüklü karo + dikkatli havuzlamanın birlikte katkısı; tek tohum; geliştirme bulgusu; test açılmadı",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    T["s"] = T.dogru.astype(str) + "/" + T.toplam.astype(str)
    pv = T.pivot_table(index=["kaynak", "evre"], columns="model", values=["s", "recall", "yuzde80e_eksik"], aggfunc="first")
    pd.set_option("display.width", 250)
    print(pv.to_string())
    print(json.dumps(dec, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    {"register": cmd_register, "cache": cmd_cache, "verify": cmd_verify, "memtest": cmd_memtest,
     "train": cmd_train, "fit": cmd_fit, "report": cmd_report}[sys.argv[1]]()
