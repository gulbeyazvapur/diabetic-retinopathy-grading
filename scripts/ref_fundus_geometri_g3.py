"""KEŞİFSEL / DUYARLILIK: EyePACS geliştirme doğrulaması, gerçek evre 3, referans + sabit kural.

1) Duyarlılık: secim.csv'deki 12 hasta (tüm gözleriyle) çıkarılır; kalan doğru evre 3 (A) ile 3→2 (B) aynı yöntemle karşılaştırılır.
2) Geometri: 392 px girdide check_image ile aynı maske (genişlik 512'ye INTER_AREA, gri > 10); en büyük bağlantılı
   bileşenin sınır kutusu genişliği / yüksekliği kare kenarına oranlanır. Ayrıca yeniden boyutlandırmasız (392) maske de ölçülür.
3) check_image'in 392→512 davranışı gerçek girdilerde doğrulanır.
Eşik seçimi, kırpma değişikliği, test, eğitim yok. Görüntü bazlı çıktılar yalnız yerelde.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfg_kd as K  # noqa: E402
from course_res384_threshold import five_class  # noqa: E402
from extract_pilot_images import check_image  # noqa: E402

BASE = resolve("outputs/referans_gradcam_g23")
OUT = BASE / "fundus_alan" / "geometri"
OUT.mkdir(parents=True, exist_ok=True)
TAM = 0.95  # betimsel: kenarın ≥ %95'i "tam" sayılır

d = K.dev_sets()["eyepacs"]
o = pd.read_csv(resolve("outputs/rfg_eyemix/referans_val_eyepacs.csv")).set_index("image").loc[d.image].reset_index()
assert (o.y_true.to_numpy() == d.label.to_numpy()).all()
o["pred"] = five_class(o, K.THR)
o["cached_path"], o["patient_id"] = d.cached_path.to_numpy(), d.patient_id.to_numpy()
g3 = o[(o.y_true == 3) & o.pred.isin([2, 3])].copy()
g3["g"] = np.where(g3.pred == 3, "A", "B")
assert (g3.g == "A").sum() == 19 and (g3.g == "B").sum() == 87


def geom(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (512, int(512 * h / w)), interpolation=cv2.INTER_AREA)  # check_image ile aynı
    r = {"h_girdi": h, "w_girdi": w, "h_512": small.shape[0], "w_512": small.shape[1],
         "oran_check_image": float(check_image(Path(path))["fundus_fraction"]),
         "oran_512": float((small > 10).mean()), "oran_392_yenidenboyutsuz": float((gray > 10).mean())}
    for tag, m in (("512", small > 10), ("392", gray > 10)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        r[f"bb_w_{tag}"] = st[k, cv2.CC_STAT_WIDTH] / m.shape[1]
        r[f"bb_h_{tag}"] = st[k, cv2.CC_STAT_HEIGHT] / m.shape[0]
        r[f"enbuyuk_bilesen_payi_{tag}"] = st[k, cv2.CC_STAT_AREA] / m.sum()
        r[f"bilesen_sayisi_{tag}"] = n - 1
    return r


G = pd.DataFrame([geom(p) for p in g3.cached_path], index=g3.index)
g3 = pd.concat([g3, G], axis=1)
assert np.allclose(g3.oran_check_image, g3.oran_512.round(4), atol=1e-4)


def kat(w, h):
    if w >= TAM and h >= TAM:
        return "iki_eksen_tam"
    if w < TAM and h < TAM:
        return "iki_eksende_kucuk"
    return "dikeyde_dar" if h < TAM else "yatayda_dar"


g3["sekil"] = [kat(w, h) for w, h in zip(g3.bb_w_512, g3.bb_h_512)]
g3[["image", "patient_id", "pred", "g", "oran_512", "oran_392_yenidenboyutsuz", "bb_w_512", "bb_h_512",
    "bb_w_392", "bb_h_392", "sekil"]].to_csv(OUT / "gercek3_geometri_YEREL.csv", index=False)


def boot(df, col, seed=2026, B=2000):
    pats = df.patient_id.unique()
    by = {p: df[df.patient_id == p] for p in pats}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        s = pd.concat([by[p] for p in rng.choice(pats, len(pats), replace=True)])
        a, b = s[s.g == "A"][col], s[s.g == "B"][col]
        if len(a) and len(b):
            out.append(np.median(b) - np.median(a))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))], len(out)


def karsilastir(df, col):
    A, Bg = df[df.g == "A"], df[df.g == "B"]
    ci, nb = boot(df, col)
    return {"A_goruntu": int(len(A)), "A_hasta": int(A.patient_id.nunique()), "A_medyan": float(A[col].median()),
            "B_goruntu": int(len(Bg)), "B_hasta": int(Bg.patient_id.nunique()), "B_medyan": float(Bg[col].median()),
            "medyan_farki_B_eksi_A": float(Bg[col].median() - A[col].median()), "GA95": ci, "gecerli_bootstrap": nb}


sec = pd.read_csv(BASE / "secim.csv")
cik = set(sec.patient_id.astype(str))
assert len(cik) == 12
g3["patient_id"] = g3.patient_id.astype(str)
kalan = g3[~g3.patient_id.isin(cik)]
cikan_goruntu = int(len(g3) - len(kalan))

res = {"kesifsel": "duyarlılık analizi, geliştirme kümesi içinde; soru ilk 12 Grad-CAM örneğinden doğdu",
       "check_image_davranisi": {
           "girdi_boyutlari": sorted({f"{w}x{h}" for w, h in zip(g3.w_girdi, g3.h_girdi)}),
           "yeniden_boyut_sonrasi": sorted({f"{w}x{h}" for w, h in zip(g3.w_512, g3.h_512)}),
           "aciklama": "cv2.resize(g, (512, int(512*h/w)), INTER_AREA) koşulsuz çağrılır; 392x392 girdi 512x512'ye BÜYÜTÜLÜR",
           "oran_512_eksi_392_mutlak_fark_maks": float((g3.oran_512 - g3.oran_392_yenidenboyutsuz).abs().max()),
           "oran_512_eksi_392_medyan": float((g3.oran_512 - g3.oran_392_yenidenboyutsuz).median())},
       "tam_ornek_oran": karsilastir(g3, "oran_512"),
       "duyarlilik_12_hasta_cikarildi": {"cikarilan_hasta": 12, "cikarilan_gercek3_A_B_goruntu": cikan_goruntu,
                                         "oran": karsilastir(kalan, "oran_512")},
       "geometri_tam_ornek": {c: karsilastir(g3, c) for c in ("bb_w_512", "bb_h_512")},
       "geometri_kalan": {c: karsilastir(kalan, c) for c in ("bb_w_512", "bb_h_512")},
       "geometri_392_yenidenboyutsuz_medyan": {gg: {"bb_w": float(x.bb_w_392.median()), "bb_h": float(x.bb_h_392.median())}
                                               for gg, x in g3.groupby("g")},
       "sekil_kategorileri_esik": TAM,
       "sekil_tam_ornek": {gg: x.sekil.value_counts().to_dict() for gg, x in g3.groupby("g")},
       "sekil_kalan": {gg: x.sekil.value_counts().to_dict() for gg, x in kalan.groupby("g")},
       "enbuyuk_bilesen_payi_min": float(g3.enbuyuk_bilesen_payi_512.min()),
       "not": "Maske gri>10 eşiğine bağlı; karanlık kenarlı fundus da küçük/dar görünebilir. Çekimin nedeni (alan kesimi, "
              "kamera, kırpma) kesinleştirilmedi. 0,785≈π/4: kareye oturan tam daire."}
save_json(res, OUT / "ozet.json")
print(json.dumps(res, ensure_ascii=False, indent=1))
