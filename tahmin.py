"""Referans model (bf4829fa…) ile fundus fotoğrafı için DR evresi tahmini.

Kullanım (paket kök klasöründen):
    python tahmin.py --kontrol                      # ağırlık SHA-256 + CPU'da yükleme + sahte girdiyle ileri geçiş
    python tahmin.py goruntu1.png goruntu2.jpeg     # bir veya daha fazla fotoğraf
    python tahmin.py klasor/ --cikti tahminler.csv  # klasördeki .png/.jpg/.jpeg dosyaları

Adımlar (940 görüntülük APTOS testindeki ana sonuçla aynı kural):
  1. Ön işleme: siyah kenar kırpma → kare dolgu → 392×392 (INTER_AREA) → RGB → [0,1] → (x − 0,5) / 0,5
     (src/drgrade/preprocess.py: crop_pad_resize)
  2. Model: timm vit_small_patch14_reg4_dinov2 (RETFound-Green mimarisi), 784 parçanın ortalaması → Linear(384, 5) → softmax
  3. Sabit eşik kuralı (sonuclar/aptos_940/FROZEN.json, 0,12896332144737244):
     en olası evre 0 veya 1 ise s = p1 / (p0 + p1); s ≥ eşik → evre 1, değilse evre 0. En olası evre 2–4 ise değişmez.

Bu yazılım klinik tanı aracı değildir.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
CKPT = ROOT / "model" / "best.pt"
FROZEN = ROOT / "sonuclar" / "aptos_940" / "FROZEN.json"
EXPECTED_SHA = "bf4829fac23a61a6a85db8d781bf75ab12f454fd393b381d44ddcca9434fc8c2"
SIZE = 392


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_model():
    import timm
    from torch import nn

    class RFGModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("vit_small_patch14_reg4_dinov2", img_size=(SIZE, SIZE), num_classes=0, pretrained=False)
            self.backbone.global_pool = "avg"
            self.head = nn.Linear(self.backbone.num_features, 5)

        def forward(self, x):
            return self.head(self.backbone(x))
    return RFGModel()


def load_model(device="cpu"):
    import torch
    if not CKPT.exists():
        raise SystemExit("Model dosyası bulunamadı: model/best.pt\n"
                         "Ağırlık bu depoda yok. Danışmana gönderilen ZIP'teki "
                         "Diyabetik_Retinopati_Projesi/model/best.pt dosyasını bu deponun model/ klasörüne kopyalayın "
                         "(README.md → Demo).")
    sha = sha256(CKPT)
    if sha != EXPECTED_SHA:
        raise SystemExit(f"Ağırlık dosyasının SHA-256 değeri kayıtla uyuşmuyor: {sha}")
    m = build_model()
    m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["model"], strict=True)
    return m.to(device).eval(), sha


def threshold():
    fr = json.load(open(FROZEN, encoding="utf-8"))
    return float(fr["conditions"]["3_ince_ayarli_APTOS_dogrulama_esigi"]["threshold"])


def preprocess(path):
    import cv2
    import torch

    from drgrade.preprocess import crop_pad_resize
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Okunamadı: {path}")
    img = cv2.cvtColor(crop_pad_resize(img, SIZE), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return (x - 0.5) / 0.5


def decide(p, t):
    am = int(np.argmax(p))
    if am in (0, 1):
        s = p[1] / max(p[0] + p[1], 1e-12)
        return (1 if s >= t else 0), am, float(s)
    return am, am, None


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi", nargs="*")
    ap.add_argument("--kontrol", action="store_true")
    ap.add_argument("--cikti")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and not a.kontrol else "cpu"
    m, sha = load_model(dev)
    t = threshold()
    print(f"Ağırlık: {CKPT.name}  SHA-256 {sha} (kayıtla aynı)  cihaz {dev}  eşik {t}")
    if a.kontrol:
        with torch.no_grad():
            p = torch.softmax(m(torch.zeros(1, 3, SIZE, SIZE)), 1)[0].numpy()
        print(f"CPU yükleme ve ileri geçiş başarılı; sahte girdi olasılık toplamı {p.sum():.4f}")
        return
    files = []
    for g in a.girdi:
        g = Path(g)
        files += sorted(f for f in g.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")) if g.is_dir() else [g]
    if not files:
        ap.error("En az bir görüntü veya klasör verin (ya da --kontrol)")
    rows = []
    with torch.no_grad():
        for f in files:
            p = torch.softmax(m(preprocess(f)[None].to(dev)).float(), 1)[0].cpu().numpy()
            evre, am, s = decide(p, t)
            rows.append({"dosya": f.name, "evre_sabit_esik": evre, "en_olasi_evre_argmax": am, "s_p1_bolu_p0p1": s,
                         **{f"p{k}": float(p[k]) for k in range(5)}})
            print(f"{f.name}: evre {evre}  (argmax {am}; olasılıklar " + ", ".join(f"{v:.3f}" for v in p) + ")")
    if a.cikti:
        import pandas as pd
        pd.DataFrame(rows).to_csv(a.cikti, index=False)
        print(f"Yazıldı: {a.cikti}")


if __name__ == "__main__":
    main()
