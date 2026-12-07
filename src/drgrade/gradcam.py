"""Grad-CAM (Selvaraju vd. 2017) — CE ve CORAL modellerinin aynı test görüntülerinde
keşifsel karşılaştırması. Isı haritaları klinik lezyon kanıtı DEĞİLDİR.

Hedef skor (açıklanan sınıf c = modelin kendi tahmini; yapılandırılabilir):
  * Softmax (CE/WCE/Focal): s = logit_c (softmax öncesi)
  * CORAL: logit_k = w·φ(x) + b_k. c ≥ 1 için s = logit_{c-1}  (“y ≥ c” eşik skoru);
           c = 0 için s = −logit_0 (“y < 1”, normal lehine kanıt).
    Not: eşik bias'ları b_k sabittir; ∂logit_k/∂φ = w her k için aynıdır. Bu yüzden
    c ≥ 1 için tüm eşiklerden aynı harita çıkar: CORAL haritası paylaşılan sıralı
    skor w·φ(x)'in haritasıdır; c = 0'da işaret ters çevrilir.

Önceden tanımlı seçim kuralı (model güveninden bağımsız):
  Her omurga ve veri kümesi için CE ve CORAL tahminleri görüntü adıyla eşleştirilir.
  Her gerçek evre g ∈ {0..4} için görüntüler sha1(f"{seed}:{image}") ile sıralanır ve
  dört ortak-sonuç kategorisinin her birinden ilk n görüntü alınır:
     both_correct, ce_only_correct, coral_only_correct, both_wrong.
  Böylece her evrede her iki modelin doğru ve hatalı örnekleri AYNI görüntülerde
  gösterilir; bulunmayan kategoriler 'mevcut değil' olarak kaydedilir.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .conditions import BACKBONES, condition_id
from .data import build_transform
from .models import DRModel
from .utils import out_dir, save_json

CATEGORIES = ["both_correct", "ce_only_correct", "coral_only_correct", "both_wrong"]
CAT_TR = {"both_correct": "ikisi de doğru", "ce_only_correct": "yalnız CE doğru",
          "coral_only_correct": "yalnız CORAL doğru", "both_wrong": "ikisi de hatalı"}


class GradCAM:
    def __init__(self, model: DRModel):
        self.model = model.eval()
        self.acts = None
        self.grads = None
        self.h = model.cam_target_module().register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def remove(self):
        self.h.remove()

    def __call__(self, x: torch.Tensor, target_class: int | None = None) -> tuple[np.ndarray, int, float]:
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x).float()
            if self.model.head_type == "coral":
                pred = int((torch.sigmoid(logits) > 0.5).sum().item())
                c = pred if target_class is None else target_class
                score = logits[0, c - 1] if c >= 1 else -logits[0, 0]
            else:
                pred = int(logits.argmax(1).item())
                c = pred if target_class is None else target_class
                score = logits[0, c]
            score.backward()
        a, g = self.acts.detach()[0], self.grads.detach()[0]
        w = g.mean(dim=(1, 2))
        cam = F.relu((w[:, None, None] * a).sum(0))
        cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam, pred, float(score.item())


def select_images(ce: pd.DataFrame, coral: pd.DataFrame, n_per_cat: int, seed: int) -> pd.DataFrame:
    m = ce[["image", "y_true", "y_pred"]].merge(coral[["image", "y_pred"]], on="image",
                                                 suffixes=("_ce", "_coral"))
    ok_ce, ok_co = m.y_pred_ce == m.y_true, m.y_pred_coral == m.y_true
    m["category"] = np.select([ok_ce & ok_co, ok_ce & ~ok_co, ~ok_ce & ok_co],
                              CATEGORIES[:3], default="both_wrong")
    m["order_key"] = [hashlib.sha1(f"{seed}:{i}".encode()).hexdigest() for i in m["image"]]
    sel = []
    for g in range(5):
        for cat in CATEGORIES:
            sub = m[(m.y_true == g) & (m.category == cat)].sort_values("order_key").head(n_per_cat)
            if sub.empty:
                sel.append({"image": None, "y_true": g, "category": cat, "available": False})
            else:
                for _, r in sub.iterrows():
                    sel.append({**r.drop("order_key").to_dict(), "available": True})
    return pd.DataFrame(sel)


def _overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (rgb * (1 - alpha) + heat * alpha).astype(np.uint8)


def run_gradcam(cfg: dict, datasets=("internal", "external")) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gcfg = cfg["gradcam"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pdir = out_dir(cfg, "predictions")
    fdir = out_dir(cfg, "figures", "gradcam")
    man = pd.read_csv(out_dir(cfg, "manifests") / "eyepacs_manifest.csv")
    ext = pd.read_csv(out_dir(cfg, "manifests") / "aptos_external_manifest.csv")
    paths = {**dict(zip(man["image"], man.get("cached_path", man["path"]))),
             **dict(zip(ext["image"], ext.get("cached_path", ext["path"])))}
    tf = build_transform(False, cfg)
    size = cfg["data"]["img_size"]
    produced, skipped = [], []

    for b in BACKBONES:
        cids = {l: condition_id(b, l) for l in ("ce", "coral")}
        ckpts = {l: out_dir(cfg, "runs", c) / "best.pt" for l, c in cids.items()}
        if not all(p.exists() for p in ckpts.values()):
            skipped.append({"backbone": b, "reason": "CE veya CORAL checkpoint'i yok"})
            continue
        models = {}
        for l, p in ckpts.items():
            ck = torch.load(p, map_location=device, weights_only=False)
            mdl = DRModel(b, ck["head"], pretrained=False).to(device)
            mdl.load_state_dict(ck["model"])
            models[l] = GradCAM(mdl)
        for ds in datasets:
            f_ce, f_co = pdir / f"{cids['ce']}_{ds}.csv", pdir / f"{cids['coral']}_{ds}.csv"
            if not (f_ce.exists() and f_co.exists()):
                skipped.append({"backbone": b, "dataset": ds, "reason": "tahmin CSV'si yok"})
                continue
            sel = select_images(pd.read_csv(f_ce), pd.read_csv(f_co), gcfg["n_per_category"], cfg["seed"])
            sel.to_csv(fdir / f"{b}_{ds}_selection.csv", index=False)
            for g in range(5):
                rows = sel[(sel.y_true == g) & sel.available]
                if rows.empty:
                    continue
                fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3.1 * len(rows)), squeeze=False)
                for ax, (_, r) in zip(axes, rows.iterrows()):
                    bgr = cv2.imread(paths[r["image"]])
                    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (size, size))
                    x = tf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))[None].to(device)
                    ax[0].imshow(rgb); ax[0].set_title(f"{r['image']}\ngerçek={g} | {CAT_TR[r['category']]}", fontsize=8)
                    for j, l in enumerate(("ce", "coral"), start=1):
                        cam, pred, _ = models[l](x)
                        ax[j].imshow(_overlay(rgb, cam))
                        tgt = (f"logit_{pred}" if l == "ce" else
                               (f"logit(y>{pred-1})" if pred >= 1 else "−logit(y>0)"))
                        ax[j].set_title(f"{cids[l]} tahmin={pred}\nhedef skor: {tgt}", fontsize=8)
                    for a in ax:
                        a.axis("off")
                fig.suptitle(f"Grad-CAM (keşifsel) — {b} — {ds} — evre {g}", fontsize=10)
                fig.tight_layout()
                fp = fdir / f"{b}_{ds}_grade{g}.png"
                fig.savefig(fp, dpi=100)
                plt.close(fig)
                produced.append(str(fp))
        for m in models.values():
            m.remove()
    save_json({"produced": produced, "skipped": skipped, "rule": __doc__}, fdir / "gradcam_index.json")
    return {"produced": len(produced), "skipped": skipped}
