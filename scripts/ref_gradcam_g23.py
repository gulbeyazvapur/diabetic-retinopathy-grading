"""Referans (bf4829fa…, sabit 0,12896332 kuralı) Grad-CAM: EyePACS geliştirme doğrulaması, gerçek evre 3 görüntüleri.

Gruplar (kayıtlı tahminlerden): A = gerçek 3, tahmin 3 (19); B = gerçek 3, tahmin 2 (87).
Seçim (haritalara bakılmadan, önceden sabit): görüntüler sha1(f"{SEED}:{image}") ile sıralanır; önce A, sonra B'den sırayla,
hastası daha önce alınmamış ilk görüntü alınır → her grupta 6 farklı hasta, hasta başına tek görüntü, gruplar arası hasta tekrarı yok.
Grad-CAM: hedef = softmax öncesi logit_2 ve logit_3 (ayrı haritalar). Katman = son ViT bloğunun çıktısı (backbone.blocks[-1]);
ilk 5 belirteç (1 CLS + 4 register) atılır, 784 yama belirteci 28×28 satır-öncelikli ızgaraya dizilir, 392'ye bilineer büyütülür.
Girdi: geliştirme önbelleğindeki 392 px görüntü (crop_pad_resize), normalizasyon 0,5; float32 (AMP yok).
Görseller ve görüntü kimlikleri yalnız yerelde (outputs/ git dışı). Haritalar lezyon kanıtı değildir.

  select | check | run
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import rfg_kd as K  # noqa: E402
from course_res384_threshold import five_class  # noqa: E402

OUT = resolve("outputs/referans_gradcam_g23")
SEED, N, GRID, NPRE, SIZE = 2026, 6, 28, 5, 392


def cmd_select(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "secim.csv").exists()
    d = K.dev_sets()["eyepacs"]
    o = pd.read_csv(resolve("outputs/rfg_eyemix/referans_val_eyepacs.csv")).set_index("image").loc[d.image].reset_index()
    o["pred"] = five_class(o, K.THR)
    o["cached_path"] = d.cached_path.to_numpy()
    o["patient_id"] = d.patient_id.to_numpy()
    grp = {"A_gercek3_tahmin3": o[(o.y_true == 3) & (o.pred == 3)], "B_gercek3_tahmin2": o[(o.y_true == 3) & (o.pred == 2)]}
    assert len(grp["A_gercek3_tahmin3"]) == 19 and len(grp["B_gercek3_tahmin2"]) == 87
    used, rows = set(), []
    for g, df in grp.items():
        df = df.assign(k=[hashlib.sha1(f"{SEED}:{i}".encode()).hexdigest() for i in df.image]).sort_values("k")
        n = 0
        for r in df.itertuples():
            if r.patient_id in used:
                continue
            used.add(r.patient_id)
            rows.append({"grup": g, "image": r.image, "patient_id": r.patient_id, "y_true": 3, "pred": int(r.pred),
                         **{f"prob_{c}": float(getattr(r, f"prob_{c}")) for c in range(5)}, "cached_path": r.cached_path})
            n += 1
            if n == N:
                break
        assert n == N
    pd.DataFrame(rows).to_csv(OUT / "secim.csv", index=False)
    print(pd.DataFrame(rows).groupby("grup").patient_id.nunique().to_dict())


def model(dev):
    import torch  # noqa: F401
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    m = K.load_model(M.REF_CKPT, dev).eval().float()
    return m


def tensor(path, cfg):
    import drgrade.data as D
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return img, D.build_transform(False, cfg)(img)[None]


def cams(m, x, targets=(2, 3)):
    import torch
    import torch.nn.functional as F
    store = {}
    blk = m.backbone.blocks[-1]

    def hook(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))
    h = blk.register_forward_hook(hook)
    res = {}
    try:
        for t in targets:
            m.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = m(x).float()
                logits[0, t].backward()
            a, g = store["a"].detach()[0, NPRE:], store["g"].detach()[0, NPRE:]  # 784 × 384
            assert a.shape[0] == GRID * GRID
            w = g.mean(0)
            cam = F.relu((a * w).sum(1)).reshape(1, 1, GRID, GRID)
            cam = F.interpolate(cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            res[t] = cam / cam.max() if cam.max() > 0 else cam
            res["logits"] = logits.detach().cpu().numpy()[0]
    finally:
        h.remove()
    return res


def cmd_check(a):
    """(1) belirteç düzeni ve yama yerleşimi; (2) ilk görüntüde haritanın fundusla hizası (panel kaydedilir, gözle bakılır)."""
    import torch
    import course_res512 as X
    K.C.patch_norm()
    dev = torch.device("cuda")
    m = model(dev)
    cfg = X.cfg_for(SIZE, 42, 4)
    bb = m.backbone
    info = {"num_prefix_tokens": int(bb.num_prefix_tokens), "patch_size": list(bb.patch_embed.patch_size),
            "grid": list(bb.patch_embed.grid_size), "global_pool": bb.global_pool}
    assert info["num_prefix_tokens"] == NPRE and info["grid"] == [GRID, GRID]
    # yama yerleşimi: yalnız (satır 3, sütun 20) yamasını değiştir → değişen yama-gömme belirteci indeksi 3·28+20 olmalı
    x0 = torch.zeros(1, 3, SIZE, SIZE, device=dev)
    x1 = x0.clone()
    x1[..., 3 * 14:4 * 14, 20 * 14:21 * 14] = 1.0
    with torch.no_grad():
        e0, e1 = bb.patch_embed(x0), bb.patch_embed(x1)
    ch = torch.where((e0 - e1).abs().sum(-1)[0] > 1e-6)[0].tolist()
    info["yama_testi_degisen_belirtec"] = ch
    assert ch == [3 * GRID + 20], ch
    with torch.no_grad():
        f = bb.forward_features(x0)
    info["forward_features_sekli"] = list(f.shape)
    assert f.shape[1] == NPRE + GRID * GRID
    s = pd.read_csv(OUT / "secim.csv")
    r = s.iloc[0]
    img, x = tensor(r.cached_path, cfg)
    c = cams(m, x.to(dev))
    p = torch.softmax(torch.tensor(c["logits"]), 0).numpy()
    info["ilk_goruntu_olasilik_kayitliyla_max_fark"] = float(np.abs(p - s.loc[0, [f"prob_{k}" for k in range(5)]].to_numpy(float)).max())
    fund = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 10)
    info["ilk_goruntu_harita_kutlesi_fundus_icinde"] = {t: float((c[t] * fund).sum() / c[t].sum()) for t in (2, 3)}
    info["fundus_alan_orani"] = float(fund.mean())
    panel(img, c, OUT / "hiza_kontrol_ilk_goruntu.png", f"{r.grup}")
    save_json(info, OUT / "kontrol.json")
    print(json.dumps(info, ensure_ascii=False, indent=1))


def overlay(rgb, cam, alpha=0.45):
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (rgb * (1 - alpha) + heat * alpha).astype(np.uint8)


def panel(img, c, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = np.exp(c["logits"] - c["logits"].max())
    p /= p.sum()
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    for k, (im, t) in enumerate([(img, "392 px görüntü"), (overlay(img, c[2]), f"Grad-CAM evre 2 (p2={p[2]:.2f})"),
                                 (overlay(img, c[3]), f"Grad-CAM evre 3 (p3={p[3]:.2f})")]):
        ax[k].imshow(im)
        ax[k].set_title(t, fontsize=10)
        ax[k].axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_run(a):
    import torch
    import course_res512 as X
    assert json.load(open(OUT / "kontrol.json", encoding="utf-8"))["yama_testi_degisen_belirtec"] == [3 * GRID + 20]
    K.C.patch_norm()
    dev = torch.device("cuda")
    m = model(dev)
    cfg = X.cfg_for(SIZE, 42, 4)
    s = pd.read_csv(OUT / "secim.csv")
    (OUT / "paneller").mkdir(exist_ok=True)
    rows = []
    for i, r in s.iterrows():
        img, x = tensor(r.cached_path, cfg)
        c = cams(m, x.to(dev))
        p = torch.softmax(torch.tensor(c["logits"]), 0).numpy()
        fund = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 10
        name = f"{r.grup}_{i:02d}.png"
        panel(img, c, OUT / "paneller" / name, f"{r.grup} · örnek {i:02d}")
        cc = float(np.corrcoef(c[2].ravel(), c[3].ravel())[0, 1])
        rows.append({"grup": r.grup, "panel": name, "image": r.image, "patient_id": r.patient_id,
                     "olasilik_kayitliyla_max_fark": float(np.abs(p - np.array([r[f"prob_{k}"] for k in range(5)])).max()),
                     "p2": float(p[2]), "p3": float(p[3]), "harita_korelasyon_e2_e3": cc,
                     "fundus_ici_kutle_e2": float((c[2] * fund).sum() / max(c[2].sum(), 1e-9)),
                     "fundus_ici_kutle_e3": float((c[3] * fund).sum() / max(c[3].sum(), 1e-9)),
                     "bos_harita_e2": bool(c[2].max() == 0), "bos_harita_e3": bool(c[3].max() == 0)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "uretim_kaydi_YEREL.csv", index=False)
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    print(R.drop(columns=["image", "patient_id"]).round(3).to_string(index=False))




def cmd_gradkontrol(a):
    """Katman yolu + yama gradyanlarının sonlu/sıfırdan farklı olduğu + normalizasyon öncesi haritanın sabit olmadığı (12 örnek)."""
    import inspect

    import torch
    import torch.nn.functional as F
    from timm.models.vision_transformer import VisionTransformer as V

    import course_res512 as X
    K.C.patch_norm()
    dev = torch.device("cuda")
    m = model(dev)
    bb = m.backbone
    cfg = X.cfg_for(SIZE, 42, 4)
    yol = {"katman": "model.backbone.blocks[11] (son ViT bloğu) çıktısı, final LayerNorm (backbone.norm) ÖNCESİ",
           "sonrasi": "backbone.norm (belirteç başına LayerNorm) → global_pool_nlc('avg', num_prefix_tokens=5): x[:, 5:].mean(1) "
                      "→ fc_norm Identity → head_drop → backbone.head Identity → model.head Linear(384, 5)",
           "blok_sayisi": len(bb.blocks), "global_pool": bb.global_pool, "attn_pool_yok": bb.attn_pool is None,
           "fc_norm": type(bb.fc_norm).__name__, "ic_head": type(bb.head).__name__,
           "pool_kaynakta_prefix_atiliyor": "x[:, num_prefix_tokens:]" in inspect.getsource(__import__("timm").models.vision_transformer.global_pool_nlc)}
    assert bb.blocks[-1] is bb.blocks[11] and bb.attn_pool is None and bb.global_pool == "avg"
    s = pd.read_csv(OUT / "secim.csv")
    rows = []
    for i, r in s.iterrows():
        _, x = tensor(r.cached_path, cfg)
        x = x.to(dev)
        store = {}

        def hook(_m, _i, out):
            store["a"] = out
            out.register_hook(lambda g: store.__setitem__("g", g))
        h = bb.blocks[-1].register_forward_hook(hook)
        try:
            for t in (2, 3):
                m.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    lg = m(x).float()
                    lg[0, t].backward()
                g, act = store["g"][0], store["a"][0].detach()
                gp, gpre = g[NPRE:], g[:NPRE]
                raw = F.relu((act[NPRE:] * gp.mean(0)).sum(1))
                rows.append({"ornek": i, "logit": t, "grad_sonlu": bool(torch.isfinite(g).all()),
                             "yama_grad_mutlak_ort": float(gp.abs().mean()), "yama_grad_sifir_olmayan_oran": float((gp != 0).float().mean()),
                             "onek_grad_mutlak_max": float(gpre.abs().max()),
                             "ham_harita_min": float(raw.min()), "ham_harita_max": float(raw.max()), "ham_harita_std": float(raw.std()),
                             "ham_harita_pozitif_yama": int((raw > 0).sum())})
        finally:
            h.remove()
    R = pd.DataFrame(rows)
    ok = bool(R.grad_sonlu.all() and (R.yama_grad_mutlak_ort > 0).all() and (R.ham_harita_std > 0).all() and (R.ham_harita_max > R.ham_harita_min).all())
    save_json({"yol": yol, "gecti": ok, "ilk_ornek": R[R.ornek == 0].to_dict("records"),
               "12_ornek_ozet": {"grad_sonlu_hepsi": bool(R.grad_sonlu.all()), "yama_grad_ort_min": float(R.yama_grad_mutlak_ort.min()),
                                 "ham_std_min": float(R.ham_harita_std.min()), "pozitif_yama_min": int(R.ham_harita_pozitif_yama.min()),
                                 "onek_grad_max": float(R.onek_grad_mutlak_max.max())}}, OUT / "grad_kontrol.json")
    print(json.dumps(yol, ensure_ascii=False, indent=1))
    print(R.round(6).to_string(index=False))
    print("GEÇTİ" if ok else "GEÇMEDİ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "check", "run", "gradkontrol"])
    globals()[f"cmd_{ap.parse_args().cmd}"](ap.parse_args())
