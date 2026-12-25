"""Dondurulmuş omurga karşılaştırması: DINOv2 ViT-S/14 reg4 (lvd142m, doğal görüntü) vs RETFound-Green (orijinal ön eğitim ağırlığı).

İki omurga: aynı timm mimarisi (vit_small_patch14_reg4_dinov2, img_size 392, num_classes 0, global_pool 'avg' = 5 ön belirteç
hariç yama ortalaması, son LayerNorm'dan sonra). Aynı 6.001 eğitim (EyePACS 4.800 + APTOS 1.201) ve 2.251 geliştirme
(EyePACS 1.899 + APTOS 352) görüntüsü, aynı 392 px önbellek, artırma yok. Tek zorunlu fark: normalizasyon
(RETFound-Green 0,5/0,5; DINOv2 ImageNet ortalama/std).
Başlık: Linear(384,5), özellikler eğitim ortalama/std ile standartlaştırılır; ağırlıklı CE (sınıf ağırlığı yalnız eğitim
etiketlerinden: n / (5·n_c)); AdamW lr 1e-3, wd 1e-4, batch 256, 100 epoch, tohum 42, son epoch. Karar: argmax.

  fetch | register | run | report
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_rfg as C  # noqa: E402
import rfg_kd as K  # noqa: E402
import course_mix as M  # noqa: E402

OUT = resolve("outputs/omurga_uygulanabilirlik")
FEAT = Path("C:/dr_data/processed/omurga_dondurulmus")
REPO, FILE = "timm/vit_small_patch14_reg4_dinov2.lvd142m", "model.safetensors"
SIZE, SEED = 392, 42
EPOCHS, LR, WD, BS = 100, 1e-3, 1e-4, 256
NORM = {"retfound_green": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "dinov2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))}
NEED80 = {"eyepacs": [596, 451, 262, 110, 103], "aptos": [147, 28, 73, 14, 22]}
MARGIN = 0.05


def cmd_fetch(a):
    from huggingface_hub import HfApi, hf_hub_download
    OUT.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(REPO)
    p = hf_hub_download(REPO, FILE, revision=info.sha)
    rec = {"repo": REPO, "dosya": FILE, "revizyon_commit": info.sha, "yerel_yol": p, "boyut_bayt": Path(p).stat().st_size,
           "sha256": sha256_file(Path(p)), "indirildi": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(rec, OUT / "dinov2_agirlik_kaydi.json")
    print(json.dumps(rec, indent=1))


def build(name, dev):
    import timm
    import torch
    m = timm.create_model("vit_small_patch14_reg4_dinov2", img_size=(SIZE, SIZE), num_classes=0, pretrained=False)
    if name == "retfound_green":
        assert sha256_file(C.WEIGHTS) == C.WEIGHTS_SHA
        sd = torch.load(C.WEIGHTS, map_location="cpu", weights_only=True)
    else:
        from safetensors.torch import load_file
        rec = json.load(open(OUT / "dinov2_agirlik_kaydi.json", encoding="utf-8"))
        assert sha256_file(Path(rec["yerel_yol"])) == rec["sha256"]
        sd = load_file(rec["yerel_yol"])
        # timm'in ön eğitim yükleyicisiyle aynı: konum gömmesi 37×37 → 28×28 interpolasyon
        from timm.layers import resample_abs_pos_embed
        pe = sd["pos_embed"]
        if pe.shape[1] != m.pos_embed.shape[1]:
            sd["pos_embed"] = resample_abs_pos_embed(pe, new_size=m.patch_embed.grid_size, num_prefix_tokens=0 if m.no_embed_class else m.num_prefix_tokens)
    miss = m.load_state_dict(sd, strict=False)
    assert not miss.missing_keys and not miss.unexpected_keys, miss
    m.global_pool = "avg"
    assert m.num_prefix_tokens == 5 and m.global_pool == "avg"
    return m.to(dev).eval()


def cmd_register(a):
    assert not (OUT / "PREREGISTRATION.json").exists()
    rec = json.load(open(OUT / "dinov2_agirlik_kaydi.json", encoding="utf-8"))
    tr, ds = K.train_df(), K.dev_sets()
    assert len(tr) == 6001 and sum(len(d) for d in ds.values()) == 2251
    y = tr.label.to_numpy()
    w = len(y) / (5 * np.bincount(y, minlength=5))
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
           "taslak": "outputs/omurga_uygulanabilirlik/KARAR_TASLAK.json",
           "kontrol": {"ad": "RETFound-Green orijinal ön eğitim", "dosya": str(C.WEIGHTS), "sha256": C.WEIGHTS_SHA, "normalizasyon": NORM["retfound_green"]},
           "aday": {"ad": "DINOv2 ViT-S/14 reg4 lvd142m", **{k: rec[k] for k in ("repo", "dosya", "revizyon_commit", "sha256")},
                    "normalizasyon": NORM["dinov2"], "konum_gommesi": "37×37 → 28×28 (timm resample_abs_pos_embed, bikübik)"},
           "ortak": {"mimari": "timm vit_small_patch14_reg4_dinov2, img_size 392, num_classes 0", "havuzlama": "global_pool avg: son LayerNorm sonrası 784 yama belirtecinin ortalaması (5 ön belirteç hariç)",
                     "egitim": "6.001 (EyePACS 4.800 + APTOS 1.201, K.train_df)", "gelistirme": "2.251 (EyePACS 1.899 + APTOS 352, K.dev_sets)",
                     "girdi": "mevcut 392 px önbellek, artırma yok, eval modu, AMP",
                     "baslik": f"Linear(384,5); özellikler eğitim ortalama/std ile standartlaştırılır; ağırlıklı CE; AdamW lr {LR}, wd {WD}, batch {BS}, {EPOCHS} epoch, tohum {SEED}, son epoch",
                     "sinif_agirligi_yalniz_egitim": {str(c): float(v) for c, v in enumerate(w)}, "karar_kurali": "argmax"},
           "birincil_olcut": "10 kaynak–evre hücresinde en düşük recall", "yuzde80_asgari_dogru": NEED80,
           "gecis_sarti": {"G1": "DINOv2 min recall ≥ RETFound-Green min recall + 0,05",
                           "G2": "DINOv2 min(EyePACS evre 0, evre 1 recall) ≥ kontrolünki",
                           "G3": "DINOv2 EyePACS evre 2 recall ≥ kontrolünki",
                           "gecis": "G1 ∧ G2 ∧ G3 → ince ayarı değerlendirmeye değer (bu turda başlatılmaz)"},
           "yuzde80_bulgusu": "yalnız 10 hücrenin tamamı ≥ %80 ise geliştirme bulgusu olarak yazılır",
           "referans_ayri": "bf4829fa… sabit 0,12896332 (APTOS test 740/940, QWK 0,8851) karşılaştırmaya katılmaz",
           "kapali": "test yok, ince ayar yok"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1))


def feats(name, df):
    import torch
    import torchvision.transforms as T
    from torch.utils.data import DataLoader
    import drgrade.data as D
    dev = torch.device("cuda")
    m = build(name, dev)
    mean, std = NORM[name]
    t = T.Compose([T.ToTensor(), T.Resize((SIZE, SIZE), antialias=True), T.Normalize(mean, std)])
    dl = DataLoader(D.FundusDataset(df[["image", "label", "cached_path"]], t), batch_size=64, shuffle=False, num_workers=0)
    out = []
    with torch.no_grad():
        for x, _, _ in dl:
            with torch.autocast("cuda"):
                out.append(m(x.to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def train_head(Xtr, ytr):
    import torch
    torch.manual_seed(SEED)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    X = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    y = torch.tensor(ytr)
    w = torch.tensor(len(ytr) / (5 * np.bincount(ytr, minlength=5)), dtype=torch.float32)
    head = torch.nn.Linear(X.shape[1], 5)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    g = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            lossf(head(X[b]), y[b]).backward()
            opt.step()
    return head, mu, sd


def cmd_run(a):
    import torch
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    FEAT.mkdir(parents=True, exist_ok=True)
    tr, ds = K.train_df(), K.dev_sets()
    dev_all = pd.concat([ds["eyepacs"].assign(kaynak="eyepacs"), ds["aptos"].assign(kaynak="aptos")], ignore_index=True)
    rows = []
    for name in ("retfound_green", "dinov2"):
        t0 = time.time()
        Xtr, Xdv = feats(name, tr), feats(name, dev_all)
        np.save(FEAT / f"{name}_egitim.npy", Xtr)
        np.save(FEAT / f"{name}_gelistirme.npy", Xdv)
        head, mu, sd = train_head(Xtr, tr.label.to_numpy())
        with torch.no_grad():
            p = torch.softmax(head(torch.tensor((Xdv - mu) / sd, dtype=torch.float32)), 1).numpy()
            ptr = head(torch.tensor((Xtr - mu) / sd, dtype=torch.float32)).argmax(1).numpy()
        o = dev_all[["image", "kaynak", "label"]].rename(columns={"label": "y_true"}).copy()
        for c in range(5):
            o[f"prob_{c}"] = p[:, c]
        o["pred"] = p.argmax(1)
        o.to_csv(OUT / f"gelistirme_{name}_YEREL.csv", index=False)
        rows.append({"model": name, "saniye": round(time.time() - t0), "egitim_dogruluk": float((ptr == tr.label.to_numpy()).mean())})
        print(rows[-1], flush=True)
    save_json({"kosu": rows, "on_kayit": reg["registered_at"], "bitti": time.strftime("%Y-%m-%d %H:%M:%S")}, OUT / "KOSU.json")


def cmd_report(a):
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    rows, sec = [], {}
    for name in ("retfound_green", "dinov2"):
        o = pd.read_csv(OUT / f"gelistirme_{name}_YEREL.csv")
        sec[name] = {}
        for k in ("eyepacs", "aptos"):
            s = o[o.kaynak == k]
            y, p = s.y_true.to_numpy(), s.pred.to_numpy()
            for c in range(5):
                n, d = int((y == c).sum()), int(((y == c) & (p == c)).sum())
                rows.append({"model": name, "kaynak": k, "evre": c, "dogru": d, "toplam": n, "recall": d / n, "yuzde80e_kalan": max(0, NEED80[k][c] - d)})
            sec[name][k] = {"dogruluk": float((y == p).mean()), "QWK": float(cohen_kappa_score(y, p, weights="quadratic")),
                            "makro_AUC_ovr": float(roc_auc_score(y, s[[f"prob_{c}" for c in range(5)]].to_numpy(), multi_class="ovr", average="macro"))}
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu.csv", index=False)
    r = lambda m, k, c: float(T[(T.model == m) & (T.kaynak == k) & (T.evre == c)].recall.iloc[0])  # noqa: E731
    mins = {}
    for m in ("retfound_green", "dinov2"):
        t = T[T.model == m]
        w = t.loc[t.recall.idxmin()]
        mins[m] = {"min_recall": float(w.recall), "hucre": f"{w.kaynak} evre {int(w.evre)}", "dogru": f"{int(w.dogru)}/{int(w.toplam)}",
                   "yuzde80e_kalan": int(w.yuzde80e_kalan), "hucre80": int((t.recall >= 0.8).sum()), "toplam_kalan": int(t.yuzde80e_kalan.sum())}
    G1 = mins["dinov2"]["min_recall"] >= mins["retfound_green"]["min_recall"] + MARGIN - 1e-12
    m01 = {m: min(r(m, "eyepacs", 0), r(m, "eyepacs", 1)) for m in mins}
    G2 = m01["dinov2"] >= m01["retfound_green"]
    G3 = r("dinov2", "eyepacs", 2) >= r("retfound_green", "eyepacs", 2)
    piv = T.pivot_table(index=["kaynak", "evre"], columns="model", values="dogru")
    dec = {"G1_min_recall_5pp": bool(G1), "G2_eyepacs_min01": bool(G2), "G3_eyepacs_e2": bool(G3), "gecis": bool(G1 and G2 and G3),
           "en_zayif": mins, "eyepacs_min01": m01, "fark_dinov2_eksi_rfg_dogru": {f"{k}_{c}": int(v) for (k, c), v in (piv["dinov2"] - piv["retfound_green"]).items()},
           "on_hucre_80": {m: mins[m]["hucre80"] == 10 for m in mins}, "ikincil": sec,
           "not": "dondurulmuş özellik + doğrusal başlık, geliştirme doğrulaması; test yok; ince ayar yok", "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(dec, OUT / "KARAR.json")
    T["s"] = T.dogru.astype(str) + "/" + T.toplam.astype(str) + " (" + (100 * T.recall).round(1).astype(str) + "; kalan " + T.yuzde80e_kalan.astype(str) + ")"
    pd.set_option("display.width", 200)
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first").to_string())
    print(json.dumps(dec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "register", "run", "report"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
