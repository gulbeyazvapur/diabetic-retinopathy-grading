"""2. aşama dondurma pilotu (tohum 42): TEK değişiklik = APTOS ince ayarında omurga donuk, yalnızca sınıflandırıcı güncellenir.

Eşleşmiş kontrol: ek veri pilotunun tam ince ayar koşusu (rfg_addata s42 asama2, 8ad9efd9…), aynı başlangıçtan (bdec3295…).
Aday da bdec3295…'ten başlar. 1. aşama ve kontrol yeniden eğitilmez. Final referans (bf4829fa…) ayrı tutulur, değişmez.
Aynı kalan: APTOS eğitim/doğrulama listesi (rfg_addata asama2 manifesti), 392 ön işleme, Focal γ=2, başlık lr 1e-4 + ilk epoch ısınma,
wd 1e-2, batch 16, ≤30 epoch, plato val MAE, val_loss erken durdurma (sabır 5), seçim APTOS doğrulama val MAE, tohum 42.
Karar: geliştirme doğrulaması (EyePACS B yarısı) + APTOS 352, sabit 0,12896332 kuralı. Testler ve A yarısı kullanılmaz.

  register | train | report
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
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import course_res384 as R  # noqa: E402
import course_rfg as C  # noqa: E402
import course_rfg_lr as L  # noqa: E402
import rfg_addata as AD  # noqa: E402

OUT = resolve("outputs/rfg_freeze")
SEED = 42
THR = 0.12896332144737244
START = resolve("outputs/rfg_addata/runs/s42/asama1/runs/R-FL/best.pt")
START_SHA = "bdec329532ca00fe52d929344e915a368556cf17cdfd5609ca3e81199d31efc9"
CTRL = resolve("outputs/rfg_addata/runs/s42/asama2/runs/R-FL/best.pt")
CTRL_SHA = "8ad9efd9a2dbc974186416800592e5e609d1593e2f6b456df9fb5e49ecd0e2d8"
CTRL_SETUP = resolve("outputs/rfg_addata/runs/s42/asama2/SETUP.json")
AB = resolve("outputs/rfg_select/ab_ayrim.csv")
AB_SHA = "252a6c98b343458f53f253c5919719a2b29a599c552c9816e82d162b72dba924"
PRED = {"referans": {"eyepacs": "outputs/rfg_eyemix/referans_val_eyepacs.csv", "aptos": "outputs/rfg_eyemix/referans_val_aptos.csv"},
        "kontrol": {"eyepacs": "outputs/rfg_addata/runs/s42/val_eyepacs.csv", "aptos": "outputs/rfg_addata/runs/s42/val_aptos.csv"}}
GUARD = {"aptos_e0": 181, "aptos_e2": 76}
MARGIN = 0.05
TARGET = {"eyepacs": (1, 3), "aptos": (3, 4)}
P = [f"prob_{k}" for k in range(5)]


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(START) == START_SHA and sha256_file(CTRL) == CTRL_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    assert sha256_file(AB) == AB_SHA
    ctrl_setup = json.load(open(CTRL_SETUP, encoding="utf-8"))
    assert ctrl_setup["start_sha256"] == START_SHA
    _, m2 = AD.manifests()
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
        "tek_degisiklik": "2. aşamada omurga dondurulur (requires_grad=False); yalnızca sınıflandırıcı başlık güncellenir",
        "baslangic": {"checkpoint": str(START.relative_to(resolve("."))), "sha256": START_SHA},
        "kontrol": {"checkpoint": str(CTRL.relative_to(resolve("."))), "sha256": CTRL_SHA, "baslangic_sha256": ctrl_setup["start_sha256"],
                    "not": "aynı başlangıçtan tam ince ayar; yeniden eğitilmez; kayıtlı tahminleri kullanılır"},
        "referans": {"sha256": M.REF_SHA, "not": "ayrı tutulur; kayıtlı tahminleri kullanılır"},
        "ayni_kalan": "APTOS eğitim (1.201) / doğrulama (352) listesi = kontrol manifesti; 392 önbellek; Focal γ=2; başlık lr 1e-4, "
                      "ilk epoch doğrusal ısınma (76 adım); wd 1e-2; batch 16; ≤30 epoch; plato val MAE (0,5; 2); val_loss erken durdurma "
                      "(sabır 5); checkpoint seçimi APTOS doğrulama val MAE; tohum 42",
        "manifest_sha256": R.sha_df(m2[["image", "label", "split"]].sort_values("image")),
        "dogrulama_ilk_adim": "ilk optimizer adımında omurga parametreleri değişmez, başlık değişir (assert, ilk_adim.json); "
                              "eğitim sonunda best.pt omurgası başlangıçla birebir aynı (assert)",
        "karar_verisi": {"eyepacs": "B yarısı (geliştirme doğrulaması; 952 görüntü / 484 hasta; ab_ayrim.csv)", "aptos": "APTOS doğrulama 352",
                         "kural": f"five_class t={THR}", "kapali": "testler (APTOS 940, EyePACS ek değerlendirmesi 1.000, bölge kilitli 1.662), A yarısı"},
        "basari_kurali": {
            "G1_APTOS_koruma": f"evre 0 ≥ {GUARD['aptos_e0']}/183 ve evre 2 ≥ {GUARD['aptos_e2']}/91 "
                               "(evre 0 şartı, aynı kuralla 165/183 alan referansın üzerinde ek kabul şartıdır)",
            "G2_hedef_dusus": f"hedef evrelerin (EyePACS 1, 3 [B yarısı]; APTOS 3, 4) hiçbirinde recall referansın {MARGIN} altına inmez",
            "G3_evre3_kazanim": f"EyePACS B yarısında evre 3 recall ≥ kontrol + {MARGIN} VE ≥ referans + {MARGIN}",
            "gecis": "G1 ∧ G2 ∧ G3",
            "evre1_yorum": "evre 1 recall, evre 1 precision, evre 0 recall ve 0–1 AUC birlikte raporlanır; evre 1 recall artışı tek başına kazanç sayılmaz",
            "durma": "G3 veya G1 sağlanmazsa yaklaşım kapatılır (yeni tohum, eşik taraması, başka dondurma oranı yok). "
                     "Geçerse sonuç paylaşılır; 43/44 için onay beklenir."},
        "rapor": "üç model (aday, kontrol, referans), aynı görüntüler: evre başına doğru/toplam, recall, precision, %80'e kalan; EyePACS 3→2 hata sayısı",
        "hedef_not": "her evrede %80 recall nihai hedef; bu pilotun geçmesi yalnızca 2. aşama değişikliğinin tekrarlanmaya değer olduğunu gösterir",
    }
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1, default=int))


def cmd_train(a):
    import torch

    import drgrade.train as T
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(START) == START_SHA
    _, m2 = AD.manifests()
    assert R.sha_df(m2[["image", "label", "split"]].sort_values("image")) == reg["manifest_sha256"]
    rd = OUT / "runs" / f"s{SEED}"
    assert not (rd / "runs/R-FL/DONE.json").exists()
    (rd / "manifests").mkdir(parents=True, exist_ok=True)
    m2.to_csv(rd / "manifests/eyepacs_manifest.csv", index=False)
    C.patch_norm()
    RFG = C.make_model_class()
    holder = {}
    init = torch.load(START, map_location="cpu", weights_only=False)["model"]

    def model_factory(backbone, head, pretrained=True):
        m = RFG(load=False)
        m.load_state_dict(init, strict=True)
        for p in m.backbone.parameters():
            p.requires_grad_(False)
        holder["m"] = m
        return m
    T.DRModel = model_factory
    n_warm = math.ceil((m2.split == "train").sum() / 16)
    assert n_warm == json.load(open(CTRL_SETUP, encoding="utf-8"))["warmup_steps"]
    Base = L.make_optimizer_class(holder, n_warm)

    class CheckedOpt(Base):
        def step(self, closure=None):
            first = self._k == 0
            if first:
                m = holder["m"]
                b0 = {k: v.detach().clone() for k, v in m.backbone.state_dict().items()}
                h0 = {k: v.detach().clone() for k, v in m.head.state_dict().items()}
            out = super().step(closure)
            if first:
                bd = max(float((v.float() - b0[k].float()).abs().max()) for k, v in m.backbone.state_dict().items())
                hd = max(float((v.float() - h0[k].float()).abs().max()) for k, v in m.head.state_dict().items())
                n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
                res = {"omurga_max_degisim": bd, "baslik_max_degisim": hd, "egitilen_parametre": n_tr,
                       "baslik_parametre": sum(p.numel() for p in m.head.parameters()),
                       "omurga_requires_grad_any": any(p.requires_grad for p in m.backbone.parameters())}
                save_json(res, rd / "ilk_adim.json")
                print("İLK ADIM", res)
                assert bd == 0.0 and hd > 0.0 and n_tr == res["baslik_parametre"] and not res["omurga_requires_grad_any"]
            return out
    torch.optim.AdamW = CheckedOpt
    cfg = load_config(C.CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", f"data.img_size={C.SIZE}", f"seed={SEED}"])
    print(T.train_condition(cfg, "resnet50", "focal", False, False))
    best = torch.load(rd / "runs/R-FL/best.pt", map_location="cpu", weights_only=False)["model"]
    same = all(torch.equal(best[k], init[k]) for k in init if k.startswith("backbone."))
    save_json({"best_omurga_baslangicla_ayni": same, "referans_sha256_sonra": sha256_file(M.REF_CKPT),
               "kontrol_sha256_sonra": sha256_file(CTRL), "baslangic_sha256_sonra": sha256_file(START)}, rd / "SONRA.json")
    assert same and sha256_file(M.REF_CKPT) == M.REF_SHA and sha256_file(CTRL) == CTRL_SHA


def per(y, p, g):
    k, n, npred = int(((y == g) & (p == g)).sum()), int((y == g).sum()), int((p == g).sum())
    return {"dogru": k, "toplam": n, "recall": k / n, "precision": k / npred if npred else None, "yuzde80e_kalan": max(0, math.ceil(0.8 * n) - k)}


def auc01(o):
    from sklearn.metrics import roc_auc_score
    m = o.y_true.isin([0, 1])
    s = o.loc[m, "prob_1"] / (o.loc[m, "prob_0"] + o.loc[m, "prob_1"]).clip(lower=1e-12)
    return float(roc_auc_score(o.loc[m, "y_true"] == 1, s))


def cmd_report(a):
    import torch
    from sklearn.metrics import cohen_kappa_score

    from course_res384_threshold import five_class
    from drgrade.evaluate import _predict_df
    import course_res512 as X
    rd = OUT / "runs" / f"s{SEED}"
    ck = rd / "runs/R-FL/best.pt"
    ab = pd.read_csv(AB)
    assert sha256_file(AB) == AB_SHA
    B = ab[ab.yari == "B"].reset_index(drop=True)
    v = pd.read_csv(resolve("outputs/rfg_eyemix/veri.csv"))
    apv = v[(v.rol == "dogrulama") & (v.kaynak == "aptos")].reset_index(drop=True)
    sets = {"eyepacs": B[["image", "label", "patient_id"]], "aptos": apv[["image", "label"]].assign(patient_id=-1)}
    C.patch_norm()
    dev = torch.device("cuda")
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True)
    m = m.to(dev).eval()
    cfg = X.cfg_for(392, 42, 4)
    preds = {"aday": {}, "kontrol": {}, "referans": {}}
    for k, d in sets.items():
        d = d.assign(cached_path=[str(Path("C:/dr_data/processed/rfg_eyemix/392") / f"{i}.png") for i in d.image])
        o = _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[d.image].reset_index()
        o.to_csv(rd / f"gelistirme_{k}.csv", index=False)
        preds["aday"][k] = o
        for mn in ("kontrol", "referans"):
            preds[mn][k] = pd.read_csv(resolve(PRED[mn][k])).set_index("image").loc[d.image].reset_index()
    res, rows = {}, []
    for mn, dd in preds.items():
        res[mn] = {}
        for k, o in dd.items():
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            cm = np.zeros((5, 5), int)
            np.add.at(cm, (y, p), 1)
            ev = [per(y, p, g) for g in range(5)]
            res[mn][k] = {"evre": ev, "cm": cm.tolist(), "acc": float((y == p).mean()), "qwk": float(cohen_kappa_score(y, p, weights="quadratic")),
                          "min_recall": min(e["recall"] for e in ev), "auc_0_1": auc01(o), "hata_3_2": int(cm[3, 2])}
            for g, e in enumerate(ev):
                rows.append({"model": mn, "kaynak": k, "evre": g, **e})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    ap, ey = res["aday"]["aptos"], res["aday"]["eyepacs"]
    rec = lambda mn, k, g: res[mn][k]["evre"][g]["recall"]  # noqa: E731
    G = {"G1_APTOS_koruma": bool(ap["cm"][0][0] >= GUARD["aptos_e0"] and ap["cm"][2][2] >= GUARD["aptos_e2"]),
         "G2_hedef_dusus": bool(all(rec("aday", k, g) >= rec("referans", k, g) - MARGIN for k, gs in TARGET.items() for g in gs)),
         "G3_evre3_kazanim": bool(rec("aday", "eyepacs", 3) >= rec("kontrol", "eyepacs", 3) + MARGIN
                                  and rec("aday", "eyepacs", 3) >= rec("referans", "eyepacs", 3) + MARGIN)}
    gecti = all(G.values())
    karar = ("GEÇTİ: sonuç paylaşılır; 43/44 için onay beklenir" if gecti else
             ("KAPATILDI: evre 3 kazanımı veya APTOS koruması sağlanmadı (durma kuralı)" if not (G["G1_APTOS_koruma"] and G["G3_evre3_kazanim"])
              else "GEÇMEDİ: hedef evre düşüş sınırı (G2) aşıldı"))
    dec = {"seed": SEED, "kosullar": G, "gecti": gecti, "karar": karar,
           "evre1_yorum": {mn: {"recall": rec(mn, "eyepacs", 1), "precision": res[mn]["eyepacs"]["evre"][1]["precision"],
                                "evre0_recall": rec(mn, "eyepacs", 0), "auc_0_1": res[mn]["eyepacs"]["auc_0_1"]} for mn in res},
           "hata_3_2_eyepacs": {mn: res[mn]["eyepacs"]["hata_3_2"] for mn in res}, "sonuc": res,
           "aday_sha256": sha256_file(ck), "kontrol_sha256": sha256_file(CTRL), "referans_sha256": sha256_file(M.REF_CKPT),
           "referans_sha256_beklenen": M.REF_SHA, "not": "geliştirme doğrulaması (B yarısı) + APTOS 352; testler kapalı",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    T["s"] = T.apply(lambda r: f"{r.dogru}/{r.toplam} r{r.recall:.2f} p{(r.precision or 0):.2f} k{r.yuzde80e_kalan}", axis=1)
    pd.set_option("display.width", 250)
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first").to_string())
    for mn in res:
        for k in res[mn]:
            print(mn, k, "acc", round(res[mn][k]["acc"], 3), "qwk", round(res[mn][k]["qwk"], 3), "auc01", round(res[mn][k]["auc_0_1"], 3),
                  "3→2", res[mn][k]["hata_3_2"], "\n", np.array(res[mn][k]["cm"]))
    print(json.dumps({k: dec[k] for k in ("kosullar", "gecti", "karar", "evre1_yorum", "hata_3_2_eyepacs")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "train", "report"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
