"""%80 planı, pilot 1: referans tarifi sabit, TEK değişiklik = zayıf kaynak–evre çiftlerine gerçek ve farklı eğitim görüntüsü eklemek.

Referans (bf4829fa…, 0,1290 eşikli kural) DEĞİŞMEZ. Referans tarifi iki aşamalıdır ve aynen tekrarlanır:
  1. aşama (course_rfg_lr): RETFound-Green temel ağırlıkları → EyePACS eğitim (3.500) / doğrulama (180), omurga lr 1e-5,
     başlık 1e-4, ilk epoch doğrusal ısınma, Focal γ=2 (sınıf ağırlığı yok), 392, batch 16, ≤30 epoch, plato val MAE (0,5; 2),
     val_loss erken durdurma (sabır 5), seçim val MAE, hflip+15°, AMP.
  2. aşama (course_aptos_ft): 1. aşamanın en iyi ağırlıklarından → APTOS eğitim (1.058) / doğrulama (352), ayarlar aynı.
Değişiklik:
  1. aşama eğitimine + EyePACS evre 1 ve evre 3 (rfg_eyemix eğitim havuzu; referans eğitimiyle görüntü/hasta ortak değil)
  2. aşama eğitimine + APTOS evre 3 ve evre 4 (önceden açılmış 1.074 APTOS'tan; 940/352/1.058 ile ortak değil)
Doğrulama ve test listeleri, karar kuralı (0,12896332144737244) ve değerlendirme kümeleri referansla aynıdır.
Kapalı: APTOS 940, EyePACS ek test 1.000 (yalnız kopya taramasında piksel), bölge kilitli testi 1.662 (okunmaz; hasta numarası).

  data | cache | register | train1 --seed N | train2 --seed N | report --seed N
"""
import argparse
import json
import math
import os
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

OUT = resolve("outputs/rfg_addata")
EM = resolve("outputs/rfg_eyemix")
CACHE = Path("C:/dr_data/processed/rfg_addata")
S1_MAN = resolve("outputs/course_rfg_lr/runs/rfglr_s42/manifests/eyepacs_manifest.csv")
APTOS_SPLIT = resolve("outputs/course_aptos_ft/aptos_split.csv")
FROZEN_FT = resolve("outputs/course_aptos_ft/FROZEN.json")
LOCKED = resolve("outputs/region_pilot/kilitli_test.csv")
EXTRA = resolve("outputs/eyepacs_test_extra/kilitli_ek_test.csv")
SIZE = 392
THR = 0.12896332144737244
TARGET = {"eyepacs": (1, 3), "aptos": (3, 4)}
GUARD = {"aptos_e0": 181, "aptos_e2": 76}
MARGIN = 0.05
P = [f"prob_{k}" for k in range(5)]


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


# ---------------------------------------------------------------- veri
def cmd_data(a):
    from drgrade.dedup import scan_cross_dataset
    assert not (OUT / "egitim_ekleri.csv").exists()
    ek = pd.read_csv(OUT / "ek_aday_listesi.csv")
    ek = ek[((ek.kaynak == "eyepacs") & ek.label.isin(TARGET["eyepacs"])) | ((ek.kaynak == "aptos") & ek.label.isin(TARGET["aptos"]))]
    s1 = pd.read_csv(S1_MAN)
    ap = pd.read_csv(APTOS_SPLIT)
    v = pd.read_csv(EM / "veri.csv")
    val = v[v.rol == "dogrulama"]
    ex, lk = pd.read_csv(EXTRA), pd.read_csv(LOCKED)
    e = ek[ek.kaynak == "eyepacs"]
    # hasta / görüntü ayrıklığı (EyePACS)
    held_pat = set(s1[s1.split != "train"].patient_id) | set(val[val.kaynak == "eyepacs"].patient_id) | set(lk.patient_id) | set(ex.patient_id)
    assert not (set(e.patient_id) & held_pat)
    assert not (set(e.patient_id) & set(s1[s1.split == "train"].patient_id))
    assert not (set(ek.image) & (set(ap.image) | set(s1.image) | set(val.image) | set(ex.image) | set(lk.image)))
    # kopya taraması: aday = eklenecek görüntüler; referans = bütün doğrulama/test listeleri (+ APTOS eğitim: aynı görüntü iki kez girmesin)
    held = pd.concat([
        s1[s1.split != "train"][["image", "path", "label", "patient_id"]].assign(split="s1_val_test"),
        val[["image", "path", "label", "patient_id"]].assign(split=val.alt),
        ap[["image", "path", "label"]].assign(split="aptos_" + ap.split, patient_id=-1),
        ex.assign(path=[f"C:/dr_data/raw/eyepacs_test_selected/{i}.jpeg" for i in ex.image], label=ex.evre,
                  split="eyepacs_ek_test_1000")[["image", "path", "label", "split", "patient_id"]]], ignore_index=True).drop_duplicates("image")
    d = load_config("configs/course_res384.yaml")["data"]["dedup"]
    kw = dict(phash_strict=int(d["phash_strict"]), phash_candidate=int(d["phash_candidate"]), ncc_threshold=float(d["ncc_threshold"]),
              top_k=int(d["top_k"]), workers=8, internal_check=False)
    scan_cross_dataset(held[["image", "path", "label", "split", "patient_id"]], ek[["image", "label", "path"]], OUT / "kopya_tarama", **kw)
    rm = pd.read_csv(OUT / "kopya_tarama/aptos_removed.csv")
    ek = ek[~ek.image.isin(set(rm.aptos_image))].reset_index(drop=True)
    ek.to_csv(OUT / "egitim_ekleri.csv", index=False)
    s1tr = s1[s1.split == "train"]
    aptr = ap[ap.split == "train"]
    cnt = {}
    for k, base in (("eyepacs", s1tr), ("aptos", aptr)):
        add = ek[ek.kaynak == k]
        cnt[k] = {g: {"referans_goruntu": int((base.label == g).sum()),
                      "referans_hasta": int(base[base.label == g].patient_id.nunique()) if k == "eyepacs" else None,
                      "eklenen_goruntu": int((add.label == g).sum()),
                      "eklenen_hasta": int(add[add.label == g].patient_id.nunique()) if k == "eyepacs" else None,
                      "pilot_goruntu": int((base.label == g).sum() + (add.label == g).sum())} for g in range(5)}
    rep = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "hedef_ciftler": TARGET, "sayilar": cnt,
           "kopya_elenen": {"toplam": int(len(rm)), "kaynak_evre": rm.groupby("aptos_label").size().to_dict(),
                            "eslesen_kume": rm.eyepacs_split.value_counts().to_dict()},
           "aptos_hasta_notu": "APTOS'ta hasta kimliği yok; birim görüntü",
           "aptos_ek_kaynagi": "önceden açılmış 1.074 APTOS (eski dış test); 940 testi, 352 doğrulama, 1.058 eğitimle ortak değil",
           "eyepacs_ek_kaynagi": "rfg_eyemix eğitim havuzu (bölge pilotu yeni_havuz + disk_ayar); referans eğitimiyle görüntü ve hasta ortak değil",
           "egitim_ekleri_sha256": sha256_file(OUT / "egitim_ekleri.csv")}
    save_json(json.loads(json.dumps(rep, default=int)), OUT / "veri_ozet.json")
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=int))


def cmd_cache(a):
    ek = pd.read_csv(OUT / "egitim_ekleri.csv")
    R.CACHE, R.RES = CACHE, [SIZE]
    R.cache_both(ek[["image", "path"]])
    miss = int(sum(not os.path.exists(CACHE / str(SIZE) / f"{i}.png") for i in ek.image))
    print("eksik", miss)
    assert miss == 0


def manifests():
    ek = pd.read_csv(OUT / "egitim_ekleri.csv")
    ek["cached_path"] = [str(CACHE / str(SIZE) / f"{i}.png") for i in ek.image]
    s1 = pd.read_csv(S1_MAN)
    s1 = s1[s1.split.isin(["train", "val"])]
    e = ek[ek.kaynak == "eyepacs"].assign(split="train", eye=lambda d: d.image.str.split("_").str[1])
    m1 = pd.concat([s1, e[s1.columns]], ignore_index=True)
    ap = pd.read_csv(APTOS_SPLIT)
    ap = ap[ap.split.isin(["train", "val"])]
    a2 = ek[ek.kaynak == "aptos"].assign(split="train")
    a2["patient_id"] = np.arange(len(a2)) + 20_000_000  # APTOS: hasta kimliği yok, görüntü başına sahte kimlik
    m2 = pd.concat([ap, a2[ap.columns]], ignore_index=True)
    return m1, m2


# ---------------------------------------------------------------- ön kayıt
def cmd_register(a):
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    m1, m2 = manifests()
    ref_rows = pd.read_csv(OUT / "referans_evre_ci.csv")
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "referans": {"checkpoint": str(M.REF_CKPT.relative_to(resolve("."))), "sha256": M.REF_SHA, "kural": f"five_class, t={THR}",
                     "degismez": True},
        "tek_degisiklik": "hedef kaynak–evre çiftlerine gerçek, farklı eğitim görüntüsü eklenir; tarif, bölmeler, doğrulama, kural aynı",
        "tarif": {"asama1": "RETFound-Green temel → EyePACS eğitim+ek / doğrulama 180 (course_rfg_lr ile aynı); ısınma = ilk epoch",
                  "asama2": "asama1 best.pt → APTOS eğitim+ek / doğrulama 352 (course_aptos_ft ile aynı); ısınma = ilk epoch",
                  "ortak": "lr omurga 1e-5 / başlık 1e-4, wd 1e-2, Focal γ=2 sınıf ağırlıksız, 392, batch 16, ≤30 epoch, "
                           "plato val MAE (0,5; 2), val_loss erken durdurma 5, checkpoint seçimi val MAE, hflip+15°, AMP",
                  "yasak": "karma eğitim, ağırlıklı örnekleme, eşik taraması yok"},
        "egitim_sayilari": {"asama1_eyepacs": m1[m1.split == "train"].label.value_counts().sort_index().to_dict(),
                            "asama1_hasta": int(m1[m1.split == "train"].patient_id.nunique()),
                            "asama2_aptos": m2[m2.split == "train"].label.value_counts().sort_index().to_dict()},
        "manifest_sha256": {"asama1": R.sha_df(m1[["image", "label", "split"]].sort_values("image")),
                            "asama2": R.sha_df(m2[["image", "label", "split"]].sort_values("image"))},
        "degerlendirme": "rfg_eyemix doğrulama kümeleri: EyePACS 1.899 (hasta ayrık), APTOS 352; 0,1290 kuralı; evre başına doğru/toplam, "
                         "recall (Wilson %95 GA), precision, karışıklık matrisi, %80'e kalan doğru sayısı",
        "referans_dogrulama": ref_rows.to_dict("records"),
        "gecis_kurallari_tohum42": {
            "K1_koruma": f"APTOS evre 0 ≥ {GUARD['aptos_e0']}/183 ve evre 2 ≥ {GUARD['aptos_e2']}/91 (0,1290 kuralıyla)",
            "K1_not": "referansın kendisi bu kuralla evre 0'da 165/183 alıyor (koruma sınırının altında); sınır yine aynen uygulanır",
            "K2_en_dusuk": f"EyePACS en düşük evre recall ≥ referans + {MARGIN} (≥ {0.1387 + MARGIN:.4f})",
            "K3_hedef_kazanc": "dört hedef çiftin (EyePACS 1, 3; APTOS 3, 4) toplam doğru sayısı referanstan fazla ve hiçbir hedef çift "
                               f"referansın {MARGIN} altına inmez",
            "bilgi": "precision kaybı ve hedef dışı evrelerdeki değişim raporlanır; geçiş kararı K1 ∧ K2 ∧ K3",
            "sonra": "geçerse aynı tarif 43 ve 44 tohumlarında; geçmezse dur ve raporla"},
        "basari_kurali_80": "her kaynakta ayrı ayrı her evre recall ≥ 0,80; iki kaynak da sağlamadan genel başarı yazılmaz; "
                            "iddia yalnızca daha önce açılmamış testte, ağırlık + kural sabitlendikten sonra tek değerlendirme ile",
        "kapali": ["APTOS 940 test", "EyePACS ek test 1.000", "bölge kilitli testi 1.662", "DeepDRiD (indirilmedi)"],
    }
    save_json(json.loads(json.dumps(reg, default=int)), OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1, default=int))


# ---------------------------------------------------------------- eğitim
def _train(stage, seed, start_ckpt=None):
    import torch

    import drgrade.train as T
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    m1, m2 = manifests()
    man = m1 if stage == 1 else m2
    assert R.sha_df(man[["image", "label", "split"]].sort_values("image")) == reg["manifest_sha256"][f"asama{stage}"]
    rd = OUT / "runs" / f"s{seed}" / f"asama{stage}"
    (rd / "manifests").mkdir(parents=True, exist_ok=True)
    man.to_csv(rd / "manifests/eyepacs_manifest.csv", index=False)  # eğitim kodu bu adı okur
    C.patch_norm()
    RFG = C.make_model_class()
    holder = {}
    init = torch.load(start_ckpt, map_location="cpu", weights_only=False)["model"] if start_ckpt else None

    def model_factory(backbone, head, pretrained=True):
        if init is None:
            m = RFG(load=True)  # RETFound-Green temel ağırlıkları
        else:
            m = RFG(load=False)
            m.load_state_dict(init, strict=True)
        holder["m"] = m
        return m
    T.DRModel = model_factory
    n_warm = math.ceil((man.split == "train").sum() / 16)
    torch.optim.AdamW = L.make_optimizer_class(holder, n_warm)
    save_json({"stage": stage, "seed": seed, "start": str(start_ckpt) if start_ckpt else "RETFound-Green temel",
               "start_sha256": sha256_file(start_ckpt) if start_ckpt else C.WEIGHTS_SHA, "warmup_steps": n_warm,
               "n_train": int((man.split == "train").sum()), "n_val": int((man.split == "val").sum())}, rd / "SETUP.json")
    cfg = load_config(C.CONFIG, [f"paths.output={rd.relative_to(resolve('.')).as_posix()}", f"data.img_size={C.SIZE}", f"seed={seed}"])
    print(T.train_condition(cfg, "resnet50", "focal", False, False))
    save_json({"referans_sha256_sonra": sha256_file(M.REF_CKPT)}, rd / "REF_SHA_AFTER.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA


def cmd_train1(a):
    _train(1, a.seed)


def cmd_train2(a):
    _train(2, a.seed, OUT / "runs" / f"s{a.seed}" / "asama1/runs/R-FL/best.pt")


# ---------------------------------------------------------------- değerlendirme (doğrulama)
def per_source(y, p):
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, p), 1)
    rows = []
    for g in range(5):
        n, k, npred = int(cm[g].sum()), int(cm[g, g]), int(cm[:, g].sum())
        need = math.ceil(0.8 * n)
        rows.append({"evre": g, "dogru": k, "toplam": n, "recall": k / n, "ci": wilson(k, n),
                     "precision": k / npred if npred else None, "yuzde80e_kalan": max(0, need - k)})
    return cm, rows


def cmd_report(a):
    import torch
    from sklearn.metrics import cohen_kappa_score

    from drgrade.evaluate import _predict_df
    import course_res512 as X
    from course_res384_threshold import five_class
    seed = a.seed
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    ck = OUT / "runs" / f"s{seed}" / "asama2/runs/R-FL/best.pt"
    assert json.load(open(FROZEN_FT, encoding="utf-8"))["conditions"]["3_ince_ayarli_APTOS_dogrulama_esigi"]["threshold"] == THR
    v = pd.read_csv(EM / "veri.csv")
    v = v[v.rol == "dogrulama"].copy()
    v["cached_path"] = [str(Path("C:/dr_data/processed/rfg_eyemix") / str(SIZE) / f"{i}.png") for i in v.image]
    v["patient_id"] = v.patient_id.fillna(-1).astype(int)
    C.patch_norm()
    dev = torch.device("cuda")
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True)
    m = m.to(dev).eval()
    cfg = X.cfg_for(SIZE, 42, 4)  # referans tahminleriyle aynı çıkarım ayarı
    res, tabs = {}, []
    for k in ("eyepacs", "aptos"):
        d = v[v.kaynak == k].reset_index(drop=True)
        o = _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True)
        o = o.set_index("image").loc[d.image].reset_index()
        o["pred_esikli"] = five_class(o, THR)
        o.to_csv(OUT / "runs" / f"s{seed}" / f"val_{k}.csv", index=False)
        y, p = o.y_true.to_numpy(), o.pred_esikli.to_numpy()
        cm, rows = per_source(y, p)
        ref = pd.read_csv(EM / f"referans_val_{k}.csv")
        rcm, rrows = per_source(ref.y_true.to_numpy(), ref.pred_esikli.to_numpy())
        res[k] = {"cm": cm.tolist(), "evre": rows, "acc": float((y == p).mean()), "macro_recall": float(np.mean([r["recall"] for r in rows])),
                  "min_recall": float(min(r["recall"] for r in rows)), "qwk": float(cohen_kappa_score(y, p, weights="quadratic")),
                  "ref_cm": rcm.tolist(), "ref_evre": rrows, "ref_min_recall": float(min(r["recall"] for r in rrows))}
        for r, rr in zip(rows, rrows):
            tabs.append({"kaynak": k, "evre": r["evre"], "hedef": r["evre"] in TARGET[k],
                         "pilot": f"{r['dogru']}/{r['toplam']}", "pilot_recall": r["recall"], "pilot_ci": f"[{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]",
                         "pilot_precision": r["precision"], "pilot_80e_kalan": r["yuzde80e_kalan"],
                         "ref": f"{rr['dogru']}/{rr['toplam']}", "ref_recall": rr["recall"], "ref_precision": rr["precision"],
                         "ref_80e_kalan": rr["yuzde80e_kalan"], "d_recall": r["recall"] - rr["recall"],
                         "d_precision": (r["precision"] or 0) - (rr["precision"] or 0)})
    t = pd.DataFrame(tabs)
    t.to_csv(OUT / f"evre_tablosu_s{seed}.csv", index=False)
    acm = np.array(res["aptos"]["cm"])
    tg = t[t.hedef]
    tgt_pilot = sum(int(s.split("/")[0]) for s in tg.pilot)
    tgt_ref = sum(int(s.split("/")[0]) for s in tg.ref)
    K = {"K1_koruma": bool(acm[0, 0] >= GUARD["aptos_e0"] and acm[2, 2] >= GUARD["aptos_e2"]),
         "K2_en_dusuk": bool(res["eyepacs"]["min_recall"] >= res["eyepacs"]["ref_min_recall"] + MARGIN),
         "K3_hedef_kazanc": bool(tgt_pilot > tgt_ref and (tg.d_recall >= -MARGIN).all())}
    hedef80 = {k: bool(all(r["recall"] >= 0.80 for r in res[k]["evre"])) for k in res}
    dec = {"seed": seed, "kosullar": K, "gecti": all(K.values()), "hedef_ciftler_dogru": {"pilot": tgt_pilot, "referans": tgt_ref},
           "her_evre_80_dogrulama": hedef80, "sonuc": res,
           "checkpoint_sha256": sha256_file(ck), "asama1_sha256": sha256_file(OUT / "runs" / f"s{seed}" / "asama1/runs/R-FL/best.pt"),
           "referans_sha256_simdi": sha256_file(M.REF_CKPT), "referans_sha256_beklenen": M.REF_SHA,
           "karar": ("GEÇTİ: aynı tarif 43 ve 44 tohumlarında tekrarlanır" if all(K.values())
                     else "GEÇMEDİ: 43/44 çalıştırılmaz; final model referans"),
           "not": "doğrulama sonucu; %80 iddiası yalnız açılmamış testte yapılabilir",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / f"KARAR_s{seed}.json")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    for k in res:
        print(k, "pilot cm\n", np.array(res[k]["cm"]), "\nacc", round(res[k]["acc"], 3), "macro", round(res[k]["macro_recall"], 3),
              "min", round(res[k]["min_recall"], 3), "qwk", round(res[k]["qwk"], 3))
    print(json.dumps({k: dec[k] for k in ("kosullar", "gecti", "hedef_ciftler_dogru", "her_evre_80_dogrulama", "karar")}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "cache", "register", "train1", "train2", "report"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
