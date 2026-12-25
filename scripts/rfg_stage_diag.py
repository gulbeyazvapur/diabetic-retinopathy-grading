"""Eğitimsiz tanı: hangi eğitim aşaması evre 1 / evre 3 kaybına yol açıyor?

Dört checkpoint (referans tarifi ve ek veri pilotu × 1. aşama EyePACS / 2. aşama APTOS ince ayar), EyePACS doğrulamasının
hasta bazlı A yarısında, aynı ön işleme (392 önbellek, rfg_eyemix) ve aynı sabit kuralla (five_class, t=0,12896332) değerlendirilir.
B yarısı ("geliştirme doğrulaması") okunmaz. Test kümeleri açılmaz. Yeni eşik veya checkpoint seçilmez.

  split   : A/B ayrımını kaydet (hasta düzeyi, hastanın en yüksek evresine göre tabakalı, tohum 2041)
  diag    : A yarısında dört checkpoint
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_rfg as C  # noqa: E402

OUT = resolve("outputs/rfg_select")
EM = resolve("outputs/rfg_eyemix")
SPLIT_SEED = 2041
THR = 0.12896332144737244
P = [f"prob_{k}" for k in range(5)]
CK = {
    "referans_asama1": ("outputs/course_rfg_lr/runs/rfglr_s42/runs/R-FL/best.pt", "6db1a159ccf8ef48aeb7fdde880c3eae42b2f8872e133acf489f8e9aa3104dea", None),
    "referans_asama2": ("outputs/course_aptos_ft/runs/aptosft_s42/runs/R-FL/best.pt", "bf4829fac23a61a6a85db8d781bf75ab12f454fd393b381d44ddcca9434fc8c2",
                        "outputs/rfg_eyemix/referans_val_eyepacs.csv"),
    "pilot_asama1": ("outputs/rfg_addata/runs/s42/asama1/runs/R-FL/best.pt", "bdec329532ca00fe52d929344e915a368556cf17cdfd5609ca3e81199d31efc9", None),
    "pilot_asama2": ("outputs/rfg_addata/runs/s42/asama2/runs/R-FL/best.pt", "8ad9efd9a2dbc974186416800592e5e609d1593e2f6b456df9fb5e49ecd0e2d8",
                     "outputs/rfg_addata/runs/s42/val_eyepacs.csv"),
}


def cmd_split(a):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "ab_ayrim.csv"
    assert not f.exists()
    v = pd.read_csv(EM / "veri.csv")
    e = v[(v.rol == "dogrulama") & (v.kaynak == "eyepacs")].copy()
    pm = e.groupby("patient_id").label.max()
    rng = np.random.default_rng(SPLIT_SEED)
    half = {}
    for g, ids in pm.groupby(pm):
        ids = np.array(ids.index)
        rng.shuffle(ids)
        k = len(ids) // 2
        half.update({i: "A" for i in ids[:k]})
        half.update({i: "B" for i in ids[k:]})
    e["yari"] = e.patient_id.map(half)
    assert not (set(e[e.yari == "A"].patient_id) & set(e[e.yari == "B"].patient_id))
    e[["image", "patient_id", "label", "yari"]].to_csv(f, index=False)
    rep = {"created_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "kaynak": "rfg_eyemix EyePACS doğrulama (1.899 görüntü, 965 hasta)",
           "yontem": f"hasta düzeyi; hastanın en yüksek evresine göre tabakalı; tohum {SPLIT_SEED}",
           "A": {"rol": "tanı / seçim", "goruntu": int((e.yari == "A").sum()), "hasta": int(e[e.yari == "A"].patient_id.nunique()),
                 "evre": e[e.yari == "A"].label.value_counts().sort_index().to_dict()},
           "B": {"rol": "geliştirme doğrulaması (1.899 kümesi daha önce topluca incelendi; bağımsız test değildir)",
                 "goruntu": int((e.yari == "B").sum()), "hasta": int(e[e.yari == "B"].patient_id.nunique()),
                 "evre": e[e.yari == "B"].label.value_counts().sort_index().to_dict()},
           "sha256": sha256_file(f)}
    save_json(json.loads(json.dumps(rep, default=int)), OUT / "ab_ayrim.json")
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=int))


def auc01(o):
    from sklearn.metrics import roc_auc_score
    m = o.y_true.isin([0, 1])
    s = o.loc[m, "prob_1"] / (o.loc[m, "prob_0"] + o.loc[m, "prob_1"]).clip(lower=1e-12)
    return float(roc_auc_score(o.loc[m, "y_true"] == 1, s))


def cmd_diag(a):
    import torch

    from course_res384_threshold import five_class
    from drgrade.evaluate import _predict_df
    import course_res512 as X
    ab = pd.read_csv(OUT / "ab_ayrim.csv")
    assert sha256_file(OUT / "ab_ayrim.csv") == json.load(open(OUT / "ab_ayrim.json", encoding="utf-8"))["sha256"]
    A = ab[ab.yari == "A"].reset_index(drop=True)
    d = A.assign(cached_path=[str(Path("C:/dr_data/processed/rfg_eyemix/392") / f"{i}.png") for i in A.image])
    C.patch_norm()
    dev = torch.device("cuda")
    cfg = X.cfg_for(392, 42, 4)
    preds, kaynak, kontrol = {}, {}, {}
    for name, (path, sha, saved) in CK.items():
        assert sha256_file(resolve(path)) == sha, name
        m = C.make_model_class()(load=False)
        m.load_state_dict(torch.load(resolve(path), map_location="cpu", weights_only=False)["model"], strict=True)
        m = m.to(dev).eval()
        o = _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[A.image].reset_index()
        del m
        torch.cuda.empty_cache()
        if saved:
            s = pd.read_csv(resolve(saved)).set_index("image").loc[A.image].reset_index()
            diff = float(np.abs(s[P].to_numpy() - o[P].to_numpy()).max())
            same = float((five_class(s, THR) == five_class(o, THR)).mean())
            kontrol[name] = {"kayitli_ile_max_olasilik_farki": diff, "kural_tahmini_ayni_oran": same}
            o = s  # kayıtlı tahmin kullanılır
            kaynak[name] = f"kayıtlı: {saved}"
        else:
            kaynak[name] = "yeni çıkarım (kayıtlı tahmin yok)"
        o["pred"] = five_class(o, THR)
        assert (o.y_true.to_numpy() == A.label.to_numpy()).all()
        preds[name] = o
        o[["image", "y_true", *P, "pred"]].to_csv(OUT / f"A_tahmin_{name}.csv", index=False)
    # tablo
    rows = []
    for name, o in preds.items():
        y, p = o.y_true.to_numpy(), o.pred.to_numpy()
        r = {"checkpoint": name}
        for g in range(5):
            r[f"evre{g}"] = f"{int(((y == g) & (p == g)).sum())}/{int((y == g).sum())}"
        r["auc_0_1"] = auc01(o)
        r["dogruluk"] = float((y == p).mean())
        rows.append(r)
    T = pd.DataFrame(rows)
    # aşama geçişi: bozulan / düzelen
    tr = []
    for tarif in ("referans", "pilot"):
        a1, a2 = preds[f"{tarif}_asama1"], preds[f"{tarif}_asama2"]
        y = a1.y_true.to_numpy()
        c1, c2 = a1.pred.to_numpy() == y, a2.pred.to_numpy() == y
        for g in range(5):
            mk = y == g
            tr.append({"tarif": tarif, "evre": g, "n": int(mk.sum()), "asama1_dogru": int(c1[mk].sum()), "asama2_dogru": int(c2[mk].sum()),
                       "bozulan": int((c1 & ~c2)[mk].sum()), "duzelen": int((~c1 & c2)[mk].sum()),
                       "asama2_hata_dagilimi": pd.Series(a2.pred.to_numpy()[mk & ~c2]).value_counts().sort_index().to_dict(),
                       "bozulanlarin_gittigi_evre": pd.Series(a2.pred.to_numpy()[mk & c1 & ~c2]).value_counts().sort_index().to_dict()})
    TR = pd.DataFrame(tr)
    T.to_csv(OUT / "A_tani_tablo.csv", index=False)
    TR.to_csv(OUT / "A_tani_gecis.csv", index=False)
    save_json(json.loads(json.dumps({"kaynak": kaynak, "kayitli_tahmin_kontrolu": kontrol, "tablo": rows, "gecis": tr,
                                     "kural": f"five_class t={THR} (dört checkpoint'e aynı)", "ab_sha256": sha256_file(OUT / "ab_ayrim.csv"),
                                     "not": "yalnız A yarısı; B (geliştirme doğrulaması) ve testler okunmadı; yeni eşik/checkpoint seçilmedi"},
                                    default=lambda x: int(x) if isinstance(x, np.integer) else float(x))), OUT / "A_tani.json")
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))
    print(TR.to_string(index=False))
    print(json.dumps(kontrol, indent=1), json.dumps(kaynak, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "diag"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
