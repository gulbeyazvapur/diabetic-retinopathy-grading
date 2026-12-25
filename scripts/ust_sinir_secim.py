"""Geliştirme verisinde TEORİK üst sınır: mevcut beş sınıflı modellerin kayıtlı sınıf kararlarından görüntü başına kusursuz seçim.

Gerçek etiket kullanılır → uygulanabilir bir kural değildir; yalnız mevcut kararlar arasından seçimin tavanıdır.
Yeni eğitim, çıkarım, eşik taraması veya test yok. Her koşu kendi önceden seçilmiş checkpoint'i ve kayıtlı kuralıyla.
Görüntü bazlı tablo yalnız yerelde (_YEREL).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfg_kd as K  # noqa: E402
from course_res384_threshold import five_class  # noqa: E402

THR = 0.12896332144737244
OUT = resolve("outputs/ust_sinir_secim")
FX = "sabit five_class t=0,12896332"
AM = "argmax (ön kayıt)"


def two(d, pre="gelistirme"):
    return {k: f"outputs/{d}/{pre}_{k}.csv" for k in ("eyepacs", "aptos")}


MODELS = {  # ad: (dosyalar, kural, checkpoint)
    "referans (bf4829fa)": ({k: f"outputs/rfg_eyemix/referans_val_{k}.csv" for k in ("eyepacs", "aptos")}, FX, "course_aptos_ft R-FL best.pt (dondurulmuş)"),
    **{f"eyemix_kontrol_s{s}": (two(f"rfg_eyemix/runs/kontrol_s{s}", "best_val"), AM, "ön kayıtlı seçim (best)") for s in (42, 43, 44)},
    **{f"eyemix_aday_s{s}": (two(f"rfg_eyemix/runs/aday_s{s}", "best_val"), AM, "ön kayıtlı seçim (best)") for s in (42, 44)},
    "ekveri_s42": ({k: f"outputs/rfg_addata/runs/s42/val_{k}.csv" for k in ("eyepacs", "aptos")}, FX, "aşama 2 best (ön kayıt)"),
    "rfg_kd_kontrol_s42": (two("rfg_kd/runs/kontrol_s42"), FX, "son adım 3000"),
    "rfg_kd_aday_s42": (two("rfg_kd/runs/aday_s42"), FX, "son adım 3000"),
    "rfg_aux_aday_s42": (two("rfg_aux/runs/aday_s42"), FX, "son adım 3000"),
    "rfg_ma_kontrol_s42": (two("rfg_ma/runs/kontrol_s42"), FX, "son adım 3000"),
    "rfg_ma_aday_s42": (two("rfg_ma/runs/aday_s42"), FX, "son adım 3000"),
    "rfg_ddr_kontrol_s42": (two("rfg_ddr/runs/kontrol_s42"), FX, "son adım 3000"),
    "rfg_ddr_aday_s42": (two("rfg_ddr/runs/aday_s42"), FX, "son adım 3000"),
    "rfg_gdro_kontrol_s42": (two("rfg_gdro/runs/kontrol_s42"), FX, "son adım 3000"),
    "rfg_gdro_aday_s42": (two("rfg_gdro/runs/aday_s42"), FX, "son adım 3000"),
    "rfg_gdro_duzeltilmis_aday_s42": (two("rfg_gdro_duzeltilmis/runs/aday_s42"), FX, "son adım 3000"),
    "rfg_g34_aday_s42": (two("rfg_g34/runs/aday_s42"), FX, "son adım 3000"),
    "dondurulmus_dinov2_dogrusal": ("outputs/omurga_uygulanabilirlik/gelistirme_dinov2_YEREL.csv", AM, "100. epoch (ön kayıt)"),
    "dondurulmus_retfound_green_dogrusal": ("outputs/omurga_uygulanabilirlik/gelistirme_retfound_green_YEREL.csv", AM, "100. epoch (ön kayıt)"),
}
DISARIDA = {
    "eyemix_aday_s43": "ön kayıtlı kuralla seçilebilir checkpoint yok",
    "course_mix kontrol/aday s42–44, course_res512 r392/r512": "EyePACS yalnız 427 görüntülük alt küme",
    "rfg_freeze s42": "EyePACS yalnız 952 (B yarısı)",
    "rfg_bin01 ikili_s42": "ikili model (evre 0/1)",
    "rfg_select A tahminleri (bdec3295, 6db1a159)": "yalnız EyePACS A yarısı (947), APTOS yok",
    "course_* APTOS tahminleri (498/553)": "farklı APTOS kümesi; EyePACS 1.899 yok",
    "region_pilot kontrol/aday s42": "seçilmiş checkpoint yok",
    "omurga_dondurulmus özellik dosyaları": "aynı iki doğrusal başlık; yukarıda bir kez sayıldı",
    "yeniden kullanılan kontroller": "rfg_aux kontrol = rfg_kd kontrol; rfg_g34 kontrol = rfg_ddr kontrol; rfg_gdro_duzeltilmis kontrol = rfg_gdro kontrol → bir kez",
}


def load(files, k, ds):
    if isinstance(files, str):
        d = pd.read_csv(files)
        d = d[d.kaynak == k]
    else:
        d = pd.read_csv(files[k])
    assert len(d) == len(ds[k]) and set(d.image) == set(ds[k].image), k
    d = d.set_index("image").loc[ds[k].image].reset_index()
    assert (d.y_true.to_numpy() == ds[k].label.to_numpy()).all()
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = K.dev_sets()
    assert len(ds["eyepacs"]) == 1899 and len(ds["aptos"]) == 352
    hits, envanter = {k: {} for k in ds}, []
    for name, (files, rule, ck) in MODELS.items():
        for k in ds:
            d = load(files, k, ds)
            p = five_class(d, THR) if rule == FX else d[[f"prob_{i}" for i in range(5)]].to_numpy().argmax(1)
            if rule == AM and "y_pred" in d:
                assert (p == d.y_pred.to_numpy()).all(), name
            if rule == AM and "pred" in d:
                assert (p == d.pred.to_numpy()).all(), name
            hits[k][name] = p == d.y_true.to_numpy()
        envanter.append({"model": name, "kural": rule, "checkpoint": ck, "eyepacs_1899": True, "aptos_352": True})
    rows, yerel = [], []
    for k in ds:
        y = ds[k].label.to_numpy()
        H = np.stack([hits[k][n] for n in MODELS], 1)
        anyh = H.any(1)
        for g in range(5):
            m = y == g
            n = int(m.sum())
            need = math.ceil(0.8 * n)
            per = {nm: int(H[m, j].sum()) for j, nm in enumerate(MODELS)}
            best = max(per.values())
            u = int(anyh[m].sum())
            rows.append({"kaynak": k, "evre": g, "toplam": n, "yuzde80_gereken": need, "en_iyi_tek_model": best,
                         "en_iyi_tek_model_adi": ", ".join(nm for nm, v in per.items() if v == best),
                         "en_az_bir_model_dogru": u, "butun_modeller_yanlis": n - u, "ust_sinirda_eksik": max(0, need - u),
                         "ust_sinir_recall": u / n, "pay": u - need})
        yerel.append(pd.DataFrame({"image": ds[k].image, "kaynak": k, "y_true": y, "dogru_bilen_model_sayisi": H.sum(1)}))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "ust_sinir_tablosu.csv", index=False)
    pd.concat(yerel).to_csv(OUT / "goruntu_bazli_YEREL.csv", index=False)
    eksik = T[T.ust_sinirda_eksik > 0]
    ozet = {"tur": "geliştirme verisinde TEORİK üst sınır (gerçek etiketle görüntü başına kusursuz seçim); uygulanabilir kural değil",
            "kapsam": "yalnız mevcut modellerin kayıtlı sınıf kararlarından birini seçmek; yeni eğitim/çıkarım/eşik taraması/test yok",
            "esdeger_tablo_kontrolu": "outputs/gelistirme_karsilastirma (7 model, birleşik sayım yok) ve rfg_select/A_kehanet_ust_sinir "
                                      "(2 model, yalnız EyePACS A 947) eşdeğer değil → yeni hesap",
            "model_sayisi": len(MODELS), "modeller": envanter, "disarida": DISARIDA,
            "dogrulama": "her modelde EyePACS 1.899 ve APTOS 352 görüntü kümesi ve gerçek etiketler rfg_kd.dev_sets ile birebir",
            "yuzde80_alti_hucreler": [{"kaynak": r.kaynak, "evre": int(r.evre), "eksik": int(r.ust_sinirda_eksik)} for r in eksik.itertuples()],
            "en_dar_pay": T.sort_values("pay").iloc[0][["kaynak", "evre", "pay"]].to_dict(),
            "tablo": T.to_dict(orient="records")}
    save_json(json.loads(json.dumps(ozet, default=int)), OUT / "ozet.json")
    pd.set_option("display.width", 250)
    print(T.drop(columns=["en_iyi_tek_model_adi"]).to_string(index=False))
    print(T[["kaynak", "evre", "en_iyi_tek_model_adi"]].to_string(index=False))


if __name__ == "__main__":
    main()
