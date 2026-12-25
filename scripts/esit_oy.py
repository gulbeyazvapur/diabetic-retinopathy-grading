"""Eşit oy denemesi (tek deneme): ust_sinir_secim.py'deki 20 modelin kayıtlı sınıf kararları, her model bir oy.

Kural (hesaplamadan önce KURAL.json'a kaydedilir): en çok oy alan evre; eşitlikte referansın tahmini eşit evreler arasındaysa
o, değilse eşit evrelerin numarası küçük olanı. İki kaynakta aynı kural. Alt küme, ağırlık, eşik araması yok. Test yok.
  register | run
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfg_kd as K  # noqa: E402
import ust_sinir_secim as U  # noqa: E402
from course_res384_threshold import five_class  # noqa: E402

OUT = resolve("outputs/esit_oy")
REF = "referans (bf4829fa)"
BINS = [("1 oy", 1, 1), ("2–5 oy", 2, 5), ("6–10 oy", 6, 10), ("11–20 oy", 11, 20)]


def cmd_register():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "KURAL.json").exists() and not (OUT / "SONUC.json").exists()
    save_json({"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "modeller": list(U.MODELS), "model_sayisi": len(U.MODELS),
               "model_kararlari": "her model kendi kayıtlı kuralı ve önceden seçilmiş checkpoint'iyle (ust_sinir_secim.py ile aynı)",
               "kural": "her model bir oy; en çok oy alan evre seçilir",
               "esitlik": "referansın (bf4829fa, sabit 0,12896332) tahmini en çok oy alan evreler arasındaysa o; değilse eşit evrelerin en küçük numaralısı",
               "kaynaklar": "EyePACS geliştirme 1.899 ve APTOS geliştirme 352; aynı kural",
               "yasak": "model alt kümesi, oy ağırlığı, eşik araması; sonuçtan sonra ayar; test",
               "ek_ozet": "APTOS evre 1 ve EyePACS evre 3, 4: en az bir modelin doğru bildiği görüntüler doğru evreye verilen oya göre "
                          "1 / 2–5 / 6–10 / 11–20; yalnız toplu sayı",
               "not": "geliştirme sonucu; referansın sabit eşikli ana sonucu ayrı kalır"}, OUT / "KURAL.json")
    print(open(OUT / "KURAL.json", encoding="utf-8").read())


def cmd_run():
    kural = json.load(open(OUT / "KURAL.json", encoding="utf-8"))
    assert kural["modeller"] == list(U.MODELS) and not (OUT / "SONUC.json").exists()
    ds = K.dev_sets()
    rows, dagilim = [], {}
    for k in ds:
        y = ds[k].label.to_numpy()
        P = {}
        for name, (files, rule, _) in U.MODELS.items():
            d = U.load(files, k, ds)
            P[name] = five_class(d, U.THR) if rule == U.FX else d[[f"prob_{i}" for i in range(5)]].to_numpy().argmax(1)
        M = np.stack([P[n] for n in U.MODELS], 1)
        V = np.stack([(M == c).sum(1) for c in range(5)], 1)
        top = V == V.max(1, keepdims=True)
        ref = P[REF]
        oy = np.where(top[np.arange(len(y)), ref], ref, top.argmax(1))
        dv = V[np.arange(len(y)), y]  # doğru evreye verilen oy
        for g in range(5):
            m = y == g
            n, c, rc = int(m.sum()), int((oy[m] == g).sum()), int((ref[m] == g).sum())
            rows.append({"kaynak": k, "evre": g, "dogru": c, "toplam": n, "recall": c / n, "yuzde80e_eksik": max(0, math.ceil(0.8 * n) - c),
                         "referans_dogru": rc, "referans_recall": rc / n})
        for g in ([1] if k == "aptos" else [3, 4]):
            m = (y == g) & (dv >= 1)
            dagilim[f"{k}_evre{g}"] = {"en_az_bir_model_dogru": int(m.sum()), "esit_oyun_kurtardigi": int((oy[m] == g).sum()),
                                      "oy_dagilimi": {b: int(((dv[m] >= lo) & (dv[m] <= hi)).sum()) for b, lo, hi in BINS},
                                      "kurtarilan_oy_dagilimi": {b: int(((dv[m] >= lo) & (dv[m] <= hi) & (oy[m] == g)).sum()) for b, lo, hi in BINS}}
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "esit_oy_tablosu.csv", index=False)
    i = T.recall.idxmin()
    sonuc = {"kural_kaydi": kural["registered_at"], "computed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
             "en_dusuk_recall": {"kaynak": T.kaynak[i], "evre": int(T.evre[i]), "recall": float(T.recall[i])},
             "yuzde80_gecen_hucre": int((T.recall >= 0.8).sum()), "tablo": T.to_dict(orient="records"), "dagilim": dagilim,
             "not": "geliştirme sonucu olduğu gibi kaydedildi; sonuçtan sonra ağırlık/eşitlik ayarı yapılmaz; test açılmadı; "
                    "referansın sabit eşikli ana sonucu (APTOS test 740/940) ayrıdır"}
    save_json(json.loads(json.dumps(sonuc, default=int)), OUT / "SONUC.json")
    pd.set_option("display.width", 200)
    print(T.to_string(index=False))
    print(json.dumps({k: sonuc[k] for k in ("en_dusuk_recall", "yuzde80_gecen_hucre", "dagilim")}, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    {"register": cmd_register, "run": cmd_run}[sys.argv[1]]()
