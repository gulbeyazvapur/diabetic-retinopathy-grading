"""Dondurma pilotu, kapanış sonrası eksik karşılaştırma (eğitim yok).

Başlangıç checkpoint'i (bdec3295…) ile donuk omurgalı aday, EyePACS B yarısındaki (geliştirme doğrulaması) gerçek evre 3 görüntülerinde,
aynı ön işleme (rfg_eyemix 392 önbelleği, cfg_for(392, 42, 4)) ve sabit five_class t=0,12896332 kuralıyla görüntü bazında eşleştirilir.
Karar değiştirilmez; testler ve A yarısı kullanılmaz.
"""
import json
import sys
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_rfg as C  # noqa: E402
import rfg_freeze as F  # noqa: E402

OUT = F.OUT


def main():
    import torch

    from course_res384_threshold import five_class
    from drgrade.evaluate import _predict_df
    import course_res512 as X
    assert sha256_file(F.AB) == F.AB_SHA and sha256_file(F.START) == F.START_SHA
    ab = pd.read_csv(F.AB)
    B3 = ab[(ab.yari == "B") & (ab.label == 3)].reset_index(drop=True)
    d = B3.assign(cached_path=[str(Path("C:/dr_data/processed/rfg_eyemix/392") / f"{i}.png") for i in B3.image])
    C.patch_norm()
    dev = torch.device("cuda")
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(F.START, map_location="cpu", weights_only=False)["model"], strict=True)
    m = m.to(dev).eval()
    o = _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", X.cfg_for(392, 42, 4), dev, True)
    o = o.set_index("image").loc[B3.image].reset_index()
    o["pred"] = five_class(o, F.THR)
    o.to_csv(OUT / "runs/s42/baslangic_B_evre3.csv", index=False)
    a = pd.read_csv(OUT / "runs/s42/gelistirme_eyepacs.csv").set_index("image").loc[B3.image].reset_index()
    a["pred"] = five_class(a, F.THR)
    assert (a.y_true == 3).all() and (o.y_true == 3).all()
    c0, c1 = o.pred.to_numpy() == 3, a.pred.to_numpy() == 3
    res = {"n": len(B3), "baslangic_dogru": int(c0.sum()), "aday_dogru": int(c1.sum()),
           "bozulan": int((c0 & ~c1).sum()), "duzelen": int((~c0 & c1).sum()),
           "dogru_3ten_2ye": int((c0 & (a.pred.to_numpy() == 2)).sum()),
           "baslangic_tahmin_dagilimi": o.pred.value_counts().sort_index().to_dict(),
           "aday_tahmin_dagilimi": a.pred.value_counts().sort_index().to_dict(),
           "baslangic_tahmin_kaynagi": "yeni çıkarım (bu görüntülerde kayıtlı tahmin yok; A_tani yalnız A yarısını kapsar)",
           "aday_tahmin_kaynagi": "kayıtlı: outputs/rfg_freeze/runs/s42/gelistirme_eyepacs.csv",
           "kural": f"five_class t={F.THR}", "baslangic_sha256": F.START_SHA, "aday_sha256": sha256_file(OUT / "runs/s42/runs/R-FL/best.pt"),
           "tur": "geliştirme bulgusu (B yarısı = geliştirme doğrulaması); pilotun kapanış kararı değişmez",
           "created_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(res, default=int)), OUT / "GELISTIRME_BULGUSU_evre3.json")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=int))


if __name__ == "__main__":
    main()
