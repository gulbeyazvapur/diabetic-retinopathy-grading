"""KEŞİFSEL: EyePACS geliştirme doğrulaması, gerçek evre 3 görüntülerinde 392 px girdideki fundus alanı oranı (referans, sabit kural).

Soru ilk 12 Grad-CAM örneğinden doğdu; o örnekler bu gruplarda da var. Eşik seçimi, test, eğitim yok.
Tanım: extract_pilot_images.check_image ile aynı (gri > 10 piksel oranı, genişlik 512'ye INTER_AREA küçültmeden sonra),
ama ham fotoğraf yerine modelin gördüğü 392 px önbellek girdisine uygulanır.
Fark: medyan(evre 2 tahmini) − medyan(doğru evre 3 tahmini); %95 GA hasta bazında yeniden örnekleme (2.000, tohum 2026).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfg_kd as K  # noqa: E402
from course_res384_threshold import five_class  # noqa: E402
from extract_pilot_images import check_image  # noqa: E402

OUT = resolve("outputs/referans_gradcam_g23/fundus_alan")
OUT.mkdir(parents=True, exist_ok=True)
d = K.dev_sets()["eyepacs"]
o = pd.read_csv(resolve("outputs/rfg_eyemix/referans_val_eyepacs.csv")).set_index("image").loc[d.image].reset_index()
assert (o.y_true.to_numpy() == d.label.to_numpy()).all()
o["pred"] = five_class(o, K.THR)
o["cached_path"], o["patient_id"] = d.cached_path.to_numpy(), d.patient_id.to_numpy()
g3 = o[o.y_true == 3].copy()
g3["fundus_orani_392"] = [check_image(Path(p))["fundus_fraction"] for p in g3.cached_path]
g3[["image", "patient_id", "pred", "fundus_orani_392"]].to_csv(OUT / "gercek3_fundus_orani_YEREL.csv", index=False)
A, B = g3[g3.pred == 3], g3[g3.pred == 2]
assert len(A) == 19 and len(B) == 87
q = lambda v: {"medyan": float(np.median(v)), "Q1": float(np.quantile(v, 0.25)), "Q3": float(np.quantile(v, 0.75)),  # noqa: E731
               "IQR": float(np.quantile(v, 0.75) - np.quantile(v, 0.25)), "min": float(v.min()), "max": float(v.max())}
AB = pd.concat([A.assign(g="A"), B.assign(g="B")])
pats = AB.patient_id.unique()
by = {p: AB[AB.patient_id == p] for p in pats}
rng = np.random.default_rng(2026)
diffs = []
for _ in range(2000):
    s = pd.concat([by[p] for p in rng.choice(pats, len(pats), replace=True)])
    a, b = s[s.g == "A"].fundus_orani_392, s[s.g == "B"].fundus_orani_392
    if len(a) and len(b):
        diffs.append(np.median(b) - np.median(a))
res = {"kesifsel": "soru ilk 12 Grad-CAM örneğinden doğdu; o görüntüler bu gruplarda da var",
       "kayitli_oran_kaynagi": "eyepacs_new_split/quality_check.csv vb.: check_image HAM fotoğraftan (geliştirme kümesinin yalnız bir kısmı) → burada 392 px girdide aynı tanımla yeniden ölçüldü",
       "tanim": "check_image: genişlik 512'ye INTER_AREA, gri > 10 piksel oranı; girdi = 392 px önbellek (crop_pad_resize)",
       "dogru_evre3": {"goruntu": int(len(A)), "hasta": int(A.patient_id.nunique()), **q(A.fundus_orani_392)},
       "evre2_tahmini": {"goruntu": int(len(B)), "hasta": int(B.patient_id.nunique()), **q(B.fundus_orani_392)},
       "iki_grupta_ortak_hasta": int(len(set(A.patient_id) & set(B.patient_id))),
       "medyan_farki_B_eksi_A": float(np.median(B.fundus_orani_392) - np.median(A.fundus_orani_392)),
       "fark_95GA_hasta_bazli": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))], "gecerli_bootstrap": len(diffs),
       "diger_tahminler": {f"tahmin_{k}": int((g3.pred == k).sum()) for k in (0, 1, 4)},
       "gercek3_toplam": int(len(g3))}
save_json(res, OUT / "ozet.json")
print(json.dumps(res, ensure_ascii=False, indent=1))
