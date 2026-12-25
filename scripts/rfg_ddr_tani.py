"""DDR pilotu kapanış tanısı (EĞİTİM YOK, TEST YOK, YENİ EŞİK SEÇİLMEZ): aday ve kontrolün kayıtlı geliştirme olasılıkları.

Her kaynak (EyePACS 1.899, APTOS 352) ve model için:
  * sabit five_class t = 0,12896332 ile keşifsel argmax: evre 0 ve 1 doğru/toplam;
  * gerçek evre 0'da kuralın argmax 0 → 1 çevirdiği görüntü; gerçek evre 1'de aynı çevirmenin kazandırdığı doğru;
  * gerçek 0/1 görüntülerinde s = p1/(p0+p1) ile 0–1 AUC (eşitlikler yarım);
  * iyimser ikili üst sınır: rfg_aux_ikili.py ile aynı yöntem (eşikler gözlenen skorlar, eşitler aynı tarafa; max min(recall0, recall1)).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
from drgrade.utils import resolve, save_json  # noqa: E402
import rfg_kd as K  # noqa: E402
from course_res384_threshold import five_class  # noqa: E402

OUT = resolve("outputs/rfg_ddr/tani")
SRC = {m: (lambda k, m=m: resolve(f"outputs/rfg_ddr/runs/{m}_s42/gelistirme_{k}.csv")) for m in ("aday", "kontrol")}


def best(y_hi, s):  # rfg_aux_ikili.best ile birebir
    n_hi, n_lo = int(y_hi.sum()), int((~y_hi).sum())
    best_r = None
    for t in np.concatenate([np.unique(s), [np.inf]]):
        up = s >= t
        d_hi, d_lo = int((up & y_hi).sum()), int((~up & ~y_hi).sum())
        r = (min(d_hi / n_hi, d_lo / n_lo), max(d_hi / n_hi, d_lo / n_lo), d_lo, d_hi)
        if best_r is None or r[:2] > best_r[:2]:
            best_r = r
    return best_r[0], best_r[2], best_r[3], bool(best_r[2] >= math.ceil(0.8 * n_lo) and best_r[3] >= math.ceil(0.8 * n_hi))


def auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = pd.Series(s).rank().to_numpy()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


OUT.mkdir(parents=True, exist_ok=True)
ds = K.dev_sets()
rows = []
for k in ("eyepacs", "aptos"):
    for mn, f in SRC.items():
        o = pd.read_csv(f(k)).set_index("image").loc[ds[k].image].reset_index()
        y = o.y_true.to_numpy()
        assert (y == ds[k].label.to_numpy()).all()
        pf, pa = five_class(o, K.THR), o[K.P].to_numpy().argmax(1)
        assert (pf[(pa >= 2)] == pa[(pa >= 2)]).all() and not ((pa == 1) & (pf == 0)).any()
        flip = (pa == 0) & (pf == 1)
        m = np.isin(y, [0, 1])
        s = (o.prob_1 / (o.prob_0 + o.prob_1).clip(lower=1e-12)).to_numpy()
        mr, d0, d1, both = best(y[m] == 1, s[m])
        n0, n1 = int((y == 0).sum()), int((y == 1).sum())
        rows.append({"kaynak": k, "model": mn,
                     "sabit_e0": f"{int(((y == 0) & (pf == 0)).sum())}/{n0}", "sabit_e1": f"{int(((y == 1) & (pf == 1)).sum())}/{n1}",
                     "argmax_e0": f"{int(((y == 0) & (pa == 0)).sum())}/{n0}", "argmax_e1": f"{int(((y == 1) & (pa == 1)).sum())}/{n1}",
                     "e0_kural_0dan1e": int((flip & (y == 0)).sum()), "e1_kural_kazanc": int((flip & (y == 1)).sum()),
                     "auc01": round(auc(s[y == 1], s[y == 0]), 4),
                     "iyimser_max_min_recall": round(mr, 4), "iyimser_e0": f"{d0}/{n0}", "iyimser_e1": f"{d1}/{n1}", "iyimser_ikisi_80": both})
T = pd.DataFrame(rows)
T.to_csv(OUT / "tablo_01.csv", index=False)
save_json({"not": "kayıtlı geliştirme olasılıkları; argmax ve iyimser ikili analiz keşifsel; yeni eşik seçilmedi; test ve eğitim yok; "
                  "ana sonuç referans + sabit 0,12896332", "tablo": rows}, OUT / "tani.json")
pd.set_option("display.width", 250)
print(T.to_string(index=False))
