"""KEŞİFSEL: 392/512 tohum 42 pilotlarının kayıtlı değerlendirme adımları (history.json) karşılaştırması.

Eğitim/çıkarım yok. Pilot kararı, seçilen checkpoint ve referans ağırlıkları değişmez; bu tablo hiçbir seçimde kullanılmaz.
Çıktı: outputs/course_res512/exploratory/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_res512 as X  # noqa: E402

OUT = X.OUT / "exploratory"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = X.guard_limits()
    rows = []
    for res in X.RESES:
        rd = X.OUT / "runs" / f"r{res}_s42"
        best = json.load(open(rd / "DONE.json", encoding="utf-8"))["best_step"]
        for h in json.load(open(rd / "history.json", encoding="utf-8")):
            ca, ce = np.array(h["aptos_cm"]), np.array(h["eyepacs_cm"])
            gd = X.check_guards(h)
            prec_fail = [k[5:] for k, v in gd.items() if k.startswith("prec_") and not v]
            rows.append({
                "çözünürlük": res, "adım": h["step"], "seçilen": h["step"] == best,
                "ölçüt": round(h["score"], 3),
                "EyePACS e1": f"{ce[1, 1]}/{ce[1].sum()}", "EyePACS e1 doğru": int(ce[1, 1]),
                "EyePACS e1 prec": round(h["eyepacs_precision"][1], 3), "EyePACS e1 tahmin": int(ce[:, 1].sum()),
                "APTOS e1 recall": round(h["aptos_recall"][1], 3), "APTOS e1 prec": round(h["aptos_precision"][1], 3),
                "APTOS e2": f"{ca[2, 2]}/{ca[2].sum()}", "APTOS e2 doğru": int(ca[2, 2]),
                f"APTOS e2≥{g['aptos_e2']}": gd["aptos_e2"],
                f"APTOS e0≥{g['aptos_e0']}": gd["aptos_e0"], "APTOS e0": int(ca[0, 0]),
                f"EyePACS e0≥{g['eyepacs_e0']}": gd["eyepacs_e0"], "EyePACS e0": int(ce[0, 0]),
                f"EyePACS e2≥{g['eyepacs_e2']}": gd["eyepacs_e2"], "EyePACS e2": int(ce[2, 2]),
                "precision sınırı aşılan": ",".join(prec_fail) or "-",
                "tüm korumalar": all(gd.values()),
            })
    t = pd.DataFrame(rows)
    # 512'de: EyePACS e1 > 392'nin seçilen adımdaki değeri (0) VE APTOS e2 ≥ 76 aynı adımda mı?
    ref392 = int(t[(t["çözünürlük"] == 392) & t["seçilen"]]["EyePACS e1 doğru"].iloc[0])
    t["e1 kazanımı (>392 seçilen)"] = t["EyePACS e1 doğru"] > ref392
    t["e1 kazanımı ve APTOS e2≥76 aynı adımda"] = t["e1 kazanımı (>392 seçilen)"] & t[f"APTOS e2≥{g['aptos_e2']}"]
    t.to_csv(OUT / "adim_karsilastirma.csv", index=False)
    json.dump({"etiket": "KEŞİFSEL — seçimde kullanılmaz; pilot kararı ve checkpoint değişmez",
               "guards": g, "392_secilen_EyePACS_e1": ref392,
               "eksik_metrikler": ["ara adımlarda olasılık dosyası yok (yalnız adım 0 ve seçilen adım kaydedildi): "
                                   "adım bazında EyePACS evre 0–1 AUC ve eşit yanlış alarm analizi hesaplanamaz",
                                   "ara adımların ağırlıkları kaydedilmedi (yalnız seçilen best.pt)",
                                   "tek tohum: adım bazında değişkenlik tahmini yok"]},
              open(OUT / "meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    print(t.drop(columns=["EyePACS e1 doğru", "APTOS e2 doğru"]).to_string(index=False))


if __name__ == "__main__":
    main()
