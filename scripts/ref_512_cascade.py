"""KEŞİFSEL: referans + 512 px pilot (tohum 42, seçilen adım 335) basamaklı kural taraması.

Kural: referansın en yüksek skorlu tahmini 2–4 ise aynen kalır. Referans 0 ya da 1 dediyse karar,
s = p1 / (p0 + p1) skorunun t eşiğini geçip geçmemesine göre 1 ya da 0 olur.
- "512 skoru": s 512 pilotunun olasılıklarından.
- "referans skoru" (karşılaştırma): s referansın kendi olasılıklarından. t = 0,5 referansın kendisini verir.
Eşikler aynı doğrulama kümelerinde taranır. EŞİK SEÇİLMEZ. Bağımsız testler (940 APTOS, DeepDRiD) açılmaz.
Çıktı: outputs/course_res512/exploratory/basamakli/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_res512 as X  # noqa: E402

OUT = X.OUT / "exploratory" / "basamakli"
REF = {"aptos": X.M.resolve("outputs/course_aptos_ft_seeds/predictions/val_42.csv"),
       "eyepacs": X.M.EY_DIR / "val_new_predictions_referans.csv"}
P512 = {"aptos": X.OUT / "runs/r512_s42/best_val_aptos.csv", "eyepacs": X.OUT / "runs/r512_s42/best_val_eyepacs.csv"}
P = X.P
TS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def apply(ref_pred, s, t):
    p = ref_pred.copy()
    m = np.isin(ref_pred, [0, 1])
    p[m] = np.where(s[m] > t, 1, 0)
    return p


def stats(y, p):
    tp1, pp1 = int(((y == 1) & (p == 1)).sum()), int((p == 1).sum())
    return {"e0_dogru": int(((y == 0) & (p == 0)).sum()), "e1_dogru": tp1, "e1_tahmin": pp1,
            "e1_precision": tp1 / pp1 if pp1 else np.nan,
            "gercek0_to_1": int(((y == 0) & (p == 1)).sum()),
            "gercek2_4_to_1": int(((y >= 2) & (p == 1)).sum()),
            "dogruluk": float((y == p).mean())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = X.guard_limits()
    e0_lim = {"aptos": g["aptos_e0"], "eyepacs": g["eyepacs_e0"]}
    sweep, summ, info = [], [], {}
    for src in ("aptos", "eyepacs"):
        r = pd.read_csv(REF[src]).set_index("image")
        q = pd.read_csv(P512[src]).set_index("image")
        assert set(r.index) == set(q.index) and len(r) == len(q)
        q = q.loc[r.index]
        assert (r.y_true == q.y_true).all()
        y = r.y_true.to_numpy()
        rp = r[P].to_numpy().argmax(1)
        assert (rp == r.y_pred).all()
        sc = {"512": q.prob_1.to_numpy() / (q.prob_0.to_numpy() + q.prob_1.to_numpy() + 1e-12),
              "referans": r.prob_1.to_numpy() / (r.prob_0.to_numpy() + r.prob_1.to_numpy() + 1e-12)}
        m01 = np.isin(rp, [0, 1])
        base = stats(y, rp)
        sub = m01 & np.isin(y, [0, 1])
        info[src] = {"n": len(y), "ref_0_1_tahmin": int(m01.sum()),
                     "bu_altkumede_gercek": pd.Series(y[m01]).value_counts().sort_index().to_dict(),
                     "gercek_e1_toplam": int((y == 1).sum()),
                     "gercek_e1_ref_2_4_dedi (kural erişemez)": int(((y == 1) & ~m01).sum()),
                     "referans": base, "e0_koruma": e0_lim[src],
                     "AUC_0v1_altkume_512": auc((y[sub] == 1).astype(int), sc["512"][sub]),
                     "AUC_0v1_altkume_referans": auc((y[sub] == 1).astype(int), sc["referans"][sub])}
        for name, s in sc.items():
            for t in TS:
                st = stats(y, apply(rp, s, t))
                sweep.append({"kaynak": src, "skor": name, "esik": t, **st,
                              "e0_koruma_ok": st["e0_dogru"] >= e0_lim[src],
                              "ek_e1": st["e1_dogru"] - base["e1_dogru"],
                              "ek_yanlis_alarm_0to1": st["gercek0_to_1"] - base["gercek0_to_1"]})
            sw = pd.DataFrame([x for x in sweep if x["kaynak"] == src and x["skor"] == name])
            ok = sw[sw.e0_koruma_ok]
            best = ok[ok.e1_dogru == ok.e1_dogru.max()]
            summ.append({"kaynak": src, "skor": name, "referans_e1": base["e1_dogru"],
                         "referans_e1_prec": base["e1_precision"], "referans_e0": base["e0_dogru"],
                         "koruma_icinde_en_cok_e1": int(best.e1_dogru.iloc[0]),
                         "ek_e1": int(best.e1_dogru.iloc[0] - base["e1_dogru"]),
                         "o_noktada_e1_prec": float(best.e1_precision.iloc[0]),
                         "o_noktada_e0": int(best.e0_dogru.iloc[0]),
                         "esik_araligi": f"{best.esik.min():.2f}–{best.esik.max():.2f}"})
    sw = pd.DataFrame(sweep)
    sw.to_csv(OUT / "esik_taramasi.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "koruma_icinde_ozet.csv", index=False)
    json.dump({"etiket": "KEŞİFSEL — eşik seçilmedi; aynı doğrulama kümesinde tarandı (iyimser)",
               "kaynaklar": {k: str(v) for k, v in {**{f"ref_{a}": b for a, b in REF.items()},
                                                    **{f"512_{a}": b for a, b in P512.items()}}.items()},
               "bilgi": info}, open(OUT / "meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pd.set_option("display.width", 250)
    print(json.dumps(info, ensure_ascii=False, indent=1, default=float))
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    for src in ("aptos", "eyepacs"):
        for name in ("512", "referans"):
            t = sw[(sw.kaynak == src) & (sw.skor == name) & sw.esik.isin([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])]
            print(src, name)
            print(t[["esik", "e0_dogru", "e1_dogru", "e1_tahmin", "e1_precision", "gercek0_to_1", "gercek2_4_to_1",
                     "e0_koruma_ok"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
