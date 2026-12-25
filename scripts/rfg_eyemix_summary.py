"""rfg_eyemix: üç tohumun (42, 43, 44) doğrulama sonuçlarını ayrı ayrı ve ortalama olarak özetler.

Yalnızca doğrulama çıktılarını okur (evre_tablosu_s*.csv, KARAR_s*.json, runs/*/DONE.json).
Kilitli test kümelerine dokunmaz, final model seçmez veya kaydetmez.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/rfg_eyemix")
SEEDS = (42, 43, 44)
GUARD = {"aptos_e0": 181, "aptos_e2": 76}

rows, summ, dones = [], [], {}
for s in SEEDS:
    t = pd.read_csv(OUT / f"evre_tablosu_s{s}.csv")
    t["tohum"] = s
    rows.append(t)
    k = json.load(open(OUT / f"KARAR_s{s}.json", encoding="utf-8"))
    for name, v in k["ozet"].items():
        summ.append({"tohum": s, "model": name, **v, "ref_sha_ok": k["referans_sha256_simdi"] == k["referans_sha256_beklenen"],
                     "kosullar_hepsi": all(k["kosullar"].values()) if name == "aday" else None})
    for c in ("kontrol", "aday"):
        dones[(c, s)] = json.load(open(OUT / "runs" / f"{c}_s{s}" / "DONE.json", encoding="utf-8"))
t = pd.concat(rows)
S = pd.DataFrame(summ)
t_models = t[t.model != "referans"]

# Koruma sınırları (her tohum, her koşul)
g = []
for (m, s), d in t_models.groupby(["model", "tohum"]):
    a = d[d.kaynak == "aptos"].set_index("evre")
    e0, e2 = int(a.loc[0, "dogru"]), int(a.loc[2, "dogru"])
    g.append({"model": m, "tohum": s, "aptos_e0": f"{e0}/{int(a.loc[0, 'toplam'])}", "aptos_e2": f"{e2}/{int(a.loc[2, 'toplam'])}",
              "koruma": bool(e0 >= GUARD["aptos_e0"] and e2 >= GUARD["aptos_e2"]), "secilen_adim": dones[(m, s)]["best_step"]})
for m in ("kontrol", "aday"):
    for s_ in SEEDS:
        if dones[(m, s_)]["best_step"] is None:
            g.append({"model": m, "tohum": s_, "aptos_e0": None, "aptos_e2": None, "koruma": False,
                      "secilen_adim": None, "not": "koruma sınırlarını sağlayan checkpoint yok (ön kayıtlı kurala göre başarısız)"})
G = pd.DataFrame(g)

# Evre bazında recall: tohum başına ve ortalama ± ss
R = t_models.pivot_table(index=["kaynak", "evre"], columns=["model", "tohum"], values="recall")
ref = t[(t.model == "referans") & (t.tohum == 42)].set_index(["kaynak", "evre"])
mean = t_models.groupby(["model", "kaynak", "evre"]).agg(recall_ort=("recall", "mean"), recall_ss=("recall", "std"),
                                                          precision_ort=("precision", "mean"),
                                                          dogru_ort=("dogru", "mean"), toplam=("toplam", "first")).reset_index()

met = ["eyepacs_acc", "eyepacs_macro_recall", "eyepacs_min_recall", "eyepacs_qwk",
       "aptos_acc", "aptos_macro_recall", "aptos_min_recall", "aptos_qwk"]
Sm = S[S.model != "referans"].groupby("model")[met].agg(["mean", "std"])

# Odak: EyePACS evre 1 ve APTOS evre 3, referansla
focus = []
for (src, ev) in (("eyepacs", 1), ("aptos", 3)):
    r = ref.loc[(src, ev)]
    for m in ("kontrol", "aday"):
        d = t_models[(t_models.model == m) & (t_models.kaynak == src) & (t_models.evre == ev)].set_index("tohum")
        focus.append({"kaynak": src, "evre": ev, "model": m,
                      **{f"s{s}": (f"{int(d.loc[s, 'dogru'])}/{int(d.loc[s, 'toplam'])} ({d.loc[s, 'recall']:.2f})" if s in d.index else "seçilebilir checkpoint yok") for s in SEEDS},
                      "ort_tohum_sayisi": len(d),
                      "ort_recall": d.recall.mean(), "referans": f"{int(r.dogru)}/{int(r.toplam)} ({r.recall:.2f})",
                      "ref_ustu_tohum_sayisi": int((d.recall > r.recall).sum())})
n_seed = t_models.groupby("model").tohum.nunique().to_dict()
F = pd.DataFrame(focus)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
print("== Koruma sınırları ==\n", G.to_string(index=False))
print("\n== Evre recall (tohum başına) ==\n", R.round(3).to_string())
print("\n== Referans (sabit kural) ==\n", ref[["dogru", "toplam", "recall", "precision"]].round(3).to_string())
print("\n== Evre ortalamaları ==\n", mean.round(3).to_string(index=False))
print("\n== Küme metrikleri (tohum başına) ==\n", S.round(3).to_string(index=False))
print("\n== Küme metrikleri ortalama/ss ==\n", Sm.round(3).to_string())
print("\n== Odak: EyePACS evre 1, APTOS evre 3 ==\n", F.round(3).to_string(index=False))

res = {"tohumlar": list(SEEDS), "koruma": g, "odak": focus,
       "kume_tohum": S.replace({np.nan: None}).to_dict("records"),
       "kume_ortalama": {m: {k: {"ort": float(Sm.loc[m, (k, "mean")]), "ss": float(Sm.loc[m, (k, "std")])} for k in met} for m in Sm.index},
       "evre_ortalama": mean.replace({np.nan: None}).to_dict("records"),
       "ref_sha_hepsi_ayni": bool(S.ref_sha_ok.all()),
       "ortalamadaki_tohum_sayisi": n_seed,
       "not": "Yalnızca doğrulama. Final model seçimi yapılmadı; karar üç tohum birlikte görüldükten sonra kullanıcıya bırakıldı."}
json.dump(res, open(OUT / "OZET_3tohum.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
mean.to_csv(OUT / "evre_ortalama_3tohum.csv", index=False)
