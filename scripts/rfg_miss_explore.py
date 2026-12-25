"""Keşifsel: EyePACS A yarısında iki modelin (başlangıç bdec3295…, referans bf4829fa…) birlikte kaçırdığı evre 2/3/4 görüntüleri.

Yalnızca kayıtlı tahminler (rfg_select/A_tahmin_*.csv) ve projede kayıtlı görüntü özellikleri (image_check / quality_check:
width, height, fundus_fraction, fundus_std) kullanılır. Yeni eğitim, çıkarım, indirme veya test değerlendirmesi yok.
Gruplar etiketlerden ve tahminlerden bağımsız, önceden sabit: özellik tertilleri A yarısının TÜMÜNDE (947) hesaplanır; göz (sol/sağ).
'Belirgin' = Fisher kesin testi, Bonferroni düzeltmeli p < 0,05 ve grupta ≥ 10 görüntü.
"""
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

OUT = "outputs/rfg_explore"
QF = ["outputs/eyepacs_new_split/quality_check.csv", "outputs/course_res384_big/image_check.csv", "outputs/course_rfl_expanded/image_check.csv",
      "outputs/course_res384/image_check.csv", "outputs/course_bin01/image_check.csv", "outputs/course_extended_eval/image_check.csv",
      "outputs/course_res384_div/image_check.csv", "outputs/course_rfl_stage12/image_check.csv", "outputs/pilot1200/manifests/pilot1200_image_check.csv"]
FEAT = ["width", "fundus_fraction", "fundus_std"]

q = pd.concat([pd.read_csv(f, usecols=["image", *FEAT]) for f in QF]).drop_duplicates("image").set_index("image")
b = pd.read_csv("outputs/rfg_select/A_tahmin_pilot_asama1.csv")
r = pd.read_csv("outputs/rfg_select/A_tahmin_referans_asama2.csv")
m = b.merge(r[["image", "pred"]], on="image", suffixes=("_b", "_r"), validate="1:1")
assert len(m) == 947
m = m.join(q, on="image")
m["eye"] = m.image.str.split("_").str[1]
cov = int(m.width.notna().sum())
cuts = {f: np.nanquantile(m[f], [1 / 3, 2 / 3]) for f in FEAT}


def grp(df, f):
    if f == "eye":
        return df.eye
    c = cuts[f]
    return pd.cut(df[f], [-np.inf, c[0], c[1], np.inf], labels=["T1_dusuk", "T2_orta", "T3_yuksek"]).astype(object).where(df[f].notna(), "kayit_yok")


m["dogru_b"], m["dogru_r"] = m.pred_b == m.y_true, m.pred_r == m.y_true
m["ikisi_yanlis"] = ~m.dogru_b & ~m.dogru_r
dest, tab, tests = {}, [], []
for g in (2, 3, 4):
    d = m[m.y_true == g]
    miss = d[d.ikisi_yanlis]
    dest[g] = {"n_ikisi_yanlis": len(miss), "baslangic_tahmini": miss.pred_b.value_counts().sort_index().to_dict(),
               "referans_tahmini": miss.pred_r.value_counts().sort_index().to_dict(),
               "cift_(baslangic,referans)": {f"{a}-{c}": int(n) for (a, c), n in miss.groupby(["pred_b", "pred_r"]).size().sort_values(ascending=False).items()}}
    for f in [*FEAT, "eye"]:
        G = grp(d, f)
        for lev in sorted(G.unique(), key=str):
            k = G == lev
            tab.append({"evre": g, "ozellik": f, "grup": lev, "ikisi_yanlis": int(d.ikisi_yanlis[k].sum()), "toplam": int(k.sum()),
                        "oran": float(d.ikisi_yanlis[k].mean()) if k.sum() else None})
            if lev != "kayit_yok" and k.sum() >= 10 and (~k).sum() > 0:
                a, bb = int(d.ikisi_yanlis[k].sum()), int(k.sum() - d.ikisi_yanlis[k].sum())
                c, dd = int(d.ikisi_yanlis[~k].sum()), int((~k).sum() - d.ikisi_yanlis[~k].sum())
                tests.append({"evre": g, "ozellik": f, "grup": lev, "p": float(fisher_exact([[a, bb], [c, dd]])[1])})
T = pd.DataFrame(tab)
S = pd.DataFrame(tests)
S["p_bonferroni"] = (S.p * len(S)).clip(upper=1)
sig = S[S.p_bonferroni < 0.05]
res = {"tur": "keşifsel; görüntü özelliklerinden etiket hatası sonucu çıkarılmaz", "A_goruntu": 947, "ozellik_kaydi_olan": cov,
       "tertil_sinirlari": {f: [float(x) for x in c] for f, c in cuts.items()}, "hedef_disi_gidis": dest,
       "test_sayisi": len(S), "belirgin_grup": sig.to_dict("records")}
if len(sig):
    s1 = pd.read_csv("outputs/course_rfg_lr/runs/rfglr_s42/manifests/eyepacs_manifest.csv")
    pool = pd.read_csv("outputs/rfg_eyemix/veri.csv")
    lists = {"referans_1asama_egitim": s1[s1.split == "train"], "eyemix_egitim_havuzu": pool[(pool.rol == "egitim") & (pool.kaynak == "eyepacs")]}
    cnt = []
    for _, s in sig.iterrows():
        for ln, L in lists.items():
            L = L.join(q, on="image").assign(eye=lambda x: x.image.str.split("_").str[1])
            L = L[L.label == s.evre]
            k = grp(L, s.ozellik) == s.grup
            cnt.append({"evre": s.evre, "ozellik": s.ozellik, "grup": s.grup, "liste": ln, "goruntu": int(k.sum()),
                        "hasta": int(L[k].patient_id.nunique()), "ozellik_kaydi_yok": int(L[s.ozellik].isna().sum()) if s.ozellik != "eye" else 0})
    res["egitimde_ayni_evre_grup"] = cnt
T.to_csv(f"{OUT}/ikisi_yanlis_gruplar.csv", index=False)
S.to_csv(f"{OUT}/ikisi_yanlis_testler.csv", index=False)
json.dump(json.loads(json.dumps(res, default=lambda x: int(x) if isinstance(x, np.integer) else float(x))),
          open(f"{OUT}/ikisi_yanlis_kesif.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.set_option("display.width", 200)
print(json.dumps({k: res[k] for k in ("ozellik_kaydi_olan", "tertil_sinirlari", "hedef_disi_gidis")}, ensure_ascii=False, indent=1, default=str))
print(T.round(2).to_string(index=False))
print(S.sort_values("p").head(8).round(4).to_string(index=False))
print("BELIRGIN:", sig.to_dict("records"), res.get("egitimde_ayni_evre_grup"))
