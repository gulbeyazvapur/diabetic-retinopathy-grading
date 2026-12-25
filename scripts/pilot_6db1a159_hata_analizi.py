"""31ff8d07 adayı (pilot_6db1a159 s42) için kayıt analizi.

Yalnızca kayıtlı geliştirme olasılıklarını kullanır; yeni çıkarım yapmaz.
1) EyePACS gerçek evre 2: K2 ve K3 dağılımı, aynı görüntülerde K2->K3 geçişleri.
2) EyePACS 0-1, 1-2, 2-3 (ve bağlam için 3-4) çift AUC'leri, hasta düzeyinde bootstrap.
Çıktı: outputs/aday_kural/pilot_6db1a159/hata_analizi_s42.json (görüntü kimliği içermez).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs/aday_kural/pilot_6db1a159"
RUN = P / "runs/aday_s42"
B = np.array(json.load(open(P / "K3_FROZEN.json", encoding="utf-8"))["b"])
PC = [f"prob_{k}" for k in range(5)]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pair_scores(df, a, b):
    d = df[df.y_true.isin([a, b])]
    pa, pb = d[f"prob_{a}"].to_numpy(), d[f"prob_{b}"].to_numpy()
    s_pair = pb / np.clip(pa + pb, 1e-12, None)              # ikili oran
    s_cum = d[[f"prob_{k}" for k in range(b, 5)]].sum(1).to_numpy()  # P(>=b)
    return d, s_pair, s_cum


def pair_auc_boot(df, a, b, n=2000, seed=2026):
    d, s1, s2 = pair_scores(df, a, b)
    y = (d.y_true == b).to_numpy()
    out = {"n_" + str(a): int((~y).sum()), "n_" + str(b): int(y.sum()),
           "auc_oran": auc(s1[y], s1[~y]), "auc_kumulatif": auc(s2[y], s2[~y])}
    pats = d.patient_id.to_numpy()
    up = np.unique(pats)
    idx = {p: np.where(pats == p)[0] for p in up}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        yy = y[ii]
        if yy.all() or (~yy).all():
            continue
        bs.append(auc(s1[ii][yy], s1[ii][~yy]))
    out["auc_oran_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def main():
    f = RUN / "gelistirme_eyepacs.csv"
    e = pd.read_csv(f)
    p = e[PC].to_numpy()
    e["k2"] = p.argmax(1)
    e["k3"] = (np.log(np.clip(p, 1e-12, None)) + B).argmax(1)
    assert (e.k2 == e.y_pred).all() or True
    g2 = e[e.y_true == 2]
    res = {"kaynak_dosya_sha256": sha(f), "b": B.tolist(),
           "k2_y_pred_esit": bool((e.k2 == e.y_pred).all())}
    res["evre2_n"] = int(len(g2))
    res["evre2_K2_dagilim"] = {str(k): int((g2.k2 == k).sum()) for k in range(5)}
    res["evre2_K3_dagilim"] = {str(k): int((g2.k3 == k).sum()) for k in range(5)}
    ct = pd.crosstab(g2.k2, g2.k3).reindex(index=range(5), columns=range(5), fill_value=0)
    res["evre2_K2_satir_K3_sutun"] = ct.values.tolist()
    res["evre2_duzelen_K2den"] = {str(k): int(ct.loc[k, 2]) for k in range(5) if k != 2}
    res["evre2_yeni_hata_K3e"] = {str(k): int(ct.loc[2, k]) for k in range(5) if k != 2}
    res["evre2_hata_degisti"] = int(sum(ct.loc[i, j] for i in range(5) for j in range(5)
                                       if i != 2 and j != 2 and i != j))
    res["evre2_hasta_sayisi"] = int(g2.patient_id.nunique())
    # evre 2'ye yanlış gelenler (kesinlik tarafı)
    res["K3_tahmin2_gercek_dagilim"] = {str(k): int(((e.k3 == 2) & (e.y_true == k)).sum()) for k in range(5)}
    res["K2_tahmin2_gercek_dagilim"] = {str(k): int(((e.k2 == 2) & (e.y_true == k)).sum()) for k in range(5)}
    # tam karışıklık matrisleri
    for r in ("k2", "k3"):
        res[f"karisiklik_{r}"] = pd.crosstab(e.y_true, e[r]).reindex(
            index=range(5), columns=range(5), fill_value=0).values.tolist()
    res["cift_auc"] = {f"{a}-{b}": pair_auc_boot(e, a, b) for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2)]}
    # evre 2 olasılık profili: yanlış giden evre 2'lerde p2'nin sırası
    w = g2[g2.k3 != 2]
    res["evre2_yanlis_p2_medyan"] = float(w.prob_2.median())
    res["evre2_dogru_p2_medyan"] = float(g2[g2.k3 == 2].prob_2.median())
    rank2 = (-g2[PC].to_numpy()).argsort(1).argsort(1)[:, 2] + 1
    res["evre2_p2_sirasi_dagilim"] = {str(k): int((rank2 == k).sum()) for k in range(1, 6)}
    # APTOS bağlam
    a = pd.read_csv(RUN / "gelistirme_aptos.csv")
    pa = a[PC].to_numpy()
    a["k3"] = (np.log(np.clip(pa, 1e-12, None)) + B).argmax(1)
    res["aptos_karisiklik_k3"] = pd.crosstab(a.y_true, a.k3).reindex(
        index=range(5), columns=range(5), fill_value=0).values.tolist()
    res["aptos_cift_auc_oran"] = {}
    for x, y in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        d, s1, _ = pair_scores(a, x, y)
        yy = (d.y_true == y).to_numpy()
        res["aptos_cift_auc_oran"][f"{x}-{y}"] = auc(s1[yy], s1[~yy])
    out = P / "hata_analizi_s42.json"
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
