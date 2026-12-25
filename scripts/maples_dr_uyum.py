"""MAPLES-DR uzmanlar arası R0/R1 uyumu (yalnız etiket tablosu; görüntü yok, eğitim yok, çıkarım yok).

Kaynak: Figshare 10.6084/m9.figshare.24328660 (v3), AdditionalData.zip → diagnosis_infos.xls, sayfa "DR".
Sütunlar: Consensus (uzlaşma; KULLANILMAZ), RetinologistA/B/C (uzlaşma öncesi üç uzman kararı). "ME" sayfası (makula ödemi) dışarıda.
Kodlar (kayıt açıklaması, Kanada tele-tarama kılavuzu): R0 yok, R1 hafif, R2 orta, R3 ağır, R4A proliferatif,
R4S tedavi edilmiş stabil proliferatif, R6 yetersiz görüntü kalitesi. R6 ve boş değer "geçerli puan yok" sayılır.

Kullanım: python scripts/maples_dr_uyum.py <AdditionalData.zip> <çıktı klasörü>   (xls okuyucu: xlrd)
"""
import io
import itertools
import json
import sys
import zipfile

import pandas as pd

LOW, HIGH, INVALID = {"R0", "R1"}, {"R2", "R3", "R4A", "R4S"}, {"R6"}
RATERS = ["RetinologistA", "RetinologistB", "RetinologistC"]


def main(zp, out):
    z = zipfile.ZipFile(zp)
    x = pd.read_excel(io.BytesIO(z.read("diagnosis_infos.xls")), sheet_name="DR", engine="xlrd")
    assert list(x.columns) == ["name", "Consensus"] + RATERS
    d = x[["name"] + RATERS].copy()
    for r in RATERS:
        d[r] = d[r].astype("string").str.strip()
        unknown = set(d[r].dropna()) - LOW - HIGH - INVALID
        assert not unknown, unknown
    valid = lambda v: pd.notna(v) and v not in INVALID  # noqa: E731
    rows = []
    for a, b in itertools.combinations(RATERS, 2):
        c = {"cift": f"{a[-1]}–{b[-1]}", "en_az_biri_R0_R1": 0, "ikisi_R0": 0, "ikisi_R1": 0, "biri_R0_digeri_R1": 0,
             "biri_R0R1_digeri_yuksek": 0, "eksik_puan": 0}
        for va, vb in zip(d[a], d[b]):
            if not ((valid(va) and va in LOW) or (valid(vb) and vb in LOW)):
                continue
            c["en_az_biri_R0_R1"] += 1
            if not (valid(va) and valid(vb)):
                c["eksik_puan"] += 1
            elif va == vb == "R0":
                c["ikisi_R0"] += 1
            elif va == vb == "R1":
                c["ikisi_R1"] += 1
            elif {va, vb} == {"R0", "R1"}:
                c["biri_R0_digeri_R1"] += 1
            else:
                c["biri_R0R1_digeri_yuksek"] += 1
        n01 = c["ikisi_R0"] + c["ikisi_R1"] + c["biri_R0_digeri_R1"]
        c["anlasmazlik_0_1_ikisi_R0R1_icinde"] = f"{c['biri_R0_digeri_R1']}/{n01}"
        nv = n01 + c["biri_R0R1_digeri_yuksek"]
        c["anlasmazlik_0_1_gecerli_ciftler_icinde"] = f"{c['biri_R0_digeri_R1']}/{nv}"
        rows.append(c)
    T = pd.DataFrame(rows)
    three = d[[all(valid(v) for v in r) for r in d[RATERS].itertuples(index=False)]]
    has_low = three[three[RATERS].isin(LOW).any(axis=1)]
    both = has_low[has_low[RATERS].eq("R0").any(axis=1) & has_low[RATERS].eq("R1").any(axis=1)]
    img = {"satir": int(len(d)), "uc_gecerli_puan": int(len(three)), "uc_gecerli_ve_en_az_bir_R0_R1": int(len(has_low)),
           "ayni_goruntude_hem_R0_hem_R1": int(len(both)), "oran": f"{len(both)}/{len(has_low)}",
           "uc_uzman_R0_veya_R1_ve_hem_R0_hem_R1": int(len(both[both[RATERS].isin(LOW).all(axis=1)])),
           "gecersiz_puan_R6_veya_bos": {r: int((~d[r].map(valid)).sum()) for r in RATERS}}
    dist = {r: d[r].value_counts(dropna=False).to_dict() for r in RATERS}
    import os
    os.makedirs(out, exist_ok=True)
    T.to_csv(os.path.join(out, "cift_tablosu.csv"), index=False)
    d.to_csv(os.path.join(out, "goruntu_puanlari_YEREL.csv"), index=False)  # görüntü bazlı: yalnız yerel
    json.dump({"kaynak": "Figshare 10.6084/m9.figshare.24328660 v3, AdditionalData.zip/diagnosis_infos.xls sayfa DR",
               "kullanilan_sutunlar": RATERS, "dislanan": ["Consensus", "ME sayfası"], "dagilim": dist, "cift": rows, "goruntu": img,
               "not": "MAPLES-DR uzman uyumu; EyePACS hatalarının nedeni veya modelin ulaşabileceği recall bundan çıkarılmaz"},
              open(os.path.join(out, "ozet.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))
    print(json.dumps({"goruntu": img, "dagilim": dist}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
