"""EyePACS 2015 test etiketleri: evre/hasta sayıları ve hasta numarası çakışma kontrolü (salt okunur).

Görüntü yok; yalnızca retinopathy_solution.csv. Test listesi kilitlenmez, tahmin alınmaz.
Çıktı: outputs/eyepacs_test_labels/
"""
import glob
import json
import re

import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

SRC = "C:/dr_data/raw/eyepacs_test_labels/retinopathy_solution.csv"
URL = "https://storage.googleapis.com/kaggle-forum-message-attachments/90528/2877/retinopathy_solution.csv"
OUT = resolve("outputs/eyepacs_test_labels")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(SRC, dtype={"image": str})
    assert list(t.columns) == ["image", "level", "Usage"]
    ok = t.image.str.fullmatch(r"\d+_(left|right)")
    t["patient_id"] = t.image.str.split("_").str[0].astype(int)
    checks = {"satir": len(t), "ad_bicimi_bozuk": int((~ok).sum()), "yinelenen_ad": int(t.image.duplicated().sum()),
              "evre_disi": int((~t.level.isin(range(5))).sum()), "usage": t.Usage.value_counts().to_dict(),
              "hasta": int(t.patient_id.nunique()),
              "iki_gozu_olan_hasta_orani": float((t.groupby("patient_id").size() == 2).mean())}

    tr = pd.read_csv("C:/dr_data/raw/eyepacs/trainLabels.csv")
    tr_pid = set(tr.image.str.split("_").str[0].astype(int))
    # proje listelerindeki EyePACS hasta numaraları (hepsi eğitim bölümünden gelir; ayrıca açıkça toplanır)
    proj = set()
    synth = set()
    for f in glob.glob(str(resolve("outputs")) + "/**/*.csv", recursive=True):
        is_synth = re.search(r"[\\/]outputs[\\/]synthetic[\\/]", f) is not None
        try:
            h = pd.read_csv(f, nrows=0).columns
        except Exception:
            continue
        if "image" not in h:
            continue
        try:
            col = pd.read_csv(f, usecols=["image"], dtype=str).image.dropna()
        except Exception:
            continue
        m = col[col.str.fullmatch(r"\d+_(left|right)")]
        (synth if is_synth else proj).update(m.str.split("_").str[0].astype(int))
    over_tr = set(t.patient_id) & tr_pid
    over_proj = set(t.patient_id) & proj
    over_synth = set(t.patient_id) & synth
    img_over = set(t.image) & set(tr.image)
    excl = over_tr | over_proj
    clean = t[~t.patient_id.isin(excl)]

    def counts(d):
        return {g: {"goruntu": int((d.level == g).sum()), "hasta": int(d[d.level == g].patient_id.nunique())} for g in range(5)}
    res = {"kaynak": {"dosya": "retinopathy_solution.csv", "url": URL,
                      "nitelik": "Kaggle 'Diabetic Retinopathy Detection' (2015) test etiketleri; Kaggle forum eki "
                                 "(kaggle-forum-message-attachments) Google Storage kopyası. TensorFlow Datasets "
                                 "diabetic_retinopathy_detection yükleyicisinin kullandığı adres. Resmi yarışma veri "
                                 "sayfasının dosya listesinde yer almıyor.",
                      "sha256": sha256_file(SRC), "indirme": "2026-12-08"},
           "dosya_kontrolleri": checks,
           "tum_test": counts(t),
           "cakisma": {"egitim_bolumu_35126_hasta_numarasi": len(over_tr), "proje_listeleri_hasta_numarasi": len(over_proj),
                       "proje_listelerinde_bulunan_EyePACS_hasta": len(proj), "egitim_bolumuyle_ayni_goruntu_adi": len(img_over),
                       "dislanan_hasta": len(excl),
                       "sentetik_akis_testi_adlari": {"cakisan_numara": len(over_synth),
                                                      "not": "outputs/synthetic altındaki uydurma adlar (gerçek görüntü değil); "
                                                             "dışlama nedeni sayılmadı"}},
           "cakisma_sonrasi": counts(clean),
           "not": "Görüntü kopyası (MD5/pHash/NCC) ve kalite kontrolleri görüntüler indirildikten sonra yapılacak. "
                  "Hasta numaralarının ayrık olması aynı kişinin farklı numarayla bulunmadığını kanıtlamaz."}
    save_json(res, OUT / "ozet.json")
    tab = pd.DataFrame({f"tum_{k}": {g: v[g][k] for g in range(5)} for v, k in ((res["tum_test"], "goruntu"), (res["tum_test"], "hasta"))})
    for k in ("goruntu", "hasta"):
        tab[f"cakisma_sonrasi_{k}"] = [res["cakisma_sonrasi"][g][k] for g in range(5)]
    tab.index.name = "evre"
    tab.to_csv(OUT / "evre_hasta_sayilari.csv")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
