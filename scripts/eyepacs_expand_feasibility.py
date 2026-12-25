"""EyePACS eğitim kümesini (rfg_kd/rfg_aux/rfg_ma: 4.800) genişletme fizibilitesi — SALT OKUNUR.
Arşiv çıkarma, eğitim, tahmin, test değerlendirmesi yok. Kategoriler extra_test_inventory.py ile aynı listelerden.
Dışlama (HASTA bazında, iki göz birlikte): geliştirme doğrulaması 1.899 (rfg_eyemix), rfg 1. aşama doğrulama/test, val2,
disk AYAR (eşik ayarı), disk SAKLI, val_new, bölge kilitli testi, EyePACS ek değerlendirmesi 1.000 (Kaggle test kimlikleri; ihtiyaten),
disk_diger (eski pilot kümeleri: içinde eski testler olabilir, ihtiyaten). Kopya/kalite nedeniyle çıkarılmış görüntüler de eklenmez.
"""
import json
import os

import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfg_addata as AD  # noqa: E402

OUT = resolve("outputs/egitim_genisletme_fizibilite")
lab = pd.read_csv("C:/dr_data/raw/eyepacs/trainLabels.csv").rename(columns={"level": "label"})
lab["patient_id"] = lab.image.str.split("_").str[0].astype(int)
cat = pd.Series("arsivde_cikarilmamis", index=lab.image)
pre = pd.read_csv(resolve("outputs/course_rfg_lr/runs/rfglr_s42/manifests/eyepacs_manifest.csv"))
v2 = pd.read_csv(resolve("outputs/course_rfg_lr/predictions/RETFound-Green_2_koşu_6_val2.csv"))
k = pd.read_csv(resolve("outputs/ref_512_layer/kume.csv"))
ns = pd.read_csv(resolve("outputs/eyepacs_new_split/final_split.csv"))
lock = pd.read_csv(resolve("outputs/region_pilot/kilitli_test.csv"))
extra = pd.read_csv(resolve("outputs/eyepacs_test_extra/kilitli_ek_test.csv"))
extracted = {os.path.splitext(f)[0] for f in os.listdir("C:/dr_data/raw/eyepacs/train_new")}
disk = {os.path.splitext(f)[0] for f in os.listdir("C:/dr_data/raw/eyepacs/train")}
for name, s in [("disk_diger", disk), ("cikarilan_kopya_kalite", extracted), ("rfg_onceden_egitim", set(pre[pre.split == "train"].image)),
                ("rfg_onceden_dogrulama", set(pre[pre.split == "val"].image)), ("rfg_onceden_test", set(pre[pre.split == "test"].image)),
                ("val2", set(v2.image)), ("disk_AYAR", set(k[k.part == "ayar"].image)), ("disk_SAKLI", set(k[k.part == "sakli"].image)),
                ("val_new", set(ns[ns.split == "val_new"].image)), ("egitim_havuzu_diger", set(ns[ns.split == "train_pool"].image)),
                ("kilitli_test", set(lock.image))]:
    cat[cat.index.isin(s)] = name
lab["kategori"] = cat.loc[lab.image].to_numpy()

m1, _ = AD.manifests()
cur = m1[m1.split == "train"]
assert len(cur) == 4800
dev = pd.read_csv(resolve("outputs/rfg_eyemix/veri.csv")).query("kaynak == 'eyepacs' and rol == 'dogrulama'")
ek_onceki = pd.read_csv(resolve("outputs/rfg_addata/egitim_ekleri.csv")).query("kaynak == 'eyepacs'")
ek_aday = pd.read_csv(resolve("outputs/rfg_addata/ek_aday_listesi.csv")).query("kaynak == 'eyepacs'")

excl_cats = ["rfg_onceden_dogrulama", "rfg_onceden_test", "val2", "disk_AYAR", "disk_SAKLI", "val_new", "kilitli_test", "disk_diger"]
excl_pat = (set(dev.patient_id) | set(lab[lab.kategori.isin(excl_cats)].patient_id) | set(extra.patient_id))
lab["mevcut_egitim"] = lab.image.isin(cur.image)
lab["hasta_dislandi"] = lab.patient_id.isin(excl_pat)
lab["eklenebilir"] = ~lab.mevcut_egitim & ~lab.hasta_dislandi & (lab.kategori != "cikarilan_kopya_kalite")
cur_pat = set(cur.patient_id)
lab["yeni_hasta"] = ~lab.patient_id.isin(cur_pat)
# mevcut eğitimde dışlanmış hasta var mı (tutarlılık)
cur_excl = int(cur.patient_id.isin(excl_pat).sum())

rows = []
A = lab[lab.eklenebilir]
for g in range(5):
    c = cur[cur.label == g]
    a = A[A.label == g]
    rows.append({"evre": g, "mevcut_goruntu": len(c), "mevcut_hasta": c.patient_id.nunique(),
                 "eklenebilir_goruntu": len(a), "eklenebilir_hasta": a.patient_id.nunique(),
                 "eklenebilir_yeni_hasta": a[a.yeni_hasta].patient_id.nunique(),
                 "eklenebilir_diger_goz_mevcut_hasta": int((~a.yeni_hasta).sum()),
                 "eklenebilir_arsivde_cikarilmamis": int((a.kategori == "arsivde_cikarilmamis").sum()),
                 "eklenebilir_baska_pilotta_egitimde_gorulmus": int((a.kategori == "egitim_havuzu_diger").sum()),
                 "eklenebilir_diger_kategori": int((~a.kategori.isin(["arsivde_cikarilmamis", "egitim_havuzu_diger"])).sum()),
                 "toplam_goruntu": len(c) + len(a), "toplam_hasta": len(set(c.patient_id) | set(a.patient_id)),
                 "artis_%": 100 * len(a) / len(c)})
T = pd.DataFrame(rows)
T.to_csv(OUT / "evre_tablosu.csv", index=False)
uniq = {"mevcut_benzersiz_hasta": int(cur.patient_id.nunique()), "eklenebilir_benzersiz_hasta": int(A.patient_id.nunique()),
        "eklenebilir_benzersiz_yeni_hasta": int(A[A.yeni_hasta].patient_id.nunique()),
        "toplam_benzersiz_hasta": int(len(cur_pat | set(A.patient_id)))}
g1 = A[A.label == 1]
kontrol = {"mevcut_egitimde_dislanan_hasta_goruntu": cur_excl,
           "rfg_addata_eklenenler_yeniden_onerildi": int(A.image.isin(ek_onceki.image).sum()),
           "rfg_addata_aday_listesinden_eklenmeyip_kalan_ve_eklenebilir": {int(g): int(((A.label == g) & A.image.isin(ek_aday.image)).sum()) for g in range(5)},
           "rfg_addata_ek_eyepacs_evre": ek_onceki.label.value_counts().sort_index().to_dict()}
g1_det = {"eklenebilir_goruntu": len(g1), "farkli_hasta": int(g1.patient_id.nunique()), "yeni_hasta": int(g1[g1.yeni_hasta].patient_id.nunique()),
          "kategoriler": g1.kategori.value_counts().to_dict(), "liste": g1[["image", "patient_id", "kategori", "yeni_hasta"]].to_dict("records")}
lab.loc[lab.eklenebilir, ["image", "patient_id", "label", "kategori", "yeni_hasta"]].to_csv(OUT / "eklenebilir_liste.csv", index=False)
res = {"not": "salt okunur fizibilite; arşiv çıkarma/eğitim/test yok", "dislama_kategorileri": excl_cats + ["geliştirme 1.899", "EyePACS ek değerlendirmesi 1.000 (ihtiyaten)"],
       "dislanan_hasta": len(excl_pat), "benzersiz_hasta": uniq, "evre1": g1_det, "onceki_pilot_kontrolu": kontrol,
       "kategori_x_evre_tum": pd.crosstab(lab.kategori, lab.label).to_dict()}
save_json(json.loads(json.dumps(res, default=int)), OUT / "ozet.json")
pd.set_option("display.width", 250)
print(T.to_string(index=False))
print(json.dumps({k: v for k, v in res.items() if k != "kategori_x_evre_tum"}, ensure_ascii=False, indent=1, default=int))
