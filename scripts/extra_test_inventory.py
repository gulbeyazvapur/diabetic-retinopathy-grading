"""Ek test envanteri (salt okunur; tahmin yok, eğitim yok).

EyePACS trainLabels.csv (35.126) ve APTOS train.csv (3.662) görüntülerini kullanım kategorilerine ayırır;
evre ve hasta sayılarını, hasta bazında çakışmayı raporlar. Çıktı: outputs/extra_test_inventory/
"""
import json
import os

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json

OUT = resolve("outputs/extra_test_inventory")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv("C:/dr_data/raw/eyepacs/trainLabels.csv").rename(columns={"level": "label"})
    lab["patient_id"] = lab.image.str.split("_").str[0].astype(int)
    cat = pd.Series("arsivde_cikarilmamis", index=lab.image)

    pre = pd.read_csv(resolve("outputs/course_rfg_lr/runs/rfglr_s42/manifests/eyepacs_manifest.csv"))
    v2 = pd.read_csv(resolve("outputs/course_rfg_lr/predictions/RETFound-Green_2_koşu_6_val2.csv"))
    k = pd.read_csv(resolve("outputs/ref_512_layer/kume.csv"))
    ns = pd.read_csv(resolve("outputs/eyepacs_new_split/final_split.csv"))
    lock = pd.read_csv(resolve("outputs/region_pilot/kilitli_test.csv"))
    rem = pd.read_csv(resolve("outputs/eyepacs_new_split/removed_images.csv"))
    extracted = {os.path.splitext(f)[0] for f in os.listdir("C:/dr_data/raw/eyepacs/train_new")}
    disk = {os.path.splitext(f)[0] for f in os.listdir("C:/dr_data/raw/eyepacs/train")}

    order = [  # sonraki atama öncekini ezer; en özel kategori en sonda
        ("disk_diger", disk),
        ("yeni_cikarilan_kopya_kalite", extracted),
        ("rfg_onceden_egitim", set(pre[pre.split == "train"].image)),
        ("rfg_onceden_dogrulama", set(pre[pre.split == "val"].image)),
        ("rfg_onceden_test", set(pre[pre.split == "test"].image)),
        ("val2", set(v2.image)),
        ("disk_AYAR", set(k[k.part == "ayar"].image)),
        ("disk_SAKLI", set(k[k.part == "sakli"].image)),
        ("yeni_dogrulama_val_new", set(ns[ns.split == "val_new"].image)),
        ("egitim_havuzu_diger", set(ns[ns.split == "train_pool"].image)),
        ("egitim_havuzu_kilitli_test", set(lock.image)),
    ]
    for name, s in order:
        cat[cat.index.isin(s)] = name
    rem_set = set(rem.image) if "image" in rem else set()
    lab["kategori"] = cat.loc[lab.image].to_numpy()
    tab = pd.crosstab(lab.kategori, lab.label, margins=True, margins_name="toplam")
    pat = lab.groupby("kategori").patient_id.nunique()
    tab["hasta"] = pat
    tab.to_csv(OUT / "eyepacs_kategori_evre.csv")

    # referans soyunun ve önceki değerlendirmelerin dokunmadığı EyePACS adayları
    used_for_reference = {"rfg_onceden_egitim", "rfg_onceden_dogrulama", "rfg_onceden_test", "val2", "disk_AYAR",
                          "disk_SAKLI", "yeni_dogrulama_val_new", "disk_diger"}
    cand = lab[lab.kategori.isin(["egitim_havuzu_diger", "egitim_havuzu_kilitli_test"])]
    used_pat = set(lab[lab.kategori.isin(used_for_reference)].patient_id)
    overlap = sorted(set(cand.patient_id) & used_pat)
    by_grade = {g: {"goruntu": int((cand.label == g).sum()), "hasta": int(cand[cand.label == g].patient_id.nunique())}
                for g in range(5)}
    # APTOS
    a_all = pd.read_csv("C:/dr_data/raw/aptos/train.csv")
    sp = pd.read_csv(resolve("outputs/course_aptos_ft/aptos_split.csv"))
    opened = {l.strip() for l in open(resolve("outputs/course_aptos_ft/opened_before_1074.txt"), encoding="utf-8") if l.strip()}
    acat = pd.Series("cikarilan_kopya_celiski", index=a_all.id_code)
    acat[acat.index.isin(opened)] = "onceki_deneylerde_acilmis"
    for s in ("train", "val", "test"):
        acat[acat.index.isin(set(sp[sp.split == s].image))] = f"referans_{s}"
    a_all["kategori"] = acat.loc[a_all.id_code].to_numpy()
    atab = pd.crosstab(a_all.kategori, a_all.diagnosis, margins=True, margins_name="toplam")
    atab.to_csv(OUT / "aptos_kategori_evre.csv")
    s = {"eyepacs_toplam": len(lab), "aptos_toplam": len(a_all),
         "eyepacs_referans_gormemis_aday": {"kaynak": "yeni eğitim havuzu (kilitli test dahil)", "evre": by_grade,
                                            "hasta_cakismasi_referans_kullanimlariyla": len(overlap),
                                            "not": "bu görüntüler başka modellerin (karışık eğitim, 512 pilotu, bölge ve düzeltme "
                                                   "başlıkları) eğitiminde kullanıldı; referansın eğitim/doğrulama/eşik/testinde kullanılmadı"},
         "aptos_temiz": int((a_all.kategori == "cikarilan_kopya_celiski").sum() * 0)}
    save_json(s, OUT / "ozet.json")
    pd.set_option("display.width", 250)
    print(tab.to_string())
    print(atab.to_string())
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
