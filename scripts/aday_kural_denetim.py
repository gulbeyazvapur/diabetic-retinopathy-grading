"""Adaya özgü kural için ayar kümesi örtüşme denetimi (eğitim/çıkarım yok). Ön kayıt: outputs/aday_kural/ON_KAYIT.json.

Aday: rfg_ddr kontrol_s42 (6.001 eğitim, son adım). Referans zinciri: course_rfg_lr 1. aşama (EyePACS 3.500 eğitim / 180 seçim /
180 test; eşik kümesi val2 380) + course_aptos_ft 2. aşama (APTOS 1.058 eğitim / 352 seçim+eşik).
Ayar havuzu: EyePACS AYAR (1.468), APTOS rezerv (553). Görüntü bazlı sonuçlar yalnız yerelde (_YEREL).
"""
import json
import sys
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/aday_kural")


def S(f, q=None, col="image"):
    d = pd.read_csv(resolve(f))
    if q:
        d = d.query(q)
    return d


def main():
    reg = json.load(open(OUT / "ON_KAYIT.json", encoding="utf-8"))
    tr, ds = K.train_df(), K.dev_sets()
    m1 = S("outputs/course_rfg_lr/runs/rfglr_s42/manifests/eyepacs_manifest.csv")
    m2 = S("outputs/course_aptos_ft/runs/aptosft_s42/manifests/eyepacs_manifest.csv")
    ap = S("outputs/course_aptos_ft/aptos_split.csv")
    b = S("outputs/course_bin01/manifests/bin01_manifest.csv") if resolve("outputs/course_bin01/manifests/bin01_manifest.csv").exists() else None
    lists = {  # ad: (kategori, DataFrame[image, patient_id?])
        "aday_egitim_6001": ("aday_egitim", tr),
        "ref1_egitim_3500": ("referans_egitim", m1[m1.split == "train"]),
        "ref1_secim_180": ("referans_secim", m1[m1.split == "val"]),
        "ref1_test_180": ("test", m1[m1.split == "test"]),
        "ref2_aptos_egitim_1058": ("referans_egitim", m2[m2.split == "train"]),
        "ref2_aptos_secim_esik_352": ("referans_secim", m2[m2.split == "val"]),
        "gelistirme_eyepacs_1899": ("gelistirme", ds["eyepacs"]),
        "gelistirme_aptos_352": ("gelistirme", ds["aptos"]),
        "kapali_bolge_1662": ("test", S("outputs/region_pilot/kilitli_test.csv")),
        "kapali_aptos_940": ("test", ap[ap.split == "test"]),
        "kapali_eyepacs_ek_1000": ("test", S("outputs/eyepacs_test_extra/kilitli_ek_test.csv")),
        "cnn_dis_test_498": ("test", S("outputs/course_rfg_lr/runs/rfglr_s42/manifests/aptos_external_manifest.csv")),
    }
    if b is not None:
        for sp in sorted(b.split.unique()):
            lists[f"bin01_{sp}"] = ("referans_secim" if sp == "val2" else ("test" if "test" in sp else "eski_liste"), b[b.split == sp])
    for f, n in (("outputs/course_res384/manifests/dev_384.csv", "eski_dev600"), ("outputs/course_res384_big/manifests/final_test_384.csv", "eski_nihai_test_600")):
        if resolve(f).exists():
            lists[n] = ("test" if "test" in n else "gelistirme", S(f))
    # ayar havuzu
    k = S("outputs/ref_512_layer/kume.csv")
    E = k[k.part == "ayar"][["image", "patient_id", "label"]].reset_index(drop=True)
    A = S("outputs/course_aptos_reserve/reserve_final.csv")[["image", "label"]].reset_index(drop=True)
    E["pid"] = E.patient_id.astype(str)
    sayim, sebep_E, sebep_A = [], {i: set() for i in E.image}, {i: set() for i in A.image}
    for n, (kat, d) in lists.items():
        ims = set(d.image.astype(str))
        pids = set(d.patient_id.astype(str)) if "patient_id" in d and d.patient_id.notna().any() else set()
        e_img = set(E.image) & ims
        e_pid = set(E[E.pid.isin(pids) & ~E.image.isin(ims)].image)
        a_img = set(A.image) & ims
        for i in e_img:
            sebep_E[i].add(f"{kat}:ayni_goruntu:{n}")
        for i in e_pid:
            sebep_E[i].add(f"{kat}:ayni_hasta:{n}")
        for i in a_img:
            sebep_A[i].add(f"{kat}:ayni_goruntu:{n}")
        sayim.append({"liste": n, "kategori": kat, "boyut": len(ims), "eyepacs_ayni_goruntu": len(e_img),
                      "eyepacs_yalniz_ayni_hasta": len(e_pid), "aptos_ayni_goruntu": len(a_img)})
    # APTOS bilinen kopyalar (rezerv tarama kayıtları + 2.588 yeni görüntünün açılmış havuzla taraması)
    kop = []
    for f in ("outputs/course_aptos_reserve/dedup_vs_aptos498/aptos_removed.csv", "outputs/course_aptos_reserve/dedup_vs_eyepacs_train_val/aptos_removed.csv",
              "outputs/course_aptos_ft/dedup_vs_opened/aptos_removed.csv"):
        if resolve(f).exists():
            r = S(f)
            for c1, c2 in (("aptos_image", "eyepacs_image"), ("eyepacs_image", "aptos_image")):
                for x, y in zip(r[c1].astype(str), r[c2].astype(str)):
                    if x in sebep_A:
                        sebep_A[x].add(f"bilinen_kopya:{Path(f).parent.name}:{y}")
                        kop.append(x)
    E["nedenler"] = [";".join(sorted(sebep_E[i])) for i in E.image]
    A["nedenler"] = [";".join(sorted(sebep_A[i])) for i in A.image]
    E["uygun"], A["uygun"] = E.nedenler == "", A.nedenler == ""
    E.to_csv(OUT / "ayar_eyepacs_denetim_YEREL.csv", index=False)
    A.to_csv(OUT / "ayar_aptos_denetim_YEREL.csv", index=False)
    pd.DataFrame(sayim).to_csv(OUT / "ortusme_sayim.csv", index=False)
    cnt = lambda d: {int(g): int(v) for g, v in d.label.value_counts().sort_index().items()}  # noqa: E731
    Eu, Au = E[E.uygun], A[A.uygun]
    hasta = {int(g): int(v) for g, v in Eu.groupby("label").pid.nunique().items()}
    hucre = {**{f"eyepacs_{g}": cnt(Eu).get(g, 0) for g in range(5)}, **{f"aptos_{g}": cnt(Au).get(g, 0) for g in range(5)}}
    yeterli = all(v >= 30 for v in hucre.values()) and all(hasta.get(g, 0) >= 15 for g in range(5))
    kat = lambda d, t: int(d.nedenler.str.contains(t).sum())  # noqa: E731
    oz = {"on_kayit": reg["registered_at"], "havuz": {"eyepacs": {"goruntu": len(E), "evre": cnt(E), "hasta": int(E.pid.nunique())},
                                                    "aptos": {"goruntu": len(A), "evre": cnt(A)}},
          "eyepacs_dislanan": {"ayni_goruntu": int(E.nedenler.str.contains("ayni_goruntu").sum()),
                               "yalniz_ayni_hasta": int((E.nedenler.str.contains("ayni_hasta") & ~E.nedenler.str.contains("ayni_goruntu")).sum()),
                               "kategori": {c: kat(E, c + ":") for c in ("aday_egitim", "referans_egitim", "referans_secim", "gelistirme", "test")}},
          "aptos_dislanan": {"ayni_goruntu": int(A.nedenler.str.contains("ayni_goruntu").sum()), "bilinen_kopya": int(A.nedenler.str.contains("bilinen_kopya").sum()),
                             "kategori": {c: kat(A, c + ":") for c in ("aday_egitim", "referans_egitim", "referans_secim", "gelistirme", "test")},
                             "hasta_ayrikligi": "APTOS'ta hasta kimliği yok → doğrulanamaz"},
          "uygun": {"eyepacs": {"goruntu": len(Eu), "evre": cnt(Eu), "evre_hasta": hasta}, "aptos": {"goruntu": len(Au), "evre": cnt(Au)}},
          "hucre_sayilari": hucre, "yeterlilik_kurali": reg["yeterlilik_kurali"], "yeterli": yeterli,
          "eksik_hucreler": {k: v for k, v in hucre.items() if v < 30}, "liste_sayim": sayim}
    save_json(json.loads(json.dumps(oz, default=int)), OUT / "denetim_ozet.json")
    print(json.dumps({k: oz[k] for k in ("havuz", "eyepacs_dislanan", "aptos_dislanan", "uygun", "yeterli", "eksik_hucreler")}, ensure_ascii=False, indent=1))
    print(pd.DataFrame(sayim).to_string(index=False))


if __name__ == "__main__":
    main()
