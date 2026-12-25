"""Yeni aday (6db1a159 = course_rfg_lr best.pt başlangıcından) için ayar/eğitim bölme planı — yalnız listeler; eğitim, çıkarım, indirme, test yok.

Ayar adayı = (a) mevcut adayın eğitim listesinde olup başlangıç zincirine (RETFound-Green 431de5db → EyePACS eğitim 3.500 / seçim 180 / test 180, eşik val2 380;
APTOS hiç yok) girmemiş görüntüler + (b) önceki denetimde uygun bulunan AYAR/rezerv görüntüleri.
Korunan listelerle (geliştirme, kapalı testler, CNN dış testi 498, eski geliştirme/test listeleri) görüntü ve EyePACS'te hasta
düzeyinde örtüşen dışlanır. APTOS'ta bilinen kopya listeleri; hasta kimliği yok.
Yeterlilik (ON_KAYIT.json, değişmez): her hücrede ≥ 30 görüntü, EyePACS'te ≥ 15 hasta.
Ayırma kuralı (eğitimi en az zayıflatan): önce eğitimde olmayan uygun görüntülerin hepsi; hücre 30 görüntü / 15 hastaya ulaşmazsa
eğitimden, tohum 2026 ile karıştırılmış hasta sırasıyla, bütün hasta (iki göz) olarak eklenir.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/aday_kural/bolme_plani_6db1a159")
MIN_IMG, MIN_PAT = 30, 15


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, ds = K.train_df(), K.dev_sets()
    tr["pid"] = tr.patient_id.astype(str)
    m1 = pd.read_csv(resolve("outputs/course_rfg_lr/runs/rfglr_s42/manifests/eyepacs_manifest.csv"))
    m2 = pd.read_csv(resolve("outputs/course_aptos_ft/runs/aptosft_s42/manifests/eyepacs_manifest.csv"))
    b = pd.read_csv(resolve("outputs/course_bin01/manifests/bin01_manifest.csv"))
    c498 = pd.read_csv(resolve("outputs/course_rfg_lr/runs/rfglr_s42/manifests/aptos_external_manifest.csv"))
    ap = pd.read_csv(resolve("outputs/course_aptos_ft/aptos_split.csv"))
    soy = pd.concat([m1[["image", "patient_id"]], b[b.split == "val2"][["image", "patient_id"]]])  # 6db1a159 zinciri: APTOS yok
    korunan = pd.concat([ds["eyepacs"][["image", "patient_id"]], ds["aptos"][["image"]], m1[m1.split == "test"][["image", "patient_id"]],
                         pd.read_csv(resolve("outputs/region_pilot/kilitli_test.csv"))[["image", "patient_id"]], ap[ap.split == "test"][["image"]],
                         pd.read_csv(resolve("outputs/eyepacs_test_extra/kilitli_ek_test.csv"))[["image"]], c498[["image"]],
                         b[b.split == "test"][["image", "patient_id"]],
                         pd.read_csv(resolve("outputs/course_res384/manifests/dev_384.csv"))[["image", "patient_id"]],
                         pd.read_csv(resolve("outputs/course_res384_big/manifests/final_test_384.csv"))[["image", "patient_id"]]])
    yasak_img = set(soy.image.astype(str)) | set(korunan.image.astype(str))
    yasak_pid = set(soy.patient_id.dropna().astype(str)) | set(korunan.patient_id.dropna().astype(str))
    # bilinen APTOS kopyaları
    kopya = set()
    for f in ("outputs/course_aptos_reserve/dedup_vs_aptos498/aptos_removed.csv", "outputs/course_aptos_reserve/dedup_vs_eyepacs_train_val/aptos_removed.csv",
              "outputs/course_aptos_ft/dedup_vs_opened/aptos_removed.csv", "outputs/course_aptos_reserve/removed_images.csv",
              "outputs/rfg_addata/kopya_tarama/aptos_removed.csv"):
        if resolve(f).exists():
            r = pd.read_csv(resolve(f))
            for c in ("aptos_image", "eyepacs_image"):
                if c in r:
                    kopya |= set(r[c].astype(str))
    prev = pd.read_csv(resolve("outputs/aday_kural/ayar_eyepacs_denetim_YEREL.csv"))
    prevA = pd.read_csv(resolve("outputs/aday_kural/ayar_aptos_denetim_YEREL.csv"))
    rows = []
    # EyePACS: hasta düzeyinde
    e = tr[tr.kaynak == "eyepacs"]
    ok_pat_tr = set(e.pid) - yasak_pid
    ok_pat_tr = {p for p in ok_pat_tr if not (set(e[e.pid == p].image) & yasak_img)}
    pe = prev[prev.uygun][["image", "patient_id", "label"]].assign(pid=lambda d: d.patient_id.astype(str), egitimde=False)
    assert not set(pe.pid) & set(e.pid)
    cand_e = pd.concat([pe, e[e.pid.isin(ok_pat_tr)][["image", "patient_id", "label", "pid"]].assign(egitimde=True)], ignore_index=True)
    rng = np.random.default_rng(2026)
    order = list(rng.permutation(sorted(set(cand_e[cand_e.egitimde].pid))))
    secili = set(pe.pid)

    def ok(g):
        d = cand_e[cand_e.pid.isin(secili) & (cand_e.label == g)]
        return len(d) >= MIN_IMG and d.pid.nunique() >= MIN_PAT
    for p in order:
        if all(ok(g) for g in range(5)):
            break
        gs = set(cand_e[cand_e.pid == p].label)
        if any(not ok(g) for g in gs):
            secili.add(p)
    ayar_e = cand_e[cand_e.pid.isin(secili)]
    # APTOS: görüntü düzeyinde
    a = tr[tr.kaynak == "aptos"]
    pa = prevA[prevA.uygun][["image", "label"]].assign(egitimde=False)
    ta = a[~a.image.astype(str).isin(yasak_img) & ~a.image.astype(str).isin(kopya)][["image", "label"]].assign(egitimde=True)
    ta["kaynak_liste"] = np.where(ta.image.isin(m2.image), "aptos_1058", "ek_143")
    cand_a = pd.concat([pa, ta], ignore_index=True)
    sel_a = []
    for g in range(5):
        d = cand_a[cand_a.label == g]
        out_tr = d[~d.egitimde]
        need = max(0, MIN_IMG - len(out_tr))
        tr_g = d[d.egitimde].sample(frac=1, random_state=2026)
        tr_g = pd.concat([tr_g[tr_g.kaynak_liste == "ek_143"], tr_g[tr_g.kaynak_liste != "ek_143"]])  # önce önceki plandaki uygunlar
        sel_a.append(pd.concat([out_tr, tr_g.iloc[:need]]))
    ayar_a = pd.concat(sel_a)
    ayar_a = ayar_a.assign(kaynak_liste=ayar_a.get("kaynak_liste"))
    g3 = cand_a[(cand_a.label == 3) & cand_a.egitimde]
    ek50 = {"aptos_1058_evre3": int(((a.label == 3) & a.image.isin(m2.image)).sum()),
            "uygun": int((g3.kaynak_liste == "aptos_1058").sum()), "ek_143_uygun": int((g3.kaynak_liste == "ek_143").sum())}
    for kay, src, ay, cand in (("eyepacs", e, ayar_e, cand_e), ("aptos", a, ayar_a, cand_a)):
        for g in range(5):
            n0 = int((src.label == g).sum())
            yeni = ay[(ay.label == g) & ~ay.egitimde]
            tasinan = ay[(ay.label == g) & ay.egitimde]
            r = {"kaynak": kay, "evre": g, "egitim_baslangic": n0, "ayar_egitim_disindan": len(yeni), "ayar_egitimden_tasinan": len(tasinan),
                 "ayar_toplam": len(yeni) + len(tasinan), "egitimde_kalan": n0 - len(tasinan),
                 "egitimden_tasinabilir_ust_sinir": int(((cand.label == g) & cand.egitimde).sum())}
            if kay == "eyepacs":
                r["ayar_hasta"] = int(ay[ay.label == g].pid.nunique())
            r["yeterli"] = r["ayar_toplam"] >= MIN_IMG and (kay == "aptos" or r["ayar_hasta"] >= MIN_PAT)
            r["eksik_goruntu"] = max(0, MIN_IMG - r["ayar_toplam"])
            rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "bolme_tablosu.csv", index=False)
    ayar_e.to_csv(OUT / "ayar_eyepacs_YEREL.csv", index=False)
    ayar_a.to_csv(OUT / "ayar_aptos_YEREL.csv", index=False)
    oz = {"aptos_evre3_onceki_50": ek50, "yeterli": bool(T.yeterli.all()), "eksik": T[~T.yeterli][["kaynak", "evre", "ayar_toplam", "eksik_goruntu"]].to_dict(orient="records"),
          "aptos_kopya_listesi_boyutu": len(kopya), "aptos_hasta_kimligi": "yok → hasta ayrıklığı doğrulanamaz",
          "not": "yalnız listeler; eğitim/çıkarım/test yok. Yetersizse liste dondurulmaz ve ön kayıt hazırlanmaz."}
    save_json(oz, OUT / "ozet.json")
    pd.set_option("display.width", 220)
    print(T.to_string(index=False))
    print(json.dumps(oz, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
