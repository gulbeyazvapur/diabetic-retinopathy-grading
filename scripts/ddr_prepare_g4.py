"""DDR evre 4 eğitim verisi hazırlığı: ddr_prepare.py (evre 1/3) ile AYNI kurallar. Eğitim yok.

  * Seçim: DDR-dataset/DR_grading/train.txt kod 4 (456), tam arşiv yoluyla DDR-dataset/DR_grading/train/<ad>.
  * Kalite: extract_pilot_images.check_image (açılabilirlik, kısa kenar ≥ 256, fundus ≥ %10, std ≥ 5).
  * Kopya: drgrade.dedup.scan_cross_dataset, configs/course_res384.yaml eşikleri. Başvuru = ddr_prepare.reference()
    (projedeki bütün kayıtlı hash önbellekleri; kapalı testler yalnız kayıtlı hash; IDRiD Test diskten)
    + önceki DDR evre 1/3 hazırlığının hash'leri (outputs/ddr_hazirlik/kopya_tarama/aptos_hashes*). DDR kendi içinde union-find.
  * Önceki eğitim listeleriyle ad karşılaştırması (rfg_kd eğitim 6.001, DDR evre 1/3 listesi, rfg_ddr birleşik liste).
  * Geçenler mevcut eğitim listesinin (rfg_kd.train_df, 6.001) AYRI bir kopyasına eklenir; 392 önbellek crop_pad_resize.
  * Görsel üretilmez; görüntü bazlı listeler yalnız yerelde. DDR'de hasta kimliği yok.
"""
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade import dedup
from drgrade.utils import load_config, resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ddr_prepare as P  # noqa: E402
import rfg_kd as K  # noqa: E402
from extract_pilot_images import check_image  # noqa: E402

P.GRADES = (4,)
P.DST = Path("C:/dr_data/raw/ddr_grading_g4")
OUT = resolve("outputs/ddr_hazirlik_g4")
CACHE = Path("C:/dr_data/processed/ddr_g4/392")
PREV = resolve("outputs/ddr_hazirlik")


def reference_plus():
    ref, sig = P.reference()
    h = pd.read_csv(PREV / "kopya_tarama/aptos_hashes.csv", dtype={"md5": str, "phash": str})
    s = np.load(PREV / "kopya_tarama/aptos_hashes_sig.npy")
    lab = pd.read_csv(PREV / "ddr_g13_karar.csv").set_index("image").label
    add = h.assign(split="ddr_g13_onceki", label=[int(lab[i]) for i in h.image], patient_id=-1, path="kayitli_hash",
                   kaynak_onbellek="outputs/ddr_hazirlik/kopya_tarama")
    assert not set(add.image) & set(ref.image)
    return pd.concat([ref, add[ref.columns]], ignore_index=True), np.concatenate([sig, s.astype(np.float16)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/course_res384.yaml")["data"]["dedup"]
    PS, PC, NT, TK = int(cfg["phash_strict"]), int(cfg["phash_candidate"]), float(cfg["ncc_threshold"]), int(cfg["top_k"])
    ddr = P.extract()
    assert len(ddr) == 456 and (ddr.label == 4).all()
    # önceki eğitim listeleriyle ad karşılaştırması
    tr = K.train_df()
    prev_lists = {"rfg_kd_egitim_6001": set(tr.image), "ddr_g13_egitim": set(pd.read_csv(PREV / "ddr_g13_egitim_listesi.csv").image),
                  "rfg_ddr_birlesik": set(pd.read_csv(resolve("outputs/rfg_ddr/egitim_listesi_birlesik.csv")).image)}
    onceki = {k: int(len(set(ddr.image) & v)) for k, v in prev_lists.items()}
    used_before = set().union(*prev_lists.values()) & set(ddr.image)
    q = pd.DataFrame([{**check_image(Path(p)), "image": i} for i, p in zip(ddr.image, ddr.path)])
    ddr = ddr.merge(q, on="image", validate="1:1")
    good = ddr[ddr.ok.astype(bool) & ~ddr.image.isin(used_before)].reset_index(drop=True)
    sd = OUT / "kopya_tarama"
    sd.mkdir(exist_ok=True)
    ref, rsig = reference_plus()
    ds = K.dev_sets()
    kapsam = {"egitim_6001": bool(set(tr.image) <= set(ref.image)),
              "gelistirme_eyepacs_1899": bool(set(ds["eyepacs"].image) <= set(ref.image)),
              "gelistirme_aptos_352": bool(set(ds["aptos"].image) <= set(ref.image))}
    assert all(kapsam.values()), kapsam
    ref[["image", "md5", "phash"]].to_csv(sd / "eyepacs_hashes.csv", index=False)
    np.save(sd / "eyepacs_hashes_sig.npy", rsig)
    dedup._contact_sheet = lambda *a, **k: None
    _, rep = dedup.scan_cross_dataset(ref[["image", "path", "label", "split", "patient_id"]], good[["image", "label", "path"]], sd,
                                      phash_strict=PS, phash_candidate=PC, ncc_threshold=NT, top_k=TK, workers=8, internal_check=False)
    rm = pd.read_csv(sd / "aptos_removed.csv")
    rm = rm.drop(columns=["aptos_path", "eyepacs_path"]).rename(columns={"aptos_image": "ddr_image", "aptos_label": "ddr_label",
                                                                         "eyepacs_image": "eslesen", "eyepacs_split": "eslesen_kume",
                                                                         "eyepacs_label": "eslesen_etiket"})
    rm.to_csv(OUT / "kaynaklar_arasi_eslesme_YEREL.csv", index=False)
    qh = pd.read_csv(sd / "aptos_hashes.csv", dtype={"md5": str, "phash": str})
    qs = np.load(sd / "aptos_hashes_sig.npy")
    assert qh.image.tolist() == good.image.tolist()
    ph = np.array([int(h, 16) for h in qh.phash], dtype=np.uint64)
    m5 = qh.md5.tolist()
    parent = list(range(len(good)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    links = []
    for i, j, h in dedup.pairs_within(ph, PC):
        n = dedup.ncc(qs[i], qs[j])
        r = [x for x, c in (("exact_md5", m5[i] == m5[j]), (f"phash<={PS}", h <= PS), (f"phash<={PC}+ncc>={NT}", n >= NT)) if c]
        if r:
            parent[find(i)] = find(j)
            links.append({"a": good.image[i], "b": good.image[j], "neden": "+".join(r), "hamming": h, "ncc_highpass": round(n, 4)})
    pd.DataFrame(links, columns=["a", "b", "neden", "hamming", "ncc_highpass"]).to_csv(OUT / "ddr_ic_kopya_baglantilari_YEREL.csv", index=False)
    good["kume"] = [find(i) for i in range(len(good))]
    why = collections.defaultdict(set)
    for i in used_before:
        why[i].add("daha_once_kullanildi")
    for r in ddr[~ddr.ok.astype(bool)].itertuples():
        why[r.image].add("kalite")
    for r in rm.itertuples():
        rs = set(r.reason.replace("+phash", "|phash").split("|"))
        if "exact_md5" in rs:
            why[r.ddr_image].add("tam_md5")
        if rs == {f"phash<={PS}"}:
            why[r.ddr_image].add("yalniz_phash")
        if f"phash<={PC}+ncc>={NT}" in rs and "exact_md5" not in rs:
            why[r.ddr_image].add("phash_ncc")
        if r.eslesen_etiket >= 0 and r.eslesen_etiket != r.ddr_label:
            why[r.ddr_image].add("etiket_celiskisi")
        why[r.ddr_image].add("kaynaklar_arasi")
        if str(r.eslesen_kume).startswith("KAPALI"):
            why[r.ddr_image].add("kapali_test_eslesmesi")
    lk = {(l["a"], l["b"]): l for l in links}
    cross = set(rm.ddr_image)
    for k, g in good.groupby("kume"):
        if len(g) == 1:
            continue
        ims = sorted(g.image)
        rs = set()
        for (a, b), l in lk.items():
            if a in ims and b in ims:
                rs |= set(l["neden"].replace("+phash", "|phash").split("|"))
        tags = {"ddr_ici"}
        if "exact_md5" in rs:
            tags.add("tam_md5")
        if rs == {f"phash<={PS}"}:
            tags.add("yalniz_phash")
        if f"phash<={PC}+ncc>={NT}" in rs and "exact_md5" not in rs:
            tags.add("phash_ncc")
        keep = next((i for i in ims if i not in cross), None)  # hepsi evre 4: etiket çelişkisi olamaz
        for i in ims:
            if i != keep:
                why[i] |= tags
    ddr["nedenler"] = [";".join(sorted(why[i])) for i in ddr.image]
    ddr["egitime_uygun"] = [not why[i] for i in ddr.image]
    ddr.drop(columns=["path"]).to_csv(OUT / "ddr_g4_karar_YEREL.csv", index=False)
    net = ddr[ddr.egitime_uygun].reset_index(drop=True)
    # 392 önbellek + eğitim listesinin ayrı kopyası
    from drgrade.preprocess import crop_pad_resize
    CACHE.mkdir(parents=True, exist_ok=True)
    cps = []
    for i, p in zip(net.image, net.path):
        o = CACHE / f"{i}.png"
        if not o.exists():
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            assert img is not None, p
            cv2.imwrite(str(o), crop_pad_resize(img, 392))
        cps.append(str(o))
    new = pd.DataFrame({"image": net.image, "label": 4, "cached_path": cps, "patient_id": -1, "kaynak": "ddr"})
    kopya = pd.concat([tr, new], ignore_index=True)
    assert kopya.image.is_unique
    kopya.to_csv(OUT / "egitim_listesi_kopya_ddr_g4_YEREL.csv", index=False)
    nq = int((~ddr.ok.astype(bool)).sum())
    ndup = int(sum(1 for i in ddr.image if why[i] and "kalite" not in why[i] and "daha_once_kullanildi" not in why[i]))
    has = lambda t: int(ddr.nedenler.str.split(";").apply(lambda s: t in s).sum())  # noqa: E731
    cur = tr.groupby("label").size().to_dict()
    summary = {"evre4": {"mevcut_egitim": int(cur[4]), "incelenen_aday": int(len(ddr)), "daha_once_kullanilmis": int(len(used_before)),
                         "kalite_elenen": nq, "kopya_elenen": ndup, "net_yeni": int(len(net)), "guncel_toplam": int(cur[4] + len(net))},
               "onceki_listelerle_ad_kesisimi": onceki, "baslangic_kapsami": kapsam,
               "ayri_sayimlar_ust_uste_binebilir": {t: has(t) for t in ("tam_md5", "yalniz_phash", "phash_ncc", "etiket_celiskisi",
                                                                       "kaynaklar_arasi", "ddr_ici", "kapali_test_eslesmesi")},
               "kaynaklar_arasi_eslesen_kume": rm.eslesen_kume.value_counts().to_dict(),
               "kalite_nedenleri": ddr.loc[~ddr.ok.astype(bool), "reason"].value_counts().to_dict(),
               "baslangic_kaydi": {"goruntu": int(len(ref)), "kume": ref.split.value_counts().to_dict()},
               "tarama_raporu": {k: rep[k] for k in ("rule", "n_aptos_before", "n_removed", "removed_by_reason", "warnings")},
               "esikler": {"phash_strict": PS, "phash_candidate": PC, "ncc": NT, "top_k": TK},
               "kopya_liste": {"satir": int(len(kopya)), "evre_dagilimi": kopya.label.value_counts().sort_index().to_dict()},
               "notlar": ["DDR, RETFound-Green ön eğitim verisinde yer alıyor (Engelmann & Bernabeu, Ek Tablo S1).",
                          "DDR'de hasta kimliği yok: yalnız görüntü sayısı; aynı hastanın gözleri ayrılamaz."]}
    save_json(json.loads(json.dumps(summary, default=int)), OUT / "ozet.json")
    print(json.dumps(json.loads(json.dumps(summary, default=int)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
