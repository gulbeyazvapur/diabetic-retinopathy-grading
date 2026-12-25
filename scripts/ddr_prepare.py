"""DDR eğitim verisi hazırlığı (evre 1 ve 3): çıkarma → okunabilirlik/kalite → kopya taraması. Eğitim yok.

Kurallar (kullanıcı onayı 2026-12-11):
  * Seçim: DDR-dataset/DR_grading/train.txt içindeki kod 1 (315) ve kod 3 (118); her dosya TAM arşiv yoluyla
    DDR-dataset/DR_grading/train/<ad> okunur. Lezyon klasörlerindeki aynı adlı dosyalar eklenmez; ad ortaklığı eleme nedeni değildir.
  * Kalite: projedeki kural (extract_pilot_images.check_image: açılabilirlik, kısa kenar ≥ 256, fundus alanı ≥ %10, fundus std ≥ 5).
  * Kopya: drgrade.dedup.scan_cross_dataset, eşikler configs/course_res384.yaml (MD5; pHash ≤ 2; pHash ≤ 12 top-10 + NCC ≥ 0,90).
    Başvuru: projede önceden kaydedilmiş bütün hash önbelleklerinin birleşimi (EyePACS, APTOS, IDRiD eğitim; kapalı testler dahil).
    Kapalı testlerin (region_pilot 1.662, APTOS 940, EyePACS ek 1.000) görüntü dosyaları AÇILMAZ; yalnız kayıtlı hash kullanılır.
    IDRiD Test (27, açılmış veri, kayıtlı hash yok) diskten hash'lenir.
    DDR kendi içinde: aynı kural, union-find kümeleri; aynı etiketli kümeden ilk ad tutulur, çelişen etiketli küme tümüyle çıkar.
  * Sayım: tam MD5, yalnız pHash (≤2, MD5 ve NCC kuralı olmadan), pHash+NCC, etiket çelişkisi ayrı; toplam kayıpta her görüntü bir kez.
  * Görsel kontak sayfası üretilmez (fundus görüntüsü çıktı klasörüne yazılmaz). DDR'de hasta kimliği yok: yalnız görüntü sayısı.
"""
import collections
import glob
import importlib.util
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade import dedup
from drgrade.utils import load_config, resolve, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_pilot_images import check_image  # noqa: E402

ARCH = Path("C:/dr_data/raw/ddr_archive")
DST = Path("C:/dr_data/raw/ddr_grading_g13")
OUT = resolve("outputs/ddr_hazirlik")
LIST = "DDR-dataset/DR_grading/train.txt"
IMG_DIR = "DDR-dataset/DR_grading/train/"
IDR_TEST = Path("C:/dr_data/raw/refined_idrid_v2/Test/Images")
GRADES = (1, 3)


def concat_zip():
    spec = importlib.util.spec_from_file_location("ddr_label_check", Path(__file__).resolve().parent / "ddr_label_check.py")
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)
    parts = sorted(glob.glob(str(ARCH / "DDR-dataset.zip.0*")))
    assert len(parts) == 10
    return zipfile.ZipFile(io.BufferedReader(lc.Concat(parts), 1 << 20))


def extract():
    z = concat_zip()
    names = set(z.namelist())
    rows = [l.split() for l in z.read(LIST).decode().splitlines() if l.strip()]
    sel = [(a, int(b)) for a, b in rows if int(b) in GRADES]
    DST.mkdir(parents=True, exist_ok=True)
    assert not any(DST.iterdir()) or set(os.listdir(DST)) <= {a for a, _ in sel}, "hedef klasörde beklenmeyen dosya"
    out = []
    for a, g in sel:
        member = IMG_DIR + a
        assert member in names, member
        assert "/" not in a and "\\" not in a and ".." not in a
        data = z.read(member)  # zipfile CRC-32'yi okurken denetler
        p = DST / a
        p.write_bytes(data)
        out.append({"image": "ddr_" + Path(a).stem, "ddr_ad": a, "arsiv_yolu": member, "label": g, "path": str(p), "bayt": len(data)})
    return pd.DataFrame(out)


def label_map():
    m = {}
    t = pd.read_csv("C:/dr_data/raw/eyepacs/trainLabels.csv")
    m.update(dict(zip(t.image, t.level)))
    s = pd.read_csv("C:/dr_data/raw/eyepacs_test_labels/retinopathy_solution.csv")
    m.update(dict(zip(s.image, s.level)))
    a = pd.read_csv("C:/dr_data/raw/aptos/train.csv")
    m.update(dict(zip(a.id_code, a.diagnosis)))
    return m


def reference():
    """Önceden kaydedilmiş bütün hash önbelleklerinin birleşimi (görüntü adına göre ilk kayıt) + IDRiD Test."""
    recs, sigs, seen = [], [], set()
    for f in sorted(glob.glob(str(resolve("outputs")) + "/**/*_hashes.csv", recursive=True)):
        if "synthetic" in f or "ddr_hazirlik" in f:
            continue
        d = pd.read_csv(f, dtype={"md5": str, "phash": str})
        s = np.load(f[:-4] + "_sig.npy")
        assert len(s) == len(d)
        for k, r in enumerate(d.itertuples()):
            if r.image not in seen:
                seen.add(r.image)
                recs.append({"image": r.image, "md5": r.md5, "phash": r.phash, "kaynak_onbellek": os.path.relpath(f, resolve("."))})
                sigs.append(s[k])
    for f in sorted(IDR_TEST.iterdir()):
        im = f"idrid_test_{f.stem}"
        if f.suffix.lower() in (".jpg", ".png") and im not in seen:
            m5, ph, sg = dedup._hash_one(str(f))
            seen.add(im)
            recs.append({"image": im, "md5": m5, "phash": ph, "kaynak_onbellek": "IDRiD Test (diskten)"})
            sigs.append(sg)
    ref = pd.DataFrame(recs)
    lk = set(pd.read_csv(resolve("outputs/region_pilot/kilitli_test.csv")).image)
    ap = pd.read_csv(resolve("outputs/course_aptos_ft/aptos_split.csv"))
    apt = set(ap[ap.split == "test"].image)
    ex = set(pd.read_csv(resolve("outputs/eyepacs_test_extra/kilitli_ek_test.csv")).image)
    for n, s in [("region_pilot", lk), ("aptos_test", apt), ("eyepacs_ek", ex)]:
        assert s <= set(ref.image), f"kapalı test {n}: kayıtlı hash eksik"
    lm = label_map()

    def tag(i):
        if i in lk:
            return "KAPALI_region_pilot_1662"
        if i in apt:
            return "KAPALI_aptos_test_940"
        if i in ex:
            return "KAPALI_eyepacs_ek_1000"
        if i.startswith("idrid"):
            return "idrid"
        return "aptos" if i in lm and len(i) == 12 and "_" not in i else "eyepacs"
    ref["split"] = ref.image.map(tag)
    ref["label"] = [int(lm[i]) if i in lm else -1 for i in ref.image]
    ref["patient_id"] = -1
    ref["path"] = "kayitli_hash"  # dosya açılmaz
    return ref, np.stack(sigs).astype(np.float16)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/course_res384.yaml")["data"]["dedup"]
    PS, PC, NT, TK = int(cfg["phash_strict"]), int(cfg["phash_candidate"]), float(cfg["ncc_threshold"]), int(cfg["top_k"])
    # 1) çıkarma
    ddr = extract()
    # 2) okunabilirlik + kalite
    q = pd.DataFrame([{**check_image(Path(p)), "image": i} for i, p in zip(ddr.image, ddr.path)])
    ddr = ddr.merge(q, on="image", validate="1:1")
    ddr.drop(columns=["path"]).to_csv(OUT / "ddr_g13_kalite.csv", index=False)
    good = ddr[ddr.ok.astype(bool)].reset_index(drop=True)
    # 3) kaynaklar arası: kayıtlı hash'lerle (başvuru önbelleği tarama klasörüne yazılır → hash_table dosya açmaz)
    sd = OUT / "kopya_tarama"
    sd.mkdir(exist_ok=True)
    ref, rsig = reference()
    ref[["image", "md5", "phash"]].to_csv(sd / "eyepacs_hashes.csv", index=False)
    np.save(sd / "eyepacs_hashes_sig.npy", rsig)
    ref[["image", "split", "label", "kaynak_onbellek"]].to_csv(sd / "baslangic_kaydi_ozet.csv", index=False)
    dedup._contact_sheet = lambda *a, **k: None  # fundus görseli üretme
    _, rep = dedup.scan_cross_dataset(ref[["image", "path", "label", "split", "patient_id"]], good[["image", "label", "path"]], sd,
                                      phash_strict=PS, phash_candidate=PC, ncc_threshold=NT, top_k=TK, workers=8, internal_check=False)
    rm = pd.read_csv(sd / "aptos_removed.csv")
    rm = rm.drop(columns=["aptos_path", "eyepacs_path"]).rename(columns={"aptos_image": "ddr_image", "aptos_label": "ddr_label",
                                                                         "eyepacs_image": "eslesen", "eyepacs_split": "eslesen_kume",
                                                                         "eyepacs_label": "eslesen_etiket"})
    rm.to_csv(sd / "aptos_removed.csv", index=False)
    rm.to_csv(OUT / "kaynaklar_arasi_eslesme.csv", index=False)
    # 4) DDR kendi içinde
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
            links.append({"a": good.image[i], "b": good.image[j], "neden": "+".join(r), "hamming": h, "ncc_highpass": round(n, 4),
                          "etiket_a": int(good.label[i]), "etiket_b": int(good.label[j])})
    pd.DataFrame(links, columns=["a", "b", "neden", "hamming", "ncc_highpass", "etiket_a", "etiket_b"]).to_csv(OUT / "ddr_ic_kopya_baglantilari.csv", index=False)
    good["kume"] = [find(i) for i in range(len(good))]
    # 5) görüntü başına nedenler
    why = collections.defaultdict(set)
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
        g = g.sort_values("image")
        ims = g.image.tolist()
        rs = set()
        for (a, b), l in lk.items():
            if a in ims and b in ims:
                rs |= set(l["neden"].replace("+phash", "|phash").split("|"))
        tags = set()
        if "exact_md5" in rs:
            tags.add("tam_md5")
        if rs == {f"phash<={PS}"}:
            tags.add("yalniz_phash")
        if f"phash<={PC}+ncc>={NT}" in rs and "exact_md5" not in rs:
            tags.add("phash_ncc")
        if g.label.nunique() > 1:
            drop = ims
            tags.add("etiket_celiskisi")
        else:
            keep = next((i for i in ims if i not in cross), None)
            drop = [i for i in ims if i != keep]
        for i in drop:
            why[i] |= tags | {"ddr_ici"}
    ddr["nedenler"] = [";".join(sorted(why[i])) for i in ddr.image]
    ddr["kalite_elendi"] = ~ddr.ok.astype(bool)
    ddr["kopya_celiski_elendi"] = [bool(why[i]) and "kalite" not in why[i] for i in ddr.image]
    ddr["egitime_uygun"] = [not why[i] for i in ddr.image]
    ddr.drop(columns=["path"]).to_csv(OUT / "ddr_g13_karar.csv", index=False)
    ddr[ddr.egitime_uygun][["image", "ddr_ad", "arsiv_yolu", "label", "path"]].to_csv(OUT / "ddr_g13_egitim_listesi.csv", index=False)

    def cnt(mask):
        return {g: int((mask & (ddr.label == g)).sum()) for g in GRADES}
    has = lambda t: ddr.nedenler.str.split(";").apply(lambda s: t in s)  # noqa: E731
    base = {1: 1616, 3: 628}
    net = cnt(ddr.egitime_uygun)
    summary = {
        "ham": cnt(ddr.label > 0), "kalite_elenen": cnt(ddr.kalite_elendi), "kopya_veya_celiski_elenen": cnt(ddr.kopya_celiski_elendi),
        "net": net, "eyepacs_egitim_havuzu": base, "eyepacs_artı_ddr": {g: base[g] + net[g] for g in GRADES},
        "ayri_sayimlar_ust_uste_binebilir": {t: cnt(has(t)) for t in ("tam_md5", "yalniz_phash", "phash_ncc", "etiket_celiskisi",
                                                                     "kaynaklar_arasi", "ddr_ici", "kapali_test_eslesmesi")},
        "kalite_nedenleri": ddr.loc[ddr.kalite_elendi, "reason"].value_counts().to_dict(),
        "okunamayan": int((ddr.reason == "açılamadı").sum()),
        "kaynaklar_arasi_eslesen_kume": rm.eslesen_kume.value_counts().to_dict(),
        "baslangic_kaydi": {"goruntu": int(len(ref)), "kume": ref.split.value_counts().to_dict(),
                            "not": "kapalı testler yalnız kayıtlı hash; IDRiD Test diskten hash'lendi; IDRiD evre etiketi yok (-1) → çelişki değerlendirilmez"},
        "tarama_raporu": {k: rep[k] for k in ("rule", "n_aptos_before", "n_removed", "removed_by_reason", "nearest_hamming_histogram_0_32",
                                               "max_ncc_quantiles", "warnings")},
        "esikler": {"phash_strict": PS, "phash_candidate": PC, "ncc": NT, "top_k": TK},
        "cikarma_klasoru": str(DST), "hasta_kimligi": "DDR'de yok; yalnız görüntü sayısı",
        "boyut_dagilimi": ddr.assign(b=ddr.width.astype(str) + "x" + ddr.height.astype(str)).b.value_counts().head(10).to_dict(),
    }
    save_json(json.loads(json.dumps(summary, default=int)), OUT / "ozet.json")
    print(json.dumps(json.loads(json.dumps(summary, default=int)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
