"""IDRiD Disease Grading eğitim bölümü evre 3 hazırlığı (yalnız veri; eğitim yok). ddr_prepare_g4.py ile AYNI kurallar.

Alt komutlar:
  extract  : (pyarrow gereken ayrı ortamda, `python -I`) HF aynası eğitim parquet'i → bütün 413 eğitim adının etiket
             manifesti + YALNIZ etiket 3 görüntülerinin JPEG baytları (değiştirilmeden) diske. Test parquet'i indirilmedi.
  prepare  : (proje ortamı) seçim doğrulama → Refined IDRiD (81) tam çiftli karşılaştırma ve rol sınıflaması →
             kalite (check_image) → scan_cross_dataset (proje kayıtlı hash'leri + DDR evre 1/3 + 451 DDR evre 4 + Refined 81)
             → IDRiD içi union-find → 392 önbellek → 6.452 satırlık aday listenin AYRI kopyasına ekleme.
Kaynak: IEEE DataPort oturum istedi (mevcut oturum yok) → HF aynası amin-nejad/idrid-disease-grading, commit sabit.
Aynadaki liste resmî CSV ile karşılaştırılamadı → "resmî listeyle doğrulanmadı" olarak işaretlenir.
Görüntüler, kimlikler ve listeler yalnız yerelde.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

RAW = Path("C:/dr_data/raw/idrid_grading_hf")
PARQ = RAW / "train.parquet"
DST = Path("C:/dr_data/raw/idrid_grading_g3/train")
MANIFEST = Path("C:/dr_data/raw/idrid_grading_g3/egitim_manifesti_413.csv")
HF = {"depo": "amin-nejad/idrid-disease-grading", "commit": "6dc04fe342e1051f1e289a7d902359b4140d50e8",
      "dosya": "data/train-00000-of-00001-d81b05cdbfbe95cd.parquet", "bayt": 158361080,
      "sha256": "80ed3450b393fd8817069d8facfa5e68057a9571f7bd5caa9287c6ba3a536a08",
      "etiket_adlari": {"0": "a_noDR", "1": "b_mildDR", "2": "c_moderateDR", "3": "d_severeDR", "4": "e_proDR"},
      "lisans": "CC BY 4.0 (aynanın kartı; özgün: IEEE DataPort doi 10.21227/H25W98)"}
GRADE = 3


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_extract():
    import pyarrow.parquet as pq
    assert sha256(PARQ) == HF["sha256"]
    t = pq.read_table(PARQ)
    ims, labs = t.column("image").to_pylist(), t.column("label").to_pylist()
    assert len(ims) == 413
    DST.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ad", "label", "bayt", "md5"])
        for d, lab in zip(ims, labs):
            name = Path(d["path"]).name
            assert name == Path(name).name and name.lower().endswith(".jpg")  # yol öğesi yok
            w.writerow([name, int(lab), len(d["bytes"]), hashlib.md5(d["bytes"]).hexdigest()])
            if int(lab) == GRADE:
                (DST / name).write_bytes(d["bytes"])
    print("manifest", MANIFEST, "evre3 dosya", sum(1 for _ in DST.iterdir()))


def cmd_prepare():
    import collections

    import cv2
    import numpy as np
    import pandas as pd

    import _path  # noqa: F401
    from drgrade import dedup
    from drgrade.utils import load_config, resolve, save_json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ddr_prepare as P  # noqa: E402
    import ddr_prepare_g4 as G4  # noqa: E402
    import rfg_kd as K  # noqa: E402
    from extract_pilot_images import check_image  # noqa: E402

    OUT = resolve("outputs/idrid_hazirlik_g3")
    CACHE = Path("C:/dr_data/processed/idrid_g3/392")
    G4OUT = resolve("outputs/ddr_hazirlik_g4")
    REF_IDR = Path("C:/dr_data/raw/refined_idrid_v2")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/course_res384.yaml")["data"]["dedup"]
    PS, PC, NT, TK = int(cfg["phash_strict"]), int(cfg["phash_candidate"]), float(cfg["ncc_threshold"]), int(cfg["top_k"])

    # 1) seçim: DR evre sütunu (parquet 'label'), yalnız eğitim bölümü
    man = pd.read_csv(MANIFEST)
    ham = man.label.value_counts().sort_index().to_dict()
    assert len(man) == 413 and man.ad.is_unique
    sel = man[man.label == GRADE].reset_index(drop=True)
    assert len(sel) == 74, len(sel)
    files = sorted(f.name for f in DST.iterdir())
    assert files == sorted(sel.ad), "diskteki evre 3 dosyaları manifestle eşleşmiyor"
    for r in sel.itertuples():
        assert hashlib.md5((DST / r.ad).read_bytes()).hexdigest() == r.md5
    cand = pd.DataFrame({"image": "idridg_" + sel.ad.str[:-4], "ad": sel.ad, "label": GRADE,
                         "path": [str(DST / a) for a in sel.ad]})

    # 2) Refined IDRiD 81: rol + tam çiftli karşılaştırma (74 × 81, top-k değil)
    used_ma = set(pd.read_csv(resolve("outputs/rfg_ma/idrid_egitim.csv")).image)  # idrid_IDRiD_xx, 53
    rr = []
    for split in ("Train", "Test"):
        for f in sorted((REF_IDR / split / "Images").iterdir()):
            if f.suffix.lower() not in (".jpg", ".png"):
                continue
            if split == "Train":
                rol = "egitimde_gorulmus" if f"idrid_{f.stem}" in used_ma else "refined_train_egitime_alinmamis"
            else:
                rol = "degerlendirmede_kullanilmis"
            rr.append({"image": f"refined_{split.lower()}_{f.stem}", "path": str(f), "rol": rol})
    rr = pd.DataFrame(rr)
    assert len(rr) == 81 and (rr.rol == "egitimde_gorulmus").sum() == 53
    rh = [dedup._hash_one(p) for p in rr.path]
    ch = [dedup._hash_one(p) for p in cand.path]
    rph = np.array([int(h[1], 16) for h in rh], dtype=np.uint64)
    rsg = [h[2] for h in rh]
    pair_rows, idr_rol = [], {}
    for i, h in enumerate(ch):
        cp = int(h[1], 16)
        best = (-2.0, None, None)
        for j in range(len(rr)):
            ham_d = bin(cp ^ int(rph[j])).count("1")
            n = dedup.ncc(h[2], rsg[j])
            md = h[0] == rh[j][0]
            hit = md or ham_d <= PS or (ham_d <= PC and n >= NT)
            if n > best[0]:
                best = (n, j, ham_d)
            if hit:
                pair_rows.append({"aday": cand.image[i], "refined": rr.image[j], "refined_rol": rr.rol[j], "md5_ayni": md,
                                  "hamming": ham_d, "ncc_highpass": round(float(n), 4)})
        idr_rol[cand.image[i]] = {"en_yakin_refined": rr.image[best[1]], "en_yuksek_ncc": round(float(best[0]), 4),
                                  "hamming_en_yakin": best[2]}
    pr = pd.DataFrame(pair_rows, columns=["aday", "refined", "refined_rol", "md5_ayni", "hamming", "ncc_highpass"])
    pr.to_csv(OUT / "refined_idrid_eslesme_YEREL.csv", index=False)
    pd.DataFrame([{"aday": k, **v} for k, v in idr_rol.items()]).to_csv(OUT / "refined_en_yakin_YEREL.csv", index=False)
    oncelik = ["egitimde_gorulmus", "degerlendirmede_kullanilmis", "refined_train_egitime_alinmamis"]
    rol_of = {}
    for a, g in pr.groupby("aday"):
        rol_of[a] = next(r for r in oncelik if r in set(g.refined_rol))
    cand["onceki_idrid_rolu"] = [rol_of.get(i, "ilk_kez") for i in cand.image]

    # 3) önceki eğitim listeleriyle ad karşılaştırması (adlandırma farklı olsa da kayıt için)
    tr6452 = pd.read_csv(G4OUT / "egitim_listesi_kopya_ddr_g4_YEREL.csv")
    assert len(tr6452) == 6452
    tr = K.train_df()
    prev = {"rfg_kd_egitim_6001": set(tr.image), "aday_liste_6452": set(tr6452.image),
            "rfg_ma_idrid_egitim_53": used_ma,
            "ddr_g13_egitim": set(pd.read_csv(resolve("outputs/ddr_hazirlik/ddr_g13_egitim_listesi.csv")).image),
            "rfg_ddr_birlesik": set(pd.read_csv(resolve("outputs/rfg_ddr/egitim_listesi_birlesik.csv")).image)}
    ad_kesisim = {k: int(len(set(cand.image) & v)) for k, v in prev.items()}

    # 4) kalite
    q = pd.DataFrame([{**check_image(Path(p)), "image": i} for i, p in zip(cand.image, cand.path)])
    cand = cand.merge(q, on="image", validate="1:1")
    prior_used = cand.onceki_idrid_rolu != "ilk_kez"
    good = cand[cand.ok.astype(bool) & ~prior_used].reset_index(drop=True)

    # 5) başvuru: proje kayıtlı hash'leri + DDR g1/3 (reference_plus) + 451 DDR g4 + Refined 81 (diskten)
    ref, rsig = G4.reference_plus()
    own = str(OUT)
    assert not any(own in str(x) for x in ref.get("kaynak_onbellek", [])), "kendi önbelleğimiz başvuruya girmiş"
    g4h = pd.read_csv(G4OUT / "kopya_tarama/aptos_hashes.csv", dtype={"md5": str, "phash": str})
    g4s = np.load(G4OUT / "kopya_tarama/aptos_hashes_sig.npy")
    g4k = pd.read_csv(G4OUT / "ddr_g4_karar_YEREL.csv")
    net451 = set(g4k[g4k.egitime_uygun].image)
    assert len(net451) == 451 and net451 <= set(g4h.image)
    m = g4h.image.isin(net451).values
    add1 = g4h[m].assign(split="ddr_g4_eklenen_451", label=4, patient_id=-1, path="kayitli_hash")
    add2 = pd.DataFrame({"image": rr.image, "md5": [h[0] for h in rh], "phash": [h[1] for h in rh],
                         "split": "refined_idrid_" + rr.rol, "label": -1, "patient_id": -1, "path": "kayitli_hash"})
    assert not (set(add1.image) | set(add2.image)) & set(ref.image)
    cols = ["image", "md5", "phash", "split", "label", "patient_id", "path"]
    ref = pd.concat([ref[cols], add1[cols], add2[cols]], ignore_index=True)
    rsig = np.concatenate([rsig, g4s[m].astype(np.float16), np.stack(rsig_r := [s.astype(np.float16) for s in rsg])])
    assert len(ref) == len(rsig) and ref.image.is_unique
    ds = K.dev_sets()
    kapsam = {"egitim_6001": bool(set(tr.image) <= set(ref.image)),
              "aday_liste_6452": bool(set(tr6452.image) <= set(ref.image)),
              "gelistirme_eyepacs_1899": bool(set(ds["eyepacs"].image) <= set(ref.image)),
              "gelistirme_aptos_352": bool(set(ds["aptos"].image) <= set(ref.image))}
    assert all(kapsam.values()), kapsam
    sd = OUT / "kopya_tarama"
    sd.mkdir(exist_ok=True)
    ref[["image", "md5", "phash"]].to_csv(sd / "eyepacs_hashes.csv", index=False)
    np.save(sd / "eyepacs_hashes_sig.npy", rsig)
    dedup._contact_sheet = lambda *a, **k: None
    _, rep = dedup.scan_cross_dataset(ref[["image", "path", "label", "split", "patient_id"]], good[["image", "label", "path"]], sd,
                                      phash_strict=PS, phash_candidate=PC, ncc_threshold=NT, top_k=TK, workers=1, internal_check=False)
    rm = pd.read_csv(sd / "aptos_removed.csv")
    rm = rm.drop(columns=["aptos_path", "eyepacs_path"]).rename(columns={"aptos_image": "aday", "aptos_label": "aday_label",
                                                                         "eyepacs_image": "eslesen", "eyepacs_split": "eslesen_kume",
                                                                         "eyepacs_label": "eslesen_etiket"})
    rm.to_csv(OUT / "kaynaklar_arasi_eslesme_YEREL.csv", index=False)
    qh = pd.read_csv(sd / "aptos_hashes.csv", dtype={"md5": str, "phash": str})
    qs = np.load(sd / "aptos_hashes_sig.npy")
    assert qh.image.tolist() == good.image.tolist()

    # 6) IDRiD içi union-find (74'ün geçenleri arasında)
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
    pd.DataFrame(links, columns=["a", "b", "neden", "hamming", "ncc_highpass"]).to_csv(OUT / "idrid_ic_kopya_baglantilari_YEREL.csv", index=False)
    good["kume"] = [find(i) for i in range(len(good))]

    why = collections.defaultdict(set)
    # IDRiD eğitim 413 içinde bayt-aynı ama farklı etiketli kopya (seçim dışı evrelerle)
    md_lab = man.groupby("md5").label.apply(set).to_dict()
    for r in sel.itertuples():
        if len(md_lab[r.md5]) > 1:
            why["idridg_" + r.ad[:-4]] |= {"idrid_ici", "tam_md5", "etiket_celiskisi"}
    for r in cand[prior_used].itertuples():
        why[r.image].add("onceki_idrid_" + r.onceki_idrid_rolu)
    for r in cand[~cand.ok.astype(bool)].itertuples():
        why[r.image].add("kalite")
    for r in rm.itertuples():
        rs = set(r.reason.replace("+phash", "|phash").split("|"))
        if "exact_md5" in rs:
            why[r.aday].add("tam_md5")
        if rs == {f"phash<={PS}"}:
            why[r.aday].add("yalniz_phash")
        if f"phash<={PC}+ncc>={NT}" in rs and "exact_md5" not in rs:
            why[r.aday].add("phash_ncc")
        if r.eslesen_etiket >= 0 and r.eslesen_etiket != r.aday_label:
            why[r.aday].add("etiket_celiskisi")
        why[r.aday].add("kaynaklar_arasi")
        if str(r.eslesen_kume).startswith("KAPALI"):
            why[r.aday].add("kapali_test_eslesmesi")
    cross = set(rm.aday)
    for k, g in good.groupby("kume"):
        if len(g) == 1:
            continue
        ims = sorted(g.image)
        keep = next((i for i in ims if i not in cross), None)  # hepsi evre 3
        for i in ims:
            if i != keep:
                why[i].add("idrid_ici")
    cand["nedenler"] = [";".join(sorted(why[i])) for i in cand.image]
    cand["egitime_uygun"] = [not why[i] for i in cand.image]
    cand.drop(columns=["path"]).to_csv(OUT / "idrid_g3_karar_YEREL.csv", index=False)
    net = cand[cand.egitime_uygun].reset_index(drop=True)

    # 7) 392 önbellek + 6.452 satırlık aday listenin ayrı kopyası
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
    new = pd.DataFrame({"image": net.image, "label": GRADE, "cached_path": cps, "patient_id": -1, "kaynak": "idrid"})
    kopya = pd.concat([tr6452, new], ignore_index=True)
    assert kopya.image.is_unique and len(kopya) == 6452 + len(net)
    kopya.to_csv(OUT / "egitim_listesi_kopya_ddr_g4_idrid_g3_YEREL.csv", index=False)

    has = lambda t: int(cand.nedenler.str.split(";").apply(lambda s: t in s).sum())  # noqa: E731
    cur = tr6452.groupby("label").size().to_dict()
    nq = int((~cand.ok.astype(bool)).sum())
    n_prior = int(prior_used.sum())
    ndup = int(sum(1 for i in cand.image if why[i] and "kalite" not in why[i] and not any(w.startswith("onceki_idrid") for w in why[i])))
    summary = {
        "kaynak": {**HF, "ieee_dataport": "sayfa 'LOGIN TO ACCESS DATASET FILES'; mevcut oturum yok → ayna kullanıldı",
                   "resmi_liste_karsilastirmasi": "YAPILMADI: resmî CSV'ye erişilemedi → ayna listesi resmî listeyle DOĞRULANMADI",
                   "test_bolumu": "test parquet'i indirilmedi; seçim ve eğitim dışında"},
        "ham_egitim_evre_sayilari": {str(k): int(v) for k, v in ham.items()},
        "evre3": {"mevcut_aday_liste": int(cur[3]), "incelenen_aday": int(len(cand)),
                  "onceki_idrid_kullanimi": {r: int((cand.onceki_idrid_rolu == r).sum()) for r in
                                             ["egitimde_gorulmus", "degerlendirmede_kullanilmis", "refined_train_egitime_alinmamis", "ilk_kez"]},
                  "kalite_elenen": nq, "kopya_elenen": ndup, "onceki_kullanim_elenen": n_prior,
                  "net_yeni": int(len(net)), "guncel_toplam": int(cur[3] + len(net))},
        "evre4_guncel_toplam": int(cur[4]),
        "ayna_413_ici_tam_md5_gruplari": {"grup": int(man.md5.duplicated(keep=False).sum() // 2),
                                         "evre3_iceren_farkli_etiketli": int(sum(1 for r in sel.itertuples() if len(md_lab[r.md5]) > 1))},
        "refined_karsilastirma": {"cift_sayisi": int(len(rr) * len(cand)), "eslesen_cift": int(len(pr)),
                                  "en_yuksek_ncc_dagilimi": pd.Series([v["en_yuksek_ncc"] for v in idr_rol.values()]).describe().round(4).to_dict(),
                                  "ozgun_kimlik_eslemesi": "Refined IDRiD arşivinde özgün Disease Grading kimlik eşlemesi yok; içerik (md5/pHash/NCC) ile karşılaştırıldı",
                                  "roller": rr.rol.value_counts().to_dict()},
        "onceki_listelerle_ad_kesisimi": ad_kesisim, "baslangic_kapsami": kapsam,
        "ayri_sayimlar_ust_uste_binebilir": {t: has(t) for t in ("tam_md5", "yalniz_phash", "phash_ncc", "etiket_celiskisi",
                                                                "kaynaklar_arasi", "idrid_ici", "kapali_test_eslesmesi")},
        "kaynaklar_arasi_eslesen_kume": rm.eslesen_kume.value_counts().to_dict(),
        "kalite_nedenleri": cand.loc[~cand.ok.astype(bool), "reason"].value_counts().to_dict(),
        "baslangic_kaydi": {"goruntu": int(len(ref)), "kume": ref.split.value_counts().to_dict()},
        "tarama_raporu": {k: rep[k] for k in ("rule", "n_aptos_before", "n_removed", "removed_by_reason", "warnings")},
        "esikler": {"phash_strict": PS, "phash_candidate": PC, "ncc": NT, "top_k": TK},
        "kopya_liste": {"satir": int(len(kopya)), "evre_dagilimi": kopya.label.value_counts().sort_index().to_dict()},
        "notlar": ["IDRiD etiketleri: veri makalesinde 'medical experts'; okuyucu sayısı ve uzlaşma yöntemi belirtilmemiş.",
                   "IDRiD Disease Grading'de hasta kimliği yok: yalnız görüntü sayısı.",
                   "Referans model ve mevcut eğitim listeleri değiştirilmedi; eğitim yapılmadı."]}
    save_json(json.loads(json.dumps(summary, default=int)), OUT / "ozet.json")
    print(json.dumps(json.loads(json.dumps(summary, default=int)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"extract": cmd_extract, "prepare": cmd_prepare}[sys.argv[1]]()
