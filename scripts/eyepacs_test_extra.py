"""Dengeli EyePACS ek testi (2015 test bölümü): seçim → parça parça çıkarma → kontrol → kilit → tek değerlendirme.

Silme yetkisi YALNIZCA bu işlem için yeni indirilen C:/dr_data/raw/eyepacs_test_archive/test.zip.00N parçalarını kapsar.
Eğitim arşivlerine, proje dosyalarına ve daha önce çıkarılmış görüntülere dokunulmaz. Yeni eğitim yok.

  fix       : evre 4, 3, 1, 2, 0 için 200 asıl + 100 yedek hasta sırası (tahminden önce sabitlenir)
  index     : .007 indirilir, ZIP dizini okunur ve doğrulanır (beklenmeyen durumda durur)
  fetch     : parçalar sırayla: indir → seçilenleri çıkar (CRC + boyut) → taşan baytları kaydet → parçayı sil
  check     : kalite + kopya (açılmış verilere ve test içine) → evre başına ilk 200 → LOCK.json
  evaluate  : FROZEN.json → referans + 0,1290 eşikli kural → metrikler (tek açılış)
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eyepacs_test_partwise import LABELS, PartMissing  # noqa: E402

OUT = resolve("outputs/eyepacs_test_extra")
ARCH = Path("C:/dr_data/raw/eyepacs_test_archive")
FRAG = ARCH / "frag"
IMG = Path("C:/dr_data/raw/eyepacs_test_selected")
CACHE = Path("C:/dr_data/processed/eyepacs_test_extra")
LABEL_SHA = "a6af3d66804e81887da89b9261bcfb7da4f5bacedb070f1b5db83fa879ab60c9"
COMP = "diabetic-retinopathy-detection"
NAMES = [f"test.zip.{i:03d}" for i in range(1, 8)]
SEED, N_MAIN, N_BACKUP, N_FINAL = 2038, 200, 100, 200
GRADE_ORDER = (4, 3, 1, 2, 0)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "islem_gunlugu.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def part_sizes():
    return json.load(open(resolve("outputs/eyepacs_test_partwise/test_part_sizes.json"), encoding="utf-8"))


# ---------------------------------------------------------------- 1. seçim sırası
def cmd_fix(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "SECIM_SIRASI.csv").exists(), "seçim sırası zaten sabit"
    assert sha256_file(LABELS) == LABEL_SHA
    t = pd.read_csv(LABELS)
    t["patient_id"] = t.image.str.split("_").str[0].astype(int)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(np.sort(t.patient_id.unique()))
    rank = {p: i for i, p in enumerate(order)}
    used, rows = set(), []
    for g in GRADE_ORDER:
        c = t[t.level == g].copy()
        c["sira"] = c.patient_id.map(rank)
        c["cekilis"] = rng.random(len(c))
        c = c.sort_values(["sira", "cekilis"]).drop_duplicates("patient_id")
        c = c[~c.patient_id.isin(used)].head(N_MAIN + N_BACKUP)
        used |= set(c.patient_id)
        for j, r in enumerate(c.itertuples(index=False)):
            rows.append({"image": r.image, "patient_id": r.patient_id, "evre": g, "liste": "asil" if j < N_MAIN else "yedek",
                         "sira": j + 1})
    d = pd.DataFrame(rows)
    assert d.patient_id.is_unique and d.image.is_unique
    # taslakla (evre 4, 3, 1) aynı mı?
    tas = pd.read_csv(resolve("outputs/eyepacs_test_partwise/TASLAK_secim.csv"))
    same = d[d.evre.isin([4, 3, 1])][["image", "evre", "liste", "sira"]].reset_index(drop=True).equals(
        tas[["image", "evre", "liste", "sira"]].reset_index(drop=True))
    d.to_csv(OUT / "SECIM_SIRASI.csv", index=False)
    s = {"sabitlendi": time.strftime("%Y-%m-%d %H:%M:%S"), "durum": "görüntü indirilmeden ve tahmin alınmadan önce",
         "tohum": SEED, "evre_sirasi": list(GRADE_ORDER),
         "kural": "hasta bazında; her hastadan tek görüntü; hasta yalnız bir evre listesinde; evreler en seyrekten başlayarak; "
                  "hasta sırası tohumlu permütasyon; aynı evrede iki göz → tohumlu kura; evre başına 200 asıl + 100 yedek; "
                  "kontrollerden sonra her evrede sıra numarasına göre (asıl, sonra yedek) ilk 200 geçen görüntü",
         "taslakla_evre_4_3_1_ayni": bool(same), "etiket_sha256": LABEL_SHA,
         "sayim": d.groupby(["evre", "liste"]).size().unstack().to_dict(), "sha256": sha256_file(OUT / "SECIM_SIRASI.csv")}
    save_json(s, OUT / "SECIM_SIRASI.json")
    print(json.dumps(s, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- indirme
class StructureError(RuntimeError):
    """Beklenmeyen arşiv yapısı: yeniden deneme yok, dur ve bildir."""


def unwrap(wrap, name, exp):
    """Kaggle sarmalından ham parçayı çıkarır. Sarmal tek girdi içermeli: adı `name`, açılmış boyutu `exp`.
    zipfile akış okumasında CRC-32'yi denetler. Yazma .part dosyasına, sonra atomik yeniden adlandırma.
    Sarmal (yeni indirilen test.zip parçası) yalnızca ham parça doğrulandıktan sonra silinir."""
    assert wrap.parent == ARCH and wrap.name == name + ".zip" and name.startswith("test.zip.")
    with zipfile.ZipFile(wrap) as z:
        inf = [i for i in z.infolist() if not i.is_dir()]
        if len(inf) != 1 or inf[0].filename != name or inf[0].file_size != exp:
            raise StructureError(f"sarmal yapısı beklenmedik: {[(i.filename, i.file_size) for i in inf]}")
        free = shutil.disk_usage(ARCH).free
        if free < exp + (2 << 30):
            raise StructureError(f"açma için disk yetersiz: {free / 1e9:.1f} GB boş")
        tmp = ARCH / (name + ".part")
        with z.open(inf[0]) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 24)  # sonuna kadar okununca CRC denetlenir (hatalıysa BadZipFile)
    if tmp.stat().st_size != exp:
        raise RuntimeError(f"açılan boyut farklı: {tmp.stat().st_size} ≠ {exp}")
    os.replace(tmp, ARCH / name)
    log(f"{name} sarmaldan açıldı (CRC ve boyut doğru); sarmal siliniyor")
    wrap.unlink()
    for p in ARCH.glob(name + ".zip.kaggle-partial"):
        p.unlink()


def download(name):
    from kaggle.api.kaggle_api_extended import KaggleApi
    exp = part_sizes()[name]
    dst = ARCH / name
    if dst.exists() and dst.stat().st_size == exp:
        return dst
    api = KaggleApi()
    api.authenticate()
    for k in range(1, 7):
        try:
            log(f"{name} indiriliyor (deneme {k}/6)")
            t0 = time.time()
            # Kaggle her parçayı tek girdili bir ZIP sarmalı olarak veriyor (name + ".zip").
            # force=False: yarım kalan indirme (.kaggle-partial) sürdürülür; tamamlanmışsa yeniden indirilmez.
            api.competition_download_file(COMP, name, path=str(ARCH), force=False, quiet=True)
            got = ARCH / name
            wrap = ARCH / (name + ".zip")
            if not got.exists() and wrap.exists():
                unwrap(wrap, name, exp)
            sz = got.stat().st_size if got.exists() else -1
            if sz != exp:
                raise RuntimeError(f"boyut farklı: {sz} ≠ {exp}")
            log(f"{name} indirildi: {sz / 1e9:.2f} GB, {(time.time() - t0) / 60:.1f} dk")
            return got
        except StructureError as e:
            log(f"DUR: {name}: {e}")
            raise
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            log(f"{name} indirme hatası: {msg[:200]}")
            if isinstance(e, zipfile.BadZipFile):  # bozuk sarmal: baştan indir
                for p in (ARCH / (name + ".zip"), ARCH / (name + ".part")):
                    if p.exists():
                        p.unlink()
            if "429" in msg or "Too Many" in msg:
                time.sleep(600)
            else:
                time.sleep(60)
    raise RuntimeError(f"{name} indirilemedi")


# ---------------------------------------------------------------- sanal arşiv (tam parça + parça kesitleri)
class Source(io.RawIOBase):
    def __init__(self, sizes):
        self.sizes = sizes
        self.starts = np.cumsum([0] + sizes[:-1]).tolist()
        self.total = int(sum(sizes))
        self.full, self.frags, self.pos = {}, [], 0  # frags: (global_start, length, path)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.total + off
        return self.pos

    def part_of(self, off):
        return max(i for i, s in enumerate(self.starts) if off >= s)

    def readinto(self, b):
        n = min(len(b), self.total - self.pos)
        done = 0
        while done < n:
            p = self.part_of(self.pos)
            if p in self.full:
                k = min(n - done, self.starts[p] + self.sizes[p] - self.pos)
                with open(self.full[p], "rb") as f:
                    f.seek(self.pos - self.starts[p])
                    c = f.read(k)
            else:
                fr = [x for x in self.frags if x[0] <= self.pos < x[0] + x[1]]
                if not fr:
                    raise PartMissing(f"konum {self.pos} (parça {p + 1}) erişilebilir değil")
                gs, ln, path = fr[0]
                k = min(n - done, gs + ln - self.pos)
                with open(path, "rb") as f:
                    f.seek(self.pos - gs)
                    c = f.read(k)
            b[done:done + len(c)] = c
            done += len(c)
            self.pos += len(c)
        return done

    def read_range(self, s, n):
        self.seek(s)
        buf = bytearray(n)
        assert self.readinto(memoryview(buf)) == n
        return bytes(buf)


def extract_entry(src, e):
    """Yerel başlığı ayrıştırır, veriyi çözer; boyut ve CRC-32'yi dizindeki değerlerle karşılaştırır."""
    h = src.read_range(e["header_offset"], 30)
    sig, _, flag, method, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", h)
    assert sig == 0x04034B50, "yerel başlık imzası yanlış"
    assert method == e["compress_type"]
    raw = src.read_range(e["header_offset"] + 30 + nlen + xlen, e["compress_size"])
    data = zlib.decompressobj(-15).decompress(raw) if method == 8 else raw
    assert method in (0, 8)
    ok = len(data) == e["file_size"] and (zlib.crc32(data) & 0xFFFFFFFF) == e["CRC"]
    return data, ok


# ---------------------------------------------------------------- 2. dizin
def cmd_index(a):
    sel = pd.read_csv(OUT / "SECIM_SIRASI.csv")
    ARCH.mkdir(parents=True, exist_ok=True)
    sizes_d = part_sizes()
    sizes = [sizes_d[n] for n in NAMES]
    p7 = download(NAMES[-1])
    src = Source(sizes)
    src.full = {6: p7}
    z = zipfile.ZipFile(io.BufferedReader(src, buffer_size=1 << 16))
    infos = sorted([i for i in z.infolist() if not i.is_dir()], key=lambda i: i.header_offset)
    starts = [i.header_offset for i in infos]
    ends = starts[1:] + [z.start_dir]
    idx = pd.DataFrame([{"name": i.filename, "image": Path(i.filename).stem, "header_offset": i.header_offset,
                         "span_end": e, "compress_size": i.compress_size, "file_size": i.file_size, "CRC": i.CRC,
                         "compress_type": i.compress_type} for i, e in zip(infos, ends)])
    lab = pd.read_csv(LABELS)
    problems = []
    if len(idx) != len(lab):
        problems.append(f"girdi sayısı {len(idx)} ≠ etiket {len(lab)}")
    if set(idx.image) != set(lab.image):
        problems.append(f"ad kümesi farklı: dizinde olup etikette olmayan {len(set(idx.image) - set(lab.image))}, "
                        f"etikette olup dizinde olmayan {len(set(lab.image) - set(idx.image))}")
    if not idx.name.str.lower().str.endswith(".jpeg").all():
        problems.append("jpeg olmayan girdi var")
    if not set(idx.compress_type) <= {0, 8}:
        problems.append(f"beklenmeyen sıkıştırma: {set(idx.compress_type)}")
    if idx.image.duplicated().any():
        problems.append("yinelenen ad")
    miss_sel = sorted(set(sel.image) - set(idx.image))
    rep = {"girdi": len(idx), "etiket": len(lab), "dizin_okunurken_erisilen": "yalnız .007", "zip_dizini_baslangic": z.start_dir,
           "toplam_bayt": src.total, "sorunlar": problems, "secimde_olup_dizinde_olmayan": len(miss_sel),
           "klasor_onekleri": sorted(set(idx.name.str.rsplit("/", n=1).str[0]))[:5]}
    idx.to_csv(OUT / "test_index.csv", index=False)
    save_json(rep, OUT / "index_report.json")
    log(f"dizin: {json.dumps(rep, ensure_ascii=False)}")
    if problems or miss_sel:
        log("DUR: yapı ya da etiket eşleşmesi beklenenden farklı")
        sys.exit(2)
    # plan: seçili (asıl + yedek) girdilerin parça kapsamı
    m = sel.merge(idx, on="image")
    m["parcalar"] = [sorted({src.part_of(s), src.part_of(e - 1)} | {p for p in range(7) if s < src.starts[p] < e})
                     for s, e in zip(m.header_offset, m.span_end)]
    m["parcalar"] = m.parcalar.apply(lambda l: "+".join(str(p + 1) for p in l))
    m.to_csv(OUT / "plan.csv", index=False)
    log(f"plan: {len(m)} dosya; parça dağılımı {m.parcalar.value_counts().to_dict()}")


# ---------------------------------------------------------------- 3. parça parça
def state():
    f = OUT / "state.json"
    return json.load(open(f, encoding="utf-8")) if f.exists() else {"extracted": {}, "frags": [], "deleted": []}


def save_state(s):
    tmp = OUT / "state.json.tmp"
    json.dump(s, open(tmp, "w", encoding="utf-8"), indent=1)
    os.replace(tmp, OUT / "state.json")


def safe_delete(p_idx):
    name = NAMES[p_idx]
    path = ARCH / name
    assert path.parent == ARCH and path.name == name and name.startswith("test.zip.")
    assert path.stat().st_size == part_sizes()[name]
    path.unlink()
    log(f"{name} silindi")


def cmd_fetch(a):
    plan = pd.read_csv(OUT / "plan.csv", dtype={"parcalar": str})
    sizes = [part_sizes()[n] for n in NAMES]
    IMG.mkdir(parents=True, exist_ok=True)
    FRAG.mkdir(parents=True, exist_ok=True)
    st = state()
    for p in [6, 0, 1, 2, 3, 4, 5]:
        if NAMES[p] in st["deleted"]:
            continue
        involved = plan[plan.parcalar.str.split("+").apply(lambda l: str(p + 1) in l)]
        pend = involved[~involved.image.isin(st["extracted"])]
        if len(pend) == 0 and not (ARCH / NAMES[p]).exists():
            st["deleted"].append(NAMES[p])
            save_state(st)
            log(f"{NAMES[p]} gerekli değil (seçili dosya yok) — indirilmedi")
            continue
        path = download(NAMES[p])
        src = Source(sizes)
        src.full = {p: path}
        src.frags = [(f["gstart"], f["len"], f["path"]) for f in st["frags"]]
        # bu parçayla tamamlanabilen girdiler
        for r in pend.itertuples(index=False):
            e = r._asdict()
            try:
                data, ok = extract_entry(src, e)
            except PartMissing:
                continue
            if not ok:
                data, ok = extract_entry(src, e)  # bir kez yeniden
            if not ok:
                log(f"HATA: {r.image} CRC/boyut tutmadı; çıkarılmadı")
                continue
            dst = IMG / f"{r.image}.jpeg"
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            st["extracted"][r.image] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data), "crc_ok": True}
        save_state(st)
        # bu parçada kalan, henüz çıkarılamayan girdiler için gerekli baytları kaydet
        still = involved[~involved.image.isin(st["extracted"])]
        for r in still.itertuples(index=False):
            gs = max(r.header_offset, src.starts[p])
            ge = min(r.span_end, src.starts[p] + sizes[p])
            fp = FRAG / f"{r.image}_p{p + 1}.bin"
            b = src.read_range(gs, ge - gs)
            fp.write_bytes(b)
            h = hashlib.sha256(b).hexdigest()
            assert sha256_file(fp) == h  # diske yazılanı yeniden oku
            st["frags"].append({"image": r.image, "part": p + 1, "gstart": gs, "len": ge - gs, "path": str(fp), "sha256": h})
            log(f"taşan bayt kaydedildi: {r.image} parça {p + 1}, {ge - gs} bayt")
        save_state(st)
        done = involved.image.isin(st["extracted"]).sum()
        fr = {f["image"] for f in st["frags"] if f["part"] == p + 1}
        assert all(i in st["extracted"] or i in fr for i in involved.image)
        # silmeden önce: çıkarılanları diskten yeniden doğrula (boyut + SHA)
        for i in involved.image[involved.image.isin(st["extracted"])]:
            f = IMG / f"{i}.jpeg"
            assert f.stat().st_size == st["extracted"][i]["size"] and sha256_file(f) == st["extracted"][i]["sha256"]
        log(f"{NAMES[p]}: {done}/{len(involved)} seçili dosya çıkarıldı, {len(fr)} dosya için taşan bayt kayıtlı")
        safe_delete(p)
        st["deleted"].append(NAMES[p])
        save_state(st)
    miss = sorted(set(plan.image) - set(st["extracted"]))
    log(f"FETCH BİTTİ: çıkarılan {len(st['extracted'])}/{len(plan)}; eksik {len(miss)}")


# ---------------------------------------------------------------- 4. kontrol ve kilit
def cmd_check(a):
    from multiprocessing import Pool

    from drgrade.dedup import ncc, pairs_within, phash_from_signature, read_gray, scan_cross_dataset, signature
    from extract_pilot_images import check_image
    assert not (OUT / "LOCK.json").exists()
    sel = pd.read_csv(OUT / "SECIM_SIRASI.csv")
    st = state()
    sel = sel[sel.image.isin(st["extracted"])].reset_index(drop=True)
    sel["path"] = [str(IMG / f"{i}.jpeg") for i in sel.image]
    with Pool(8) as pool:
        q = pool.map(check_image, [Path(p) for p in sel.path], chunksize=16)
    q = pd.DataFrame([{**r, "image": i} for r, i in zip(q, sel.image)])
    q.to_csv(OUT / "kalite.csv", index=False)
    bad_q = set(q.loc[~q.ok.astype(bool), "image"])
    d = load_config("configs/course_res384.yaml")["data"]["dedup"]
    kw = dict(phash_strict=int(d["phash_strict"]), phash_candidate=int(d["phash_candidate"]), ncc_threshold=float(d["ncc_threshold"]),
              top_k=int(d["top_k"]), workers=8, internal_check=False)
    ey = pd.read_csv("C:/dr_data/raw/eyepacs/trainLabels.csv").set_index("image").level
    refs = []
    for dname, tag in ((Path("C:/dr_data/raw/eyepacs/train"), "eyepacs_disk"), (Path("C:/dr_data/raw/eyepacs/train_new"), "eyepacs_yeni")):
        ids = sorted(f[:-5] for f in os.listdir(dname) if f.endswith(".jpeg"))
        refs.append(pd.DataFrame({"image": ids, "path": [str(dname / f"{i}.jpeg") for i in ids], "label": ey.loc[ids].to_numpy(),
                                  "split": tag, "patient_id": [int(i.split("_")[0]) for i in ids]}))
    ap = pd.read_csv("C:/dr_data/raw/aptos/train.csv")
    refs.append(pd.DataFrame({"image": ap.id_code, "path": [f"C:/dr_data/raw/aptos/train_images/{i}.png" for i in ap.id_code],
                              "label": ap.diagnosis, "split": "aptos", "patient_id": -1}))
    ref = pd.concat(refs, ignore_index=True)
    cand = sel[~sel.image.isin(bad_q)].reset_index(drop=True)
    cand_df = cand.rename(columns={"evre": "label"})[["image", "label", "path"]]
    scan_cross_dataset(ref[["image", "path", "label", "split", "patient_id"]], cand_df, OUT / "kopya_acilmis", **kw)
    r1 = pd.read_csv(OUT / "kopya_acilmis/aptos_removed.csv")
    bad_x = set(r1.aptos_image)
    rest = cand[~cand.image.isin(bad_x)].reset_index(drop=True)
    sig = [signature(read_gray(p)) for p in rest.path]
    ph = np.array([phash_from_signature(s) for s in sig], dtype=np.uint64)
    links = []
    for i, j, h in pairs_within(ph, int(d["phash_candidate"])):
        n = ncc(sig[i], sig[j])
        if h <= int(d["phash_strict"]) or n >= float(d["ncc_threshold"]):
            links.append({"a": rest.image[i], "b": rest.image[j], "hamming": int(h), "ncc_highpass": round(float(n), 4)})
    lk = pd.DataFrame(links, columns=["a", "b", "hamming", "ncc_highpass"])
    lk.to_csv(OUT / "test_ici_kopya.csv", index=False)
    bad_i = set(lk.a) | set(lk.b)  # farklı hastalar (her hasta tek görüntü) → ikisi de dışlanır
    removed = ([{"image": i, "neden": "kalite: " + q.set_index("image").reason[i]} for i in sorted(bad_q)]
               + [{"image": r.aptos_image, "neden": f"açılmış veriyle kopya ({r.reason}; {r.eyepacs_split}); NCC {r.ncc_highpass}"}
                  for r in r1.itertuples()]
               + [{"image": i, "neden": "test içinde başka hastayla kopya"} for i in sorted(bad_i)])
    pd.DataFrame(removed, columns=["image", "neden"]).to_csv(OUT / "elenen.csv", index=False)
    ok = sel[~sel.image.isin(bad_q | bad_x | bad_i)].copy()
    ok["liste_sira"] = np.where(ok.liste == "asil", 0, 1)
    final = ok.sort_values(["evre", "liste_sira", "sira"]).groupby("evre").head(N_FINAL)
    cnt = final.evre.value_counts().sort_index().to_dict()
    log(f"kontrol: kalite {len(bad_q)}, açılmışla kopya {len(bad_x)}, test içi {len(bad_i)}; son sayılar {cnt}")
    if any(cnt.get(g, 0) < N_FINAL for g in range(5)):
        log("DUR: bir evrede 200'e ulaşılamadı; yedek yetersiz")
        sys.exit(3)
    assert final.patient_id.is_unique
    final = final.sort_values(["evre", "image"])[["image", "patient_id", "evre", "liste", "sira"]]
    final.to_csv(OUT / "kilitli_ek_test.csv", index=False)
    lock = {"kilitlendi": time.strftime("%Y-%m-%d %H:%M:%S"), "durum": "tahmin alınmadan önce",
            "liste_sha256": sha256_file(OUT / "kilitli_ek_test.csv"), "secim_sirasi_sha256": sha256_file(OUT / "SECIM_SIRASI.csv"),
            "evre_basina": cnt, "hasta_tekil": True, "elenen": {"kalite": len(bad_q), "acilmis_kopya": len(bad_x), "test_ici": len(bad_i)},
            "kullanilan_yedek": final[final.liste == "yedek"].evre.value_counts().sort_index().to_dict(),
            "goruntu_sha256": {i: st["extracted"][i]["sha256"] for i in final.image}}
    save_json(lock, OUT / "LOCK.json")
    log(f"LİSTE KİLİTLENDİ: {lock['liste_sha256']}")


# ---------------------------------------------------------------- 5. tek değerlendirme
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def cmd_evaluate(a):
    import torch
    from sklearn.metrics import cohen_kappa_score

    import course_mix as M
    import course_res384 as R
    import course_rfg as C
    import course_res512 as X
    from course_res384_threshold import five_class
    from drgrade.evaluate import _predict_df
    lock = json.load(open(OUT / "LOCK.json", encoding="utf-8"))
    lst = pd.read_csv(OUT / "kilitli_ek_test.csv")
    assert sha256_file(OUT / "kilitli_ek_test.csv") == lock["liste_sha256"]
    # tek açılış: tahmin ya da sonuç dosyası varsa yeniden çalıştırılmaz (FROZEN.json, tahminden önceki
    # teknik bir hatadan sonra aynı içerikle yeniden kullanılabilir)
    assert not (OUT / "tahminler_YEREL.csv").exists() and not (OUT / "sonuc.json").exists(), "tek açılış"
    for i in lst.image:
        assert sha256_file(IMG / f"{i}.jpeg") == lock["goruntu_sha256"][i]
    ft = json.load(open(resolve("outputs/course_aptos_ft/FROZEN.json"), encoding="utf-8"))
    thr = ft["conditions"]["3_ince_ayarli_APTOS_dogrulama_esigi"]["threshold"]
    assert sha256_file(M.REF_CKPT) == M.REF_SHA == ft["checkpoints_sha256"]["ince_ayarli"]
    fz = {"model": str(M.REF_CKPT.relative_to(resolve("."))), "sha256": M.REF_SHA,
          "kural": ft["threshold_rule"], "esik": thr, "esik_kaynagi": "outputs/course_aptos_ft/FROZEN.json (2026-12-06)",
          "on_isleme": ft["preprocessing"], "liste_sha256": lock["liste_sha256"], "not": "tek açılış; sonuca göre değişiklik yok"}
    if (OUT / "FROZEN.json").exists():
        old = json.load(open(OUT / "FROZEN.json", encoding="utf-8"))
        assert {k: old.get(k) for k in fz} == json.loads(json.dumps(fz)), "FROZEN.json içeriği değişmiş"
    else:
        save_json({"dondu": time.strftime("%Y-%m-%d %H:%M:%S"), **fz}, OUT / "FROZEN.json")
    df = lst.assign(path=[str(IMG / f"{i}.jpeg") for i in lst.image], label=lst.evre)
    R.CACHE, R.RES = CACHE, [392]
    R.cache_both(df[["image", "path"]])
    df["cached_path"] = [str(CACHE / "392" / f"{i}.png") for i in df.image]
    C.patch_norm()
    dev = torch.device("cuda")
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(M.REF_CKPT, map_location="cpu", weights_only=False)["model"], strict=True)
    o = _predict_df(m.to(dev).eval(), df[["image", "label", "cached_path", "patient_id"]], "softmax", X.cfg_for(392, 42, 4), dev, True)
    o = o.set_index("image").loc[df.image].reset_index()
    p = np.asarray(five_class(o, thr))
    y = o.y_true.to_numpy()
    o.assign(pred_esikli=p).to_csv(OUT / "tahminler_YEREL.csv", index=False)
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, p), 1)
    per = []
    for g in range(5):
        tp, n, pp = int(cm[g, g]), int(cm[g].sum()), int(cm[:, g].sum())
        per.append({"evre": g, "dogru": tp, "toplam": n, "recall": tp / n, "recall_GA": wilson(tp, n),
                    "tahmin": pp, "precision": tp / pp if pp else float("nan"), "precision_GA": wilson(tp, pp)})
    rng = np.random.default_rng(2026)
    qb = []
    for _ in range(2000):
        ix = rng.integers(0, len(y), len(y))
        qb.append(cohen_kappa_score(y[ix], p[ix], weights="quadratic"))
    res = {"kume": "dengeli EyePACS ek testi (2015 test bölümü; evre başına 200 farklı hasta, hasta başına tek görüntü)",
           "n": len(y), "dogruluk": float((y == p).mean()), "QWK": float(cohen_kappa_score(y, p, weights="quadratic")),
           "QWK_GA": [float(np.percentile(qb, 2.5)), float(np.percentile(qb, 97.5))],
           "cohen_kappa": float(cohen_kappa_score(y, p)), "evre": per, "karisiklik": cm.tolist(),
           "kural": "0,1290 eşikli (önceden sabit)", "acildi": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(res, OUT / "sonuc.json")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd", choices=["fix", "index", "fetch", "check", "evaluate"])
    a = ap_.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"fix": cmd_fix, "index": cmd_index, "fetch": cmd_fetch, "check": cmd_check, "evaluate": cmd_evaluate}[a.cmd](a)
