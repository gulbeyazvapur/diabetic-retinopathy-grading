"""EyePACS 2015 test arşivi için parça parça çıkarma: yöntem doğrulaması ve taslak seçim.

İndirme ve silme YAPMAZ. Arşiv parçalarını yalnızca okur.

  selftest : diskteki train.zip.001–005 üzerinde yöntemin sınanması
             - ZIP dizini yalnızca SON parçadan okunur (başka parçaya erişilirse hata)
             - parça sınırını geçen dosyalar bulunur; her biri yalnızca ilgili parçalara izin verilerek çıkarılır
             - CRC-32 (zipfile) ve diskteki daha önce çıkarılmış kopyayla SHA-256 eşleşmesi
  sizes    : Kaggle API'den test parçalarının kesin boyutları (yalnız liste; indirme yok)
  select   : retinopathy_solution.csv'den TASLAK asıl + yedek listeler (kilitlenmez)
"""
import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

OUT = resolve("outputs/eyepacs_test_partwise")
TRAIN_PARTS = [Path(f"C:/dr_data/raw/eyepacs/archive/train.zip.{i:03d}") for i in range(1, 6)]
EXISTING = [Path("C:/dr_data/raw/eyepacs/train"), Path("C:/dr_data/raw/eyepacs/train_new")]
LABELS = Path("C:/dr_data/raw/eyepacs_test_labels/retinopathy_solution.csv")
SEED, N_MAIN, N_BACKUP = 2038, 200, 100


class PartMissing(IOError):
    pass


class PartialMultiPart(io.RawIOBase):
    """Ham bölünmüş ZIP parçalarını tek sanal dosya gibi sunar; yalnızca `available` kümesindeki
    parçalara erişir, diğerlerine dokunulursa PartMissing. Erişilen parçalar `touched` içinde tutulur."""

    def __init__(self, paths, sizes):
        self.paths, self.sizes = list(paths), list(sizes)
        self.starts = np.cumsum([0] + self.sizes[:-1]).tolist()
        self.total = int(sum(self.sizes))
        self.pos, self.available, self.touched = 0, set(range(len(paths))), set()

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
        for i in range(len(self.sizes) - 1, -1, -1):
            if off >= self.starts[i]:
                return i
        return 0

    def readinto(self, b):
        n = min(len(b), self.total - self.pos)
        if n <= 0:
            return 0
        done = 0
        while done < n:
            i = self.part_of(self.pos)
            if i not in self.available:
                raise PartMissing(f"parça {i + 1} erişilebilir değil (konum {self.pos})")
            self.touched.add(i)
            k = min(n - done, self.starts[i] + self.sizes[i] - self.pos)
            with open(self.paths[i], "rb") as f:
                f.seek(self.pos - self.starts[i])
                chunk = f.read(k)
            b[done:done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done


def entry_spans(z, total):
    """Her girdi için [yerel başlık başı, sonraki girdinin başı) aralığı: başlık + veri (+ tanımlayıcı)."""
    infos = sorted([i for i in z.infolist() if not i.is_dir()], key=lambda i: i.header_offset)
    starts = [i.header_offset for i in infos]
    cd_start = z.start_dir
    ends = starts[1:] + [cd_start]
    return [(i, s, e) for i, s, e in zip(infos, starts, ends)]


def parts_for(mp, s, e):
    return sorted({mp.part_of(s), mp.part_of(e - 1)} | {p for p in range(len(mp.sizes)) if s < mp.starts[p] < e})


def cmd_selftest(a):
    OUT.mkdir(parents=True, exist_ok=True)
    sizes = [p.stat().st_size for p in TRAIN_PARTS]
    mp = PartialMultiPart(TRAIN_PARTS, sizes)
    last = len(TRAIN_PARTS) - 1
    mp.available = {last}
    t0 = time.time()
    z = zipfile.ZipFile(io.BufferedReader(mp, buffer_size=1 << 16))
    dir_parts = sorted(mp.touched)
    spans = entry_spans(z, mp.total)
    cross = [(i, s, e) for i, s, e in spans if len(parts_for(mp, s, e)) > 1]
    per_part = pd.Series([parts_for(mp, s, e)[0] + 1 for _, s, e in spans]).value_counts().sort_index().to_dict()
    # sınır geçen bütün girdiler + karşılaştırma için 4 sınır geçmeyen girdi
    normal = [x for x in spans if len(parts_for(mp, x[1], x[2])) == 1][:: max(1, len(spans) // 4)][:4]
    rows = []
    for info, s, e in cross + normal:
        need = set(parts_for(mp, s, e))
        mp.available, mp.touched = need, set()
        data = z.read(info)  # CRC-32 zipfile tarafından denetlenir (hatalıysa BadZipFile)
        name = Path(info.filename).name
        ref = next((d / name for d in EXISTING if (d / name).exists()), None)
        rows.append({"dosya": name, "parcalar": "+".join(str(p + 1) for p in sorted(need)),
                     "erisilen_parcalar": "+".join(str(p + 1) for p in sorted(mp.touched)),
                     "sinir_gecer": len(need) > 1, "boyut": info.file_size, "crc_ok": True,
                     "diskteki_kopya": ref is not None,
                     "sha256_eslesir": None if ref is None else hashlib.sha256(data).hexdigest() == sha256_file(ref)})
        assert mp.touched <= need
    # yanlış parça izni verilirse gerçekten hata veriyor mu?
    info, s, e = cross[0]
    mp.available = {parts_for(mp, s, e)[0]}
    try:
        z.read(info)
        neg = "HATA: eksik parçayla okundu"
    except PartMissing:
        neg = "doğru: ikinci parça yokken okuma reddedildi"
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "selftest_girdiler.csv", index=False)
    rep = {"arsiv": "train.zip.001–005 (diskte; yalnız okundu)", "parca_boyutlari": sizes, "girdi": len(spans),
           "zip_dizini_okunurken_erisilen_parcalar": [p + 1 for p in dir_parts],
           "parca_basina_baslayan_girdi": per_part, "sinir_gecen_girdi": len(cross),
           "sinanan_girdi": len(t), "crc_ok": int(t.crc_ok.sum()),
           "sha256_karsilastirilan": int(t.diskteki_kopya.sum()), "sha256_eslesen": int((t.sha256_eslesir == True).sum()),  # noqa: E712
           "eksik_parca_negatif_sinama": neg, "zip64": bool(any(i.file_size > 0xFFFFFFFF for i in z.infolist())) or mp.total > 0xFFFFFFFF,
           "sure_s": round(time.time() - t0, 1)}
    save_json(rep, OUT / "selftest.json")
    print(t.to_string(index=False))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


def cmd_sizes(a):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    r = api.competition_list_files("diabetic-retinopathy-detection", page_size=200)
    s = {f.name: int(f.total_bytes) for f in r.files if f.name.startswith("test.zip")}
    save_json(s, OUT / "test_part_sizes.json")
    print(json.dumps(s, indent=1), sum(s.values()))


def cmd_select(a):
    """Hasta bazında, evre başına 200 asıl + 100 yedek; her hastadan tek görüntü; listeler arası hasta ayrık.
    Sıra: evre 4, 3, 1 (en seyrekten başlayarak). Hasta sırası tohumlu permütasyon; aynı evrede iki göz varsa
    tohumlu seçim. Eleme olursa aynı evrenin yedek listesinden sıradaki kullanılır. TASLAK — kilitlenmez."""
    t = pd.read_csv(LABELS)
    assert sha256_file(LABELS) == "a6af3d66804e81887da89b9261bcfb7da4f5bacedb070f1b5db83fa879ab60c9"
    t["patient_id"] = t.image.str.split("_").str[0].astype(int)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(np.sort(t.patient_id.unique()))
    rank = {p: i for i, p in enumerate(order)}
    used, rows = set(), []
    for g in (4, 3, 1):
        cand = t[t.level == g].copy()
        cand["sira"] = cand.patient_id.map(rank)
        cand["cekilis"] = rng.random(len(cand))
        cand = cand.sort_values(["sira", "cekilis"]).drop_duplicates("patient_id")
        cand = cand[~cand.patient_id.isin(used)]
        take = cand.head(N_MAIN + N_BACKUP)
        used |= set(take.patient_id)
        for j, r in enumerate(take.itertuples(index=False)):
            rows.append({"image": r.image, "patient_id": r.patient_id, "evre": g,
                         "liste": "asil" if j < N_MAIN else "yedek", "sira": j + 1})
    d = pd.DataFrame(rows)
    assert d.patient_id.is_unique and d.image.is_unique
    d.to_csv(OUT / "TASLAK_secim.csv", index=False)
    s = {"durum": "TASLAK — kilitlenmedi; görüntü kalite/kopya kontrolü yapılmadı", "tohum": SEED,
         "kural": cmd_select.__doc__.strip(), "etiket_sha256": sha256_file(LABELS),
         "sayim": d.groupby(["evre", "liste"]).size().unstack().to_dict(),
         "liste_sha256": sha256_file(OUT / "TASLAK_secim.csv")}
    save_json(s, OUT / "TASLAK_secim.json")
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "sizes", "select"])
    a = ap.parse_args()
    {"selftest": cmd_selftest, "sizes": cmd_sizes, "select": cmd_select}[a.cmd](a)
