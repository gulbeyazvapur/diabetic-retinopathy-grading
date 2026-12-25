"""DDR arşivi: bütünlük + derecelendirme eğitim etiket listesi sayımı (görüntü ÇIKARILMAZ, eğitim/test yok).

Parçalar (DDR-dataset.zip.001…010) diske birleştirilmeden sanal olarak art arda okunur. Yalnız etiket .txt dosyaları belleğe
okunur. Bütünlük: zip merkez dizini + her üyenin CRC-32 denetimi (veri okunur, diske yazılmaz).
Yalnız standart kütüphane; `python -I` ile çalıştırılır. Çıktı (yalnız sayılar): argv[2] klasörü.
"""
import collections
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile


class Concat(io.RawIOBase):
    def __init__(self, paths):
        self.f = [open(p, "rb") for p in paths]
        self.sz = [os.path.getsize(p) for p in paths]
        self.off = [sum(self.sz[:i]) for i in range(len(paths))]
        self.total, self.pos = sum(self.sz), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else (self.pos + o if w == 1 else self.total + o)
        return self.pos

    def readinto(self, b):
        n, got = len(b), 0
        while got < n and self.pos < self.total:
            i = max(k for k in range(len(self.off)) if self.off[k] <= self.pos)
            self.f[i].seek(self.pos - self.off[i])
            chunk = self.f[i].read(min(n - got, self.sz[i] - (self.pos - self.off[i])))
            if not chunk:
                break
            b[got:got + len(chunk)] = chunk
            got += len(chunk)
            self.pos += len(chunk)
        return got


def main(arch, out):
    os.makedirs(out, exist_ok=True)
    parts = sorted(os.path.join(arch, p) for p in os.listdir(arch) if re.fullmatch(r"DDR-dataset\.zip\.\d{3}", p))
    rep = {"parcalar": [{"ad": os.path.basename(p), "bayt": os.path.getsize(p)} for p in parts]}
    for r in rep["parcalar"]:
        h = hashlib.sha256()
        with open(os.path.join(arch, r["ad"]), "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        r["sha256"] = h.hexdigest()
    z = zipfile.ZipFile(io.BufferedReader(Concat(parts), 1 << 20))
    infos = z.infolist()
    names = [i.filename for i in infos]
    rep["uye_sayisi"] = len(infos)
    rep["ust_klasorler"] = dict(collections.Counter("/".join(n.split("/")[:3]) for n in names if n.count("/") >= 2).most_common(30))
    txts = [n for n in names if n.lower().endswith((".txt", ".csv", ".xlsx", ".xls"))]
    rep["etiket_benzeri_dosyalar"] = txts
    grad = [n for n in txts if "grad" in n.lower()]
    rep["derecelendirme_etiket_dosyalari"] = grad
    lists = {}
    for n in grad:
        raw = z.read(n).decode("utf-8", "replace").splitlines()
        rows = [l.split() for l in raw if l.strip()]
        lists[n] = rows
        codes = collections.Counter(r[-1] for r in rows)
        fn = [r[0] for r in rows]
        dup = [k for k, v in collections.Counter(fn).items() if v > 1]
        rep.setdefault("listeler", {})[n] = {"satir": len(rows), "bos_olmayan_satir": len(rows), "alan_sayisi": dict(collections.Counter(len(r) for r in rows)),
                                            "kod_sayilari": dict(sorted(codes.items())), "yinelenen_ad_sayisi": len(dup),
                                            "yinelenen_ad_ornek": dup[:10]}
    # eğitim listesi: evre 1 ve 3 adları arşiv dizininde var mı
    tr = [n for n in grad if re.search(r"(^|/)train\.txt$", n.lower())]
    rep["egitim_listesi"] = tr
    if len(tr) == 1:
        rows = lists[tr[0]]
        # Düzeltme 2026-12-11: seçim tam arşiv yoluyla (DDR-dataset/DR_grading/train/<ad>); yalnız ada göre eşleme,
        # aynı adı taşıyan lezyon klasörü dosyalarını seçebiliyordu. Aynı ad başka klasörde de varsa yalnız bilgi olarak sayılır.
        nameset = {n for n in names if not n.endswith("/")}
        img_dir = os.path.dirname(tr[0]) + "/train/"
        other = collections.defaultdict(set)
        for n in nameset:
            if not n.startswith(img_dir):
                other[os.path.basename(n)].add(os.path.dirname(n))
        chk, same_name = {}, collections.Counter()
        for g in ("1", "3"):
            sel = [r[0] for r in rows if r[-1] == g]
            found = [s for s in sel if img_dir + s in nameset]
            for s in sel:
                for d in other.get(s, ()):
                    same_name[d] += 1
            chk[g] = {"listede": len(sel), "tam_yolda_bulunan": len(found), "eksik": sorted(set(sel) - set(found))[:20],
                      "baska_klasorde_ayni_ad": sum(s in other for s in sel)}
        rep["evre1_3_ad_kontrolu"] = chk
        rep["evre1_3_tam_yol_klasoru"] = img_dir
        rep["evre1_3_ayni_adin_baska_klasorlerde_gorulmesi_BILGI"] = dict(same_name)
    # bütünlük: tüm üyeler için CRC (diske yazmadan)
    t0 = time.time()
    rep["crc_hatali_ilk_uye"] = z.testzip()
    rep["crc_sure_sn"] = round(time.time() - t0)
    rep["zaman"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(out, "ddr_etiket_denetimi.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "ust_klasorler"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
