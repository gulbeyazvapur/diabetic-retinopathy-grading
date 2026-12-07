"""APTOS 2019 yarışma arşivini tek istekle indirir, yalnızca eksik görüntüleri çıkarır.

  download : aptos2019-blindness-detection.zip → C:/dr_data/raw/aptos/archive (force=False, kaldığı
             yerden sürer). 429 (hız sınırı) gelirse 10 dk bekleyip en çok --tries kez dener; yine
             olmazsa çıkış kodu 2 ile durur. Diskteki görüntülere dokunmaz.
  extract  : Eksik listeyi ÇIKARMADAN HEMEN ÖNCE yeniden hesaplar (diskte yok ya da boyutu zip ile
             uyuşmayan dosyalar). Yalnızca bunları .part → os.replace ile yazar; mevcut dosyaların
             üzerine yazmaz. Sonra listedeki bütün dosyaları zip'teki boyut ve CRC-32 ile doğrular.
ZIP silinmez. test_images çıkarılmaz.
"""
import argparse
import json
import os
import sys
import time
import zipfile
import zlib
from pathlib import Path

COMP = "aptos2019-blindness-detection"
ARCH_DIR = Path("C:/dr_data/raw/aptos/archive")
ZIP = ARCH_DIR / f"{COMP}.zip"
IMG = Path("C:/dr_data/raw/aptos/train_images")
LOG = Path("C:/dr_data/logs/download_aptos_archive.log")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def cmd_download(a):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    ARCH_DIR.mkdir(parents=True, exist_ok=True)
    if a.initial_wait:
        log(f"soğuma beklemesi {a.initial_wait} s")
        time.sleep(a.initial_wait)
    for i in range(1, a.tries + 1):
        log(f"arşiv isteği, deneme {i}/{a.tries}")
        t = time.time()
        try:
            api.competition_download_files(COMP, path=str(ARCH_DIR), force=False, quiet=True)
        except Exception as e:
            log(f"HATA: {str(e)[:200]}")
            if i < a.tries:
                time.sleep(600 if "429" in str(e) else 60)
                continue
            log("DURUM: hız sınırı/hata nedeniyle arşiv indirilemedi; diskteki dosyalar korunuyor")
            sys.exit(2)
        size = ZIP.stat().st_size if ZIP.exists() else -1
        log(f"arşiv indirildi: {size / 2**30:.2f} GiB, {(time.time() - t) / 60:.1f} dk")
        with zipfile.ZipFile(ZIP) as z:
            n = sum(1 for m in z.namelist() if m.startswith("train_images/"))
        log(f"zip açılıyor: train_images içinde {n} dosya")
        return
    sys.exit(2)


def cmd_extract(a):
    names = [l.strip() for l in open(a.list, encoding="utf-8") if l.strip()]
    with zipfile.ZipFile(ZIP) as z:
        info = {m.filename: m for m in z.infolist()}
        miss_in_zip = [n for n in names if f"train_images/{n}" not in info]
        if miss_in_zip:
            raise SystemExit(f"Zip'te olmayan {len(miss_in_zip)} dosya: {miss_in_zip[:5]}")
        # eksik liste: çıkarmadan hemen önce yeniden hesaplanır
        missing = [n for n in names
                   if not (IMG / n).exists() or (IMG / n).stat().st_size != info[f"train_images/{n}"].file_size]
        log(f"çıkarma öncesi: listede {len(names)}, diskte tam {len(names) - len(missing)}, eksik {len(missing)}")
        for k, n in enumerate(missing, 1):
            tmp = IMG / (n + ".part")
            with z.open(f"train_images/{n}") as src, open(tmp, "wb") as dst:  # CRC okuma sonunda denetlenir
                while chunk := src.read(8 << 20):
                    dst.write(chunk)
            os.replace(tmp, IMG / n)
            if k % 200 == 0:
                log(f"çıkarıldı {k}/{len(missing)}")
        log(f"çıkarılan: {len(missing)}")
        # doğrulama: bütün liste, zip boyutu + CRC-32
        bad = []
        for n in names:
            zi = info[f"train_images/{n}"]
            p = IMG / n
            if not p.exists() or p.stat().st_size != zi.file_size:
                bad.append((n, "boyut")); continue
            crc = 0
            with open(p, "rb") as f:
                while chunk := f.read(8 << 20):
                    crc = zlib.crc32(chunk, crc)
            if crc != zi.CRC:
                bad.append((n, "crc"))
    rep = {"listed": len(names), "extracted_from_zip": len(missing),
           "kept_existing": len(names) - len(missing), "verified_ok": len(names) - len(bad),
           "bad": bad, "extracted_names": missing, "zip": str(ZIP), "zip_bytes": ZIP.stat().st_size}
    Path(a.report).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"APTOS arşiv doğrulama: {len(names) - len(bad)}/{len(names)} boyut+CRC zip ile aynı; hatalı {len(bad)}")
    if bad:
        sys.exit(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    d = s.add_parser("download")
    d.add_argument("--tries", type=int, default=6)
    d.add_argument("--initial-wait", type=int, default=0)
    e = s.add_parser("extract")
    e.add_argument("--list", required=True)
    e.add_argument("--report", required=True)
    a = p.parse_args()
    {"download": cmd_download, "extract": cmd_extract}[a.cmd](a)
