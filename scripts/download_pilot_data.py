"""Pilot için yalnızca gerekli Kaggle dosyalarını indirir (Windows uyumlu, kaldığı yerden sürer).

  --eyepacs : diabetic-retinopathy-detection train.zip.001–005 → C:/dr_data/raw/eyepacs/archive
              (test.zip.* İNDİRİLMEZ; parçalar silinmez; boyut Kaggle listesiyle bayt bayt doğrulanır)
  --aptos   : aptos2019-blindness-detection train_images/*.png (3.662 dosya, tek tek)
              → C:/dr_data/raw/aptos/train_images  (test_images İNDİRİLMEZ)
              Kaggle her dosyayı tek dosyalık bir zip içinde verir; PNG çıkarılıp boyutu
              Kaggle listesiyle eşleşince yalnızca o sarmalayıcı zip silinir.
Günlük: C:/dr_data/logs/download_<hedef>.log
"""
import argparse
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("C:/dr_data")
EYEPACS = "diabetic-retinopathy-detection"
APTOS = "aptos2019-blindness-detection"
_local = threading.local()
PAUSE = 2.0  # APTOS: dosyalar arası bekleme (s)


def api():
    if not hasattr(_local, "api"):
        from kaggle.api.kaggle_api_extended import KaggleApi
        a = KaggleApi()
        a.authenticate()
        _local.api = a
    return _local.api


def list_sizes(comp: str) -> dict[str, int]:
    out, tok = {}, None
    while True:
        r = api().competition_list_files(comp, page_token=tok, page_size=200)
        for f in r.files:
            out[f.name] = int(f.total_bytes)
        tok = getattr(r, "next_page_token", None)
        if not tok:
            return out


def log(fh, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def eyepacs(fh) -> None:
    sizes = list_sizes(EYEPACS)
    dest = ROOT / "raw/eyepacs/archive"
    dest.mkdir(parents=True, exist_ok=True)
    # Önce son parça: arşiv dizini (central directory) oradadır → biçim erkenden doğrulanır.
    for name in ["train.zip.005", "train.zip.001", "train.zip.002", "train.zip.003", "train.zip.004"]:
        exp, p = sizes[name], dest / name
        wrapped = dest / f"{name}.zip"
        for attempt in range(1, 31):
            if p.exists() and p.stat().st_size == exp:
                log(fh, f"OK {name} {exp} bayt")
                break
            if not _unwrap_part(wrapped, name, p, exp, fh):
                log(fh, f"indiriliyor {name} ({exp / 2**30:.2f} GiB), deneme {attempt}")
                t = time.time()
                try:
                    # force=False → kopmada .kaggle-partial ile kalan yerden sürer (HTTP Range)
                    api().competition_download_file(EYEPACS, name, path=str(dest), force=False, quiet=True)
                except Exception as e:  # ağ hatası → tekrar dene; 429 (istek sınırı) → 5 dk bekle
                    log(fh, f"HATA {name}: {e}")
                    time.sleep(300 if "429" in str(e) else min(30 * attempt, 300))
                    continue
                log(fh, f"{name} indirildi, {(time.time() - t) / 60:.1f} dk")
                _unwrap_part(wrapped, name, p, exp, fh)
        else:
            raise SystemExit(f"{name} 30 denemede indirilemedi")
    log(fh, "EyePACS train parçaları tamam")


def _unwrap_part(wrapped: Path, name: str, p: Path, exp: int, fh) -> bool:
    """Kaggle'ın tek dosyalık zip sarmalayıcısından parçayı çıkarır (CRC-32 + boyut doğrulaması).
    Sarmalayıcı yalnızca parça doğrulandıktan sonra silinir; parçanın kendisine dokunulmaz."""
    if not wrapped.exists() or (wrapped.parent / f"{wrapped.name}.kaggle-partial").exists():
        return False
    try:
        with zipfile.ZipFile(wrapped) as z:
            if z.namelist() != [name] or z.getinfo(name).file_size != exp:
                raise zipfile.BadZipFile(f"beklenmeyen içerik {z.namelist()}")
            tmp = p.with_suffix(p.suffix + ".part")
            with z.open(name) as src, open(tmp, "wb") as dst:  # okuma sonunda CRC-32 denetlenir
                while chunk := src.read(16 << 20):
                    dst.write(chunk)
    except (zipfile.BadZipFile, EOFError, OSError) as e:
        log(fh, f"{wrapped.name} geçersiz/eksik ({e}) → yeniden indirilecek")
        return False
    if tmp.stat().st_size != exp:
        log(fh, f"{name}: boyut {tmp.stat().st_size} != {exp}")
        tmp.unlink()
        return False
    os.replace(tmp, p)
    wrapped.unlink()
    log(fh, f"{name} sarmalayıcıdan çıkarıldı ve doğrulandı ({exp} bayt, CRC-32 OK); sarmalayıcı silindi")
    return True


def _aptos_one(name: str, exp: int, dl: Path, out: Path) -> str:
    final = out / Path(name).name
    if final.exists() and final.stat().st_size == exp:
        return "skip"
    for attempt in range(1, 9):
        try:
            api().competition_download_file(APTOS, name, path=str(dl), force=True, quiet=True)
            w = dl / f"{name}.zip"
            raw = dl / name
            if w.exists():
                with zipfile.ZipFile(w) as z:
                    members = z.namelist()
                    if len(members) != 1:
                        raise IOError(f"beklenmeyen zip içeriği {members}")
                    data = z.read(members[0])  # CRC burada doğrulanır
                if len(data) != exp:
                    raise IOError(f"boyut {len(data)} != {exp}")
                tmp = final.with_suffix(".part")
                tmp.write_bytes(data)
                os.replace(tmp, final)
                w.unlink()  # yalnızca tek dosyalık sarmalayıcı; içerik doğrulandıktan sonra
            elif raw.exists() and raw.stat().st_size == exp:
                os.replace(raw, final)
            else:
                raise IOError("indirilen dosya bulunamadı")
            time.sleep(PAUSE)  # Kaggle istek sınırına takılmamak için
            return "ok"
        except Exception as e:
            if attempt == 8:
                return f"FAIL {e}"
            time.sleep(300 if "429" in str(e) else 5 * attempt)  # istek sınırı → 5 dk bekle
    return "FAIL"


def aptos(fh, threads: int, only: Path | None = None) -> None:
    sizes = {k: v for k, v in list_sizes(APTOS).items() if k.startswith("train_images/")}
    if only is not None:  # yalnızca sabit listedeki dosyalar (ör. aptos500_images.txt)
        want = {f"train_images/{l.strip()}" for l in only.read_text().splitlines() if l.strip()}
        unknown = want - set(sizes)
        if unknown:
            raise SystemExit(f"Listede Kaggle'da olmayan dosya: {sorted(unknown)[:5]}")
        sizes = {k: v for k, v in sizes.items() if k in want}
    log(fh, f"APTOS train_images: {len(sizes)} dosya, {sum(sizes.values()) / 2**30:.2f} GiB")
    dl, out = ROOT / "raw/aptos/_dl", ROOT / "raw/aptos/train_images"
    out.mkdir(parents=True, exist_ok=True)
    t, done, fails = time.time(), 0, []
    with ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(_aptos_one, n, s, dl, out): n for n, s in sorted(sizes.items())}
        for f in as_completed(futs):
            r = f.result()
            done += 1
            if r.startswith("FAIL"):
                fails.append((futs[f], r))
                log(fh, f"{futs[f]}: {r}")
            if done % 200 == 0 or done == len(sizes):
                log(fh, f"APTOS {done}/{len(sizes)} ({(time.time() - t) / 60:.1f} dk), hata {len(fails)}")
    have = {p.name: p.stat().st_size for p in out.glob("*.png")}
    bad = [n for n, s in sizes.items() if have.get(Path(n).name) != s]
    log(fh, f"APTOS doğrulama: {len(sizes) - len(bad)}/{len(sizes)} dosya boyutu Kaggle ile aynı; eksik/hatalı {len(bad)}")
    if bad:
        raise SystemExit(f"Eksik APTOS dosyaları: {bad[:5]} … tekrar çalıştırın (kaldığı yerden sürer)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["eyepacs", "aptos"])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--list", type=Path, default=None, help="APTOS: yalnızca bu listedeki dosyalar")
    a = ap.parse_args()
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    with open(ROOT / f"logs/download_{a.target}.log", "a", encoding="utf-8") as fh:
        eyepacs(fh) if a.target == "eyepacs" else aptos(fh, a.threads, a.list)


if __name__ == "__main__":
    main()
