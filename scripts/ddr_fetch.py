"""DDR arşivi (Google Drive, 10 parça) için kota korumalı yeniden deneme döngüsü. Yalnız standart kütüphane; `python -I`.

Kurallar (kullanıcı onayı 2026-12-11):
  * 4 saatte bir tur, en çok 24 saat (turlar: 0, 4, …, 24. saat). Aynı anda tek süreç (kilit dosyası).
  * Her tur önce EKSİK parçalardan birinde küçük bir erişim yoklaması yapar; kota/HTML yanıtı gelirse o turda başka istek yok.
  * İndirme sırasında yanıt denetlenir: text/html ya da HTML gövde → kaydedilmez (.partial silinir), tur biter.
    İlk baytların gelmesi başarı sayılmaz; parça yalnız boyutu Content-Length ile ve yayımlanan boyutla uyuşunca tamamlanır.
  * Tamamlanan parçalar korunur; yarım kalan geçerli ikili .partial Range ile sürdürülür.
  * Ara parçalarda PK başlığı aranmaz (yalnız .001 zip yerel başlığıyla başlamalı).
  * 10 parça tamamlanınca scripts/ddr_label_check.py çalıştırılır (görüntü çıkarılmaz).
"""
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ARCH = "C:/dr_data/raw/ddr_archive"
ONCE = "--once" in sys.argv  # kaçan turu tek sefer elle denemek için: bir tur yapar, beklemez, çıkar
_args = [a for a in sys.argv[1:] if a != "--once"]
OUT = _args[0] if _args else "outputs/ddr_etiket"
IDS = ["1_gmRXJ3Wc9lNScbAlC3Jt1zOwpFHfDgE", "14a5HcSTtGwEchKMpUGieuv0rNfm0Mbs9", "10i8OzBuHqPICgrkxoGLpHPy_3nDg0buX",
       "1-26gAtV2TsoLioT3BsL8S5sieHLW3z-c", "1joj-KN556wtnzipQ54OpPBMXM-pW-oJ9", "1rNV-yqdcG5j9ZA05G0lmiZUc3xK7YRFv",
       "12U7sn-8UwBgeL5pY7EOYUJAyqjFxTHS6", "1fJwdYVO8_lDeJI8ic1yr7sl5RtqYfxOW", "1rrWddjsrmrwKQVCWU9x7onVkgMdtv0Wf",
       "1RxRx_ImIDAmUp1h8BNaqVJ9LJ0jCmyua"]
PUB = [("GB", 1.46)] * 9 + [("MB", 941.1)]  # Drive liste sayfasında yayımlanan boyutlar
INTERVAL, DEADLINE_H = 4 * 3600, 24
URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
LOCK = os.path.join(ARCH, ".ddr_fetch.lock")
LOG = os.path.join(OUT, "indirme_log.jsonl")


def name(i):
    return os.path.join(ARCH, f"DDR-dataset.zip.{i + 1:03d}")


def log(**kw):
    kw["zaman"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(kw, ensure_ascii=False) + "\n")
    print(kw, flush=True)


def size_approx(i, n):
    """Drive'da görünen yuvarlanmış boyutla YAKLAŞIK uyum (±%1; GB/GiB ya da MB/MiB). Kesin doğrulama sunucu başlıklarıyla yapılır."""
    unit, v = PUB[i]
    ref = [v * 1e9, v * 2 ** 30] if unit == "GB" else [v * 1e6, v * 2 ** 20]
    return any(abs(n - r) / r <= 0.01 for r in ref)


def looks_html(b):
    s = b[:512].lstrip().lower()
    return s.startswith(b"<!doctype html") or s.startswith(b"<html") or b"quota exceeded" in b[:4096].lower()


def done(i):
    return os.path.exists(name(i))


def request(i, start=0, end=None):
    rq = urllib.request.Request(URL.format(IDS[i]), headers={"User-Agent": "Mozilla/5.0"})
    if start or end is not None:
        rq.add_header("Range", f"bytes={start}-{'' if end is None else end}")
    return urllib.request.urlopen(rq, timeout=120)


def probe(i):
    try:
        with request(i, 0, 1023) as r:
            ct, body = r.headers.get("Content-Type", ""), r.read(4096)
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return False, f"ağ hatası: {type(e).__name__}"
    if "text/html" in ct or looks_html(body):
        return False, "kota/HTML yanıtı"
    if i == 0 and not body.startswith(b"PK"):
        return False, ".001 zip başlığıyla başlamıyor"
    return True, f"ikili yanıt ({ct})"


def download(i):
    """Kesin doğrulama:
    200 → bu istekte gelen bayt == Content-Length; dosya boyutu == Content-Length.
    206 → Content-Range 'bytes a-b/T' ile a == mevcut .partial boyutu; bu istekte gelen bayt == Content-Length == b−a+1;
          tamamlanan dosya boyutu == T. Yayımlanan Drive boyutu yalnız yaklaşık kontroldür."""
    import re
    part = name(i) + ".partial"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    try:
        r = request(i, have) if have else request(i)
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    with r:
        ct = r.headers.get("Content-Type", "")
        if "text/html" in ct:
            return False, "kota/HTML yanıtı (indirme başında)"
        cl = r.headers.get("Content-Length")
        cl = int(cl) if cl is not None else None
        total = None
        if r.status == 206:
            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", (r.headers.get("Content-Range") or "").strip())
            if not m:
                return False, f"206 ama Content-Range okunamadı: {r.headers.get('Content-Range')!r}"
            a, b, total = map(int, m.groups())
            if a != have:
                return False, f"Content-Range başlangıcı {a} ≠ mevcut .partial {have} (.partial korunur)"
            if cl is not None and cl != b - a + 1:
                return False, f"Content-Length {cl} ≠ Content-Range aralığı {b - a + 1}"
            mode = "ab"
        else:
            if have:
                have = 0  # sunucu sürdürmeyi desteklemedi: baştan
            total = cl
            mode = "wb"
        first = r.read(1 << 16)
        if looks_html(first):
            return False, "kota/HTML gövde (indirme başında)"
        if i == 0 and have == 0 and not first.startswith(b"PK"):
            return False, ".001 zip başlığıyla başlamıyor"
        got = len(first)
        try:
            with open(part, mode) as fh:
                fh.write(first)
                for blk in iter(lambda: r.read(1 << 22), b""):
                    fh.write(blk)
                    got += len(blk)
        except (OSError, http.client.HTTPException) as e:  # bağlantı koptu: yazılan baytlar geçerli ikili, .partial korunur
            return False, f"indirme sırasında bağlantı koptu ({type(e).__name__}); bu istekte {got} bayt; .partial {os.path.getsize(part)} bayt korunur"
    n = os.path.getsize(part)
    if cl is not None and got != cl:
        return False, f"bu istekte gelen {got} bayt ≠ Content-Length {cl} (.partial korunur, sonraki turda sürdürülür)"
    if total is None:
        return False, "sunucu toplam boyut bildirmedi (Content-Length/Content-Range yok); tamamlandı sayılmaz"
    if n != total:
        return False, f"dosya {n} bayt ≠ sunucu toplamı {total} (.partial korunur)"
    approx = size_approx(i, n)
    if not approx:
        return False, f"sunucu toplamıyla uyumlu ({n}) ama yayımlanan boyuttan %1'den fazla sapıyor; .partial korunur, elle incelenmeli"
    os.replace(part, name(i))
    return True, f"{n} bayt; kesin: {'Content-Range toplamı' if have else 'Content-Length'}; yayımlanan boyutla yaklaşık uyumlu"


def html_partial_cleanup():
    for i in range(10):
        p = name(i) + ".partial"
        if os.path.exists(p):
            with open(p, "rb") as fh:
                if looks_html(fh.read(4096)):
                    os.remove(p)


def main():
    os.makedirs(ARCH, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(LOCK):
        print("başka bir indirme süreci çalışıyor (kilit var); çıkılıyor")
        sys.exit(2)
    open(LOCK, "w").write(str(os.getpid()))
    t0 = time.time()
    if os.path.exists(LOG):  # yeniden başlatmada 24 saatlik pencere ilk turdan sayılır
        first = json.loads(open(LOG, encoding="utf-8").readline())
        t0 = time.mktime(time.strptime(first["zaman"], "%Y-%m-%d %H:%M:%S"))
    try:
        if ONCE:
            miss = [i for i in range(10) if not done(i)]
            html_partial_cleanup()
            if miss:
                ok, why = probe(miss[0])
                log(tur="ek (elle, tek sefer)", yoklama_parca=miss[0] + 1, erisim=ok, neden=why, eksik=[m + 1 for m in miss])
                if ok:
                    for i in miss:
                        res, why = download(i)
                        log(tur="ek (elle, tek sefer)", parca=i + 1, tamam=res, neden=why)
                        if not res:
                            break
            log(durum="ek tur bitti", tamamlanan=sum(done(i) for i in range(10)))
            return
        rnd = 0
        if time.time() - t0 > 60:
            rnd = int((time.time() - t0) // INTERVAL) + 1
            wait = t0 + rnd * INTERVAL - time.time()
            log(durum=f"yeniden başlatıldı; sonraki tur {rnd + 1} için {round(wait / 60)} dk beklenecek")
            time.sleep(max(0, wait))
        while True:
            rnd += 1
            html_partial_cleanup()
            miss = [i for i in range(10) if not done(i)]
            if not miss:
                break
            ok, why = probe(miss[0])
            log(tur=rnd, yoklama_parca=miss[0] + 1, erisim=ok, neden=why, eksik=[m + 1 for m in miss])
            if ok:
                for i in miss:
                    res, why = download(i)
                    log(tur=rnd, parca=i + 1, tamam=res, neden=why)
                    if not res:
                        break
            if all(done(i) for i in range(10)):
                break
            if time.time() + INTERVAL > t0 + DEADLINE_H * 3600 + 60:
                log(durum="24 saat doldu; döngü durdu", tamamlanan=sum(done(i) for i in range(10)))
                return
            time.sleep(INTERVAL)
        log(durum="10 parça tamam; etiket denetimi başlıyor", sure_saat=round((time.time() - t0) / 3600, 2))
        rc = subprocess.call([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ddr_label_check.py"), ARCH, OUT])
        log(durum="etiket denetimi bitti", cikis_kodu=rc)
    finally:
        os.remove(LOCK)


if __name__ == "__main__":
    main()
