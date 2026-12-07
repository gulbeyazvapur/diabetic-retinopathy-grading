"""EyePACS ↔ APTOS birebir (MD5) ve algısal (pHash + NCC) kopya taraması.

Kural ayrıntısı `scan_cross_dataset` belgesindedir. Tüm görüntünün pHash'i fundus
siluetine baskın olduğundan (sentetik denemede %64 yanlış pozitif) imza, fundusun
iç bölgesinin yüksek geçiren dokusundan çıkarılır; görsel yakınlık NCC ile ölçülür.
EyePACS içi bölümler arası yakın kopyalar yalnızca bilgi amaçlı raporlanır.
"""
from __future__ import annotations

import hashlib
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_BIG_FILE = 2 * 1024 * 1024


# ----------------------------------------------------------------------------- image helpers
def read_gray(path: str) -> np.ndarray:
    flag = cv2.IMREAD_REDUCED_GRAYSCALE_4 if os.path.getsize(path) > _BIG_FILE else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(path, flag)
    if img is None:
        raise IOError(f"Görüntü okunamadı: {path}")
    return img


def crop_fundus_gray(g: np.ndarray) -> np.ndarray:
    """Siyah kenarı sağlam biçimde kırpar (JPEG gürültüsü/parlaklık kaymasına dayanıklı)."""
    b = cv2.GaussianBlur(g, (5, 5), 0)
    thr = max(15.0, 0.15 * float(np.percentile(b, 99)))
    m = b > thr
    rows = np.where(m.mean(1) > 0.02)[0]
    cols = np.where(m.mean(0) > 0.02)[0]
    if len(rows) < 10 or len(cols) < 10:
        return g
    return g[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


def signature(g: np.ndarray, n: int = 128, inner: float = 0.6, out: int = 64) -> np.ndarray:
    """Fundus iç bölgesinin yüksek geçiren (damar/lezyon dokusu) imzası, out×out float16.

    Tüm görüntünün pHash'i dairesel fundus siluetine baskın olduğundan farklı gözler
    arasında yanlış pozitif üretir; bu yüzden siluet dışarıda bırakılır ve düşük
    frekanslı aydınlatma çıkarılır.
    """
    g = cv2.resize(crop_fundus_gray(g), (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    s = int(n * (1 - inner) / 2)
    c = g[s: n - s, s: n - s]
    hp = c - cv2.GaussianBlur(c, (0, 0), c.shape[0] / 20)
    return cv2.resize(hp, (out, out), interpolation=cv2.INTER_AREA).astype(np.float16)


def phash_from_signature(sig: np.ndarray) -> int:
    small = cv2.resize(sig.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    bits = (lambda low: (low > np.median(low)).flatten())(cv2.dct(small)[:8, :8])
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32); b = b.astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean())


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_one(path: str):
    sig = signature(read_gray(path))
    return md5_file(path), format(phash_from_signature(sig), "016x"), sig


def hash_table(df: pd.DataFrame, workers: int = 4, cache_prefix: Path | None = None):
    """df(image, path) → (DataFrame[image, md5, phash], imza dizisi N×64×64). Önbellekli."""
    if cache_prefix is not None:
        csv, npy = Path(f"{cache_prefix}.csv"), Path(f"{cache_prefix}_sig.npy")
        if csv.exists() and npy.exists():
            cached = pd.read_csv(csv, dtype={"phash": str, "md5": str})
            if cached["image"].tolist() == df["image"].tolist():
                return cached, np.load(npy)
    paths = df["path"].tolist()
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(_hash_one, paths, chunksize=32)
    else:
        res = [_hash_one(p) for p in paths]
    out = pd.DataFrame({"image": df["image"].values, "md5": [r[0] for r in res],
                        "phash": [r[1] for r in res]})
    sigs = np.stack([r[2] for r in res]) if res else np.zeros((0, 64, 64), np.float16)
    if cache_prefix is not None:
        Path(cache_prefix).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(f"{cache_prefix}.csv", index=False)
        np.save(f"{cache_prefix}_sig.npy", sigs)
    return out, sigs


def _to_u64(hex_list) -> np.ndarray:
    return np.array([int(h, 16) for h in hex_list], dtype=np.uint64)


def topk_hamming(query: np.ndarray, ref: np.ndarray, k: int = 10, chunk: int = 256):
    """Her sorgu için en yakın k referans (indeks, uzaklık), artan uzaklık sırasıyla."""
    k = min(k, len(ref))
    I = np.empty((len(query), k), np.int64)
    D = np.empty((len(query), k), np.int16)
    for s in range(0, len(query), chunk):
        d = np.bitwise_count(query[s: s + chunk, None] ^ ref[None, :]).astype(np.int16)
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        pd_ = np.take_along_axis(d, part, 1)
        o = np.argsort(pd_, axis=1, kind="stable")
        I[s: s + chunk] = np.take_along_axis(part, o, 1)
        D[s: s + chunk] = np.take_along_axis(pd_, o, 1)
    return I, D


def pairs_within(h: np.ndarray, thr: int, chunk: int = 512) -> list[tuple[int, int, int]]:
    """Aynı küme içinde Hamming ≤ thr olan (i<j) çiftler."""
    out = []
    for s in range(0, len(h), chunk):
        d = np.bitwise_count(h[s: s + chunk, None] ^ h[None, :])
        ii, jj = np.where(d <= thr)
        for i, j in zip(ii + s, jj):
            if i < j:
                out.append((int(i), int(j), int(d[i - s, j])))
    return out


# ----------------------------------------------------------------------------- main scan
def scan_cross_dataset(eyepacs: pd.DataFrame, aptos: pd.DataFrame, out_dir: Path,
                       phash_strict: int = 2, phash_candidate: int = 12, ncc_threshold: float = 0.90,
                       top_k: int = 10, workers: int = 4, warn_fraction: float = 0.05,
                       internal_check: bool = True) -> tuple[pd.DataFrame, dict]:
    """eyepacs: image, path, label, split, patient_id ; aptos: image, label, path.

    Çıkarma kuralı (önceden sabit):
      exact_md5                   : dosya baytları aynı
      phash_strict                : imza-pHash Hamming ≤ phash_strict
      phash_candidate+ncc         : Hamming ≤ phash_candidate (en yakın top_k içinde) VE
                                    yüksek geçiren iç-bölge NCC ≥ ncc_threshold
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    he, e_sig = hash_table(eyepacs, workers, out_dir / "eyepacs_hashes")
    ha, a_sig = hash_table(aptos, workers, out_dir / "aptos_hashes")
    e = eyepacs.reset_index(drop=True).merge(he, on="image", validate="1:1")
    a = aptos.reset_index(drop=True).merge(ha, on="image", validate="1:1")

    md5_map = dict(zip(e["md5"], range(len(e))))
    I, D = topk_hamming(_to_u64(a["phash"]), _to_u64(e["phash"]), top_k)

    rows, nearest_ncc = [], []
    for k in range(len(a)):
        nccs = [ncc(a_sig[k], e_sig[j]) for j in I[k]]
        nearest_ncc.append(max(nccs) if nccs else np.nan)
        reasons, j_match, dist, nc = [], None, None, None
        if a.at[k, "md5"] in md5_map:
            reasons.append("exact_md5")
            j_match = md5_map[a.at[k, "md5"]]
        if D[k, 0] <= phash_strict:
            reasons.append(f"phash<={phash_strict}")
            j_match = I[k, 0] if j_match is None else j_match
        cand = [(n, int(I[k, t]), int(D[k, t])) for t, n in enumerate(nccs)
                if D[k, t] <= phash_candidate and n >= ncc_threshold]
        if cand:
            n, j, d = max(cand)
            reasons.append(f"phash<={phash_candidate}+ncc>={ncc_threshold}")
            j_match = j if j_match is None else j_match
        if reasons:
            er = e.iloc[j_match]
            rows.append({"aptos_image": a.at[k, "image"], "aptos_label": int(a.at[k, "label"]),
                         "reason": "+".join(reasons), "eyepacs_image": er["image"],
                         "eyepacs_split": er.get("split"), "eyepacs_label": int(er["label"]),
                         "hamming": int(bin(int(a.at[k, "phash"], 16) ^ int(er["phash"], 16)).count("1")),
                         "ncc_highpass": round(ncc(a_sig[k], e_sig[j_match]), 4),
                         "aptos_path": a.at[k, "path"], "eyepacs_path": er["path"]})
    cols = ["aptos_image", "aptos_label", "reason", "eyepacs_image", "eyepacs_split", "eyepacs_label",
            "hamming", "ncc_highpass", "aptos_path", "eyepacs_path"]
    removed = pd.DataFrame(rows, columns=cols)
    clean = a[~a["image"].isin(removed["aptos_image"])][["image", "label", "path"]].reset_index(drop=True)

    def counts(s: pd.Series) -> dict:
        return {int(c): int(v) for c, v in s.value_counts().reindex(range(5), fill_value=0).items()}

    nn = pd.DataFrame({"aptos_image": a["image"], "nearest_hamming": D[:, 0],
                       "max_ncc_topk": np.round(nearest_ncc, 4)})
    nn.to_csv(out_dir / "aptos_nearest_neighbour_stats.csv", index=False)
    report = {
        "rule": {"exact": "MD5(dosya baytları) eşitliği",
                 "signature": "fundus kırp → 128² → iç %60 kare → yüksek geçiren (σ=boyut/20) → 64²",
                 "perceptual_strict": f"imza-pHash(64 bit) Hamming ≤ {phash_strict}",
                 "perceptual_plus_visual": f"Hamming ≤ {phash_candidate} (top-{top_k}) ve NCC ≥ {ncc_threshold}"},
        "n_eyepacs_scanned": int(len(e)),
        "n_aptos_before": int(len(a)),
        "n_aptos_after": int(len(clean)),
        "n_removed": int(len(removed)),
        "removed_by_reason": {r: int(v) for r, v in removed["reason"].value_counts().items()},
        "class_counts_before": counts(a["label"]),
        "class_counts_after": counts(clean["label"]),
        "removed_by_class": counts(removed["aptos_label"]),
        "nearest_hamming_histogram_0_32": np.bincount(D[:, 0].astype(int), minlength=65)[:33].tolist(),
        "max_ncc_quantiles": {q: round(float(np.nanquantile(nearest_ncc, q)), 4)
                              for q in (0.5, 0.9, 0.99, 1.0)} if len(a) else {},
        "warnings": [],
    }
    if len(a) and len(removed) / len(a) > warn_fraction:
        report["warnings"].append(
            f"Çıkarılan oran {len(removed)/len(a):.1%} > {warn_fraction:.0%}: eşikler gevşek olabilir; "
            "aptos_removed_pairs.png'yi elle inceleyip eşikleri DIŞ TEST SONUÇLARINA BAKMADAN sabitleyin.")

    if internal_check and "split" in e.columns:
        e_h = _to_u64(e["phash"])
        cross = []
        for i, j, d in pairs_within(e_h, phash_strict):
            ri, rj = e.iloc[i], e.iloc[j]
            if ri["split"] != rj["split"] and ri["patient_id"] != rj["patient_id"]:
                cross.append({"image_a": ri["image"], "split_a": ri["split"], "image_b": rj["image"],
                              "split_b": rj["split"], "hamming": d,
                              "ncc_highpass": round(ncc(e_sig[i], e_sig[j]), 4)})
        pd.DataFrame(cross, columns=["image_a", "split_a", "image_b", "split_b", "hamming",
                                     "ncc_highpass"]).to_csv(
            out_dir / "eyepacs_cross_split_near_duplicates_INFO.csv", index=False)
        report["eyepacs_cross_split_near_duplicates_info"] = {
            "rule": f"Hamming ≤ {phash_strict}, farklı hasta ve farklı bölüm", "n_pairs": len(cross),
            "note": "Yalnızca bilgi; bölmeyi değiştirmez. Sayı yüksekse elle incelenmeli."}

    removed.to_csv(out_dir / "aptos_removed.csv", index=False)
    _contact_sheet(removed, out_dir / "aptos_removed_pairs.png")
    return clean, report


def _contact_sheet(removed: pd.DataFrame, path: Path, max_pairs: int = 12) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if removed.empty:
        return
    sub = removed.head(max_pairs)
    fig, axes = plt.subplots(len(sub), 2, figsize=(5, 2.4 * len(sub)), squeeze=False)
    for ax_row, (_, r) in zip(axes, sub.iterrows()):
        for ax, p, t in [(ax_row[0], r["aptos_path"], f"APTOS {r['aptos_image']} (y={r['aptos_label']})"),
                         (ax_row[1], r["eyepacs_path"], f"EyePACS {r['eyepacs_image']}")]:
            img = cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4 if os.path.getsize(p) > _BIG_FILE else cv2.IMREAD_COLOR)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(t, fontsize=7)
            ax.axis("off")
        ax_row[0].text(0, -0.08, f"{r['reason']} | H={r['hamming']} | NCC={r['ncc_highpass']}",
                       transform=ax_row[0].transAxes, fontsize=6, va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
