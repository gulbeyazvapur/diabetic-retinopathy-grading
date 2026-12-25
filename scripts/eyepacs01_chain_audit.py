"""EyePACS evre 0–1 eğitim verisinin uçtan uca eşleşme denetimi (EĞİTİM YOK, TAHMİN YOK, TEST YOK).

Kapsam: rfg_addata 1. aşama EyePACS eğitim listesi (4.800 = course_rfg_lr eğitim listesi + 1.300 ek), yani rfg_addata, rfg_freeze
başlangıcı, rfg_kd ve rfg_aux koşularının EyePACS eğitim girdisi; course_rfg_lr alt kümesi referansın 1. aşama eğitim listesidir.
  1) trainLabels.csv (ad, göz, evre) ↔ manifest ↔ eğitim yükleyicisinin okuduğu dosya ve döndürdüğü etiket (artırma öncesi).
  2) Evre başına 30 görüntü (tohum 2061, tahminsiz): orijinal JPEG'den 392 önbelleği geçici olarak bellekte yeniden üret,
     eğitimde okunan PNG ile piksel düzeyinde karşılaştır.
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: F401,E402
import drgrade.data as D  # noqa: E402
from drgrade.preprocess import crop_pad_resize  # noqa: E402
from drgrade.utils import resolve, save_json, sha256_file  # noqa: E402
import rfg_addata as AD  # noqa: E402
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/eyepacs01_zincir")
LABELS = Path("C:/dr_data/raw/eyepacs/trainLabels.csv")
NSAMP, SSEED = 30, 2061
res = {"not": "etiket aktarımı ve görüntü kimliği denetimi; fotoğrafa verilen tıbbi evrenin doğruluğunu kanıtlamaz"}

tl = pd.read_csv(LABELS, dtype={"image": str})
res["trainLabels"] = {"sha256": sha256_file(LABELS), "satir": len(tl), "yinelenen_ad": int(tl.image.duplicated().sum())}
cnt = tl.image.value_counts()

m1, _ = AD.manifests()
man = m1[m1.split == "train"].reset_index(drop=True)
s1 = set(pd.read_csv(AD.S1_MAN).query("split == 'train'").image)
loader_df = K.train_df()
ldr = loader_df[loader_df.kaynak == "eyepacs"].reset_index(drop=True)
assert len(ldr) == len(man)
res["liste"] = {"manifest_egitim": len(man), "yukleyici_eyepacs": len(ldr),
                "yukleyici_manifest_ayni_sira_ad": bool((ldr.image.to_numpy() == man.image.to_numpy()).all()),
                "yukleyici_manifest_ayni_etiket": bool((ldr.label.to_numpy() == man.label.to_numpy()).all()),
                "yukleyici_manifest_ayni_dosya": bool((ldr.cached_path.to_numpy() == man.cached_path.to_numpy()).all())}

# 1) zincir — evre 0 ve 1 (manifest etiketine VE trainLabels evresine göre ayrı sayılır)
ds = D.FundusDataset(ldr[["image", "label", "cached_path"]], lambda x: x)  # artırma yok: yükleyicinin okuduğu ham piksel
per = {}
rows = []
for i, r in ldr.iterrows():
    name_ok = bool(re.fullmatch(r"\d+_(left|right)", r.image))
    mr = man.iloc[i]
    n_tl = int(cnt.get(r.image, 0))
    lvl = int(tl.loc[tl.image == r.image, "level"].iloc[0]) if n_tl == 1 else None
    if lvl not in (0, 1) and r.label not in (0, 1):
        continue
    img, lab, idx = ds[i]
    raw_ok = Path(mr.path).name == f"{r.image}.jpeg" and Path(mr.path).exists()
    cache_ok = Path(r.cached_path).name == f"{r.image}.png" and Path(r.cached_path).exists()
    rows.append({"image": r.image, "s1_listesi": r.image in s1, "manifest_evre": int(r.label), "trainLabels_evre": lvl,
                 "trainLabels_kayit": n_tl, "manifest_kayit": int((man.image == r.image).sum()),
                 "ad_bicimi": name_ok, "goz_ad_ile_ayni": mr.eye == r.image.split("_")[1],
                 "hasta_ad_ile_ayni": int(mr.patient_id) == int(r.image.split("_")[0]),
                 "ham_dosya_ad_ve_var": raw_ok, "onbellek_ad_ve_var": cache_ok,
                 "yukleyici_etiket": lab, "yukleyici_dosya_ayni": ds.df.iloc[idx].cached_path == r.cached_path,
                 "yukleyici_boyut": "x".join(map(str, img.shape))})
A = pd.DataFrame(rows)
A["eslesti"] = ((A.trainLabels_kayit == 1) & (A.manifest_kayit == 1) & A.ad_bicimi & A.goz_ad_ile_ayni & A.hasta_ad_ile_ayni
                & A.ham_dosya_ad_ve_var & A.onbellek_ad_ve_var & A.yukleyici_dosya_ayni
                & (A.manifest_evre == A.trainLabels_evre) & (A.yukleyici_etiket == A.trainLabels_evre))
A.to_csv(OUT / "zincir_satirlari.csv", index=False)
for g in (0, 1):
    a = A[(A.trainLabels_evre == g) | (A.manifest_evre == g)]
    per[g] = {"kontrol_edilen": len(a), "eslesen": int(a.eslesti.sum()),
              "eksik_trainLabels": int((a.trainLabels_kayit == 0).sum()),
              "eksik_ham_dosya": int((~a.ham_dosya_ad_ve_var).sum()), "eksik_onbellek": int((~a.onbellek_ad_ve_var).sum()),
              "celiskili_evre_manifest": int((a.trainLabels_evre.notna() & (a.manifest_evre != a.trainLabels_evre)).sum()),
              "celiskili_evre_yukleyici": int((a.trainLabels_evre.notna() & (a.yukleyici_etiket != a.trainLabels_evre)).sum()),
              "celiskili_goz_veya_hasta": int((~a.goz_ad_ile_ayni | ~a.hasta_ad_ile_ayni).sum()),
              "birden_fazla_kayit": int(((a.trainLabels_kayit > 1) | (a.manifest_kayit > 1)).sum()),
              "yukleyici_baska_dosya": int((~a.yukleyici_dosya_ayni).sum()),
              "ref_1asama_listesinden": int(a.s1_listesi.sum()), "ek_goruntu": int((~a.s1_listesi).sum()),
              "yukleyici_goruntu_boyutlari": a.yukleyici_boyut.value_counts().to_dict()}
res["1_zincir"] = per

# 2) görüntü kimliği: 30 + 30, tahminsiz sabit tohum
rng = np.random.default_rng(SSEED)
samp = []
for g in (0, 1):
    pool = man[man.label == g].sort_values("image").reset_index(drop=True)
    samp.append(pool.iloc[np.sort(rng.choice(len(pool), NSAMP, replace=False))])
S = pd.concat(samp, ignore_index=True)
irows = []
for _, r in S.iterrows():
    used = cv2.imread(r.cached_path, cv2.IMREAD_COLOR)
    raw = cv2.imread(r.path, cv2.IMREAD_COLOR)
    regen = crop_pad_resize(raw, 392)
    ok, buf = cv2.imencode(".png", regen)
    regen_png = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    d = np.abs(used.astype(int) - regen_png.astype(int))
    corr = float(np.corrcoef(used.ravel().astype(float), regen_png.ravel().astype(float))[0, 1])
    sinif = "birebir" if d.max() == 0 else ("kodlama/boyutlandırma farkı" if (d.mean() < 2 and corr > 0.995) else "FARKLI FOTOĞRAF ŞÜPHESİ")
    alt = None
    if sinif != "birebir":  # olası diğer üretim yolu: yarı çözünürlükte okuma (drgrade.preprocess._one)
        r2 = crop_pad_resize(cv2.imread(r.path, cv2.IMREAD_REDUCED_COLOR_2), 392)
        alt = int(np.abs(used.astype(int) - r2.astype(int)).max())
    irows.append({"image": r.image, "evre": int(r.label), "s1_listesi": r.image in s1, "ham_boyut": "x".join(map(str, raw.shape)),
                  "max_fark": int(d.max()), "ort_fark": float(d.mean()), "korelasyon": corr, "sinif": sinif, "yari_cozunurluk_max_fark": alt})
I = pd.DataFrame(irows)
I.to_csv(OUT / "goruntu_kimligi_orneklem.csv", index=False)
res["2_goruntu_kimligi"] = {"tohum": SSEED, "evre_basina": NSAMP, "secim": "manifest evresine göre, ada göre sıralı havuzdan, tahminsiz",
                            "sonuc": {int(g): I[I.evre == g].sinif.value_counts().to_dict() for g in (0, 1)},
                            "max_fark_en_buyuk": int(I.max_fark.max()), "korelasyon_en_kucuk": float(I.korelasyon.min()),
                            "uretim": "cv2.imread(IMREAD_COLOR) → crop_pad_resize(392, eşik 10, INTER_AREA) → PNG; diske yazılmadı (bellekte)"}
save_json(json.loads(json.dumps(res, default=int)), OUT / "denetim.json")
print(json.dumps(res, ensure_ascii=False, indent=1, default=int))
