"""Bölge (yüksek çözünürlüklü karo) pilotu: veri bölmesi ve kilitli test listesi. Eğitim yok.

Çıktı: outputs/region_pilot/{veri_plani.csv, kilitli_test.csv, split_summary.json}
"""
import json
import time

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

OUT = resolve("outputs/region_pilot")
SEED, TEST_FRAC = 2037, 0.20


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "kilitli_test.csv").exists(), "kilitli liste zaten var"
    ns = pd.read_csv(resolve("outputs/eyepacs_new_split/final_split.csv"))
    tp = ns[ns.split == "train_pool"]
    pm = tp.groupby("patient_id").label.max()
    rng = np.random.default_rng(SEED)
    test = set()
    for _, ids in pm.groupby(pm):
        ids = rng.permutation(ids.index.to_numpy())
        test |= set(ids[: int(round(TEST_FRAC * len(ids)))])
    k = pd.read_csv(resolve("outputs/ref_512_layer/kume.csv"))
    ap = pd.read_csv(resolve("outputs/course_aptos_ft/aptos_split.csv"))
    rows = [
        tp[~tp.patient_id.isin(test)].assign(kaynak="eyepacs", rol="egitim", alt="yeni_havuz"),
        k[k.part == "ayar"].assign(kaynak="eyepacs", rol="egitim", alt="disk_ayar"),
        ap[ap.split == "train"].assign(kaynak="aptos", rol="egitim", alt="aptos_train"),
        k[k.part == "sakli"].assign(kaynak="eyepacs", rol="dogrulama", alt="disk_sakli"),
        ns[ns.split == "val_new"].assign(kaynak="eyepacs", rol="dogrulama", alt="val_new"),
        ap[ap.split == "val"].assign(kaynak="aptos", rol="dogrulama", alt="aptos_val"),
    ]
    cols = ["image", "patient_id", "label", "path", "kaynak", "rol", "alt"]
    plan = pd.concat([r[cols] for r in rows], ignore_index=True)
    lock = tp[tp.patient_id.isin(test)][["image", "patient_id", "label", "path"]].sort_values("image")
    # hasta bazında ayrıklık
    for a_ in ("egitim", "dogrulama"):
        assert not (set(plan[plan.rol == a_].patient_id) & set(lock.patient_id))
    ey = plan[plan.kaynak == "eyepacs"]
    assert not (set(ey[ey.rol == "egitim"].patient_id) & set(ey[ey.rol == "dogrulama"].patient_id))
    plan.to_csv(OUT / "veri_plani.csv", index=False)
    lock.to_csv(OUT / "kilitli_test.csv", index=False)
    cnt = {f"{r}/{a}": plan[(plan.rol == r) & (plan.alt == a)].label.value_counts().sort_index().to_dict()
           for r, a in plan[["rol", "alt"]].drop_duplicates().itertuples(index=False)}
    cnt_p = {f"{r}/{a}": int(plan[(plan.rol == r) & (plan.alt == a)].patient_id.nunique())
             for r, a in plan[["rol", "alt"]].drop_duplicates().itertuples(index=False)}
    s = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED, "goruntu_sayilari_evre": cnt, "hasta_sayilari": cnt_p,
         "kilitli_test": {"n": len(lock), "hasta": int(lock.patient_id.nunique()),
                          "evre": lock.label.value_counts().sort_index().to_dict(), "sha256": sha256_file(OUT / "kilitli_test.csv")},
         "veri_plani_sha256": sha256_file(OUT / "veri_plani.csv")}
    save_json(s, OUT / "split_summary.json")
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
