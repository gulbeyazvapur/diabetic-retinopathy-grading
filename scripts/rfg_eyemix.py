"""RETFound-Green temel ağırlıklarından iki koşul: kontrol (yalnız EyePACS) ↔ aday (EyePACS + APTOS), tohum 42.

Referans (APTOS ince ayarlı RETFound-Green, bf4829fa…) ve 0,1290 eşikli kuralı DEĞİŞMEZ; yalnızca doğrulamada
karşılaştırma için tahmin alınır. Yeni koşular outputs/rfg_eyemix/runs altına yazılır.

Kapalı / kullanılmayan kümeler (eğitim, eşik, model seçimi dışında):
  - 940 APTOS testi, 1.000 görüntülük dengeli EyePACS ek testi: yalnızca kopya taramasında piksel okunur
    (eğitim görüntüsü bunlardan birinin kopyasıysa eğitimden çıkarılır); tahmin alınmaz.
  - Bölge pilotunun kilitli testi (1.662): okunmaz. Hasta ayrıklığı numarayla doğrulanır.
  - DeepDRiD indirilmez.

  data | cache | register | train --cond {kontrol,aday} --seed N | report
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import load_config, resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import course_res384 as R  # noqa: E402
import course_rfg as C  # noqa: E402
import course_rfg_lr as L  # noqa: E402

OUT = resolve("outputs/rfg_eyemix")
CACHE = Path("C:/dr_data/processed/rfg_eyemix")
PLAN = resolve("outputs/region_pilot/veri_plani.csv")
PLAN_SHA = "6257442e"  # önek; tam değer split_summary.json'da
LOCKED = resolve("outputs/region_pilot/kilitli_test.csv")
EXTRA = resolve("outputs/eyepacs_test_extra/kilitli_ek_test.csv")
APTOS_SPLIT = resolve("outputs/course_aptos_ft/aptos_split.csv")
FROZEN_FT = resolve("outputs/course_aptos_ft/FROZEN.json")
SIZE = 392
STEPS, EVAL_EVERY, WARMUP, BATCH = 3000, 150, 150, 16
MIX = {"kontrol": (16, 0), "aday": (12, 4)}          # (EyePACS, APTOS) her batch'te
GUARD = {"aptos_e0": 181, "aptos_e2": 76}            # course_mix / bölge pilotu ile aynı (APTOS doğrulama 183 / 91)
MARGIN = 0.05                                        # umut verici aday için referansa göre en düşük evre recall artışı
P = M.P


# ---------------------------------------------------------------- veri
def cmd_data(a):
    from drgrade.dedup import scan_cross_dataset
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "veri.csv").exists(), "veri listesi zaten var"
    assert sha256_file(PLAN).startswith(PLAN_SHA)
    p = pd.read_csv(PLAN)
    tr = p[p.rol == "egitim"].copy()
    va = p[p.rol == "dogrulama"].copy()
    ap = pd.read_csv(APTOS_SPLIT)
    ex = pd.read_csv(EXTRA)
    lk = pd.read_csv(LOCKED)
    # hasta ayrıklığı (EyePACS; numarayla)
    e_tr, e_va = set(tr[tr.kaynak == "eyepacs"].patient_id), set(va[va.kaynak == "eyepacs"].patient_id)
    assert not (e_tr & e_va) and not (e_tr & set(lk.patient_id)) and not (e_va & set(lk.patient_id))
    assert not ((e_tr | e_va) & set(ex.patient_id))
    assert not (set(tr.image) & set(ap[ap.split == "test"].image)) and not (set(va.image) & set(ap[ap.split == "test"].image))
    # kopya taraması: aday = eğitim görüntüleri; referans = doğrulama + APTOS testi + EyePACS ek testi (piksel; tahmin yok)
    held = pd.concat([
        va[["image", "path", "label"]].assign(split=va.alt, patient_id=va.patient_id),
        ap[ap.split == "test"][["image", "path", "label"]].assign(split="aptos_test_940", patient_id=-1),
        ex.assign(path=[f"C:/dr_data/raw/eyepacs_test_selected/{i}.jpeg" for i in ex.image], label=ex.evre,
                  split="eyepacs_ek_test_1000")[["image", "path", "label", "split", "patient_id"]]], ignore_index=True)
    d = load_config("configs/course_res384.yaml")["data"]["dedup"]
    kw = dict(phash_strict=int(d["phash_strict"]), phash_candidate=int(d["phash_candidate"]), ncc_threshold=float(d["ncc_threshold"]),
              top_k=int(d["top_k"]), workers=8, internal_check=False)
    scan_cross_dataset(held, tr[["image", "label", "path"]], OUT / "kopya_tarama", **kw)
    rm = pd.read_csv(OUT / "kopya_tarama/aptos_removed.csv")
    bad = set(rm.aptos_image)
    tr["kopya_disi"] = ~tr.image.isin(bad)
    veri = pd.concat([tr[tr.kopya_disi].drop(columns="kopya_disi"), va], ignore_index=True)
    veri.to_csv(OUT / "veri.csv", index=False)

    def counts(df):
        out = {}
        for g in range(5):
            s = df[df.label == g]
            out[g] = {"goruntu": int(len(s)), "hasta": int(s.patient_id.nunique()) if (s.patient_id >= 0).all() else None}
        return out
    rep = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "kaynak_plan": str(PLAN.relative_to(resolve("."))),
           "kaynak_plan_sha256": sha256_file(PLAN),
           "kopya_kurali": "MD5 ya da pHash ≤ 2 ya da (Hamming ≤ 12 ve NCC ≥ 0,90); eğitim görüntüsü elenir",
           "kopya_referans_kumeleri": held.split.value_counts().to_dict(),
           "kopya_elenen_egitim": {"toplam": len(bad),
                                   "kaynak_evre": {f"{k}_e{g}": int(n) for (k, g), n in rm.assign(k=rm.aptos_image.map(tr.set_index("image").kaynak))
                                                   .groupby(["k", "aptos_label"]).size().items()},
                                   "eslesen_kume": rm.eyepacs_split.value_counts().to_dict(),
                                   "ncc_ge_090": int((rm.ncc_highpass >= 0.90).sum())},
           "sayilar": {f"{r}/{k}": counts(veri[(veri.rol == r) & (veri.kaynak == k)]) for r in ("egitim", "dogrulama")
                       for k in ("eyepacs", "aptos")},
           "hasta_toplam": {f"{r}/{k}": (int(veri[(veri.rol == r) & (veri.kaynak == k)].patient_id.nunique()) if k == "eyepacs" else None)
                            for r in ("egitim", "dogrulama") for k in ("eyepacs", "aptos")},
           "aptos_hasta_notu": "APTOS'ta hasta kimliği yok; birim görüntü",
           "hasta_ayrikligi": "EyePACS eğitim ∩ doğrulama ∩ bölge kilitli testi ∩ ek test = ∅ (numarayla, assert)",
           "bolge_kilitli_test": "okunmadı; yalnız hasta numaraları karşılaştırıldı",
           "veri_sha256": sha256_file(OUT / "veri.csv")}
    et = veri[(veri.rol == "egitim") & (veri.kaynak == "eyepacs")].label.value_counts()
    rep["evre_1_3_4_en_az_200"] = {g: int(et.get(g, 0)) for g in (1, 3, 4)}
    assert all(et.get(g, 0) >= 200 for g in (1, 3, 4))
    save_json(rep, OUT / "veri_ozet.json")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


def frames():
    v = pd.read_csv(OUT / "veri.csv")
    v["cached_path"] = [str(CACHE / str(SIZE) / f"{i}.png") for i in v.image]
    g = {(r, k): v[(v.rol == r) & (v.kaynak == k)].reset_index(drop=True) for r in ("egitim", "dogrulama") for k in ("eyepacs", "aptos")}
    for d in g.values():
        d["patient_id"] = d.patient_id.fillna(-1).astype(int)
    return g


def cmd_cache(a):
    v = pd.read_csv(OUT / "veri.csv")
    R.CACHE, R.RES = CACHE, [SIZE]
    t0 = time.time()
    R.cache_both(v[["image", "path"]])
    miss = int(sum(not os.path.exists(CACHE / str(SIZE) / f"{i}.png") for i in v.image))
    save_json({"n": len(v), "eksik": miss, "saniye": round(time.time() - t0)}, OUT / "cache_report.json")
    print("eksik", miss)
    assert miss == 0


# ---------------------------------------------------------------- değerlendirme yardımcıları
def per_source(y, p):
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, p), 1)
    rec = [float(cm[g, g] / cm[g].sum()) for g in range(5)]
    prec = [float(cm[g, g] / cm[:, g].sum()) if cm[:, g].sum() else 0.0 for g in range(5)]
    return cm, rec, prec


def summarize(ye, pe, ya, pa):
    cme, re_, pre = per_source(ye, pe)
    cma, ra, pra = per_source(ya, pa)
    from sklearn.metrics import cohen_kappa_score
    return {"eyepacs_cm": cme.tolist(), "eyepacs_recall": re_, "eyepacs_precision": pre, "eyepacs_min_recall": min(re_),
            "eyepacs_macro_recall": float(np.mean(re_)), "eyepacs_acc": float((ye == pe).mean()),
            "eyepacs_qwk": float(cohen_kappa_score(ye, pe, weights="quadratic")),
            "aptos_cm": cma.tolist(), "aptos_recall": ra, "aptos_precision": pra, "aptos_min_recall": min(ra),
            "aptos_macro_recall": float(np.mean(ra)), "aptos_acc": float((ya == pa).mean()),
            "aptos_qwk": float(cohen_kappa_score(ya, pa, weights="quadratic")),
            "guard_ok": bool(cma[0, 0] >= GUARD["aptos_e0"] and cma[2, 2] >= GUARD["aptos_e2"])}


def sampler_probs(labels):
    n = np.bincount(labels, minlength=5).astype(float)
    q = np.sqrt(n)
    return (q / q.sum()).tolist()


class SqrtSampler:
    """Her batch: n_e EyePACS + n_a APTOS. Kaynak içinde her yuva için evre, kaynağın evre sayılarının karekökü ile orantılı
    olasılıkla çekilir; evre içinde tohumlu iadesiz karıştırma (tükenince yeniden karıştırma). Kayıpta sınıf ağırlığı yok."""

    def __init__(self, lab_e, lab_a, n_e, n_a, steps, seed):
        self.rng = np.random.default_rng(seed)
        self.src = []
        off = 0
        for lab, k in ((lab_e, n_e), (lab_a, n_a)):
            lab = np.asarray(lab)
            self.src.append((k, np.array(sampler_probs(lab)), {g: np.where(lab == g)[0] + off for g in range(5)}))
            off += len(lab)
        self.steps = steps

    def __iter__(self):
        streams = {}

        def nxt(si, g, idx):
            key = (si, g)
            if key not in streams or not streams[key]:
                streams[key] = list(self.rng.permutation(idx))
            return int(streams[key].pop())
        for _ in range(self.steps):
            b = []
            for si, (k, pr, by) in enumerate(self.src):
                for g in self.rng.choice(5, size=k, p=pr):
                    b.append(nxt(si, int(g), by[int(g)]))
            yield b

    def __len__(self):
        return self.steps


def ref_val():
    """Referansın doğrulama tahminleri (yalnız okuma; 0,1290 eşikli kural + bilgi için argmax)."""
    import torch
    from course_res384_threshold import five_class
    from drgrade.evaluate import _predict_df
    import course_res512 as X
    f = frames()
    ft = json.load(open(FROZEN_FT, encoding="utf-8"))
    thr = ft["conditions"]["3_ince_ayarli_APTOS_dogrulama_esigi"]["threshold"]
    assert sha256_file(M.REF_CKPT) == M.REF_SHA
    C.patch_norm()
    dev = torch.device("cuda")
    m = C.make_model_class()(load=False)
    m.load_state_dict(torch.load(M.REF_CKPT, map_location="cpu", weights_only=False)["model"], strict=True)
    m = m.to(dev).eval()
    cfg = X.cfg_for(SIZE, 42, 4)
    out = {}
    for k in ("eyepacs", "aptos"):
        d = f[("dogrulama", k)]
        o = _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True)
        o = o.set_index("image").loc[d.image].reset_index()
        o["pred_esikli"] = five_class(o, thr)
        o["pred_argmax"] = o[P].to_numpy().argmax(1)
        o.to_csv(OUT / f"referans_val_{k}.csv", index=False)
        out[k] = o
    res = {}
    for rule in ("pred_esikli", "pred_argmax"):
        res[rule] = summarize(out["eyepacs"].y_true.to_numpy(), out["eyepacs"][rule].to_numpy(),
                              out["aptos"].y_true.to_numpy(), out["aptos"][rule].to_numpy())
    return res, thr


def cmd_register(a):
    assert not (OUT / "PREREGISTRATION.json").exists()
    assert json.load(open(OUT / "cache_report.json", encoding="utf-8"))["eksik"] == 0
    assert sha256_file(C.WEIGHTS) == C.WEIGHTS_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    f = frames()
    ref, thr = ref_val()
    vo = json.load(open(OUT / "veri_ozet.json", encoding="utf-8"))
    le, la = f[("egitim", "eyepacs")].label.to_numpy(), f[("egitim", "aptos")].label.to_numpy()
    rmin = ref["pred_esikli"]["eyepacs_min_recall"]
    reg = {
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "amac": "beş evrenin her birinde ≥ %80 recall (uzun vadeli); bu deney: EyePACS en düşük evre recall'unu yükseltmek",
        "baslangic": {"agirlik": str(C.WEIGHTS), "sha256": C.WEIGHTS_SHA,
                      "not": "RETFound-Green temel (ön eğitimli) omurga, iki koşulda aynı; sınıflandırma başlığı tohumla rastgele"},
        "referans_degismez": {"checkpoint": str(M.REF_CKPT.relative_to(resolve("."))), "sha256": M.REF_SHA,
                              "kural": "0,1290 eşikli (FROZEN.json)", "esik": thr},
        "kosullar": {"kontrol": "her batch 16 EyePACS eğitim görüntüsü",
                     "aday": "her batch 12 EyePACS + 4 APTOS eğitim görüntüsü (karışım oranı sabit %75 / %25)"},
        "karisim_gerekcesi": "APTOS eğitim kümesi küçük (1.058); %25 pay 3.000 adımda ~11 APTOS turu eder. APTOS koruma "
                             "sınırları için yeterli APTOS örneği, EyePACS payını yarıya düşürmeden.",
        "iki_kosulda_ayni": {
            "adim": STEPS, "degerlendirme_araligi": EVAL_EVERY, "isinma": WARMUP, "batch": BATCH, "img_size": SIZE,
            "on_isleme": "orijinal → siyah kenar kırpma → kare dolgu → INTER_AREA 392; normalizasyon 0,5/0,5",
            "kayip": "Focal γ=2, sınıf ağırlığı YOK (sert ters sınıf ağırlığı kullanılmaz)",
            "ornekleme": "kaynak içinde evre olasılığı √(evre sayısı) ile orantılı (yumuşak dengeleme); evre içinde iadesiz",
            "ornekleme_olasiliklari": {"eyepacs": sampler_probs(le), "aptos": sampler_probs(la)},
            "optimizer": f"AdamW omurga {L.LR_BACKBONE}, başlık {L.LR_HEAD}, wd 1e-2; {WARMUP} adım doğrusal ısınma, sonra sabit; "
                         "plato ve erken durdurma yok (eşit bütçe)",
            "artirma": "hflip + 15° döndürme", "amp": True, "karar_kurali": "en yüksek skorlu evre (eşik yok)"},
        "veri": {"veri_sha256": vo["veri_sha256"], "sayilar": vo["sayilar"], "hasta_toplam": vo["hasta_toplam"],
                 "kopya_elenen_egitim": vo["kopya_elenen_egitim"]},
        "checkpoint_secimi": {
            "olcut": "her 150 adımda EyePACS doğrulamasında (1.899) beş evrenin recall'u; en düşük evre recall'u en büyük olan adım; "
                     "eşitlikte EyePACS makro recall, sonra erken adım. Adım 0 değerlendirilmez.",
            "aday_kisiti": f"aday için yalnızca APTOS doğrulamada evre 0 ≥ {GUARD['aptos_e0']}/183 VE evre 2 ≥ {GUARD['aptos_e2']}/91 "
                           "olan adımlar seçilebilir; hiçbiri yoksa aday başarısız",
            "kontrol": "APTOS kısıtı yok (APTOS yalnızca raporlanır)",
            "esik_ayari": "yok"},
        "referans_dogrulama": {"esikli": ref["pred_esikli"], "argmax_bilgi": ref["pred_argmax"]},
        "karar_tohum42": {
            "umut_verici_aday": [
                "uygun (APTOS koruma sınırlarını sağlayan) seçilmiş adım var",
                f"aday EyePACS en düşük evre recall'u ≥ referansınki + {MARGIN} (referans 0,1290 kuralı: {rmin:.4f} → "
                f"≥ {rmin + MARGIN:.4f})",
                "aday EyePACS en düşük evre recall'u > kontrolünki"],
            "sonuc": "hepsi sağlanırsa sonuçlar paylaşılır ve 43/44 için onay beklenir; biri sağlanmazsa final model mevcut referans "
                     "(0,885 QWK) olarak kalır",
            "izlenen_hatalar": "EyePACS ve APTOS'ta evre 2→1, 3→2, 4→2, 4→3 sayıları"},
        "kapali_kumeler": "940 APTOS testi ve 1.000 EyePACS ek testi eğitim/eşik/seçimde kullanılmaz (yalnızca kopya taramasında "
                          "piksel okundu); bölge pilotu kilitli testi okunmaz; DeepDRiD indirilmez",
        "iddia_kurali": "her evrede %80'e ulaşıldığı yalnızca daha önce açılmamış bir testte ölçülürse söylenir"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps({k: reg[k] for k in ("kosullar", "checkpoint_secimi", "karar_tohum42")}, ensure_ascii=False, indent=1))
    r = ref["pred_esikli"]
    print("referans EyePACS recall", [round(x, 3) for x in r["eyepacs_recall"]], "APTOS doğru", np.diag(r["aptos_cm"]).tolist())


# ---------------------------------------------------------------- eğitim
def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader

    import course_res512 as X
    import drgrade.data as D
    from drgrade.evaluate import _predict_df
    from drgrade.losses import build_loss
    from drgrade.utils import set_seed
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    assert sha256_file(C.WEIGHTS) == C.WEIGHTS_SHA and sha256_file(M.REF_CKPT) == M.REF_SHA
    assert sha256_file(OUT / "veri.csv") == reg["veri"]["veri_sha256"]
    cond, seed = a.cond, a.seed
    n_e, n_a = MIX[cond]
    rd = OUT / "runs" / f"{cond}_s{seed}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    f = frames()
    e_tr, a_tr, e_va, a_va = f[("egitim", "eyepacs")], f[("egitim", "aptos")], f[("dogrulama", "eyepacs")], f[("dogrulama", "aptos")]
    C.patch_norm()
    set_seed(seed, True)
    cfg = X.cfg_for(SIZE, seed, 4)
    dev = torch.device("cuda")
    m = C.make_model_class()(load=True).to(dev)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD]
    crit = build_loss("focal", None, cfg["train"]).to(dev)
    scaler = torch.amp.GradScaler("cuda")
    cols = ["image", "label", "cached_path"]
    df = pd.concat([e_tr[cols], a_tr[cols]], ignore_index=True)
    mk = lambda: SqrtSampler(e_tr.label.to_numpy(), a_tr.label.to_numpy(), n_e, n_a, STEPS, seed)  # noqa: E731
    comp = np.concatenate(list(mk()))
    save_json({"n_batches": STEPS, "eyepacs_cekilen": int((comp < len(e_tr)).sum()), "aptos_cekilen": int((comp >= len(e_tr)).sum()),
               "evre_sayilari": pd.Series(df.label.to_numpy()[comp]).value_counts().sort_index().to_dict(),
               "farkli_goruntu": int(len(np.unique(comp)))}, rd / "batch_composition.json")
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(D.FundusDataset(df, D.build_transform(True, cfg)), batch_sampler=mk(), num_workers=4,
                        pin_memory=True, worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)

    def evaluate(step):
        m.eval()
        oe = _predict_df(m, e_va[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[e_va.image].reset_index()
        oa = _predict_df(m, a_va[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[a_va.image].reset_index()
        m.train()
        h = summarize(oe.y_true.to_numpy(), oe[P].to_numpy().argmax(1), oa.y_true.to_numpy(), oa[P].to_numpy().argmax(1))
        return {"step": step, **h}, oe, oa
    hist, best, best_free, step, run_loss, t0 = [], None, None, 0, 0.0, time.time()
    m.train()
    for x, y, idx in loader:
        if step < WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / WARMUP
        opt.zero_grad(set_to_none=True)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda"):
            logits = m(x)
        loss = crit(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        run_loss += loss.item()
        step += 1
        if step % EVAL_EVERY == 0:
            h, oe, oa = evaluate(step)
            h["train_loss"] = run_loss / EVAL_EVERY
            run_loss = 0.0
            hist.append(h)
            key = (h["eyepacs_min_recall"], h["eyepacs_macro_recall"], -step)
            eligible = h["guard_ok"] or cond == "kontrol"
            if eligible and (best is None or key > best[0]):
                best = (key, step)
                torch.save({"model": m.state_dict(), "step": step, "cond": cond, "seed": seed}, rd / "best.pt")
                oe.to_csv(rd / "best_val_eyepacs.csv", index=False)
                oa.to_csv(rd / "best_val_aptos.csv", index=False)
            if best_free is None or key > best_free[0]:
                best_free = (key, step)
            print(f"[{cond} s{seed}] adım {step} kayıp {h['train_loss']:.4f} EyePACS recall "
                  f"{[round(v, 2) for v in h['eyepacs_recall']]} min {h['eyepacs_min_recall']:.3f} | APTOS doğru "
                  f"{np.diag(h['aptos_cm']).tolist()} koruma {h['guard_ok']} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    save_json({"cond": cond, "seed": seed, "best_step": best[1] if best else None, "best_key": list(best[0]) if best else None,
               "kisitsiz_en_iyi_adim_bilgi": best_free[1], "steps": step,
               "sha256": sha256_file(rd / "best.pt") if best else None, "seconds": round(time.time() - t0),
               "referans_sha256_sonra": sha256_file(M.REF_CKPT), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")


# ---------------------------------------------------------------- rapor
def cmd_report(a):
    reg = json.load(open(OUT / "PREREGISTRATION.json", encoding="utf-8"))
    ref = reg["referans_dogrulama"]["esikli"]
    seed = a.seed or 42
    H = {"referans": ref}
    done = {}
    for cond in ("kontrol", "aday"):
        rd = OUT / "runs" / f"{cond}_s{seed}"
        dn = json.load(open(rd / "DONE.json", encoding="utf-8"))
        done[cond] = dn
        if dn["best_step"] is not None:
            H[cond] = [x for x in json.load(open(rd / "history.json", encoding="utf-8")) if x["step"] == dn["best_step"]][0]
    rows = []
    for name, h in H.items():
        for src in ("eyepacs", "aptos"):
            cm = np.array(h[f"{src}_cm"])
            for g in range(5):
                rows.append({"model": name, "kaynak": src, "evre": g, "dogru": int(cm[g, g]), "toplam": int(cm[g].sum()),
                             "recall": cm[g, g] / cm[g].sum(), "tahmin": int(cm[:, g].sum()),
                             "precision": cm[g, g] / cm[:, g].sum() if cm[:, g].sum() else np.nan})
    pd.DataFrame(rows).to_csv(OUT / f"evre_tablosu_s{seed}.csv", index=False)
    summ, errs = {}, {}
    for name, h in H.items():
        summ[name] = {k: h[k] for k in ("eyepacs_acc", "eyepacs_macro_recall", "eyepacs_min_recall", "eyepacs_qwk",
                                        "aptos_acc", "aptos_macro_recall", "aptos_min_recall", "aptos_qwk", "guard_ok")}
        summ[name]["adim"] = h.get("step")
        errs[name] = {}
        for src in ("eyepacs", "aptos"):
            cm = np.array(h[f"{src}_cm"])
            errs[name][src] = {"2→1": int(cm[2, 1]), "3→2": int(cm[3, 2]), "4→2": int(cm[4, 2]), "4→3": int(cm[4, 3])}
    rmin = ref["eyepacs_min_recall"]
    cand = H.get("aday")
    cond_ok = {"uygun_adim_var": cand is not None,
               "aday_min_ge_ref_plus_margin": bool(cand is not None and cand["eyepacs_min_recall"] >= rmin + MARGIN),
               "aday_min_gt_kontrol": bool(cand is not None and "kontrol" in H and cand["eyepacs_min_recall"] > H["kontrol"]["eyepacs_min_recall"])}
    dec = {"seed": seed, "kosullar": cond_ok, "ozet": summ, "izlenen_hatalar": errs,
           "referans_sha256_simdi": sha256_file(M.REF_CKPT), "referans_sha256_beklenen": M.REF_SHA,
           "karar": ("UMUT VERİCİ ADAY: sonuçlar paylaşılır, 43/44 için onay beklenir" if all(cond_ok.values())
                     else "ADAY ŞARTLARI SAĞLAMADI: final model mevcut referans (0,1290 kurallı, APTOS testi QWK 0,885)"),
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S"), "egitim_suresi_s": {k: v["seconds"] for k, v in done.items()}}
    save_json(dec, OUT / f"KARAR_s{seed}.json")
    t = pd.DataFrame(rows)
    t["s"] = t.apply(lambda r: f"{r.dogru}/{r.toplam} r{r.recall:.2f} p{r.precision:.2f}", axis=1)
    pd.set_option("display.width", 250)
    print(t.pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first").to_string())
    print(json.dumps(dec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "cache", "register", "train", "report"])
    ap.add_argument("--cond", choices=list(MIX))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"data": cmd_data, "cache": cmd_cache, "register": cmd_register, "train": cmd_train, "report": cmd_report}[a.cmd](a)
