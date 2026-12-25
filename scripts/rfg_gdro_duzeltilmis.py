"""Ölçeği düzeltilmiş GroupDRO düzeltme pilotu (yalnız tohum 42, yalnız aday eğitilir).

TEK değişiklik (önceki rfg_gdro adayına göre): aday kaybı G * (q * gl).sum() yerine (q * gl).sum().
Aynı kalan: η = 0,01, q güncellemesi kayıptan ÖNCE (aynı batch'in detach grup kayıplarıyla), başlangıç = referans kopyası,
rfg_gdro batch dizisi ve eğitim listesi, optimizer/ısınma/artırma/AMP, 3.000 adım, son checkpoint.
Kontrol: rfg_gdro kontrol_s42 kayıtlı sonuçları (başlangıç ve batch kayıtları doğrulanarak) yeniden kullanılır.
Eski koşunun ön kaydı, kararı ve kapanışı (outputs/rfg_gdro) değiştirilmez.

  register | verify | train | report
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from drgrade.utils import resolve, save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_mix as M  # noqa: E402
import course_rfg_lr as L  # noqa: E402
import rfg_gdro as R  # noqa: E402
import rfg_kd as K  # noqa: E402

OUT = resolve("outputs/rfg_gdro_duzeltilmis")
OLD = R.OUT
SEED, THR, G, ETA, GAMMA = R.SEED, R.THR, R.G, R.ETA, R.GAMMA


def kayip(logits, y, gid, q, cond, eta):
    """Eğitimde kullanılan kayıp hesabının TEK kaynağı. Dönüş: (loss, gl, q_yeni)."""
    import torch
    logp = torch.log_softmax(logits.float(), 1).gather(1, y[:, None]).squeeze(1)
    per = -((1 - logp.exp()) ** GAMMA) * logp
    gl = torch.zeros(G, device=logits.device).index_add(0, gid, per) / torch.bincount(gid, minlength=G).float()
    if cond == "aday":
        with torch.no_grad():
            q = q * torch.exp(eta * gl.detach())
            q = q / q.sum()
        loss = (q * gl).sum()  # DÜZELTME: önceki koşuda G * (q * gl).sum()
    else:
        loss = gl.mean()
    return loss, gl, q


def old_checks():
    reg = json.load(open(OLD / "PREREGISTRATION.json", encoding="utf-8"))
    kd = json.load(open(OLD / "runs/kontrol_s42/DONE.json", encoding="utf-8"))
    ok = {"batch_dizisi_sha_kayitla_ayni": sha256_file(OLD / "batch_dizisi.npy") == reg["batch_dizisi"]["sha256"],
          "egitim_listesi_sha_kayitla_ayni": sha256_file(OLD / "egitim_listesi.csv") == reg["egitim_verisi"]["sha256"],
          "baslangic_sha_referans": sha256_file(R.START) == M.REF_SHA and reg["baslangic"]["sha256"] == M.REF_SHA,
          "kontrol_baslangic_kopya_sonra": kd["baslangic_kopya_sha256_sonra"] == M.REF_SHA,
          "kontrol_batch_birebir": bool(kd["batch_dizisi_ve_etiketler_birebir"]) and kd["steps"] == R.STEPS,
          "kontrol_final_sha": sha256_file(OLD / "runs/kontrol_s42/final.pt") == kd["final_sha256"],
          "referans_sha": sha256_file(M.REF_CKPT) == M.REF_SHA}
    assert all(ok.values()), ok
    return reg, ok


def cmd_register(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "PREREGISTRATION.json").exists()
    reg_old, ok = old_checks()
    reg = {"registered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": SEED,
           "tur": "ayrı düzeltme pilotu; eski rfg_gdro ön kaydı/kararı/kapanışı korunur",
           "tek_degisiklik": "aday kaybı G * (q * gl).sum() → (q * gl).sum()",
           "ayni_kalan": {"eta": ETA, "q0": "1/10", "q_sirasi": "kayıptan önce, aynı eğitim batch'inin detach grup kayıplarıyla",
                          "baslangic_sha256": M.REF_SHA, "batch_dizisi_sha256": reg_old["batch_dizisi"]["sha256"],
                          "egitim_listesi_sha256": reg_old["egitim_verisi"]["sha256"], "egitim_ayarlari": reg_old["iki_kosulda_ayni"],
                          "grup_kaybi": reg_old["grup_kaybi"], "checkpoint": reg_old["checkpoint_secimi"]},
           "kontrol": {"kaynak": "outputs/rfg_gdro/runs/kontrol_s42 (yeniden eğitilmez)", "dogrulama": ok},
           "dogrulama_egitimden_once": "kayip() ile aynı logitler + q = 0,1: aday kaybı = gl.mean(), logit gradyanları kontrolle eşit (tolerans), Σq = 1",
           "karar_kurali": reg_old["karar_kurali"], "yuzde80_asgari_dogru": R.NEED80,
           "ilerleme_sarti": reg_old["ilerleme_sarti"], "ayri_karar": reg_old["ayri_karar"],
           "ek_karsilastirma": "eski (ölçeği hatalı) adayla hücre farkları, yalnız bilgi",
           "kapali": "test yok, eşik taraması yok, başka tohum yok"}
    save_json(reg, OUT / "PREREGISTRATION.json")
    print(json.dumps(reg, ensure_ascii=False, indent=1))


def cmd_verify(a):
    import torch
    import course_res512 as X
    import drgrade.data as D
    from drgrade.utils import set_seed
    old_checks()
    df = pd.read_csv(OLD / "egitim_listesi.csv")
    seq = np.load(OLD / "batch_dizisi.npy")
    gid_all = R.group_of(df.kaynak, df.label)
    set_seed(SEED, True)
    cfg = X.cfg_for(R.SIZE, SEED, 4)
    dev = torch.device("cuda")
    m = K.load_model(R.START, dev).train()
    dsx = D.FundusDataset(df[["image", "label", "cached_path"]], D.build_transform(True, cfg))
    items = [dsx[int(j)] for j in seq[0]]
    x = torch.stack([t[0] for t in items]).to(dev)
    y = torch.as_tensor([int(t[1]) for t in items], device=dev)
    with torch.no_grad(), torch.autocast("cuda"):
        base = m(x).float()
    gid = torch.as_tensor(gid_all[seq[0]], device=dev)
    r = {}
    for cond in ("kontrol", "aday"):
        lg = base.clone().requires_grad_(True)
        loss, gl, q = kayip(lg, y, gid, torch.full((G,), 0.1, device=dev), cond, 0.0)
        loss.backward()
        r[cond] = (loss.item(), lg.grad.clone(), q, gl.detach())
    # gerçek η ile bir güncelleme: Σq = 1
    _, _, q_eta = kayip(base.clone(), y, gid, torch.full((G,), 0.1, device=dev), "aday", ETA)
    res = {"kontrol_kaybi": r["kontrol"][0], "aday_kaybi": r["aday"][0], "gl_mean": float(r["kontrol"][3].mean()),
           "oran": r["aday"][0] / r["kontrol"][0],
           "kayip_esit": bool(abs(r["aday"][0] - float(r["aday"][3].mean())) < 1e-6),
           "gradyan_maks_mutlak_fark": float((r["aday"][1] - r["kontrol"][1]).abs().max()),
           "gradyan_maks_mutlak": float(r["kontrol"][1].abs().max()),
           "gradyan_esit": bool(torch.allclose(r["aday"][1], r["kontrol"][1], rtol=1e-5, atol=1e-8)),
           "q_toplam_q01": float(r["aday"][2].sum()), "q_toplam_eta001": float(q_eta.sum()),
           "q_toplam_1": bool(abs(float(r["aday"][2].sum()) - 1) < 1e-6 and abs(float(q_eta.sum()) - 1) < 1e-6)}
    res["GECTI"] = res["kayip_esit"] and res["gradyan_esit"] and res["q_toplam_1"]
    save_json(res, OUT / "dogrulama.json")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    assert res["GECTI"]


def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader
    import course_res512 as X
    import drgrade.data as D
    from drgrade.evaluate import _predict_df
    from drgrade.utils import set_seed
    from course_res384_threshold import five_class
    assert json.load(open(OUT / "dogrulama.json", encoding="utf-8"))["GECTI"]
    old_checks()
    rd = OUT / "runs" / f"aday_s{SEED}"
    assert not (rd / "DONE.json").exists()
    rd.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OLD / "egitim_listesi.csv")
    seq = np.load(OLD / "batch_dizisi.npy")
    gid_all = R.group_of(df.kaynak, df.label)
    set_seed(SEED, True)
    cfg = X.cfg_for(R.SIZE, SEED, 4)
    dev = torch.device("cuda")
    m = K.load_model(R.START, dev)
    groups = [{"params": list(m.backbone.parameters()), "lr": L.LR_BACKBONE}, {"params": list(m.head.parameters()), "lr": L.LR_HEAD}]
    opt = torch.optim.AdamW(groups, lr=L.LR_HEAD, weight_decay=1e-2)
    base = [L.LR_BACKBONE, L.LR_HEAD]
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(D.FundusDataset(df[["image", "label", "cached_path"]], D.build_transform(True, cfg)), batch_sampler=[list(b) for b in seq],
                        num_workers=4, pin_memory=True, worker_init_fn=D._seed_worker, generator=g, persistent_workers=True)
    ds = K.dev_sets()
    q = torch.full((G,), 1.0 / G, device=dev)

    def evaluate(step):
        m.eval()
        out = {k: _predict_df(m, d[["image", "label", "cached_path", "patient_id"]], "softmax", cfg, dev, True).set_index("image").loc[d.image].reset_index()
               for k, d in ds.items()}
        m.train()
        h = {"step": step}
        for k, o in out.items():
            yy, p = o.y_true.to_numpy(), five_class(o, THR)
            h[f"{k}_dogru"] = [int(((yy == c) & (p == c)).sum()) for c in range(5)]
        return h, out
    hist, step, t0, ok = [], 0, time.time(), True
    acc_gl = torch.zeros(G, device=dev)
    lab = df.label.to_numpy()
    m.train()
    for x, y, idx in loader:
        if step < R.WARMUP:
            for gr, b in zip(opt.param_groups, base):
                gr["lr"] = b * (step + 1) / R.WARMUP
        ii = idx.numpy()
        ok &= bool((ii == seq[step]).all()) and bool((y.numpy() == lab[seq[step]]).all())
        gid = torch.as_tensor(gid_all[ii], device=dev)
        opt.zero_grad(set_to_none=True)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda"):
            logits = m(x)
        loss, gl, q = kayip(logits, y, gid, q, "aday", ETA)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        acc_gl += gl.detach()
        step += 1
        if step % R.EVAL_EVERY == 0:
            h, _ = evaluate(step)
            h["grup_kaybi_ort"] = (acc_gl / R.EVAL_EVERY).tolist()
            h["q"] = q.tolist()
            acc_gl.zero_()
            hist.append(h)
            print(f"[aday-duz] adım {step} EyePACS {h['eyepacs_dogru']} APTOS {h['aptos_dogru']} q_maks {max(h['q']):.3f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(hist).to_json(rd / "history.json", orient="records", force_ascii=False, indent=1)
    assert step == R.STEPS and ok
    torch.save({"model": m.state_dict(), "step": step, "cond": "aday_duzeltilmis", "seed": SEED, "q": q.cpu()}, rd / "final.pt")
    _, out = evaluate(step)
    for k, o in out.items():
        o.to_csv(rd / f"gelistirme_{k}.csv", index=False)
    save_json({"cond": "aday_duzeltilmis", "steps": step, "batch_dizisi_ve_etiketler_birebir": ok, "final_sha256": sha256_file(rd / "final.pt"),
               "q_son": q.tolist(), "seconds": round(time.time() - t0), "referans_sha256_sonra": sha256_file(M.REF_CKPT),
               "baslangic_kopya_sha256_sonra": sha256_file(R.START), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, rd / "DONE.json")
    assert sha256_file(M.REF_CKPT) == M.REF_SHA


def cmd_report(a):
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    from course_res384_threshold import five_class
    ds = K.dev_sets()
    src = {"aday_duz": {k: OUT / f"runs/aday_s{SEED}/gelistirme_{k}.csv" for k in R.SRC},
           "kontrol": {k: OLD / f"runs/kontrol_s{SEED}/gelistirme_{k}.csv" for k in R.SRC},
           "referans": {k: resolve(f"outputs/rfg_eyemix/referans_val_{k}.csv") for k in R.SRC},
           "aday_eski": {k: OLD / f"runs/aday_s{SEED}/gelistirme_{k}.csv" for k in R.SRC}}
    rows, sec, mins = [], {}, {}
    for mn, fs in src.items():
        sec[mn] = {}
        for k, f in fs.items():
            o = pd.read_csv(f).set_index("image").loc[ds[k].image].reset_index()
            assert (o.y_true.to_numpy() == ds[k].label.to_numpy()).all()
            y, p = o.y_true.to_numpy(), five_class(o, THR)
            for c in range(5):
                n, d = int((y == c).sum()), int(((y == c) & (p == c)).sum())
                rows.append({"model": mn, "kaynak": k, "evre": c, "dogru": d, "toplam": n, "recall": d / n,
                             "yuzde80e_kalan": max(0, R.NEED80[k][c] - d)})
            sec[mn][k] = {"dogruluk": float((y == p).mean()), "QWK": float(cohen_kappa_score(y, p, weights="quadratic")),
                          "makro_AUC_ovr": float(roc_auc_score(y, o[K.P].to_numpy(), multi_class="ovr", average="macro"))}
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sonuc_tablosu_s42.csv", index=False)
    for mn in src:
        t = T[T.model == mn]
        w = t.loc[t.recall.idxmin()]
        mins[mn] = {"min_recall": float(w.recall), "hucre": f"{w.kaynak} evre {int(w.evre)}", "dogru": f"{int(w.dogru)}/{int(w.toplam)}",
                    "yuzde80e_kalan": int(w.yuzde80e_kalan), "toplam_kalan": int(t.yuzde80e_kalan.sum()), "hucre80": int((t.recall >= 0.8).sum())}
    ad = T[(T.model == "aday_duz") & (T.kaynak == "aptos")].set_index("evre").dogru
    S1 = mins["aday_duz"]["min_recall"] >= mins["kontrol"]["min_recall"] + R.MARGIN - 1e-12
    S2 = mins["aday_duz"]["min_recall"] >= mins["referans"]["min_recall"] + R.MARGIN - 1e-12
    S3 = bool(ad[0] >= R.NEED80["aptos"][0] and ad[2] >= R.NEED80["aptos"][2])
    piv = T.pivot_table(index=["kaynak", "evre"], columns="model", values="dogru")
    fark = (piv["aday_duz"] - piv["aday_eski"]).astype(int)
    done = json.load(open(OUT / f"runs/aday_s{SEED}/DONE.json", encoding="utf-8"))
    dec = {"seed": SEED, "S1_aday_vs_kontrol": bool(S1), "S2_aday_vs_referans": bool(S2), "S3_APTOS_e0_e2_80": S3,
           "pilot_ilerledi": bool(S1 and S2 and S3), "on_hucre_80": {mn: mins[mn]["hucre80"] == 10 for mn in src},
           "en_zayif": mins, "ikincil": sec, "duzeltilmis_eksi_eski_dogru": {f"{k}_{c}": int(v) for (k, c), v in fark.items()},
           "q_son_aday_duz": done["q_son"], "not": "geliştirme doğrulaması; test yok; eşik taraması yok; tek tohum",
           "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(json.loads(json.dumps(dec, default=float)), OUT / "KARAR_s42.json")
    T["s"] = T.dogru.astype(str) + "/" + T.toplam.astype(str) + " (" + (100 * T.recall).round(1).astype(str) + "; kalan " + T.yuzde80e_kalan.astype(str) + ")"
    pd.set_option("display.width", 250)
    print(T.pivot_table(index=["kaynak", "evre"], columns="model", values="s", aggfunc="first")[list(src)].to_string())
    print(json.dumps({k: v for k, v in dec.items() if k != "decided_at"}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "verify", "train", "report"])
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
