"""Dondurulmuş modellerle kilitli EyePACS iç testi ve APTOS dış testinde tahmin üretimi.

Dondurma kaydı (frozen/FROZEN.json): her koşulun best.pt SHA-256'sı, manifesto
parmak izleri ve zaman damgası. Kayıt oluştuktan sonra bir checkpoint değişirse
değerlendirme reddedilir (test sonuçlarına bakıp yeniden ayar yapmayı engeller).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import torch

from .conditions import condition_id, priority_order
from .data import make_loader
from .models import DRModel
from .split import manifest_fingerprint
from .train import load_eyepacs_manifest, predict
from .utils import load_json, out_dir, save_json, sha256_file


def completed_runs(cfg: dict) -> list[tuple[str, str, Path]]:
    runs = []
    for b, l in priority_order():
        rd = out_dir(cfg, "runs", condition_id(b, l))
        if (rd / "DONE.json").exists() and (rd / "best.pt").exists():
            runs.append((b, l, rd))
    return runs


def freeze(cfg: dict, refreeze: bool = False) -> dict:
    fdir = out_dir(cfg, "frozen")
    fpath = fdir / "FROZEN.json"
    runs = completed_runs(cfg)
    current = {condition_id(b, l): sha256_file(rd / "best.pt") for b, l, rd in runs}
    if fpath.exists() and not refreeze:
        rec = load_json(fpath)
        for cid, h in rec["checkpoints"].items():
            if cid in current and current[cid] != h:
                raise SystemExit(f"{cid} checkpoint'i dondurulduktan sonra değişmiş. "
                                 "Test sonucuna göre yeniden ayar yapılmamalı. (Bilinçliyse --refreeze)")
        new = {k: v for k, v in current.items() if k not in rec["checkpoints"]}
        if new:
            rec["checkpoints"].update(new)
            rec.setdefault("appended", []).append({"at": time.strftime("%F %T"), "conditions": list(new)})
            save_json(rec, fpath)
        return rec
    m = load_eyepacs_manifest(cfg)
    ext = pd.read_csv(out_dir(cfg, "manifests") / "aptos_external_manifest.csv")
    rec = {"frozen_at": time.strftime("%F %T"), "checkpoints": current,
           "eyepacs_manifest_sha256": manifest_fingerprint(m),
           "aptos_external_images": int(len(ext)),
           "note": "Model/hiperparametre seçimleri yalnızca EyePACS doğrulama ile yapılmıştır."}
    save_json(rec, fpath)
    return rec


def _predict_df(model, df, head, cfg, device, amp) -> pd.DataFrame:
    bs = int(cfg["eval"].get("batch_size", 32))
    loader = make_loader(df, cfg, False, bs, int(cfg["seed"]))
    y, p, idx, probs, cum = predict(model, loader, head, device, amp)
    d = df.iloc[idx].reset_index(drop=True)
    out = pd.DataFrame({"image": d["image"],
                        "patient_id": d["patient_id"] if "patient_id" in d else pd.NA,
                        "y_true": y, "y_pred": p})
    for c in range(probs.shape[1]):
        out[f"prob_{c}"] = probs[:, c]
    if cum is not None:
        for k in range(cum.shape[1]):
            out[f"cum_gt{k}"] = cum[:, k]
    return out


def evaluate_all(cfg: dict, refreeze: bool = False, only: list[str] | None = None) -> list[str]:
    rec = freeze(cfg, refreeze)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and cfg["train"].get("amp", True)
    m = load_eyepacs_manifest(cfg)
    internal = m[m["split"] == "test"].reset_index(drop=True)
    external = pd.read_csv(out_dir(cfg, "manifests") / "aptos_external_manifest.csv")
    pdir = out_dir(cfg, "predictions")
    done = []
    for b, l, rd in completed_runs(cfg):
        cid = condition_id(b, l)
        if only and cid not in only:
            continue
        ck = torch.load(rd / "best.pt", map_location=device, weights_only=False)
        assert sha256_file(rd / "best.pt") == rec["checkpoints"][cid]
        model = DRModel(b, ck["head"], pretrained=False).to(device)
        model.load_state_dict(ck["model"])
        for name, df in (("internal", internal), ("external", external)):
            out = _predict_df(model, df, ck["head"], cfg, device, amp)
            out.insert(0, "condition", cid)
            out.to_csv(pdir / f"{cid}_{name}.csv", index=False)
        done.append(cid)
        print(f"[{cid}] iç test n={len(internal)}, dış test n={len(external)} tahminleri kaydedildi")
    ledger = out_dir(cfg, "frozen") / "evaluation_ledger.csv"
    pd.DataFrame([{"at": time.strftime("%F %T"), "condition": c} for c in done]).to_csv(
        ledger, mode="a", header=not ledger.exists(), index=False)
    return done
