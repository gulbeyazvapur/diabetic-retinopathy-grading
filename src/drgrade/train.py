"""Tek koşul eğitimi: erken durdurma, checkpoint seçimi (yalnız EyePACS doğrulama),
karma hassasiyet, OOM'da batch küçültme ve kesintiden devam."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .conditions import condition_id
from .data import make_loader
from .losses import build_loss
from .metrics import compute_metrics
from .models import DRModel, head_for_loss, logits_to_outputs
from .split import assert_split_usage, class_weights
from .utils import environment_info, out_dir, save_json, save_yaml, set_seed


# ----------------------------------------------------------------------------- data
def load_eyepacs_manifest(cfg: dict) -> pd.DataFrame:
    p = out_dir(cfg, "manifests") / "eyepacs_manifest.csv"
    if not p.exists():
        raise SystemExit(f"{p} yok. Önce scripts/prepare_data.py çalıştırın.")
    return pd.read_csv(p)


def train_val_frames(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = load_eyepacs_manifest(cfg)
    tr = m[m["split"] == "train"].reset_index(drop=True)
    va = m[m["split"] == "val"].reset_index(drop=True)
    assert_split_usage(pd.concat([tr, va]), {"train", "val"})  # test/APTOS asla burada değil
    return tr, va


# ----------------------------------------------------------------------------- helpers
def auto_batch_size(cfg: dict) -> int:
    bs = cfg["train"]["batch_size"]
    if bs != "auto":
        return int(bs)
    if torch.cuda.is_available():
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        return 32 if mem >= cfg["train"].get("bs32_min_gpu_gb", 12) else 16
    return 16


def _rng_state() -> dict:
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s: dict) -> None:
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def is_better(cur: dict, best: dict | None, metric: str) -> bool:
    """Önceden sabit seçim kuralı: doğrulama MAE en düşük; eşitlikte QWK yüksek."""
    if best is None:
        return True
    lower = metric in ("mae", "severe_error_rate", "loss")
    a, b = cur[metric], best[metric]
    if np.isclose(a, b):
        return cur.get("qwk", -1) > best.get("qwk", -1) + 1e-12
    return a < b if lower else a > b


@torch.no_grad()
def predict(model, loader, head: str, device, amp: bool, limit: int | None = None):
    model.eval()
    ys, preds, idxs, probs, cums, losses = [], [], [], [], [], []
    for bi, (x, y, idx) in enumerate(loader):
        if limit is not None and bi >= limit:
            break
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            logits = model(x)
        o = logits_to_outputs(logits, head)
        ys.append(y.numpy()); idxs.append(idx.numpy())
        preds.append(o["pred"].cpu().numpy()); probs.append(o["probs"].cpu().numpy())
        if o["cum"] is not None:
            cums.append(o["cum"].cpu().numpy())
    return (np.concatenate(ys), np.concatenate(preds), np.concatenate(idxs),
            np.concatenate(probs), np.concatenate(cums) if cums else None)


@torch.no_grad()
def validate(model, loader, head: str, criterion, device, amp: bool, limit: int | None = None):
    """Doğrulama: tahminler + eğitimdeki kayıp fonksiyonuyla ortalama doğrulama kaybı."""
    model.eval()
    ys, preds, tot, n = [], [], 0.0, 0
    for bi, (x, y, _) in enumerate(loader):
        if limit is not None and bi >= limit:
            break
        x, yd = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            logits = model(x)
        tot += criterion(logits.float(), yd).item() * len(y)
        n += len(y)
        ys.append(y.numpy())
        preds.append(logits_to_outputs(logits, head)["pred"].cpu().numpy())
    return np.concatenate(ys), np.concatenate(preds), tot / max(n, 1)


def plot_history(history: list[dict], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h["epoch"], h["train_loss"], "o-", label="eğitim kaybı")
    if "val_loss" in h:
        ax[0].plot(h["epoch"], h["val_loss"], "s-", label="doğrulama kaybı")
    ax[0].set_xlabel("epoch"); ax[0].set_title("Kayıp"); ax[0].legend()
    ax[1].plot(h["epoch"], h["val_mae"], "o-", label="val MAE")
    ax[1].plot(h["epoch"], h["val_qwk"], "s-", label="val QWK")
    best = h[h["is_best"]]
    if len(best):
        ax[1].axvline(best["epoch"].iloc[-1], ls="--", c="gray", label="seçilen checkpoint")
    ax[1].set_xlabel("epoch"); ax[1].set_title("Doğrulama metrikleri"); ax[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


class _OOM(Exception):
    pass


# ----------------------------------------------------------------------------- main
def train_condition(cfg: dict, backbone: str, loss_name: str, smoke: bool = False,
                    resume: bool = True) -> dict:
    cid = condition_id(backbone, loss_name)
    run_dir = out_dir(cfg, "runs", cid + ("_smoke" if smoke else ""))
    done = run_dir / "DONE.json"
    if done.exists() and resume:
        print(f"[{cid}] zaten tamamlanmış → atlanıyor ({done})")
        return json.loads(done.read_text())

    bs_file = run_dir / "batch_size.txt"
    bs = int(bs_file.read_text()) if bs_file.exists() else auto_batch_size(cfg)
    while True:
        try:
            return _train(cfg, backbone, loss_name, run_dir, bs, smoke, resume)
        except _OOM:
            if bs <= cfg["train"].get("min_batch_size", 4):
                raise RuntimeError(f"[{cid}] batch {bs} ile bile GPU belleği yetersiz")
            bs //= 2
            bs_file.write_text(str(bs))
            print(f"[{cid}] CUDA OOM → batch {bs} ile son checkpoint'ten devam")
            torch.cuda.empty_cache()


def _train(cfg, backbone, loss_name, run_dir: Path, bs: int, smoke: bool, resume: bool) -> dict:
    tcfg = dict(cfg["train"])
    if smoke:
        tcfg.update(cfg.get("smoke", {}))
    cid = condition_id(backbone, loss_name)
    seed = int(cfg["seed"])
    set_seed(seed, tcfg.get("deterministic", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    head = head_for_loss(loss_name)

    tr, va = train_val_frames(cfg)
    cw = class_weights(tr["label"].values)  # yalnızca EYEPACS EĞİTİM bölümü
    save_json({"class_counts_train": np.bincount(tr["label"], minlength=5).tolist(),
               "class_weights": cw.tolist(), "formula": "N/(K*n_c)", "source": "EyePACS train split"},
              run_dir / "class_weights.json")
    resolved = {k: v for k, v in cfg.items() if not k.startswith("_")}
    resolved.update({"condition": cid, "backbone": backbone, "loss": loss_name, "head": head,
                     "batch_size_effective": bs, "smoke": smoke, "train_effective": tcfg})
    save_yaml(resolved, run_dir / "config_resolved.yaml")
    save_json(environment_info(), run_dir / "environment.json")

    model = DRModel(backbone, head, pretrained=tcfg.get("pretrained", True)).to(device)
    criterion = build_loss(loss_name, torch.tensor(cw, dtype=torch.float32), tcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    sel = tcfg.get("selection_metric", "mae")
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min" if sel in ("mae", "severe_error_rate", "loss") else "max", factor=tcfg.get("plateau_factor", 0.5), patience=tcfg.get("plateau_patience", 2))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    train_loader = make_loader(tr, cfg, True, bs, seed)
    val_loader = make_loader(va, cfg, False, bs, seed)

    start_epoch, best, bad_epochs, history = 0, None, 0, []
    best_vloss = None
    last = run_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad_epochs, history = ck["epoch"] + 1, ck["best"], ck["bad_epochs"], ck["history"]
        best_vloss = ck.get("best_val_loss")
        _set_rng_state(ck["rng"])
        print(f"[{cid}] {last} üzerinden epoch {start_epoch}'dan devam")

    max_epochs = int(tcfg["max_epochs"])
    patience = int(tcfg["early_stopping_patience"])
    # "val_loss": doğrulama kaybı `patience` epoch boyunca en iyi değerini (min_delta ile) geçemezse dur.
    # "selection": eski davranış — seçim metriği iyileşmezse dur.
    es_metric = tcfg.get("early_stopping_metric", "selection")
    min_delta = float(tcfg.get("early_stopping_min_delta", 0.0))
    lim_tr, lim_va = tcfg.get("limit_train_batches"), tcfg.get("limit_val_batches")
    stopped_early = False

    for epoch in range(start_epoch, max_epochs):
        t0 = time.time()
        model.train()
        train_loader.generator.manual_seed(seed + epoch)
        run_loss, n_seen = 0.0, 0
        try:
            for bi, (x, y, _) in enumerate(train_loader):
                if lim_tr is not None and bi >= lim_tr:
                    break
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    logits = model(x)
                loss = criterion(logits.float(), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                run_loss += loss.item() * len(y)
                n_seen += len(y)
            yv, pv, vloss = validate(model, val_loader, head, criterion, device, amp, lim_va)
        except torch.cuda.OutOfMemoryError as e:
            raise _OOM() from e

        vm = compute_metrics(yv, pv)
        vm.pop("confusion_matrix")
        sched.step(vm[sel])
        rec = {"epoch": epoch, "train_loss": run_loss / max(n_seen, 1), "val_loss": vloss,
               "lr": opt.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1), **{f"val_{k}": v for k, v in vm.items()}}
        improved = is_better(vm, best, sel)
        if improved:
            best = {**vm, "epoch": epoch, "val_loss": vloss}
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_metrics": vm, "val_loss": vloss,
                        "condition": cid, "backbone": backbone, "loss": loss_name, "head": head},
                       run_dir / "best.pt")
        vloss_improved = best_vloss is None or vloss < best_vloss - min_delta
        if vloss_improved:
            best_vloss = vloss
        if es_metric == "val_loss":
            bad_epochs = 0 if vloss_improved else bad_epochs + 1
        else:
            bad_epochs = 0 if improved else bad_epochs + 1
        rec["is_best"] = improved
        rec["val_loss_improved"] = vloss_improved
        rec["epochs_without_improvement"] = bad_epochs
        history.append(rec)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad_epochs": bad_epochs,
                    "best_val_loss": best_vloss,
                    "history": history, "rng": _rng_state(), "batch_size": bs}, last)
        print(f"[{cid}] ep {epoch:02d} train loss {rec['train_loss']:.4f} val loss {vloss:.4f} "
              f"val MAE {vm['mae']:.4f} QWK {vm['qwk']:.4f} {'*' if improved else ''} ({rec['seconds']}s)")
        if bad_epochs >= patience:
            stopped_early = True
            print(f"[{cid}] erken durdurma: {patience} epoch boyunca "
                  f"{'doğrulama kaybı' if es_metric == 'val_loss' else 'val ' + sel} iyileşmedi")
            break

    plot_history(history, run_dir / "loss_curves.png", cid)
    h = pd.DataFrame(history)
    i_vl = int(h["val_loss"].idxmin())
    summary = {"condition": cid, "smoke": smoke, "best_epoch": best["epoch"] if best else None,
               "best_val": best, "epochs_run": len(history), "stopped_early": stopped_early,
               "min_val_loss_epoch": int(h.loc[i_vl, "epoch"]), "min_val_loss": float(h.loc[i_vl, "val_loss"]),
               "train_loss_change_after_min_val_loss": float(h["train_loss"].iloc[-1] - h.loc[i_vl, "train_loss"]),
               "val_loss_change_after_min_val_loss": float(h["val_loss"].iloc[-1] - h.loc[i_vl, "val_loss"]),
               "batch_size": bs, "selection_rule": f"val {sel} (eşitlikte val QWK)",
               "early_stopping_rule": (f"val_loss, patience={patience}, min_delta={min_delta}"
                                       if es_metric == "val_loss" else f"val {sel}, patience={patience}"),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(summary, run_dir / "DONE.json")
    return summary
