"""rfg_gdro kayıp ölçeği denetimi (eğitim yok, optimizasyon adımı yok).

Kayıtlı batch dizisinin ilk batch'i + başlangıç modeli (referans kopyası) → logitler BİR kez üretilir (eğitimdeki gibi train
modu, artırmalı yükleyici, autocast), detach edilip yaprak tensör yapılır. Kayıp satırları rfg_gdro.cmd_train kaynağından
birebir alınıp çalıştırılır (gerçek kod yolu). Aday için q_g = 0,1 sabit: ETA = 0 verilir, böylece kodun güncelleme satırı
çalışır ama q değişmez.
"""
import inspect
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import _path  # noqa: F401
from drgrade.utils import save_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfg_gdro as R  # noqa: E402
import rfg_kd as K  # noqa: E402
import course_mix as M  # noqa: E402

src = inspect.getsource(R.cmd_train).splitlines()
i0 = next(i for i, s in enumerate(src) if "logp = torch.log_softmax" in s)
i1 = next(i for i, s in enumerate(src) if "loss = gl.mean()" in s)
block = textwrap.dedent("\n".join(src[i0:i1 + 1]))
iq = next(i for i, s in enumerate(src) if "q = q * torch.exp" in s)
il = next(i for i, s in enumerate(src) if "loss = G * (q * gl).sum()" in s)

reg = json.load(open(R.OUT / "PREREGISTRATION.json", encoding="utf-8"))
assert sha256_file(R.OUT / "batch_dizisi.npy") == reg["batch_dizisi"]["sha256"] and sha256_file(R.START) == M.REF_SHA
import course_res512 as X  # noqa: E402
import drgrade.data as D  # noqa: E402
from drgrade.utils import set_seed  # noqa: E402

df = pd.read_csv(R.OUT / "egitim_listesi.csv")
seq = np.load(R.OUT / "batch_dizisi.npy")
gid_all = R.group_of(df.kaynak, df.label)
set_seed(R.SEED, True)
cfg = X.cfg_for(R.SIZE, R.SEED, 4)
dev = torch.device("cuda")
m = K.load_model(R.START, dev)
m.train()
dsx = D.FundusDataset(df[["image", "label", "cached_path"]], D.build_transform(True, cfg))
items = [dsx[int(j)] for j in seq[0]]
x = torch.stack([t[0] for t in items]).to(dev)
y = torch.as_tensor([int(t[1]) for t in items], device=dev)
with torch.no_grad(), torch.autocast("cuda"):
    base_logits = m(x).float()
gid = torch.as_tensor(gid_all[seq[0]], device=dev)
out = {}
for cond in ("kontrol", "aday"):
    logits = base_logits.clone().requires_grad_(True)
    ns = {"torch": torch, "dev": dev, "logits": logits, "y": y, "gid": gid, "G": R.G, "GAMMA": R.GAMMA, "ETA": 0.0, "cond": cond,
          "q": torch.full((R.G,), 0.1, device=dev)}
    exec(block, ns)
    ns["loss"].backward()
    out[cond] = {"loss": ns["loss"].item(), "grad": logits.grad.detach().clone(), "q": ns["q"].tolist(), "gl": ns["gl"].detach()}
assert torch.allclose(out["kontrol"]["gl"], out["aday"]["gl"])
gk, ga = out["kontrol"]["grad"], out["aday"]["grad"]
cnt = torch.bincount(gid, minlength=R.G)
res = {"batch": "kayıtlı batch_dizisi.npy adım 0 (20 görüntü)", "baslangic_sha256": M.REF_SHA,
       "kod_blogu_satirlari": f"rfg_gdro.cmd_train kaynak satır {i0}–{i1} (fonksiyon içi), exec ile birebir",
       "grup_kaybi_paydasi": f"torch.bincount(gid) = grubun batch içindeki örnek sayısı; bu batch'te {cnt.tolist()}",
       "aday_q_denetimde": out["aday"]["q"],
       "kontrol_kaybi": out["kontrol"]["loss"], "aday_kaybi": out["aday"]["loss"],
       "oran_aday_bolu_kontrol": out["aday"]["loss"] / out["kontrol"]["loss"],
       "gradyan_esit_mi": bool(torch.allclose(gk, ga, rtol=1e-5, atol=1e-9)),
       "gradyan_oran_medyan": float((ga[gk != 0] / gk[gk != 0]).median()),
       "gradyan_ga_eq_10gk": bool(torch.allclose(ga, 10 * gk, rtol=1e-5, atol=1e-9)),
       "gercek_kosuda_q_sirasi": f"q güncellemesi (kaynak satır {iq}) kayıp hesabından (satır {il}) ÖNCE, aynı batch'in detach grup kayıplarıyla",
       "on_kayit_ifadesi": "PREREGISTRATION 'q eşitken kontrolle birebir aynı ölçek' diyordu"}
save_json(res, R.OUT / "olcek_denetimi.json")
print(json.dumps(res, ensure_ascii=False, indent=1))
