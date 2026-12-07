"""PyTorch Dataset ve dönüşümler."""
from __future__ import annotations

import cv2
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(train: bool, cfg: dict) -> T.Compose:
    size = cfg["data"]["img_size"]
    ops: list = [T.ToTensor(), T.Resize((size, size), antialias=True)]
    if train:
        aug = cfg["data"]["augment"]
        if aug.get("hflip", True):
            ops.append(T.RandomHorizontalFlip(0.5))
        if aug.get("rotation_deg", 0):
            ops.append(T.RandomRotation(aug["rotation_deg"]))
    ops.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(ops)


class FundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, path_col: str = "cached_path"):
        self.df = df.reset_index(drop=True)
        self.t = transform
        self.path_col = path_col if path_col in df.columns else "path"

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(r[self.path_col], cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(r[self.path_col])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.t(img), int(r["label"]), i


def make_loader(df, cfg, train: bool, batch_size: int, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    nw = cfg["train"].get("num_workers", 4)
    return DataLoader(
        FundusDataset(df, build_transform(train, cfg)),
        batch_size=batch_size, shuffle=train, drop_last=False,
        num_workers=nw, pin_memory=torch.cuda.is_available(),
        generator=g, worker_init_fn=_seed_worker, persistent_workers=nw > 0,
    )


def _seed_worker(worker_id: int) -> None:
    import random

    import numpy as np

    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
