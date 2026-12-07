"""Kayıp fonksiyonları: CE, ağırlıklı CE, Focal, CORAL."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Çok sınıflı focal loss (Lin vd. 2017). alpha=None: sınıf ağırlığı yok
    (WCE etkisiyle karışmasın diye); gamma varsayılan 2."""

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), 1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t) ** self.gamma) * logp_t
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


class CoralLoss(nn.Module):
    """Cao vd. (2020) Denk. 4: ağırlıklı ikili çapraz entropi toplamı, batch ortalaması.

    levels[i,k] = 1[y_i > k]. importance=None → tüm görevler eşit (λ_k = 1).
    """

    def __init__(self, importance: torch.Tensor | None = None, num_classes: int = 5):
        super().__init__()
        self.k = num_classes
        self.register_buffer("importance", importance if importance is not None else None)

    def forward(self, logits, target):
        logits = logits.float()
        levels = (target[:, None] > torch.arange(self.k - 1, device=target.device)[None]).float()
        term = F.logsigmoid(logits) * levels + (F.logsigmoid(logits) - logits) * (1 - levels)
        if self.importance is not None:
            term = term * self.importance
        return (-term.sum(1)).mean()


def build_loss(name: str, class_weights: torch.Tensor | None = None, cfg: dict | None = None) -> nn.Module:
    cfg = cfg or {}
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "wce":
        if class_weights is None:
            raise ValueError("WCE için eğitim bölümünden sınıf ağırlıkları gerekli")
        return nn.CrossEntropyLoss(weight=class_weights.float())
    if name == "focal":
        return FocalLoss(gamma=cfg.get("focal_gamma", 2.0))
    if name == "coral":
        return CoralLoss()
    raise ValueError(name)
