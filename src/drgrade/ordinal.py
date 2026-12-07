"""CORAL (Cao, Mirjalili, Raschka 2020) için torch'suz kodlama/çözme yardımcıları.

K=5 evre → K-1=4 ikili görev: y>0, y>1, y>2, y>3.
Tahmin = olasılığı 0.5'i aşan görev sayısı.
"""
from __future__ import annotations

import numpy as np

NUM_CLASSES = 5
NUM_TASKS = NUM_CLASSES - 1


def labels_to_levels(y, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """y=2 → [1,1,0,0]."""
    y = np.asarray(y, dtype=int)[:, None]
    return (y > np.arange(num_classes - 1)[None, :]).astype(np.float32)


def cumprobs_to_label(p: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """p: (N, K-1) sigmoid(P(y>k)) → 0..K-1."""
    return (np.asarray(p) > threshold).sum(axis=1).astype(int)


def cumprobs_to_class_probs(p: np.ndarray) -> np.ndarray:
    """Kümülatif olasılıklardan (yaklaşık) sınıf olasılıkları; CORAL'de p monoton azalan
    olduğundan negatif değer oluşmaz, yine de sayısal güvenlik için kırpılır."""
    p = np.asarray(p, dtype=float)
    n = p.shape[0]
    ext = np.concatenate([np.ones((n, 1)), p, np.zeros((n, 1))], axis=1)
    probs = np.clip(ext[:, :-1] - ext[:, 1:], 0, None)
    return probs / probs.sum(axis=1, keepdims=True)


def is_rank_consistent(p: np.ndarray, tol: float = 1e-6) -> bool:
    """CORAL'in teorik garantisi: P(y>0) ≥ P(y>1) ≥ … (paylaşılan ağırlık + sıralı bias)."""
    return bool((np.diff(np.asarray(p), axis=1) <= tol).all())
