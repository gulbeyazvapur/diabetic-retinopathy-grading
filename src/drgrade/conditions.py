"""12 koşullu deney matrisi (PDF Tablo 1) ve öncelik sırası."""
from __future__ import annotations

BACKBONES = {"resnet50": "R", "densenet121": "D", "efficientnet_b0": "E"}
LOSSES = {"ce": "CE", "wce": "WCE", "focal": "FL", "coral": "CORAL"}


def condition_id(backbone: str, loss: str) -> str:
    return f"{BACKBONES[backbone]}-{LOSSES[loss]}"


def parse_condition_id(cid: str) -> tuple[str, str]:
    b_inv = {v: k for k, v in BACKBONES.items()}
    l_inv = {v: k for k, v in LOSSES.items()}
    b, l = cid.split("-", 1)
    return b_inv[b], l_inv[l]


def all_conditions() -> list[tuple[str, str]]:
    return [(b, l) for b in BACKBONES for l in LOSSES]


def priority_order(backbones=None) -> list[tuple[str, str]]:
    """Önce her omurgada CE–CORAL çifti, sonra WCE ve Focal (PDF R6 B planı)."""
    bbs = list(backbones or BACKBONES)
    first = [(b, l) for b in bbs for l in ("ce", "coral")]
    rest = [(b, l) for b in bbs for l in ("wce", "focal")]
    return first + rest
