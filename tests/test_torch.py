"""PyTorch gerektiren testler — torch yoksa otomatik atlanır.

GPU/PyTorch bulunan makinede: python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drgrade.losses import CoralLoss, FocalLoss, build_loss  # noqa: E402
from drgrade.models import CoralLayer, DRModel, logits_to_outputs  # noqa: E402


def test_coral_loss_matches_manual_bce():
    torch.manual_seed(0)
    logits = torch.randn(8, 4)
    y = torch.tensor([0, 1, 2, 3, 4, 0, 2, 4])
    lev = (y[:, None] > torch.arange(4)[None]).float()
    manual = torch.nn.functional.binary_cross_entropy_with_logits(logits, lev, reduction="none").sum(1).mean()
    assert torch.allclose(CoralLoss()(logits, y), manual, atol=1e-6)


def test_coral_layer_rank_consistent():
    layer = CoralLayer(16)
    with torch.no_grad():
        layer.bias.copy_(torch.tensor([1.0, 0.3, -0.2, -1.0]))
    out = logits_to_outputs(layer(torch.randn(32, 16)), "coral")
    cum = out["cum"].numpy()
    assert (np.diff(cum, axis=1) <= 1e-6).all()
    assert torch.equal(out["pred"], (out["cum"] > 0.5).sum(1))
    assert torch.allclose(out["probs"].sum(1), torch.ones(32))


def test_focal_reduces_to_ce_when_gamma0():
    logits, y = torch.randn(10, 5), torch.randint(0, 5, (10,))
    assert torch.allclose(FocalLoss(0.0)(logits, y), torch.nn.functional.cross_entropy(logits, y), atol=1e-6)


def test_wce_requires_weights():
    with pytest.raises(ValueError):
        build_loss("wce", None)


@pytest.mark.parametrize("bb", ["resnet50", "densenet121", "efficientnet_b0"])
@pytest.mark.parametrize("head", ["softmax", "coral"])
def test_model_shapes_and_gradcam(bb, head):
    from drgrade.gradcam import GradCAM
    m = DRModel(bb, head, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    assert m(x).shape == (2, 4 if head == "coral" else 5)
    cam, pred, _ = GradCAM(m)(x[:1])
    assert cam.shape == (224, 224) and 0 <= pred <= 4 and cam.max() <= 1 + 1e-6


def test_val_loss_early_stopping_and_history(tmp_path, monkeypatch):
    """Doğrulama kaybı her epoch kaydedilir; val_loss iyileşmezse patience sonunda durur."""
    import pandas as pd
    import cv2
    from drgrade import train as T

    rng = np.random.default_rng(0)
    rows = []
    for i in range(20):
        p = tmp_path / f"{i}.png"
        cv2.imwrite(str(p), rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
        rows.append({"image": str(i), "patient_id": i, "label": i % 5, "split": "train" if i < 15 else "val",
                     "cached_path": str(p)})
    man = pd.DataFrame(rows)
    monkeypatch.setattr(T, "train_val_frames",
                        lambda cfg: (man[man.split == "train"].reset_index(drop=True),
                                     man[man.split == "val"].reset_index(drop=True)))
    monkeypatch.setattr(T, "DRModel", lambda bb, head, pretrained=True: _Tiny(4 if head == "coral" else 5))
    cfg = {"seed": 0, "paths": {"output": str(tmp_path / "out")},
           "data": {"img_size": 32, "augment": {"hflip": False, "rotation_deg": 0}},
           "train": {"pretrained": False, "lr": 0.0, "weight_decay": 0.0, "max_epochs": 10,
                     "early_stopping_patience": 2, "early_stopping_metric": "val_loss",
                     "batch_size": 8, "amp": False, "deterministic": False, "num_workers": 0,
                     "selection_metric": "mae", "focal_gamma": 2.0}}
    s = T.train_condition(cfg, "resnet50", "coral", resume=False)
    h = pd.read_csv(tmp_path / "out" / "runs" / "R-CORAL" / "history.csv")
    assert {"train_loss", "val_loss", "val_mae"} <= set(h.columns)
    assert s["stopped_early"] and s["epochs_run"] == 3  # lr=0 → val kaybı sabit → 1 + patience epoch
    assert (tmp_path / "out" / "runs" / "R-CORAL" / "loss_curves.png").exists()


class _Tiny(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, k))

    def forward(self, x):
        return self.f(x)
