"""Omurgalar (ImageNet önceden eğitilmiş) + kategorik veya CORAL başlık."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models as tvm

NUM_CLASSES = 5

WEIGHTS = {
    "resnet50": "IMAGENET1K_V2",
    "densenet121": "IMAGENET1K_V1",
    "efficientnet_b0": "IMAGENET1K_V1",
}


class CoralLayer(nn.Module):
    """Cao vd. (2020): paylaşılan ağırlık w (d→1, biassız) + K-1 eşik-özgü bias.

    logit_k = w·x + b_k ; P(y>k) = σ(logit_k). Bias başlangıcı coral-pytorch ile aynı
    (azalan), böylece başlangıçta da sıralı tutarlılık korunur.
    """

    def __init__(self, in_features: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.bias = nn.Parameter(torch.arange(num_classes - 1, 0, -1).float() / (num_classes - 1))

    def forward(self, x):
        return self.fc(x) + self.bias


def build_backbone(name: str, pretrained: bool = True) -> tuple[nn.Module, int, str]:
    """Dönüş: (özellik çıkarıcı, özellik boyutu, Grad-CAM hedef katman adı)."""
    w = WEIGHTS[name] if pretrained else None
    if name == "resnet50":
        m = tvm.resnet50(weights=w)
        d = m.fc.in_features
        m.fc = nn.Identity()
        target = "layer4"
    elif name == "densenet121":
        m = tvm.densenet121(weights=w)
        d = m.classifier.in_features
        m.classifier = nn.Identity()
        target = "features.norm5"
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=w)
        d = m.classifier[1].in_features
        m.classifier[1] = nn.Identity()  # özgün Dropout(0.2) korunur
        target = "features.8"
    else:
        raise ValueError(name)
    return m, d, target


class DRModel(nn.Module):
    def __init__(self, backbone: str, head: str, pretrained: bool = True):
        super().__init__()
        self.backbone, d, self.cam_layer = build_backbone(backbone, pretrained)
        self.head_type = head
        self.head = CoralLayer(d) if head == "coral" else nn.Linear(d, NUM_CLASSES)

    def forward(self, x):
        return self.head(self.backbone(x))

    def cam_target_module(self) -> nn.Module:
        return self.backbone.get_submodule(self.cam_layer)


def head_for_loss(loss: str) -> str:
    return "coral" if loss == "coral" else "softmax"


@torch.no_grad()
def logits_to_outputs(logits: torch.Tensor, head: str) -> dict:
    """Tahmin ve olasılıklar. CORAL: tahmin = #{σ(logit_k) > 0.5}."""
    logits = logits.float()
    if head == "coral":
        cum = torch.sigmoid(logits)
        pred = (cum > 0.5).sum(1)
        ext = torch.cat([torch.ones_like(cum[:, :1]), cum, torch.zeros_like(cum[:, :1])], 1)
        probs = (ext[:, :-1] - ext[:, 1:]).clamp_min(0)
        probs = probs / probs.sum(1, keepdim=True).clamp_min(1e-12)
        return {"pred": pred, "probs": probs, "cum": cum}
    probs = torch.softmax(logits, 1)
    return {"pred": probs.argmax(1), "probs": probs, "cum": None}
