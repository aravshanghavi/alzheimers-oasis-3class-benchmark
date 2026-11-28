"""Model factory. src/model.py is left byte-identical to the 2026-09 tree.

For arch "efficientnet_b0" this returns exactly ``model.DementiaModel``, built
with the same arguments in the same order, so the parameter-initialisation
stream (and therefore the classifier-head initial weights at a given seed) is
unchanged. tests/test_model_zoo.py checks that bit for bit.

Other backbones exist for one purpose: Reviewer 1 (round 3) objects that only
one architecture was used. ``BackboneHeadModel`` keeps the SAME task head
(in_features -> 512, ReLU, dropout 0.7, -> 3) and exposes the same two
attributes the two-stage training loop relies on:
    model.model       the backbone, frozen in Stage 1
    model.classifier  the head, trained alone in Stage 1 and kept into Stage 2
"""
from __future__ import annotations

from typing import Dict

from torch import nn
from torchvision import models

from .model import DementiaModel

SUPPORTED = ("efficientnet_b0", "resnet50", "densenet121")


class BackboneHeadModel(nn.Module):
    def __init__(self, arch: str, num_classes: int = 3, pretrained: bool = True,
                 head_hidden: int = 512, dropout: float = 0.7):
        super().__init__()
        self.arch = arch
        if arch == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = models.resnet50(weights=weights)
            in_features = self.model.fc.in_features            # 2048
            self.model.fc = nn.Identity()
            self._cam_layer = lambda: [self.model.layer4[-1]]
        elif arch == "densenet121":
            weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = models.densenet121(weights=weights)
            in_features = self.model.classifier.in_features    # 1024
            self.model.classifier = nn.Identity()
            self._cam_layer = lambda: [self.model.features[-1]]
        else:
            raise ValueError(f"unsupported arch {arch!r}")
        self.classifier = nn.Sequential(
            nn.Linear(in_features, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.model(x))

    @property
    def gradcam_target_layers(self):
        return self._cam_layer()


def build_model(cfg: Dict, num_classes: int) -> nn.Module:
    m = cfg["model"]
    arch = m.get("arch", "efficientnet_b0")
    if arch not in SUPPORTED:
        raise ValueError(f"model.arch {arch!r} not in {SUPPORTED}")
    if arch == "efficientnet_b0":
        return DementiaModel(num_classes=num_classes, pretrained=m["pretrained"],
                             head_hidden=m["head_hidden"], dropout=m["dropout"])
    return BackboneHeadModel(arch, num_classes=num_classes, pretrained=m["pretrained"],
                             head_hidden=m["head_hidden"], dropout=m["dropout"])
