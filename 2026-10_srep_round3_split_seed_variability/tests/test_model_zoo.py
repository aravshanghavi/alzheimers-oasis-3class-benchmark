"""The factory must not change the EfficientNet path, and must give other
backbones the same head and attributes."""
from __future__ import annotations

import torch

from src.model import DementiaModel
from src.model_zoo import build_model


def _cfg(arch):
    return {"model": {"arch": arch, "pretrained": False, "head_hidden": 512, "dropout": 0.7}}


def test_efficientnet_identical_to_direct_construction():
    torch.manual_seed(42)
    a = DementiaModel(num_classes=3, pretrained=False, head_hidden=512, dropout=0.7)
    torch.manual_seed(42)
    b = build_model(_cfg("efficientnet_b0"), num_classes=3)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert type(b) is DementiaModel


def test_resnet50_has_same_head_and_attributes():
    torch.manual_seed(0)
    m = build_model(_cfg("resnet50"), num_classes=3)
    assert hasattr(m, "model") and hasattr(m, "classifier")
    assert m.classifier[0].in_features == 2048 and m.classifier[0].out_features == 512
    assert abs(m.classifier[2].p - 0.7) < 1e-12
    m.eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 64, 64)).shape == (2, 3)
