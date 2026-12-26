"""
===============================================================================
File:               test_known_networks.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Networks of torchvision and timm, with random weights. Each
                    is compressed and runs, with the listed number of prunable
                    layers, or comes back whole with a warning. Every other
                    layer is refused with a reason.
===============================================================================
"""
from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn as nn

import suture

#: Network and the layers of it that can be cut.
NETWORKS = {
    "torchvision": {
        "alexnet": 5, "vgg11_bn": 8, "resnet18": 8, "resnet50": 33, "mobilenet_v2": 20,
        "mobilenet_v3_small": 13, "efficientnet_b0": 19, "shufflenet_v2_x1_0": 18,
        "squeezenet1_1": 25, "mnasnet1_0": 20, "regnet_y_400mf": 17, "googlenet": 57,
        "convnext_tiny": 0,
    },
    "timm": {
        "resnet18": 8, "mobilenetv3_small_100": 14, "mobilenetv4_conv_small": 19,
        "efficientnet_b0": 19, "efficientnet_lite0": 19, "ghostnet_100": 9, "mixnet_s": 14,
        "regnety_004": 17, "convnext_atto": 12, "repvgg_a0": 0, "vit_tiny_patch16_224": 0,
    },
}


def _build(library: str, name: str) -> nn.Module:
    torch.manual_seed(0)
    if library == "timm":
        return pytest.importorskip("timm").create_model(name)
    extra = {"init_weights": True} if name == "googlenet" else {}
    return pytest.importorskip("torchvision").models.get_model(name, weights=None, **extra)


@pytest.mark.parametrize("library, name, prunable", [
    (library, name, count) for library, names in NETWORKS.items()
    for name, count in names.items()])
def test_a_known_network_is_compressed_or_comes_back_with_a_reason(library, name, prunable):
    model = _build(library, name).eval()
    size = 224 if name.startswith(("vit", "alexnet")) else 96
    images = [torch.randn(2, 3, size, size)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = suture.compress(model, images, ratio=0.5, selection="l2", repair="none")
    assert len(result.plan) == prunable
    assert all(reason for reason in result.refused.values())
    if not prunable:
        assert result.params_removed == 0
        assert any("no layer" in str(w.message) for w in caught)
        return
    assert result.params_removed > 0.05
    with torch.no_grad():
        assert result.model(images[0]).shape == model(images[0]).shape
