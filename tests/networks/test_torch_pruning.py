"""
===============================================================================
File:               test_torch_pruning.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Networks cut by Torch-Pruning and repaired by `suture`, which is
                    told nothing about the cut. The weights are random: what is
                    tested is that every layer is matched and fitted, and that the
                    outputs on new images come closer to the original's.
===============================================================================
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

import suture


@pytest.mark.parametrize("library, name", [
    ("torchvision", "resnet18"), ("torchvision", "mobilenet_v3_small"),
    ("torchvision", "regnet_y_400mf"), ("timm", "mobilenetv4_conv_small"),
    ("timm", "vit_tiny_patch16_224")])
def test_a_network_cut_by_torch_pruning_is_repaired(library, name):
    tp = pytest.importorskip("torch_pruning")
    torch.manual_seed(0)
    size, heads = 64, {}
    if library == "timm":
        timm = pytest.importorskip("timm")
        model = timm.create_model(name, **({"img_size": size, "depth": 3} if "vit" in name else {}))
    else:
        model = pytest.importorskip("torchvision").models.get_model(name, weights=None)
    for module in model.modules():
        if type(module).__name__ == "Attention":
            module.fused_attn = False
    model.eval()
    images = [torch.randn(16, 3, size, size) for _ in range(4)]
    pruned = copy.deepcopy(model)
    attention = [m for m in pruned.modules() if type(m).__name__ == "Attention"]
    heads = {m.qkv: m.num_heads for m in attention}
    last = [m for m in pruned.modules() if isinstance(m, nn.Linear)][-1]
    tp.pruner.BasePruner(pruned, images[0][:1], importance=tp.importance.MagnitudeImportance(),
                         pruning_ratio=0.25, ignored_layers=[last], num_heads=heads).step()
    for m in attention:
        m.head_dim = m.qkv.out_features // (3 * m.num_heads)
        m.attn_dim = m.head_dim * m.num_heads

    result = suture.repair(model, pruned, images)
    assert result.repairs and not result.skipped
    new = torch.randn(32, 3, size, size)
    with torch.no_grad():
        wanted, cut, repaired = model(new), pruned(new), result.model(new)
    assert (repaired - wanted).norm() < 0.8 * (cut - wanted).norm()
