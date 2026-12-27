"""
===============================================================================
File:               test_repair.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        `suture.repair` on networks cut outside the library: what it
                    reads from the weights, what it restores, and that it does no
                    harm when images are few.
===============================================================================
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

import suture
from suture.engine._wiring import input_patches, patches_at
from suture.engine.dense_target import find_kept


class Gated(nn.Module):
    """A layer scaled by squeeze-and-excitation, a depthwise and a grouped convolution, a
    residual sum, and a layer that runs twice."""

    def __init__(self, width=12):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1)
        self.norm = nn.BatchNorm2d(width)
        self.squeeze, self.excite = nn.Conv2d(width, 4, 1), nn.Conv2d(4, width, 1)
        self.depthwise = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.grouped = nn.Conv2d(width, 8, 3, padding=1, groups=2, bias=False)
        self.twice = nn.Conv2d(8, 8, 3, padding=1)
        self.head = nn.Linear(8, 5)

    def forward(self, x):
        x = torch.relu(self.norm(self.stem(x)))
        x = x * torch.sigmoid(self.excite(torch.relu(self.squeeze(x.mean((2, 3), keepdim=True)))))
        x = self.grouped(torch.relu(self.depthwise(x)))
        x = x + torch.relu(self.twice(torch.relu(self.twice(x))))
        return self.head(x.mean((2, 3)))


def _cut(model, keep):
    """``model`` with only the filters ``keep`` of its stem, cut by hand as a tool would."""
    small, half = copy.deepcopy(model), len(model.stem.weight) // 2
    fresh = Gated(len(keep))
    for name in ("stem", "norm", "squeeze", "excite", "depthwise", "grouped"):
        old, new = getattr(model, name), getattr(fresh, name)
        for key, value in old.state_dict().items():
            if value.ndim and name not in ("squeeze", "grouped"):
                value = value[keep]
            elif name == "squeeze" and key == "weight":
                value = value[:, keep]
            elif name == "grouped":         # each group reads its own half
                value = torch.cat([value[:4][:, [k for k in keep if k < half]],
                                   value[4:][:, [k - half for k in keep if k >= half]]])
            new.state_dict()[key].copy_(value)
        setattr(small, name, new)
    return small.eval()


@pytest.fixture
def images():
    g = torch.Generator().manual_seed(1)
    return [torch.randn(32, 3, 8, 8, generator=g) for _ in range(4)]


@pytest.fixture
def new_images():
    return torch.randn(64, 3, 8, 8, generator=torch.Generator().manual_seed(2))


@pytest.fixture
def net():
    torch.manual_seed(0)
    model = Gated()
    model(torch.randn(64, 3, 8, 8))
    return model.eval()


def _error(model, dense, x):
    with torch.no_grad():
        return float((model(x) - dense(x)).square().mean() / dense(x).var(0).mean())


def test_the_kept_filters_are_read_from_the_weights(net):
    keep = [1, 2, 4, 7, 9, 10]
    assert find_kept(net, _cut(net, keep)) == dict.fromkeys(
        ("stem", "excite", "depthwise"), keep)
    with torch.no_grad():
        for layer in (net.stem, net.depthwise):     # filters that do nothing
            layer.weight[[2, 5, 9]] = 0
    assert find_kept(net, _cut(net, [1, 2, 4, 7, 10, 11]))["stem"] == [1, 2, 4, 7, 10, 11]


def test_filters_that_were_trained_further_must_be_named(net, images):
    keep = [0, 1, 2, 6, 7, 8]
    small = _cut(net, keep)
    with torch.no_grad():
        small.stem.weight.mul_(1.01)
    with pytest.raises(ValueError, match="cannot tell which filters.*stem"):
        suture.repair(net, small, images)
    assert suture.repair(net, small, images, kept={"stem": keep}).repairs
    with pytest.raises(ValueError, match="6 different filters"):
        suture.repair(net, small, images, kept={"stem": keep[:5]})


def test_filters_that_others_can_replace_are_made_up_for(net, images, new_images):
    # Each half of the channels, one per group, holds three filters and their doubles.
    with torch.no_grad():
        for half in (0, 6):
            for name in ("weight", "bias"):
                for layer in (net.stem, net.norm, net.excite, net.depthwise):
                    values = getattr(layer, name)
                    values[half + 3:half + 6] = values[half:half + 3]
            for stat in (net.norm.running_mean, net.norm.running_var):
                stat[half + 3:half + 6] = stat[half:half + 3]
    small = _cut(net, [0, 1, 2, 6, 7, 8])
    before = {name: v.clone() for name, v in small.state_dict().items()}
    result = suture.repair(net, small, images, kept=dict.fromkeys(
        ("stem", "excite", "depthwise"), [0, 1, 2, 6, 7, 8]), positions=64)
    assert _error(small, net, new_images) > 0.1
    assert _error(result.model, net, new_images) < 1e-4
    assert not result.skipped
    assert [r["layer"] for r in result.repairs] == [
        "stem", "squeeze", "excite", "depthwise", "grouped", "twice", "head"]
    assert max(r["error"] for r in result.repairs) < 1e-3
    assert all(torch.equal(v, before[name]) for name, v in small.state_dict().items())


def test_low_memory_gives_the_same_network(net, images):
    small = _cut(net, [0, 1, 2, 6, 7, 8])
    a, b = (suture.repair(net, small, images, low_memory=low).model for low in (False, True))
    for (name, x), y in zip(a.state_dict().items(), b.state_dict().values()):
        torch.testing.assert_close(x, y, msg=lambda m, n=name: f"{n}: {m}")


def test_repaired_layers_vary_as_much_as_the_original_ones(net, images):
    fixed = suture.repair(net, _cut(net, [1, 2, 4, 7, 9, 10]), images).model
    seen = {}
    for model in (net, fixed):
        for name in ("grouped", "head"):
            getattr(model, name).register_forward_hook(
                lambda _m, _x, out, key=(model, name): seen.setdefault(key, []).append(out))
        with torch.no_grad():
            for x in images:
                model(x)
    for name in ("grouped", "head"):
        ours, theirs = (torch.cat(seen[model, name]).transpose(0, 1).flatten(1)
                        for model in (fixed, net))
        torch.testing.assert_close(ours.mean(1), theirs.mean(1), atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(ours.std(1), theirs.std(1), atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("n", [1, 4, 16])
def test_a_few_images_do_no_harm(net, new_images, n):
    small = _cut(net, [0, 1, 2, 6, 7, 8])
    few = torch.randn(n, 3, 8, 8, generator=torch.Generator().manual_seed(3))
    repaired = suture.repair(net, small, [few]).model
    assert _error(repaired, net, new_images) < _error(small, net, new_images)


def test_networks_that_do_not_match_are_refused(net, images):
    with pytest.raises(ValueError, match="nothing to repair"):
        suture.repair(net, net, images)
    with pytest.raises(ValueError, match="no layer named '0'"):
        suture.repair(net, nn.Sequential(nn.Conv2d(3, 4, 1)), images)


@pytest.mark.parametrize("geometry", [
    {"kernel_size": 3, "padding": 1},
    {"kernel_size": (3, 5), "stride": (2, 1), "padding": (1, 2), "dilation": (2, 1)},
    {"kernel_size": 3, "padding": "same", "padding_mode": "reflect"},
    {"kernel_size": 1, "stride": 2}])
def test_patches_at_some_positions_are_those_of_the_whole_map(geometry):
    conv, x = nn.Conv2d(3, 4, **geometry), torch.randn(2, 3, 17, 13)
    at = torch.randperm(conv(x)[0, 0].numel())[:20]
    assert torch.equal(patches_at(conv, x, at), input_patches(conv, x)[:, :, at])
