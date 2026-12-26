"""
===============================================================================
File:               test_coupled.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Layers that must lose the same channels: a depthwise
                    convolution with the layer before it, and the layers whose
                    outputs are added. In most tests every channel has an exact
                    copy, so a right cut and repair give back the same output.
===============================================================================
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import suture
from suture.algo.discovery import conv_prunable_set
from suture.algo.pruning import apply_plan_surgery, prune_producer_layer
from suture.algo.scoring import select_indices_to_prune
from suture.engine.selection import _weight_scores
from suture.utils.flops import conv2d_macs, linear_macs, realized_plan_cost

SIZE = (1, 3, 8, 8)
C = 12


class Separable(nn.Module):
    """A convolution, two depthwise layers after it, and the 1x1 layer that reads them."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, C, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(C)
        self.dw1 = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False)
        self.bn1 = nn.BatchNorm2d(C)
        self.dw2 = nn.Conv2d(C, C, 3, stride=2, padding=1, groups=C)
        self.point = nn.Conv2d(C, 6, 1)

    def forward(self, x):
        x = F.relu6(self.bn(self.conv(x)))
        x = F.relu6(self.bn1(self.dw1(x)))
        return self.point(torch.relu(self.dw2(x))).mean((2, 3))


class Residual(nn.Module):
    """A skip path written by three layers.

    ``both`` reads the path and writes to it, ``norm`` acts on the sum, and a
    convolution and a flattened linear layer read the end of it.
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, C, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(C)
        self.inner = nn.Conv2d(C, 10, 3, padding=1)
        self.outer = nn.Conv2d(10, C, 3, padding=1, bias=False)
        self.bn_outer = nn.BatchNorm2d(C)
        self.both = nn.Conv2d(C, C, 1)
        self.norm = nn.BatchNorm2d(C)
        self.read = nn.Conv2d(C, 5, 3)
        self.fc = nn.Linear(C * 4 * 4, 5)

    def forward(self, x):
        x = torch.relu(self.bn(self.stem(x)))
        x = torch.relu(x + self.bn_outer(self.outer(torch.relu(self.inner(x)))))
        x = x + torch.tanh(self.both(x))
        x = torch.relu(self.norm(x))
        return self.read(x).mean((2, 3)) + self.fc(F.max_pool2d(x, 2).flatten(1))


@torch.no_grad()
def _twinned(model, names):
    """Give the second half of the channels of ``names`` the parameters of the first half."""
    torch.manual_seed(0)
    model.train()
    model(torch.randn(64, *SIZE[1:]))       # gives the BatchNorms real statistics
    for name in names:
        layer = model.get_submodule(name)
        for values in (layer.weight, layer.bias, getattr(layer, "running_mean", None),
                       getattr(layer, "running_var", None)):
            if values is not None:
                values[C // 2:] = values[:C // 2]
    return model.eval()


@pytest.fixture
def separable():
    torch.manual_seed(0)
    return _twinned(Separable(), ["conv", "bn", "dw1", "bn1", "dw2"])


@pytest.fixture
def residual():
    torch.manual_seed(0)
    return _twinned(Residual(), ["stem", "bn", "outer", "bn_outer", "both", "norm"])


@pytest.fixture
def images():
    g = torch.Generator().manual_seed(1)
    return [torch.randn(64, *SIZE[1:], generator=g) for _ in range(6)]


@torch.no_grad()
def _error(got, model, x):
    y = model(x)
    return float((got(x) - y).norm() / (y - y.mean(0)).norm())


def _names(items):
    return [item["conv_name"] for item in items]


# --- depthwise layers ------------------------------------------------------------

def test_depthwise_layers_are_cut_with_the_layer_before_them(separable, images):
    dense = copy.deepcopy(separable)
    out = suture.compress(separable, images, ratio=0.5)
    new = out.model
    assert _names(out.plan) == ["conv"]
    assert new.conv.out_channels == new.bn.num_features == new.bn1.num_features == C // 2
    assert all(d.groups == d.in_channels == d.out_channels == C // 2 for d in (new.dw1, new.dw2))
    assert new.point.in_channels == C // 2
    assert _error(new, dense, images[0]) < 2e-2
    bare = suture.compress(separable, images, ratio=0.5, repair="none").model
    assert _error(bare, dense, images[0]) > 0.2
    assert out.refused.pop("point").startswith("terminal: ")
    assert out.refused == {"dw1": "cut_with: conv", "dw2": "cut_with: conv"}


def test_the_thesis_admission_still_refuses_them(separable, residual):
    items, rejected = conv_prunable_set(separable, SIZE, with_rejects=True)
    assert not items
    assert {r["conv_name"]: r["reason"] for r in rejected}["conv"] == "grouped_consumer"
    assert _names(conv_prunable_set(residual, SIZE)) == ["inner"]


# --- skip paths -------------------------------------------------------------------

def test_a_skip_path_is_cut_only_on_request(residual, images):
    assert _names(suture.find_prunable(residual, SIZE)[0]) == ["inner"]
    items, refused = suture.find_prunable(residual, SIZE, streams=True)
    assert _names(items) == ["inner", "stem"]
    # The output of `read` is added to that of `fc`; `streams` is on, so it is not advised.
    assert refused.pop("read") == "sum_coupled: its output is added to another tensor"
    assert refused == {"both": "cut_with: stem", "outer": "cut_with: stem"}
    assert not suture.compress(residual, images, ratio={"inner": 0.3}).refused.keys() & {"inner"}


@pytest.mark.parametrize("repair", ["none", "mean_shift", "mean_var", "full", "full_var"])
def test_every_layer_on_the_path_loses_the_same_channels(residual, images, repair):
    out = suture.compress(residual, images, ratio={"stem": 0.5}, streams=True, repair=repair)
    new = out.model
    for layer in (new.stem, new.outer, new.both):
        assert layer.out_channels == C // 2
    for layer in (new.inner, new.both, new.read):
        assert layer.in_channels == C // 2
    assert new.bn.num_features == new.bn_outer.num_features == new.norm.num_features == C // 2
    assert new.fc.in_features == C // 2 * 16
    error = _error(new, residual, images[0])
    assert error < 2e-2 if repair.startswith("full") else error > 0.05


def test_the_plan_rebuilds_the_network(residual, images):
    out = suture.compress(residual, images, ratio=0.5, streams=True, repair="none")
    again = copy.deepcopy(residual)
    apply_plan_surgery(again, out.plan)
    assert torch.equal(again.eval()(images[0]), out.model(images[0]))


def test_the_search_can_cut_the_path(residual, images):
    def score(model):
        return -_error(model, residual, images[-1])

    kw = dict(max_loss=0.1, depths=2)
    out = suture.compress_to_target(residual, images[:-1], score, streams=True, **kw)
    assert "stem" in _names(out.plan) and out.score_before - out.score_after <= 0.1
    assert out.params_after < suture.compress_to_target(
        residual, images[:-1], score, **kw).params_after


def test_weight_scores_count_every_writer(residual):
    item = suture.find_prunable(residual, SIZE, streams=True)[0][1]
    before = _weight_scores(residual, item)["l2"]
    with torch.no_grad():
        residual.outer.weight[3] *= 10
    after = _weight_scores(residual, item)["l2"]
    assert after[3] > before[3] and torch.equal(after[:3], before[:3])


def test_a_group_is_named_by_its_first_layer_and_skipped_as_a_whole(residual, images):
    with pytest.raises(ValueError, match="cut_with: stem"):
        suture.compress(residual, images, ratio={"outer": 0.5}, streams=True)
    out = suture.compress(residual, images, ratio=0.3, streams=True, skip=["outer"])
    assert _names(out.plan) == ["inner"]


class Preactivated(nn.Module):
    """Every norm acts on the path, and the first layer has none of its own."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, C, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(C)
        self.inner = nn.Conv2d(C, 10, 3, padding=1)
        self.outer = nn.Conv2d(10, C, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(C)
        self.fc = nn.Linear(C, 5)

    def forward(self, x):
        x = self.stem(x)
        x = x + self.outer(torch.relu(self.inner(torch.relu(self.bn1(x)))))
        return self.fc(torch.relu(self.bn2(x)).mean((2, 3)))


def test_the_norms_of_a_preactivated_path_are_cut_once(images):
    torch.manual_seed(0)
    net = _twinned(Preactivated(), ["stem", "bn1", "outer", "bn2"])
    new = suture.compress(net, images, ratio={"stem": 0.5}, streams=True).model
    assert new.bn1.num_features == new.bn2.num_features == new.fc.in_features == C // 2
    assert _error(new, net, images[0]) < 2e-2


def test_a_layer_without_a_norm_is_not_given_its_neighbours():
    net = nn.Sequential(nn.Conv2d(3, C, 3), nn.ReLU(), nn.Conv2d(C, C, 3),
                        nn.BatchNorm2d(C), nn.ReLU(), nn.Conv2d(C, 5, 1))
    items, _ = suture.find_prunable(net, SIZE)
    assert [(i["conv_name"], i["post_bn_name"]) for i in items] == [("0", None), ("2", "3")]


class Odd(Residual):
    """The same path with one more use of it, which no cut can preserve."""

    def __init__(self, use):
        super().__init__()
        self.use = use

    def forward(self, x):
        path = torch.relu(self.bn(self.stem(x)))
        path = path + self.outer(torch.relu(self.inner(path)))
        return self.use(self, x, path)


@pytest.mark.parametrize("use, reason", [
    (lambda m, x, path: (path, m.read(path)), "model_output"),
    (lambda m, x, path: m.read(path) * path.mean(1, keepdim=True)[..., 1:-1, 1:-1],
     "survivors_change: output"),
    (lambda m, x, path: m.read(F.normalize(path, dim=1)), "survivors_change"),
    (lambda m, x, path: m.read(path + x.mean(1, keepdim=True).expand(-1, C, -1, -1)),
     "does_not_run"),
], ids=["returned", "averaged", "normalised", "fixed-width"])
def test_a_path_with_a_use_the_cut_would_change_is_refused(use, reason):
    torch.manual_seed(0)
    items, refused = suture.find_prunable(Odd(use).eval(), SIZE, streams=True)
    assert "stem" not in _names(items)
    assert refused["stem"].startswith(reason)


# --- the surgery and the closed-form count ------------------------------------------

def test_layers_of_different_widths_are_not_coupled(residual):
    before = copy.deepcopy(residual.state_dict())
    with pytest.raises(ValueError, match="equal width"):
        prune_producer_layer(residual, "stem", ["inner"], keep=[0, 1],
                             coupled=[{"name": "inner"}])
    assert all(torch.equal(v, before[k]) for k, v in residual.state_dict().items())


@pytest.mark.parametrize("name, repair", [("separable", "none"), ("separable", "full"),
                                          ("residual", "none"), ("residual", "full")])
def test_the_closed_form_count_agrees_with_the_cut_network(name, repair, request, images):
    net = request.getfixturevalue(name)
    out = suture.compress(net, images, ratio=0.4, streams=True, repair=repair, selection="l2")
    cost = realized_plan_cost(net, out.plan, SIZE, add_compensation_bias=repair == "full")
    assert cost["params_final"] == out.params_after
    assert cost["macs_final"] == conv2d_macs(out.model, SIZE)
    assert cost["macs_linear_final"] == linear_macs(out.model, SIZE)


@pytest.mark.parametrize("selection", ["l2", "wvr"])
def test_the_surgery_and_the_scores_rank_a_group_alike(residual, selection):
    item = suture.find_prunable(residual, SIZE, streams=True)[0][1]
    with torch.no_grad():
        residual.outer.weight.mul_(torch.linspace(0, 9, C).view(-1, 1, 1, 1))
    scores = _weight_scores(residual, item)[selection]
    keep, _, _ = prune_producer_layer(
        residual, "stem", item["next_layer_names"], keep_count=5, selection=selection,
        post_bn_name=item["post_bn_name"], coupled=item["coupled"])
    assert keep == select_indices_to_prune(scores, keep_count=5)[0]
