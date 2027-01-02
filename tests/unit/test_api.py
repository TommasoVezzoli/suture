"""
===============================================================================
File:               test_api.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The one-call interface: what it cuts, what it leaves alone,
                    and that it does the same work as the drivers' engine.
===============================================================================
"""
from __future__ import annotations

import ast
import copy
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

import suture
from suture.algo.attention import convert_attention
from suture.algo.pruning import apply_plan_surgery
from suture.algo.scoring import select_indices_to_prune
from suture.api import _rank


class Net(nn.Module):
    """Two convolutions with BatchNorm, a flattened linear layer and a head."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 12, 3, padding=1)
        self.fc1 = nn.Linear(12 * 4 * 4, 20)
        self.fc2 = nn.Linear(20, 5)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = nn.functional.max_pool2d(torch.relu(self.conv2(x)), 2)
        return self.fc2(torch.relu(self.fc1(x.flatten(1))))


@pytest.fixture
def net():
    torch.manual_seed(0)
    model = Net()
    model(torch.randn(64, 3, 8, 8))     # gives the BatchNorm real statistics
    return model.eval()


@pytest.fixture
def images():
    g = torch.Generator().manual_seed(1)
    return [torch.randn(64, 3, 8, 8, generator=g) for _ in range(8)]


def _error(model, dense, x):
    with torch.no_grad():
        return float(((model(x) - dense(x)) ** 2).mean())


def test_find_prunable_reports_both_kinds_and_the_refusals(net):
    items, refused = suture.find_prunable(net, (1, 3, 8, 8))
    assert [i["conv_name"] for i in items] == ["conv1", "conv2"]
    items, refused = suture.find_prunable(net, (1, 3, 8, 8), linear=True)
    assert [i["conv_name"] for i in items] == ["conv1", "conv2", "fc1"]
    assert list(refused) == ["fc2"] and refused["fc2"].startswith("terminal: ")


@pytest.mark.parametrize("selection", ["obc_greedy", "l2"])
def test_a_uniform_cut_shrinks_every_layer_and_leaves_the_input_alone(net, images, selection):
    before = copy.deepcopy(net.state_dict())
    out = suture.compress(net, images, ratio=0.5, selection=selection, linear=True)
    assert out.model.conv1.out_channels == 8 and out.model.bn1.num_features == 8
    assert out.model.conv2.out_channels == 6 and out.model.fc1.in_features == 6 * 16
    assert out.model.fc1.out_features == 10
    assert out.params_after == sum(p.numel() for p in out.model.parameters())
    assert 0.0 < out.params_removed < 1.0
    assert out.model(images[0]).shape == (64, 5)
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())


def test_the_repair_lowers_the_output_error_on_unseen_images(net, images):
    x = torch.randn(256, 3, 8, 8, generator=torch.Generator().manual_seed(9))
    cut = {arm: _error(suture.compress(net, images, ratio=0.5, repair=arm).model, net, x)
           for arm in ("none", "full")}
    assert cut["full"] < 0.7 * cut["none"]


def _is_the_plan_repaired(out, net, images):
    cut = copy.deepcopy(net)
    apply_plan_surgery(cut, out.plan)
    want, got = suture.repair(net, cut, images).model.state_dict(), out.model.state_dict()
    return want.keys() == got.keys() and all(torch.equal(v, got[k]) for k, v in want.items())


def test_low_memory_gives_the_same_network(net, images):
    ours, theirs = (suture.compress(net, images, ratio=0.5, linear=True, low_memory=low)
                    for low in (True, False))
    assert [i["keep"] for i in ours.plan] == [i["keep"] for i in theirs.plan]
    torch.testing.assert_close(ours.model(images[0]), theirs.model(images[0]))


def test_it_repairs_as_repair_does(net, images):
    out = suture.compress(net, images, ratio=0.25)
    assert out.plan and _is_the_plan_repaired(out, net, images)


def test_ratio_by_layer_and_skip(net, images):
    named = suture.compress(net, images, ratio={"conv2": 0.5})
    assert [i["conv_name"] for i in named.plan] == ["conv2"]
    skipped = suture.compress(net, iter(images), ratio=0.5, skip=["conv2"])
    assert [i["conv_name"] for i in skipped.plan] == ["conv1"]
    untouched = suture.compress(net, images, ratio=0.0)
    assert untouched.plan == [] and untouched.params_removed == 0.0


@pytest.mark.parametrize("kwargs, message", [
    ({"ratio": 1.0}, "ratio"),
    ({"ratio": {"fc2": 0.5}, "linear": True}, "terminal"),
    ({"ratio": {"fc1": 0.5}}, "linear=True"),
    ({"ratio": {"conv9": 0.5}}, "conv9"),
    ({"ratio": 0.5, "skip": ["conv9"]}, "conv9"),
    ({"ratio": 0.5, "selection": "taylor"}, "selection"),
    ({"ratio": 0.5, "selection": "wvr", "linear": True}, "linear"),
])
def test_bad_requests_are_refused(net, images, kwargs, message):
    with pytest.raises(ValueError, match=message):
        suture.compress(net, images, **kwargs)


class Attention(nn.Module):
    """One pre-norm transformer block on image patches."""

    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(3, 32, 4, 4)
        self.norm1, self.norm2 = nn.LayerNorm(32), nn.LayerNorm(32)
        self.attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.up, self.down = nn.Linear(32, 64), nn.Linear(64, 32)
        self.head = nn.Linear(32, 5)

    def forward(self, x):
        x = self.patches(x).flatten(2).transpose(1, 2)
        y = self.norm1(x)
        x = x + self.attention(y, y, y, need_weights=False)[0]
        return self.head((x + self.down(torch.relu(self.up(self.norm2(x))))).mean(1))


def test_a_converted_self_attention_is_cut_evenly_in_every_head_and_repaired():
    torch.manual_seed(0)
    net = Attention().eval()
    g = torch.Generator().manual_seed(1)
    images = [torch.randn(16, 3, 16, 16, generator=g) for _ in range(8)]
    convert_attention(net, images[0])
    cut = {arm: suture.compress(net, images, ratio=0.5, linear=True, repair=arm)
           for arm in ("none", "full")}
    assert {i["conv_name"]: len(i["keep"]) for i in cut["full"].plan} == \
        {"attention.value": 16, "up": 32}
    value = next(i for i in cut["full"].plan if i["conv_name"] == "attention.value")
    assert [sum(k // 8 == head for k in value["keep"]) for head in range(4)] == [4] * 4
    x = torch.randn(64, 3, 16, 16, generator=g)
    assert _error(cut["full"].model, net, x) < 0.7 * _error(cut["none"].model, net, x)


# --- which filters go -----------------------------------------------------------

@pytest.mark.parametrize("selection", ["obc_greedy", "l2", "wvr"])
def test_the_filters_that_matter_least_are_the_ones_removed(net, images, selection):
    useless = [1, 4, 5, 8, 10, 11]
    with torch.no_grad():
        net.conv2.weight[useless] *= 1e-3
        net.conv2.bias[useless] = 0.0
    kept = [i for i in range(12) if i not in useless]
    out = suture.compress(net, images, ratio={"conv2": 0.5}, selection=selection)
    assert out.plan[0]["keep"] == kept
    found = suture.compress_to_target(net, images, lambda m: 1.0, max_loss=0.1, depths=1,
                                      selection=selection, skip=["conv1"])
    assert found.plan[0]["keep"] == kept


def test_one_ranking_serves_every_depth_of_the_search(net, images):
    """The search ranks a layer once, down to its narrowest width, and reads every
    wider cut from that ranking: each must be the set ranked for that width alone."""
    item = suture.find_prunable(net, images[0].shape)[0][1]
    ranked, = _rank(net, [item], images, "obc_greedy", [3], low_memory=False)
    for n_keep in (3, 6, 9):
        alone = suture.compress(net, images, ratio={"conv2": 1 - n_keep / 12})
        assert select_indices_to_prune(ranked, keep_count=n_keep)[0] == alone.plan[0]["keep"]


# --- the layers that read a cut one ---------------------------------------------

class Standardised(nn.Conv2d):
    """Weight standardisation: the weight that runs is computed at every call."""

    def forward(self, x):
        w = self.weight - self.weight.mean((1, 2, 3), keepdim=True)
        return F.conv2d(x, w / w.std((1, 2, 3), keepdim=True), self.bias, self.stride,
                        self.padding)


class Squashed(nn.Conv2d):
    def forward(self, x):
        return torch.tanh(super().forward(x))


def _pair_with_twins(reader):
    """A layer whose last 8 filters repeat its first 8, and the layer that reads it.

    Half the filters can go at no cost, if and only if the repair is exact.
    """
    first = nn.Conv2d(3, 16, 3, padding=1)
    with torch.no_grad():
        first.weight[8:], first.bias[8:] = first.weight[:8], first.bias[:8]
    return nn.Sequential(first, nn.ReLU(), reader, nn.Flatten(), nn.LazyLinear(5))


@pytest.mark.parametrize("reader", [
    lambda: nn.Conv2d(16, 6, 3, stride=2, padding=1),
    lambda: nn.Conv2d(16, 6, 3, padding=2, dilation=2),
    lambda: nn.Conv2d(16, 6, (4, 3), padding="same"),
    lambda: nn.Conv2d(16, 6, 3, padding="valid"),
    lambda: nn.Conv2d(16, 6, 3, padding=1, padding_mode="reflect"),
    lambda: nn.Conv2d(16, 6, 3, padding=(1, 2), padding_mode="circular"),
    lambda: Standardised(16, 6, 3, stride=2),
    lambda: weight_norm(nn.Conv2d(16, 6, 3)),
], ids=["stride", "dilation", "same", "valid", "reflect", "circular", "standardised",
        "weight_norm"])
def test_a_reader_is_repaired_whatever_its_geometry_or_reparameterisation(images, reader):
    torch.manual_seed(0)
    net = _pair_with_twins(reader()).eval()
    net(images[0])
    with torch.no_grad():
        before = net(images[1])
    cut = {arm: suture.compress(net, images, ratio={"0": 0.5}, repair=arm).model
           for arm in ("none", "full")}
    assert cut["full"][0].out_channels == 8
    assert _error(cut["full"], net, images[1]) < 1e-3 * _error(cut["none"], net, images[1])
    with torch.no_grad():
        assert torch.equal(net(images[1]), before), "the network given was changed"


def test_a_reader_that_is_not_a_convolution_is_refused(images):
    net = _pair_with_twins(Squashed(16, 6, 3)).eval()
    net(images[0])
    out = suture.compress(net, images, ratio=0.5)
    assert out.refused["0"].startswith("custom_forward: ") and out.plan == []


def test_a_layer_the_network_returns_is_refused(net, images):
    class Features(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return {"features": self.net.conv1(x), "scores": self.net(x)}

    out = suture.compress(Features().eval(), images, ratio=0.5)
    assert out.refused["net.conv1"].startswith("model_output")
    assert [i["conv_name"] for i in out.plan] == ["net.conv2"]


def test_a_compressed_network_is_saved_and_read_back(net, images, tmp_path):
    out = suture.compress(net, images, ratio=0.5)
    torch.save(out.model, tmp_path / "compressed.pt")
    again = torch.load(tmp_path / "compressed.pt", weights_only=False)
    with torch.no_grad():
        assert torch.equal(again(images[0]), out.model(images[0]))


def test_no_images_is_refused(net):
    with pytest.raises(ValueError, match="at least one batch"):
        suture.compress(net, [], ratio=0.5)


@pytest.mark.parametrize("wrap, message", [
    (lambda xs: xs[0], r"\[x\]"),
    (lambda xs: [(x, torch.zeros(len(x))) for x in xs], "inputs alone"),
])
def test_images_of_the_wrong_kind_are_refused(net, images, wrap, message):
    with pytest.raises(TypeError, match=message):
        suture.compress(net, wrap(images), ratio=0.5)


def test_a_layer_both_given_a_ratio_and_skipped_is_refused(net, images):
    with pytest.raises(ValueError, match="in skip"):
        suture.compress(net, images, ratio={"conv2": 0.5}, skip=iter(["conv2"]))


def test_frozen_weights_stay_frozen(net, images):
    for layer in (net.conv1, net.conv2):
        layer.requires_grad_(False)
    out = suture.compress(net, images, ratio=0.5).model
    before = {n: p.requires_grad for n, p in net.named_parameters()}
    after = {n: p.requires_grad for n, p in out.named_parameters()}
    assert {n: after[n] for n in before} == before
    assert not after["conv1.bias"]      # added by the repair


class Auxiliary(Net):
    """A second head, used in training only, that reads ``conv1``."""

    def __init__(self):
        super().__init__()
        self.aux = nn.Conv2d(16, 5, 1)

    def forward(self, x):
        out = super().forward(x)
        return (out, self.aux(self.conv1(x))) if self.training else out


def test_a_branch_used_only_in_training_warns_when_the_cut_breaks_it(images):
    net = Auxiliary().eval()
    with pytest.warns(UserWarning, match="training mode: aux"):
        suture.compress(net, images, ratio={"conv1": 0.5})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        suture.compress(net, images, ratio={"conv2": 0.5})


class Concatenated(nn.Module):
    """One normalisation over two layers' channels, as in DenseNet."""

    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Conv2d(3, 8, 1), nn.Conv2d(3, 8, 1)
        self.bn, self.head = nn.BatchNorm2d(16), nn.Conv2d(16, 4, 1)

    def forward(self, x):
        return self.head(self.bn(torch.cat([self.a(x), self.b(x)], 1)))


def test_no_refusal_is_a_bare_exception():
    _, refused = suture.find_prunable(Concatenated().eval(), (1, 3, 8, 8))
    assert refused and not any("Error" in r.split(":")[0] for r in refused.values())


# --- compress_to_target -------------------------------------------------------

@pytest.fixture
def agreement(net):
    """A score that needs no dataset: minus the distance from the original outputs."""
    x = torch.randn(128, 3, 8, 8, generator=torch.Generator().manual_seed(5))
    dense = copy.deepcopy(net)
    with torch.no_grad():
        scale = float((dense(x) ** 2).mean())
    calls = []

    def evaluate(model):
        calls.append(1)
        return 1.0 - _error(model, dense, x) / scale

    evaluate.calls = calls
    return evaluate


def test_the_target_is_met_and_the_input_is_left_alone(net, images, agreement):
    before = copy.deepcopy(net.state_dict())
    out = suture.compress_to_target(net, images, agreement, max_loss=0.02, depths=4,
                                    linear=True)
    assert out.plan and out.params_after == sum(p.numel() for p in out.model.parameters())
    assert out.score_before - out.score_after <= 0.02
    assert agreement(out.model) == pytest.approx(out.score_after, abs=1e-6)
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())


def test_the_most_compressed_plan_within_the_target_is_returned(net, images, agreement):
    out = suture.compress_to_target(net, images, agreement, max_loss=0.02, depths=4,
                                    linear=True)
    within = [t for t in out.trials if t["loss"] <= 0.02]
    assert len(within) < len(out.trials), "every plan met the target: nothing was tested"
    assert out.params_removed == pytest.approx(max(t["params_removed"] for t in within))
    looser = suture.compress_to_target(net, images, agreement, max_loss=0.1, depths=4,
                                    linear=True)
    assert looser.params_removed > out.params_removed


def test_every_layer_is_measured_at_every_depth_and_no_plan_twice(net, images, agreement):
    out = suture.compress_to_target(net, images, agreement, max_loss=0.02, depths=3,
                                    linear=True)
    assert [(r["layer"], r["keep"]) for r in out.sensitivity] == [
        ("conv1", 4), ("conv1", 8), ("conv1", 12), ("conv2", 3), ("conv2", 6),
        ("conv2", 9), ("fc1", 5), ("fc1", 10), ("fc1", 15)]
    assert len({tuple(t["keep"].items()) for t in out.trials}) == len(out.trials)
    assert len(agreement.calls) == 1 + len(out.sensitivity) + len(out.trials)


def test_the_plan_rebuilds_the_returned_network(net, images, agreement):
    out = suture.compress_to_target(net, images, agreement, max_loss=0.02, depths=4)
    assert out.plan and _is_the_plan_repaired(out, net, images)


def test_the_search_uses_the_repair_and_leaves_out_the_layers_it_is_told_to(
        net, images, agreement):
    loss = {}
    for repair in ("none", "full"):
        out = suture.compress_to_target(net, images, agreement, max_loss=0.5, depths=1,
                                        skip=["conv1"], repair=repair)
        assert [r["layer"] for r in out.sensitivity] == ["conv2"]
        loss[repair] = out.sensitivity[0]["loss"]
    assert loss["full"] < 0.7 * loss["none"]


def test_an_unreachable_target_returns_an_uncut_copy(net, images):
    params = sum(p.numel() for p in net.parameters())
    out = suture.compress_to_target(
        net, images, lambda m: float(sum(p.numel() for p in m.parameters()) == params),
        max_loss=0.5, depths=3)
    assert out.plan == [] and out.params_removed == 0.0
    assert out.score_after == out.score_before == 1.0
    assert out.model is not net


def test_an_evaluation_that_trains_is_refused(net, images):
    def trains(model):
        model.train()
        model(images[0])
        return 1.0
    with pytest.raises(RuntimeError, match="running statistics"):
        suture.compress_to_target(net, images, trains, max_loss=0.1)


@pytest.mark.parametrize("score, kwargs, message", [
    (1.0, {"max_loss": 0.0}, "max_loss"),
    (1.0, {"max_loss": 0.1, "depths": 0}, "depths"),
    (float("nan"), {"max_loss": 0.1}, "finite"),
])
def test_bad_searches_are_refused(net, images, score, kwargs, message):
    with pytest.raises(ValueError, match=message):
        suture.compress_to_target(net, images, lambda m: score, **kwargs)


def test_the_package_imports_nothing_else_from_the_repository():
    """What is installed is `suture/` alone, so it cannot need `thesis` or `networks`."""
    package = Path(suture.__file__).parent
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not {n.partition(".")[0] for n in names} & {"thesis", "networks", "scripts"}, path
