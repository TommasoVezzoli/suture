"""Unit tests for `suture.engine.compensation`: the ridge solve, capture and
write-back, the sequential plan driver, and how a filter selection is named."""

import copy
import inspect

import pytest
import torch
import torch.nn as nn

from suture.algo.scoring import score_filters
from suture.algo.surgery import slice_conv_input
from suture.engine import pipeline
from suture.engine.compensation import SELECTIONS, _resolve_selection
from suture.engine.compensation import (ConsumerGramAccumulator, accumulate_consumer_grams,
                                        build_compensated_consumer, compensate_plan_sequential,
                                        consumer_reconstruction_error)

F64 = torch.float64


def _calib(n_items, *shape):
    return [torch.randn(*shape) for _ in range(n_items)]


def _l2_keep(producer):
    """Indices of the stronger half of the producer's filters, sorted."""
    c = producer.out_channels
    strength = producer.weight.detach().reshape(c, -1).norm(dim=1)
    return sorted(torch.argsort(strength, descending=True)[: c // 2].tolist())


def _errors(net, producer, consumer, calib, l2):
    """(error of the plain cut, error after the repair) on the captured moments."""
    keep = _l2_keep(producer)
    acc = accumulate_consumer_grams(net, consumer, iter(calib), keep, device="cpu")
    cut = consumer_reconstruction_error(acc, consumer, keep_in=keep)
    fixed = build_compensated_consumer(slice_conv_input(consumer, keep), acc, l2=l2,
                                       ridge_form="absolute")
    return cut, consumer_reconstruction_error(acc, fixed)


# ---------------------------------------------------------------------------
# solve, capture, write-back
# ---------------------------------------------------------------------------
def test_an_exact_linear_map_is_recovered():
    torch.manual_seed(0)
    d_in, c_out, n = 6, 3, 4000
    true_w = torch.randn(c_out, d_in, dtype=F64)
    true_b = torch.randn(c_out, dtype=F64)
    inputs = torch.randn(d_in, n, dtype=F64)
    acc = ConsumerGramAccumulator(d_in=d_in, c_out=c_out)
    acc.update(inputs, true_w @ inputs + true_b[:, None])

    got_w, got_b = acc.solve(l2=1e-8, fit_bias=True, ridge_form="absolute")
    assert torch.allclose(got_w, true_w, atol=1e-4)
    assert torch.allclose(got_b, true_b, atol=1e-4)


@pytest.mark.parametrize("kernel", [1, 3], ids=["1x1", "3x3"])
def test_the_repair_beats_the_plain_cut(kernel):
    torch.manual_seed(1)
    prod = nn.Conv2d(4, 8, 3, padding=1)
    cons = nn.Conv2d(8, 5, (kernel, kernel), padding=(kernel // 2, kernel // 2), bias=False)
    net = nn.Sequential(prod, nn.ReLU(), cons).eval()
    calib = _calib(12, 2, 4, 16, 16)
    cut, fixed = _errors(net, prod, cons, calib, l2=1e-4)
    assert fixed < cut


def test_correlated_channels_are_largely_recovered():
    """If the dropped channels are predictable from the kept ones, as in trained
    networks, the repair wins back a large part of the lost output."""
    torch.manual_seed(2)
    prod = nn.Conv2d(3, 12, 3, padding=1)
    with torch.no_grad():
        # rank-3 filter bank: post-ReLU channels are strongly correlated
        atoms = torch.randn(3, 3, 3, 3)
        mix = torch.randn(12, 3)
        prod.weight.copy_(torch.einsum("mr,rixy->mixy", mix, atoms))
    cons = nn.Conv2d(12, 6, 1, bias=False)
    net = nn.Sequential(prod, nn.ReLU(), cons).eval()
    calib = _calib(16, 2, 3, 16, 16)
    cut, fixed = _errors(net, prod, cons, calib, l2=1e-5)
    assert fixed < 0.6 * cut


def test_without_an_intercept_the_original_bias_is_not_added_back():
    """With ``fit_bias=False`` the fit already reproduces the old bias, so the new
    layer must have none."""
    torch.manual_seed(0)
    layer = nn.Linear(8, 4).double()
    with torch.no_grad():
        layer.bias.fill_(10.0)
    inputs = torch.randn(4096, 8, dtype=F64) + 3.0
    target = layer(inputs).detach()
    acc = ConsumerGramAccumulator(8, 4)
    acc.update(inputs.t(), target.t())
    rebuilt = build_compensated_consumer(layer, acc, l2=1e-12, fit_bias=False,
                                         ridge_form="absolute")
    assert rebuilt.bias is None
    plain_ls = torch.linalg.lstsq(inputs, target).solution.t()
    with torch.no_grad():
        assert torch.allclose(rebuilt(inputs), inputs @ plain_ls.t(), atol=1e-6)


# ---------------------------------------------------------------------------
# networks for the plan driver
# ---------------------------------------------------------------------------
def _conv(c_in, c_out, k=3, bias=True):
    return nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=bias)


class _Block(nn.Module):
    """conv -> BN -> ReLU -> 1x1 conv."""

    def __init__(self, c_in, c_mid, c_out):
        super().__init__()
        self.conv, self.bn = _conv(c_in, c_mid, bias=False), nn.BatchNorm2d(c_mid)
        self.act, self.cons = nn.ReLU(), _conv(c_mid, c_out, k=1)

    def forward(self, x):
        h = self.act(self.bn(self.conv(x)))
        return self.cons(h)


class _TwoStageNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1, self.s2 = _Block(3, 8, 6), _Block(6, 8, 5)

    def forward(self, x):
        return self.s2(self.s1(x))


class _CatNet(nn.Module):
    """Two conv branches concatenated into a single 3x3 consumer."""

    def __init__(self):
        super().__init__()
        for side in "ab":
            setattr(self, f"p{side}", _conv(3, 8, bias=False))
            setattr(self, f"bn{side}", nn.BatchNorm2d(8))
        self.act, self.cons = nn.ReLU(), _conv(16, 5)

    def forward(self, x):
        branches = [self.act(self.bna(self.pa(x))), self.act(self.bnb(self.pb(x)))]
        return self.cons(torch.cat(branches, dim=1))


class _FullSpanNet(nn.Module):
    """A producer whose single consumer reads all of its channels."""

    def __init__(self):
        super().__init__()
        self.p, self.bn, self.c = _conv(3, 8), nn.BatchNorm2d(8), _conv(8, 5)

    def forward(self, x):
        return self.c(self.bn(self.p(x)))


def _warm(net):
    """Three throwaway forwards. The model is already in eval mode, so the BN
    statistics stay at their defaults; the passes only draw from the random
    stream, which the later fixtures depend on."""
    with torch.no_grad():
        for _ in range(3):
            net(torch.randn(2, 3, 16, 16))
    return net.eval()


def _sequential(net, plan, calib, selection="l2", **kw):
    return compensate_plan_sequential(net, plan, calib, selection=selection, l2=1e-4,
                                      device="cpu", ridge_form="absolute", **kw)


def _assert_never_worse(reports):
    for rep in reports:
        for rec in rep["consumers"].values():
            assert rec["err_comp"] <= rec["err_pruned"] + 1e-9


def _assert_runs(net, n_out=5):
    y = net(torch.randn(1, 3, 16, 16))
    assert y.shape[1] == n_out and torch.isfinite(y).all()


# ---------------------------------------------------------------------------
# the sequential plan driver
# ---------------------------------------------------------------------------
def test_both_branches_of_one_concatenation_can_be_cut():
    """Cutting both producers of a concatenation shrinks and shifts the shared
    consumer's input axis; the second cut must use the rebased offsets."""
    torch.manual_seed(5)
    net = _warm(_CatNet().eval())
    calib = _calib(12, 2, 3, 16, 16)
    plan = [{"conv_name": name, "post_bn_name": bn, "ratio": 0.5,
             "next_layer_names": [{"name": "cons", "offset": off, "length": 8}]}
            for name, bn, off in (("pa", "bna", 0), ("pb", "bnb", 8))]
    reports = _sequential(net, plan, calib, measure_error=True)
    assert len(reports) == 2
    _assert_never_worse(reports)
    assert net.cons.in_channels == 8           # 4 survivors from each branch
    _assert_runs(net)


def test_a_two_layer_plan_shrinks_the_model_and_never_hurts_a_consumer():
    torch.manual_seed(3)
    net = _warm(_TwoStageNet().eval())
    calib = _calib(12, 2, 3, 16, 16)
    plan = [{"conv_name": f"{s}.conv", "next_layer_names": [f"{s}.cons"],
             "post_bn_name": f"{s}.bn", "ratio": 0.5} for s in ("s1", "s2")]
    size = sum(p.numel() for p in net.parameters())
    reports = _sequential(net, plan, calib, measure_error=True)
    assert len(reports) == 2
    _assert_never_worse(reports)
    assert sum(p.numel() for p in net.parameters()) < size
    _assert_runs(net)


@pytest.mark.parametrize("net_cls, item", [
    (_CatNet, {"conv_name": "pa", "post_bn_name": "bna", "ratio": 0.5,
               "next_layer_names": [{"name": "cons", "offset": 0, "length": 8}]}),
    (_TwoStageNet, {"conv_name": "s1.conv", "post_bn_name": "s1.bn", "ratio": 0.5,
                    "next_layer_names": []}),
    (_FullSpanNet, {"conv_name": "p", "post_bn_name": "bn", "keep_count": 4,
                    "next_layer_names": [{"name": "c", "offset": 0, "length": 8}]}),
], ids=["cat", "two-stage", "full-span"])
def test_obc_greedy_without_an_explicit_keep_is_refused(net_cls, item):
    """The greedy needs keep-sets chosen on the dense network beforehand; an item
    that would need scoring is refused by name before the model is touched."""
    torch.manual_seed(6)
    net = net_cls().eval()
    snapshot = {k: v.clone() for k, v in net.state_dict().items()}
    with pytest.raises(ValueError, match=item["conv_name"]):
        _sequential(net, [item], _calib(4, 2, 3, 16, 16), selection="obc_greedy")
    for k, v in net.state_dict().items():
        assert torch.equal(v, snapshot[k])


# ---------------------------------------------------------------------------
# naming the selection
# ---------------------------------------------------------------------------
def test_the_registered_selections_use_the_panel_names():
    assert "obc_greedy" in SELECTIONS
    assert "greedy" not in SELECTIONS          # accepted only as an alias


def test_the_greedy_alias_resolves():
    for given, want in (("greedy", "obc_greedy"), ("obc_greedy", "obc_greedy"),
                        ("wvr", "wvr")):
        assert _resolve_selection(given) == want


def test_an_unknown_selection_raises_rather_than_falling_back():
    with pytest.raises(ValueError, match="Unknown selection"):
        compensate_plan_sequential(nn.Conv2d(3, 4, 1), [], [], selection="taylor",
                                   ridge_form="absolute")


@pytest.mark.parametrize("fn, first_arg", [
    (compensate_plan_sequential, lambda: nn.Conv2d(3, 4, 1)),
    (score_filters, lambda: nn.Conv2d(3, 4, 1).weight),
], ids=["compensate_plan_sequential", "score_filters"])
def test_metric_is_not_an_accepted_keyword(fn, first_arg):
    """`metric` names the task metric; passing it where a selection is meant
    must fail rather than be silently ignored."""
    assert "metric" not in inspect.signature(fn).parameters
    with pytest.raises(TypeError, match="unexpected keyword argument 'metric'"):
        fn(first_arg(), metric="wvr")


@pytest.mark.parametrize("fn", [compensate_plan_sequential, score_filters,
                                pipeline.prune, pipeline.compensate],
                         ids=["compensate_plan_sequential", "score_filters",
                              "prune", "compensate"])
def test_selection_has_no_default(fn):
    """A default would let a plan allocated under one selection be cut under
    another without any error."""
    assert inspect.signature(fn).parameters["selection"].default is inspect.Parameter.empty


def _cut_full_span(selection, *, with_keep, boost=False):
    torch.manual_seed(11)
    net = _FullSpanNet().eval()
    if boost:
        with torch.no_grad():
            # constant, large filters: ranked first by L2 and last by WVR
            net.p.weight[:4] = 3.0
    calib = _calib(4, 2, 3, 16, 16)
    item = {"conv_name": "p", "post_bn_name": "bn",
            "next_layer_names": [{"name": "c", "offset": 0, "length": 8}]}
    item.update({"keep": [0, 2, 4, 6]} if with_keep else {"keep_count": 4})
    _sequential(net, [item], calib, selection=selection)
    return net.state_dict()


def test_an_explicit_keep_makes_the_selection_irrelevant_bit_for_bit():
    """When every item carries `keep` (the panel route), the selection argument is
    never consulted: the weights after the repair are identical bit for bit."""
    def cut(selection):
        torch.manual_seed(11)
        net = copy.deepcopy(_TwoStageNet().eval())
        calib = _calib(4, 2, 3, 16, 16)
        plan = [{"conv_name": "s1.conv", "post_bn_name": "s1.bn", "keep": [0, 2, 4, 6],
                 "next_layer_names": [{"name": "s2.conv", "offset": 0, "length": 8}]}]
        _sequential(net, plan, calib, selection=selection)
        return net.state_dict()

    ref = cut("l2")
    for other in ("obc_greedy", "wvr"):
        got = cut(other)
        assert got.keys() == ref.keys()
        for k in ref:
            assert torch.equal(ref[k], got[k]), f"{k} differs between l2 and {other}"


def test_the_selection_gate_is_not_vacuous():
    """Negative control for the test above: without `keep` the selection does
    decide the survivors, so two selections must give different weights, while
    an explicit `keep` still makes them agree."""
    by_l2 = _cut_full_span("l2", with_keep=False, boost=True)
    by_wvr = _cut_full_span("wvr", with_keep=False, boost=True)
    assert any(not torch.equal(by_l2[k], by_wvr[k]) for k in by_l2), \
        "the selection had no effect even without an explicit keep"

    pinned_l2 = _cut_full_span("l2", with_keep=True)
    pinned_greedy = _cut_full_span("obc_greedy", with_keep=True)
    assert all(torch.equal(pinned_l2[k], pinned_greedy[k]) for k in pinned_l2), \
        "an explicit keep must override the selection"
