"""
===============================================================================
File:               test_few_samples.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        A large consumer calibrated on fewer samples than it has
                    inputs keeps the samples instead of its Gram matrix. Every
                    quantity read from it must be the one the Gram gives.
===============================================================================
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

import suture
from suture.engine import ranking
from thesis.engine import compensation as C
from thesis.engine.decomposition import (
    repair_plan_sequential, residual_energy_per_channel, restrict_accumulator)

K, CHANNELS, D = 4, 15, 60
KW = dict(l2=1e-3, ridge_form="relative")


def _accumulator(monkeypatch, *, large, batches):
    monkeypatch.setattr(ranking, "LARGE_INPUT", 0 if large else 10**9)
    acc = ranking.ConsumerGramAccumulator(D, batches[0][1].shape[0])
    for X, Y in batches:
        acc.update(X, Y)
    return acc


def _batches(n, c_out, count=3):
    g = torch.Generator().manual_seed(0)
    mixing = torch.randn(c_out, D, generator=g)
    out = []
    for _ in range(count):
        X = torch.randn(D, n, generator=g) + torch.linspace(0, 2, D).unsqueeze(1)
        X[D // 2:] = 0.8 * X[:D // 2] + 0.2 * X[D // 2:]
        out.append((X, mixing @ X + 0.1))
    return out


@pytest.fixture(params=[5, 90], ids=["narrow-output", "output-wider-than-samples"])
def pair(request, monkeypatch):
    batches = _batches(12, request.param)
    few = _accumulator(monkeypatch, large=True, batches=batches)
    gram = _accumulator(monkeypatch, large=False, batches=batches)
    assert few.batches is not None and gram.batches is None
    return few, gram


def _close(a, b):
    torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("fit_bias", [True, False])
def test_the_solution_is_the_same(pair, fit_bias):
    few, gram = pair
    rows = list(range(8, 40))
    for a, b in ((few, gram), (restrict_accumulator(few, rows), restrict_accumulator(gram, rows))):
        (W, bias), (W_ref, bias_ref) = (acc.solve(fit_bias=fit_bias, **KW) for acc in (a, b))
        _close(W, W_ref)
        if fit_bias:
            _close(bias, bias_ref)
            _close(C.variance_correct(W, a)[0], C.variance_correct(W, b)[0])
        assert a.batches is not None, "the Gram was formed after all"


def test_the_residual_is_the_same(pair):
    few, gram = pair
    rows = list(range(0, 32))
    W, b = restrict_accumulator(few, rows).solve(**KW)
    _close(residual_energy_per_channel(few, W, b, rows),
           residual_energy_per_channel(gram, W, b, rows))
    assert few.batches is not None


@pytest.mark.parametrize("fit_bias", [True, False])
@pytest.mark.parametrize("span, groups", [((0, CHANNELS), 1), ((0, CHANNELS), 3), ((2, 9), 1)])
def test_the_greedy_removes_the_same_channels_at_the_same_cost(pair, fit_bias, span, groups):
    few, gram = pair
    got, want = (ranking.greedy_structured_obc_order_multi(
        [{"accumulator": acc, "k_per_channel": K, "span": span}], fit_bias=fit_bias,
        groups=groups, **KW) for acc in (few, gram))
    assert got["removal_order"] == want["removal_order"]
    _close(torch.tensor(got["saliencies"]), torch.tensor(want["saliencies"]))
    _close(torch.tensor(got["recon_curve"]), torch.tensor(want["recon_curve"]))
    assert few.batches is not None


def test_the_gram_is_formed_bit_for_bit_once_samples_outnumber_inputs(monkeypatch):
    batches = _batches(25, 5)
    many = _accumulator(monkeypatch, large=True, batches=batches)
    gram = _accumulator(monkeypatch, large=False, batches=batches)
    assert many.batches is None
    assert torch.equal(many.XtX, gram.XtX) and torch.equal(many.YtX, gram.YtX)


@pytest.mark.parametrize("repair", ["mean_var", "full", "full_var"])
def test_a_flattened_layer_is_repaired_alike(monkeypatch, repair):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Flatten(),
                        nn.Linear(8 * 36, 6)).eval()
    images = [torch.randn(20, 3, 6, 6) for _ in range(4)]
    outputs = []
    for limit in (0, 10**9):
        monkeypatch.setattr(ranking, "LARGE_INPUT", limit)
        plan = suture.compress(net, images, ratio=0.5, repair="none").plan
        cut = copy.deepcopy(net)
        repair_plan_sequential(cut, plan, images, arm=repair, selection="obc_greedy", l2=1e-3,
                               ridge_form="relative", decompose=False, progress=False)
        outputs.append((plan[0]["keep"], cut(images[0])))
    assert outputs[0][0] == outputs[1][0]
    torch.testing.assert_close(outputs[0][1], outputs[1][1], rtol=1e-4, atol=1e-5)
