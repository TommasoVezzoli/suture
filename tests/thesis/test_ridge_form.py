"""
===============================================================================
File:               test_ridge_form.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Tests for the two ridge forms (`compensation.RIDGE_FORMS`).
                    The relative ridge is scaled by the consumer's WHOLE input,
                    never by its survivors, so that one λ serves every support:
                    the greedy's downdate stays exact and a capture restricted
                    to the survivors takes the same λ as an unrestricted one.
                    Each test carries the fault it exists to catch, injected, so
                    it is proven able to fail.
===============================================================================
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from suture.engine._wiring import channel_patch_rows
from suture.engine.ranking import ConsumerGramAccumulator, greedy_structured_obc_order_multi
from thesis.engine.compensation import accumulate_consumer_grams, recon_error_for_support
from thesis.engine.decomposition import (
    accumulate_unrestricted_grams, decompose_consumer, repair_plan_sequential, restrict_accumulator)

ROOT = Path(__file__).resolve().parents[2]


class _Stage(nn.Module):
    def __init__(self, c_in, c_mid, c_out, k):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_mid, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c_mid)
        self.cons = nn.Conv2d(c_mid, c_out, k, padding=k // 2)

    def forward(self, x):
        return self.cons(torch.relu(self.bn(self.conv(x))))


class _Net(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.s1, self.s2 = _Stage(3, 8, 6, k), _Stage(6, 8, 5, k)

    def forward(self, x):
        return self.s2(self.s1(x))


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(6, 10), nn.Linear(10, 4)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def _net():
    torch.manual_seed(3)
    net = _Net().eval()
    with torch.no_grad():                 # non-trivial BatchNorm statistics
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.3, 3.0)
    return net, [torch.randn(2, 3, 12, 12) for _ in range(10)]


_PLAN = [{"conv_name": "s1.conv", "next_layer_names": ["s1.cons"],
          "post_bn_name": "s1.bn", "ratio": 0.5},
         {"conv_name": "s2.conv", "next_layer_names": ["s2.cons"],
          "post_bn_name": "s2.bn", "ratio": 0.5}]


# ---------------------------------------------------------------------------
# The scale: the whole input, whichever rows a capture keeps
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["conv", "linear"])
def test_the_scale_is_the_whole_inputs_whichever_rows_are_kept(kind):
    if kind == "conv":
        net, calib = _net()
        consumer, keep = net.s1.cons, [0, 3, 5, 6]
        x = []
        h = consumer.register_forward_hook(lambda m, i, o: x.append(i[0]))
        with torch.no_grad():
            for b in calib:
                net(b)
        h.remove()
        cols = torch.cat([F.unfold(t, 3, padding=1).permute(1, 0, 2).reshape(72, -1)
                          for t in x], dim=1).double()
        rows = channel_patch_rows(keep, 3, 3)
    else:
        torch.manual_seed(4)
        net = _MLP().eval()
        calib = [torch.randn(5, 7, 6) * torch.linspace(0.2, 3.0, 6) for _ in range(6)]
        consumer, keep = net.fc2, [1, 2, 7]
        x = []
        h = consumer.register_forward_hook(lambda m, i, o: x.append(i[0]))
        with torch.no_grad():
            for b in calib:
                net(b)
        h.remove()
        cols = torch.cat([t.reshape(-1, 10) for t in x]).t().double()
        rows = keep
    want = float(cols.var(dim=1, unbiased=False).mean())

    full = accumulate_unrestricted_grams(net, consumer, calib)
    kept = accumulate_consumer_grams(net, consumer, calib, keep)
    sliced = restrict_accumulator(full, rows)
    for acc in (full, kept, sliced):
        assert acc.input_scale() == pytest.approx(want, rel=1e-9)
    # INJECTION: the survivors' own variance, which a support-dependent ridge
    # would use, is a different number on this data.
    own = ConsumerGramAccumulator(len(rows), kept.c_out)
    own.XtX, own.x_sum, own.count = kept.XtX, kept.x_sum, kept.count
    assert abs(own.input_scale() / want - 1.0) > 0.01


def test_a_capture_must_carry_the_whole_input_on_every_batch_or_none():
    acc = ConsumerGramAccumulator(2, 1)
    X, Y = torch.randn(2, 5), torch.randn(1, 5)
    acc.update(X, Y, whole=(torch.ones(3), torch.ones(3)))
    with pytest.raises(ValueError, match="every batch"):
        acc.update(X, Y)


# ---------------------------------------------------------------------------
# What the relative form buys: a solution independent of the input scale
# ---------------------------------------------------------------------------
def test_the_relative_ridge_is_invariant_to_the_input_scale():
    torch.manual_seed(0)
    X = torch.randn(6, 400, dtype=torch.float64)
    Y = torch.randn(3, 6, dtype=torch.float64) @ X + 0.3 * torch.randn(3, 400, dtype=torch.float64)

    def solved(scale, form):
        acc = ConsumerGramAccumulator(6, 3)
        acc.update(scale * X, Y)
        return acc.solve(l2=0.05, ridge_form=form)

    (w1, b1), (w2, b2) = solved(1.0, "relative"), solved(100.0, "relative")
    assert torch.allclose(w2 * 100.0, w1, rtol=1e-10) and torch.allclose(b2, b1, rtol=1e-10)
    # INJECTION: the absolute form's strength does depend on the input scale.
    (a1, _), (a2, _) = solved(1.0, "absolute"), solved(100.0, "absolute")
    assert not torch.allclose(a2 * 100.0, a1, rtol=1e-3)


# ---------------------------------------------------------------------------
# Why the scale is the whole input: the greedy's downdate stays exact
# ---------------------------------------------------------------------------
def test_the_greedy_is_exact_under_the_relative_ridge():
    torch.manual_seed(1)
    X = torch.randn(24, 3000, dtype=torch.float64) * torch.linspace(0.1, 4.0, 24).unsqueeze(1).double()
    Y = torch.randn(4, 24, dtype=torch.float64) @ X + 0.05 * torch.randn(4, 3000, dtype=torch.float64)
    acc = ConsumerGramAccumulator(24, 4)
    acc.update(X, Y)
    alpha = 0.05
    res = greedy_structured_obc_order_multi(
        [{"accumulator": acc, "k_per_channel": 3}], l2=alpha, ridge_form="relative",
        target_keep_channels=2, saliency_weight="energy")
    removed, worst, drift = [], 0.0, 0.0
    for n_keep, err in res["recon_curve"][1:]:
        removed.append(res["removal_order"][len(removed)])
        kept = sorted(set(range(8)) - set(removed))
        assert len(kept) == n_keep
        exact = recon_error_for_support(acc, 3, kept, l2=alpha, ridge_form="relative")
        worst = max(worst, abs(err - exact))
        # INJECTION: a ridge scaled by the survivors changes the problem the
        # greedy was solving at every step but the first.
        Mc, _, _, n = acc.centered_moments()
        rows = channel_patch_rows(kept, 3, 1)
        own = alpha * float(Mc[rows][:, rows].diagonal().mean() / n)
        support = recon_error_for_support(acc, 3, kept, l2=own, ridge_form="absolute")
        drift = max(drift, abs(err - support))
    assert worst < 1e-9, worst
    assert drift > 1e-4, drift


# ---------------------------------------------------------------------------
# The decomposition solves under the same λ as the repair
# ---------------------------------------------------------------------------
def test_the_decomposition_solves_and_records_the_same_lambda():
    net, calib = _net()
    consumer = net.s1.cons
    acc = accumulate_unrestricted_grams(net, consumer, calib)
    keep = [0, 2, 4, 6]
    dec = decompose_consumer(acc, consumer, keep, l2=0.05, ridge_form="relative")
    lam = dec.scalars["ridge_lambda"]
    assert lam == pytest.approx(0.05 * acc.input_scale(), rel=1e-12)
    rows = channel_patch_rows(keep, 3, 3)
    W, _ = restrict_accumulator(acc, rows).solve(l2=0.05, ridge_form="relative")
    W_abs, _ = restrict_accumulator(acc, rows).solve(l2=lam, ridge_form="absolute")
    assert torch.allclose(W, W_abs, rtol=1e-12, atol=1e-14)
    # INJECTION: the absolute reading of the same coefficient is a different solve.
    W_wrong, _ = restrict_accumulator(acc, rows).solve(l2=0.05, ridge_form="absolute")
    assert not torch.allclose(W, W_wrong, rtol=1e-6)


# ---------------------------------------------------------------------------
# Refused, never defaulted
# ---------------------------------------------------------------------------
def test_an_unknown_form_and_a_constant_input_are_refused():
    acc = ConsumerGramAccumulator(2, 1)
    acc.update(torch.ones(2, 6), torch.randn(1, 6))
    assert acc.ridge(1e-3, "absolute") == 1e-3
    with pytest.raises(ValueError, match="ridge_form must be one of"):
        acc.ridge(1e-3, "scaled")
    with pytest.raises(ValueError, match="needs input variance"):
        acc.ridge(1e-3, "relative")


def test_a_cell_that_never_solves_still_refuses_an_unknown_form():
    net, calib = _net()
    with pytest.raises(ValueError, match="ridge_form must be one of"):
        repair_plan_sequential(net, _PLAN, calib, arm="none", selection="l2",
                               ridge_form="scaled", decompose=False, device="cpu")
    from thesis.engine import registry as R
    with pytest.raises(ValueError, match="ridge_form must be one of"):
        R.run_cell_in_fresh_process("resnet20", metric="l2", ridge_form="scaled")


def _script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_mod", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("driver", ["ladder", "sensitivity", "filter_scores"])
def test_every_driver_that_repairs_requires_the_form(driver, monkeypatch, capsys):
    mod = _script(driver)
    out = "--out" if driver == "filter_scores" else "--out-dir"
    monkeypatch.setattr(sys, "argv", [f"{driver}.py", "--model", "resnet20", out, "unused"])
    with pytest.raises(SystemExit):
        mod.main()
    assert "--ridge-form" in capsys.readouterr().err


def test_a_stamp_silent_on_the_form_reads_as_absolute():
    ladder = _script("ladder")
    prev = {"model": "m", "l2": 1e-3}
    assert ladder._stamp_conflicts(prev, {"model": "m", "l2": 1e-3,
                                          "ridge_form": "absolute"}) == {}
    assert ladder._stamp_conflicts(prev, {"model": "m", "l2": 1e-3,
                                          "ridge_form": "relative"}) == {
        "ridge_form": ("absolute", "relative")}


def test_a_plan_allocated_under_another_ridge_is_caught():
    ladder = _script("ladder")
    legacy = {"provenance": {"sensitivity_cell": {"l2": 1e-3}}}
    assert ladder._plan_ridge_conflict(legacy, 1e-3, "absolute") is None
    assert ladder._plan_ridge_conflict(legacy, 1e-3, "relative") == (1e-3, "absolute")
    fresh = {"provenance": {"sensitivity_cell": {"l2": 1e-3, "ridge_form": "relative"}}}
    assert ladder._plan_ridge_conflict(fresh, 1e-3, "relative") is None
    assert ladder._plan_ridge_conflict({"plan": []}, 1e-3, "relative") is None


def test_a_greedy_panel_ranked_under_another_ridge_is_refused():
    from thesis.engine.selection import check_panel_ridge
    legacy = {"config": {"l2": 0.001}}
    check_panel_ridge(legacy, "obc_greedy", l2=0.001, ridge_form="absolute")
    check_panel_ridge(legacy, "l2", l2=0.001, ridge_form="relative")   # reads no ridge
    with pytest.raises(SystemExit, match="computed under ridge"):
        check_panel_ridge(legacy, "obc_greedy", l2=0.001, ridge_form="relative")


def test_the_committed_cells_load_as_relative():
    """The protocol's ridge is relative on every network."""
    from thesis.workflow import load_config
    for model in ("simplecnn", "resnet20", "yolo_nas_pose_n", "rfdetr_large"):
        assert load_config(model).ridge_form == "relative"
