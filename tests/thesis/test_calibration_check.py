"""
===============================================================================
File:               test_calibration_check.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Tests for `scripts/calibration_check.py`: the held-out residual
                    it reads off second moments equals the one a forward pass
                    measures, its streamed capture of several consumers at once
                    equals the engine's own capture of each, and a consumer run
                    twice per forward contributes both calls to both.
===============================================================================
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from suture.engine._wiring import channel_patch_rows, consumer_geometry
from suture.engine.ranking import ConsumerGramAccumulator
from thesis.engine.compensation import accumulate_consumer_grams

_S = importlib.util.spec_from_file_location(
    "calibration_check", Path(__file__).resolve().parents[2] / "thesis" / "scripts" / "calibration_check.py")
cc = importlib.util.module_from_spec(_S)
_S.loader.exec_module(cc)

KEEP = [0, 2, 3, 5]


def _net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(6, 4, 3, padding=1, bias=False)).eval()


def test_held_out_residual_matches_a_forward_pass():
    m = _net()
    fit = [torch.randn(4, 3, 8, 8) for _ in range(3)]
    held = [torch.randn(4, 3, 8, 8) + 0.5 for _ in range(3)]      # a shifted set
    consumer = m[2]
    a_fit = accumulate_consumer_grams(m, consumer, fit, KEEP)
    a_held = accumulate_consumer_grams(m, consumer, held, KEEP)
    got = cc.score(a_fit, a_held, consumer, KEEP, 1e-3, "absolute")["held_out"]

    from suture.engine._wiring import new_consumer_like
    from thesis.engine.compensation import build_compensated_consumer
    comp = build_compensated_consumer(new_consumer_like(consumer, c_in=len(KEEP)),
                                      a_fit, l2=1e-3, ridge_form="absolute").double()
    num = den = 0.0
    with torch.no_grad():
        for x in held:
            h = m[1](m[0](x)).double()
            y = consumer.double()(h)
            num += float(((y - comp(h[:, KEEP])) ** 2).sum())
            den += float((y ** 2).sum())
            consumer.float()
    direct = (num / den) ** 0.5
    assert abs(got["err_repaired"] - direct) < 1e-6 * direct
    # INJECTION: scoring on the fitting set instead must NOT pass for the held-out one.
    ins = cc.score(a_fit, a_fit, consumer, KEEP, 1e-3, "absolute")["held_out"]["err_repaired"]
    assert abs(ins - direct) > 1e-3 * direct


class _Two(nn.Module):
    """A conv consumer and a token-wise Linear consumer in one forward."""

    def __init__(self):
        super().__init__()
        self.conv, self.cons = nn.Conv2d(3, 6, 3, padding=1), nn.Conv2d(6, 4, 3, padding=1)
        self.fc1, self.fc2 = nn.Linear(4, 8), nn.Linear(8, 5)
        self.twice = False

    def forward(self, x):
        h = self.cons(torch.relu(self.conv(x)))                   # [N, 4, H, W]
        t = torch.relu(self.fc1(h.flatten(2).transpose(1, 2)))    # [N, HW, 8]
        out = self.fc2(t)
        return out + self.fc2(0.5 * t) if self.twice else out     # a second, different call


def _target(key, module, keep):
    geom = consumer_geometry(module)
    rows = channel_patch_rows(keep, geom["kh"], geom["kw"])
    return {"key": key, "name": key, "module": module, "geom": geom, "keep_abs": keep,
            "row_idx": torch.tensor(rows), "partial": len(rows) != geom["c_in"] * geom["kh"] * geom["kw"]}


@pytest.mark.parametrize("twice", [False, True])
def test_the_streamed_capture_is_the_engines_capture(twice):
    torch.manual_seed(1)
    m = _Two().eval()
    m.twice = twice
    data = [torch.randn(2, 3, 6, 6) for _ in range(4)]
    targets = [_target("cons", m.cons, KEEP), _target("fc2", m.fc2, [1, 4, 6])]
    accs = {t["key"]: ConsumerGramAccumulator(len(t["row_idx"]), t["geom"]["c_out"])
            for t in targets}
    seen = []
    assert cc.capture(m, targets, iter(data), accs, on_batch=seen.append) == 8
    assert seen == [2, 4, 6, 8]
    for t in targets:
        want = accumulate_consumer_grams(m, t["module"], data, t["keep_abs"])
        got = accs[t["key"]]
        assert got.count == want.count
        for f in ("XtX", "YtX", "x_sum", "y_sum", "y_sq", "whole_sq", "whole_sum"):
            assert torch.allclose(getattr(got, f), getattr(want, f), rtol=1e-12, atol=1e-12), f
        assert got.input_scale() == pytest.approx(want.input_scale(), rel=1e-12)


def test_a_consumer_run_twice_contributes_both_calls():
    """Its repair serves both uses, so both belong to its least-squares problem."""
    torch.manual_seed(1)
    m = _Two().eval()
    m.twice = True
    x = torch.randn(2, 3, 6, 6)
    seen = []
    h = m.fc2.register_forward_hook(lambda _m, i, o: seen.append((i[0], o)))
    with torch.no_grad():
        m(x)
    h.remove()
    want = ConsumerGramAccumulator(8, 5)
    for xi, yi in seen:
        want.update(xi.reshape(-1, 8).t(), yi.reshape(-1, 5).t())
    got = accumulate_consumer_grams(m, m.fc2, [x], list(range(8)))
    assert len(seen) == 2 and got.count == want.count
    assert torch.allclose(got.XtX, want.XtX, rtol=1e-12) and torch.allclose(got.YtX, want.YtX, rtol=1e-12)
    # INJECTION: the last call alone, which a capture keeping one call per batch holds.
    last = ConsumerGramAccumulator(8, 5)
    last.update(seen[-1][0].reshape(-1, 8).t(), seen[-1][1].reshape(-1, 5).t())
    assert not torch.allclose(got.XtX, last.XtX, rtol=1e-3)


def test_the_paired_capture_pairs_every_call():
    """The dense-target capture pairs the k-th call of one network with the k-th of
    the other; with the same network on both sides it is the ordinary capture."""
    import copy

    from thesis.engine.decomposition import accumulate_paired_grams, accumulate_unrestricted_grams

    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.cons = nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, 2, 1)

        def forward(self, x):
            h = torch.relu(self.conv(x))
            return self.cons(h) + self.cons(0.5 * h)

    torch.manual_seed(2)
    m = Twice().eval()
    data = [torch.randn(2, 3, 5, 5) for _ in range(2)]
    want = accumulate_unrestricted_grams(m, m.cons, data)
    twin = copy.deepcopy(m)
    got = accumulate_paired_grams(m, m.cons, twin, twin.cons, data)
    assert got.count == want.count == 2 * 2 * 2 * 25
    assert torch.allclose(got.XtX, want.XtX, rtol=1e-12) and torch.allclose(got.YtX, want.YtX, rtol=1e-12)


def _record(consumer, in_sample_n, held):
    """A size-rule record: in-sample recovery at n, held-out recovery at n, 2n, 4n."""
    by = {lab: {"in_sample": {"recovery": in_sample_n}, "held_out": {"recovery": h}}
          for lab, h in zip(("n/1", "2n", "4n"), held)}
    return {"producer": consumer + ".p", "consumer": consumer, "by_size_adopted": by}


def test_the_size_rule_leaves_out_a_ridge_bound_consumer():
    """RF-DETR-Large's `ref_point_head.layers.1` at half width, as measured:
    repaired worse than unrepaired on its own fitting images, and a
    held-out recovery wandering by 0.3 on a residual of 0.05 % of the output."""
    converged = _record("a", 0.9, (0.830, 0.832, 0.835))
    ridge_bound = _record("b", -6.888, (-6.830, -6.510, -6.677))
    undamaged = _record("c", None, (None, None, None))
    rule = cc.size_rule([converged, ridge_bound, undamaged], 512)
    assert rule["size"] == 512 and rule["worst_n_2n"] == "a"
    assert rule["ridge_bound"] == ["b.p->b", "c.p->c"]
    # INJECTION: the same wandering on a consumer the repair does help must still count.
    ridge_bound["by_size_adopted"]["n/1"]["in_sample"]["recovery"] = 0.5
    assert cc.size_rule([converged, ridge_bound], 512)["size"] == 1024
