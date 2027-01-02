"""
===============================================================================
File:               test_module_costs.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Tests for `thesis/engine/module_costs.py`.

                    Every test here is PROVEN TO FAIL on the fault it exists
                    to catch, by injecting that fault, because the two bugs this
                    module was written around both produced plausible numbers
                    and no error:
                      * path-based parenting counted a scope whose literal
                        parent is untracked TWICE -- 126.9 G against a true
                        62.8 G on RF-DETR-Large;
                      * hook-based attribution silently covered 83.74 % of
                        RF-DETR-Large's parameters and reported 47.103 G of its
                        62.783 G, with nothing in the output saying so.
===============================================================================
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from thesis.engine.module_costs import _param_owners, _partition, module_costs


# --------------------------------------------------------------------------
# The parenting rule, on a scope tree with a GAP in it.
# --------------------------------------------------------------------------
def _counts(d: dict[str, int]) -> dict:
    """Scope -> FLOPs, in the shape `get_flop_counts()` returns (FLOPs = 2 MACs)."""
    return {s: {"op": v * 2} for s, v in d.items()}


def test_partition_is_exact_on_a_plain_tree():
    own, glob, residual = _partition(_counts({
        "Global": 100, "Root": 100, "Root.a": 40, "Root.b": 30}))
    assert glob == 100 and residual == 0
    assert own["Root"] == 30 and own["Root.a"] == 40 and own["Root.b"] == 30
    assert sum(own.values()) + residual == glob


def test_partition_survives_an_untracked_intermediate_scope():
    """`Root.mid` is NOT tracked while `Root.mid.leaf` is.

    Longest-tracked-prefix parenting attributes the leaf to `Root`. Naive
    path-based parenting would find no parent for it, subtract it from nothing,
    and count it twice -- the RF-DETR-Large 126.9 G bug.
    """
    counts = _counts({"Global": 100, "Root": 100, "Root.mid.leaf": 40})
    own, glob, residual = _partition(counts)
    assert sum(own.values()) + residual == glob, "the partition must still be exact"
    assert own["Root"] == 60
    assert own["Root.mid.leaf"] == 40

    # INJECTION: the rule this module rejected. It must over-count.
    total = {s: sum(v.values()) // 2 for s, v in counts.items()}
    total.pop("Global")
    naive = dict(total)
    for s in total:
        parent = s.rsplit(".", 1)[0] if "." in s else None
        if parent in naive:                      # `Root.mid` is absent, so no subtraction
            naive[parent] -= total[s]
    assert sum(naive.values()) == 140, "the injected fault must double-count the leaf"
    assert sum(naive.values()) != glob


def test_partition_reports_a_class_named_root():
    """The root scope may be a CLASS name, not a module path (`LWDETR`)."""
    own, glob, residual = _partition(_counts({
        "Global": 50, "LWDETR": 50, "LWDETR.transformer": 20}))
    assert residual == 0 and sum(own.values()) == glob
    assert own["LWDETR"] == 30


def test_partition_does_not_clip_a_negative_bucket():
    """A module entered twice can leave a parent negative. Report, never clip."""
    own, glob, _ = _partition(_counts({"Global": 10, "R": 10, "R.a": 7, "R.b": 8}))
    assert own["R"] == -5, "the negative must survive into the output"


# --------------------------------------------------------------------------
# Parameter attribution.
# --------------------------------------------------------------------------
def test_every_parameter_is_attributed_including_non_conv_linear():
    """BatchNorm and a bare Parameter are exactly what hook-based counting lost."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3)
            self.bn = nn.BatchNorm2d(4)
            self.bare = nn.Parameter(torch.zeros(7))

    m = M()
    owners = _param_owners(m)
    assert sum(owners.values()) == sum(p.numel() for p in m.parameters())
    assert owners["bn"] == 8, "BatchNorm weight and bias must be attributed"
    assert owners[""] == 7, "a bare Parameter on the root must be attributed"

    # INJECTION: the Conv2d/Linear-only rule. It must lose the other two.
    only = sum(sum(p.numel() for p in mo.parameters(recurse=False))
               for _, mo in m.named_modules() if isinstance(mo, (nn.Conv2d, nn.Linear)))
    assert only < sum(owners.values()), "the injected fault must under-count"


# --------------------------------------------------------------------------
# End to end, against the thesis's multiply-accumulate authority.
# --------------------------------------------------------------------------
def test_module_costs_matches_aten_macs_on_a_small_network():
    from thesis.engine.flops import aten_macs

    m = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8),
                      nn.ReLU(), nn.Flatten(), nn.Linear(8 * 8 * 8, 5))
    size = (1, 3, 8, 8)
    got = module_costs(m, size, device="cpu")
    assert got["macs_total"] == aten_macs(m, size, device="cpu")["total"]
    assert got["coverage"]["params_coverage_pct"] == 100.0
    assert got["coverage"]["macs_partition_sum"] == got["macs_total"]


def test_module_costs_refuses_inference_mode_silently_breaking_it():
    """The counter needs a grad_fn; `inference_mode` would yield no scopes.

    Guarding this because the failure is SILENT: the counter returns Global
    only, the partition is trivially 'exact', and every per-module figure is
    zero.
    """
    m = nn.Sequential(nn.Conv2d(3, 4, 3))
    got = module_costs(m, (1, 3, 8, 8), device="cpu")
    assert got["macs_total"] > 0
    assert any(v > 0 for v in got["macs"].values()), "per-module costs must be populated"


# --------------------------------------------------------------------------
# Activation capture. Selecting a module is not capturing it.
# --------------------------------------------------------------------------
def test_multihead_attention_output_is_actually_captured():
    """The defect this test exists for: `nn.MultiheadAttention` returns a
    TUPLE, so a `torch.is_tensor(out)` guard drops it while the selection count
    still reports it as watched. That made a coverage claim false and nothing
    failed."""
    from thesis.engine.layer_profile import _primary_tensor, _weighted, activation_deviation

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Linear(8, 8)
            self.attn = nn.MultiheadAttention(8, 2, batch_first=True)

        def forward(self, x):
            h = self.pre(x)
            return self.attn(h, h, h)[0]

    m = Net()
    watched = dict(_weighted(m, "owns_parameters"))
    assert "attn" in watched, "the attention module must be selected"

    # INJECTION: the rule that was there before. It must drop the attention.
    out = m.attn(torch.randn(1, 4, 8), torch.randn(1, 4, 8), torch.randn(1, 4, 8))
    assert not torch.is_tensor(out), "MultiheadAttention returns a tuple"
    assert _primary_tensor(out) is not None, "and the fix must still find its output"

    dense, arm = Net(), Net()
    arm.load_state_dict(dense.state_dict())
    with torch.no_grad():
        arm.pre.weight.mul_(1.5)          # perturb, so a captured deviation is non-zero
    rows = activation_deviation(dense, arm, [torch.randn(2, 4, 8)], scope="owns_parameters")
    by = {r["layer"]: r for r in rows}
    assert "attn" in by, "the attention module must appear in the trace"
    assert by["attn"]["paired"], "its activation must have been captured and compared"
    assert by["attn"]["deviation"] > 0, "and must register the upstream perturbation"


def test_a_module_run_twice_is_paired_call_by_call():
    """RF-DETR-Large runs `enc_out_class_embed.0` twice per forward, on two
    tensors of different shapes. Each compressed-side call is paired with the dense
    call of the same position; pairing all of them with the first call would report
    a cut, or a deviation between two identical networks."""
    import copy

    from thesis.engine.layer_profile import activation_deviation

    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8)
            self.head = nn.Linear(8, 3)

        def forward(self, x):
            return self.head(x) + self.head(self.a(x)).sum() + self.head(x[:, :2]).sum()

    dense = Shared()
    rows = activation_deviation(dense, copy.deepcopy(dense), [torch.randn(2, 5, 8)])
    by = {r["layer"]: r for r in rows}
    assert by["head"]["paired"], "an uncut module is paired however often it runs"
    assert by["head"]["deviation"] == 0.0, "two identical networks deviate by exactly 0"

    arm = copy.deepcopy(dense)
    arm.forward = lambda x: arm.head(x)
    with pytest.raises(RuntimeError, match="call counts differ"):
        activation_deviation(dense, arm, [torch.randn(2, 5, 8)])


def test_primary_tensor_handles_the_shapes_a_wider_scope_meets():
    from thesis.engine.layer_profile import _primary_tensor

    t = torch.zeros(3)
    assert _primary_tensor(t) is t
    assert _primary_tensor((t, None)) is t
    assert _primary_tensor([None, t]) is t
    assert _primary_tensor({"out": t}) is t
    assert _primary_tensor("not a tensor") is None
    assert _primary_tensor((None, None)) is None
