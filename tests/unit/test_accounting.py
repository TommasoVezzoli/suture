"""
===============================================================================
File:               test_accounting.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Tests for `thesis.engine.accounting`.

                    Each check in `verify` is also exercised with a planted
                    fault, so a check that never fires cannot pass unnoticed.
                    The fixture network is tiny and needs no checkpoint, yet it
                    contains the three layer types that make size figures go
                    wrong: a ConvTranspose2d (not a Conv2d subclass, priced on
                    its input grid), BatchNorms (parameters plus buffers) and an
                    `nn.MultiheadAttention` (projections applied functionally,
                    so its children never trigger a hook).
===============================================================================
"""
from __future__ import annotations

import copy

import pytest
import torch.nn as nn

from thesis.engine import accounting as acc

INPUT = (1, 3, 8, 8)


class _Fixture(nn.Module):
    def __init__(self, width1=8):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width1, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(width1)
        self.conv2 = nn.Conv2d(width1, 8, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_features=8)
        self.up = nn.ConvTranspose2d(8, 4, kernel_size=2, stride=2)
        self.attn = nn.MultiheadAttention(embed_dim=4, num_heads=2, batch_first=True)
        self.head = nn.Linear(in_features=4, out_features=2)

    def forward(self, x):
        y = self.up(self.bn2(self.conv2(self.bn1(self.conv1(x)))))
        tokens = y.flatten(2).transpose(1, 2)
        tokens, _ = self.attn(tokens, tokens, tokens)
        return self.head(tokens)


def _n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


@pytest.fixture(scope="module")
def net():
    return _Fixture().eval()


@pytest.fixture
def narrow_report():
    """Report of the fixture with conv1 cut from 8 to 4 filters."""
    return acc.accounting(_Fixture(width1=4).eval(), INPUT)


@pytest.fixture
def wiring():
    return {
        "admitted": [{"conv_name": "conv1", "next_layer_names": [{"name": "conv2"}],
                      "post_bn_name": "bn1"}],
        "rejected": [{"conv_name": "conv2", "reason": "terminal"}],
    }


# --- census ------------------------------------------------------------------

def test_census_totals_match_the_model(net):
    counts = acc.census(net)
    assert counts["params_total"] == _n_params(net)
    assert counts["buffers_total"] == sum(b.numel() for b in net.buffers())
    assert sum(counts["params"].values()) == counts["params_total"]
    assert sum(counts["buffers"].values()) == counts["buffers_total"]


def test_buffers_are_counted_apart_and_belong_to_the_norms(net):
    counts = acc.census(net)
    assert counts["buffers_total"] > 0
    assert counts["buffers_total"] != counts["params_total"]
    assert sum(n for name, n in counts["buffers"].items() if name.startswith("bn")) > 0


def test_conv_transpose_is_in_the_report(net):
    report = acc.accounting(net, INPUT)
    assert "ConvTranspose2d" in report["by_type"]
    assert report["by_type"]["ConvTranspose2d"]["parameters"] > 0
    assert nn.ConvTranspose2d in acc.OPERATORS
    assert not isinstance(net.up, nn.Conv2d)


# --- hook visibility -----------------------------------------------------------

def test_functional_projection_is_reported_unobserved(net):
    vis = acc.hook_visibility(net, INPUT)
    assert vis["modules_observed"] > 0
    assert any("out_proj" in name for name in vis["modules_unobserved"]), \
        "out_proj triggered a hook, so the fixture no longer tests this case"
    assert vis["parameters_unobserved"] > 0
    assert vis["parameters_observed"] + vis["parameters_unobserved"] == _n_params(net)


def test_operator_counts_and_propagation_points(net):
    vis = acc.hook_visibility(net, INPUT)
    expected = sum(isinstance(m, acc.OPERATORS) for _, m in net.named_modules())
    assert vis["operators"] == expected
    assert vis["propagation_points"] == vis["operators_observed"]
    assert vis["operators_observed"] <= vis["operators"]
    assert "up" not in vis["operators_unobserved"]


def test_uncalled_module_is_reported_unobserved(net):
    """Planted: a weighted module the forward never reaches, as with a
    reparameterisable block whose fused branch exists before fusion."""
    model = copy.deepcopy(net)
    model.dead = nn.Conv2d(3, 3, 1)
    model.eval()
    vis = acc.hook_visibility(model, INPUT)
    assert "dead" in vis["modules_unobserved"]
    assert "dead" in vis["operators_unobserved"]
    assert vis["parameters_unobserved"] >= _n_params(model.dead)


# --- verify ------------------------------------------------------------------

def test_verify_accepts_a_correct_report(net):
    report = acc.verify(net, INPUT)
    assert report["totals"]["parameters"] == _n_params(net)
    assert report["totals"]["macs"] > 0


def _add_one_mac(report):
    report["totals"]["macs"] += 1


def _break_partition(report):
    report["macs_partition"]["macs_partition_sum"] += 1000


def _drop_transpose_type(report):
    report["by_type"].pop("ConvTranspose2d")


@pytest.mark.parametrize("plant, message", [
    (_add_one_mac, "aten_macs authority"),
    (_break_partition, "scope tree wrong"),
    (_drop_transpose_type, "census"),
], ids=["macs_off_by_one", "partition_does_not_sum", "type_missing_from_census"])
def test_verify_rejects_a_planted_fault(net, monkeypatch, plant, message):
    original = acc.accounting

    def faulty(*args, **kwargs):
        report = original(*args, **kwargs)
        plant(report)
        return report

    monkeypatch.setattr(acc, "accounting", faulty)
    with pytest.raises(AssertionError, match=message):
        acc.verify(net, INPUT)


# --- coverage ------------------------------------------------------------------

def test_coverage_includes_the_producer_norm(net, wiring):
    cov = acc.accounting(net, INPUT, wiring=wiring)["coverage"]
    owned = acc.census(net)["params"]
    producer_and_consumer = owned["conv1"] + owned["conv2"]
    assert cov["parameters_in_sliced_norms"] > 0, "bn1 is rebuilt, so it is modified"
    assert cov["parameters_modified_by_surgery"] > producer_and_consumer
    assert cov["parameters_modified_by_surgery"] == producer_and_consumer + owned["bn1"]


def test_coverage_counts_add_up(net, wiring):
    report = acc.accounting(net, INPUT, wiring=wiring)
    cov = report["coverage"]
    assert (cov["parameters_modified_by_surgery"] + cov["parameters_never_modified"]
            == report["totals"]["parameters"])
    assert (cov["producers_admitted"], cov["producers_rejected"]) == (1, 1)
    assert cov["rejection_reasons"] == {"terminal": 1}


def test_producers_and_consumers_alone_understate_coverage(net, wiring):
    """Planted: leaving the norms out of the modified set gives a smaller figure."""
    owned = acc.census(net)["params"]
    without_norms = owned["conv1"] + owned["conv2"]
    cov = acc.accounting(net, INPUT, wiring=wiring)["coverage"]
    assert without_norms < cov["parameters_modified_by_surgery"]


# --- reduction ---------------------------------------------------------------

def test_reduction_covers_parameters_and_buffers(net, narrow_report):
    red = acc.reduction(acc.accounting(net, INPUT), narrow_report)
    assert red["parameters"]["reduction_pct"] > 0
    assert red["buffers"]["removed"] > 0, "bn1 lost running statistics as well"
    assert red["tensor_values"]["removed"] == (
        red["parameters"]["removed"] + red["buffers"]["removed"])


def test_conv_only_denominator_gives_a_larger_reduction(net, narrow_report):
    """Unpruned mass dilutes the ratio, so dropping it from the denominator
    always inflates the reduction."""
    dense = acc.accounting(net, INPUT)
    whole = acc.reduction(dense, narrow_report)["parameters"]["reduction_pct"]
    before = dense["by_type"]["Conv2d"]["parameters"]
    after = narrow_report["by_type"]["Conv2d"]["parameters"]
    assert 100.0 * (before - after) / before > whole
