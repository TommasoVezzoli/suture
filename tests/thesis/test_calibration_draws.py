"""
===============================================================================
File:               test_calibration_draws.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The calibration-draw replicates: the gate that a replicate's
                    unrepaired score equals the protocol cell's, the layout that
                    keeps replicate and protocol cells apart, and the driver's
                    command, which must be the committed cell's own with only the
                    draw, the arms and the directory changed.
===============================================================================
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"
sys.path.insert(0, str(ROOT))

from thesis import results_layout as RL  # noqa: E402


def _load(name):
    sp = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


CD = _load("calibration_draws")
CR = _load("calibration_replicates")


def _row(metric, params="1000"):
    return {"metric": metric, "params": params}


# --- the gate ------------------------------------------------------------------

def test_an_identical_unrepaired_row_passes():
    prot = {("none", ""): _row("0.5"), ("full", ""): _row("0.6")}
    rep = {("none", ""): _row("0.5"), ("full", ""): _row("0.61")}
    CD.check_unrepaired(prot, rep, "x")


def test_a_different_unrepaired_score_is_refused():
    """The unrepaired variant reads no calibration data: a difference means the
    replicate changed something other than the draw, and the spread would price it."""
    prot = {("none", ""): _row("0.5")}
    with pytest.raises(SystemExit, match="something other than the draw"):
        CD.check_unrepaired(prot, {("none", ""): _row("0.5000001")}, "x")
    with pytest.raises(SystemExit, match="something other than the draw"):
        CD.check_unrepaired(prot, {("none", ""): _row("0.5", params="999")}, "x")


def test_an_unrepaired_row_without_a_protocol_counterpart_is_refused():
    with pytest.raises(SystemExit, match="no protocol counterpart"):
        CD.check_unrepaired({("none", "0"): _row("0.5")}, {("none", "7"): _row("0.5")}, "x")


# --- the variant order ---------------------------------------------------------

def test_a_pair_is_held_reversed_or_tied_across_the_draws_measuring_it():
    by_draw = {0: {"none": 0.1, "full": 0.5, "full_var": 0.6},
               1: {"none": 0.1, "full": 0.7, "full_var": 0.6},
               2: {"full": 0.6, "full_var": 0.6}}
    state = {tuple(p["pair"]): p for p in CD.order_pairs(by_draw)}
    assert state[("none", "full")]["state"] == "held"
    assert state[("none", "full")]["margin_pp"] == {"0": -40.0, "1": -60.0}
    assert state[("none", "full_var")]["state"] == "held"
    assert state[("full", "full_var")]["state"] == "tied"
    by_draw[2] = {"full": 0.65, "full_var": 0.6}
    state = {tuple(p["pair"]): p for p in CD.order_pairs(by_draw)}
    assert state[("full", "full_var")]["state"] == "reversed"
    # a pair measured in one draw only is not read
    assert ("mean_shift", "full") not in state


# --- the layout ----------------------------------------------------------------

def test_replicate_cells_live_apart_from_the_protocol_cells():
    d = RL.calibration_draw_dir("resnet20", 1, "budget_1.0")
    assert RL.is_calibration_draw_dir(d)
    assert not RL.is_calibration_draw_dir(RL.allocated_dir("resnet20", "1.0"))
    with pytest.raises(ValueError, match="protocol draw"):
        RL.calibration_draw_dir("resnet20", 0)
    macs = RL.calibration_draw_dir("resnet20", 1, "budget_1.0", "macs")
    assert RL.is_calibration_draw_dir(macs) and macs != d


# --- the driver ----------------------------------------------------------------

class _FV:
    """`fill_variant_matrix.command`'s contract: the committed cell's command."""
    @staticmethod
    def command(key, job, device):
        return ["python", "ladder.py", "--model", key, "--arms", *job["missing"],
                "--device", device, "--out-dir", str(job["cell"])]


def test_the_driver_changes_only_the_draw_the_arms_and_the_directory():
    job = {"cell": RL.allocated_dir("resnet20", "1.0"), "stamp": {}, "param_red_pct": 25.5,
           "seeds": ["0", "7", "42"]}
    first = CR.command(_FV, "resnet20", job, 1, "cpu")
    assert first[first.index("--arms") + 1:first.index("--device")] == list(RL.VARIANTS)
    assert first[first.index("--out-dir") + 1] == str(
        RL.calibration_draw_dir("resnet20", 1, "budget_1.0"))
    assert first[-2:] == ["--calib-draw", "1"]
    later = CR.command(_FV, "resnet20", job, 2, "cpu")
    assert "none" not in later[later.index("--arms") + 1:later.index("--device")]
    macs = CR.command(_FV, "resnet20", {**job, "cell": RL.allocated_dir("resnet20", "1.0", "macs")},
                      1, "cpu")
    assert macs[macs.index("--out-dir") + 1] == str(
        RL.calibration_draw_dir("resnet20", 1, "budget_1.0", "macs"))
