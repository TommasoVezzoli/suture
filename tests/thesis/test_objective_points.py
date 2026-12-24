"""
===============================================================================
File:               test_objective_points.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The measured dominance between the two allocation
                    objectives: strict in one coordinate, never against a point
                    holding the same plan, and read on each plane separately.
===============================================================================
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "thesis"
_sp = importlib.util.spec_from_file_location("objective_points",
                                             ROOT / "scripts" / "objective_points.py")
OP = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(OP)


def _pt(cell, plan, macs, params, full):
    return {"cell": cell, "plan_sha256": plan, "mac_red_pct": macs,
            "param_red_pct": params, "metric": {"full": full}}


def test_dominance_is_strict_per_plane_and_ignores_a_shared_plan():
    rec = {"params": [_pt("a", "p1", 10.0, 30.0, 0.80), _pt("b", "p2", 20.0, 40.0, 0.70)],
           "macs": [_pt("a", "p1", 10.0, 30.0, 0.80), _pt("c", "p3", 25.0, 20.0, 0.75)]}
    summary = OP.dominance(rec)
    a_par, b_par = rec["params"]
    a_mac, c_mac = rec["macs"]
    assert a_par["same_plan_as"] == ["macs/a"] and a_par["dominated_on_macs"] == []
    assert b_par["dominated_on_macs"] == ["macs/c"]       # more MACs removed, higher score
    assert b_par["dominated_on_params"] == []             # most parameters removed
    assert c_mac["dominated_on_params"] == ["macs/a", "params/a"]
    assert summary["macs"] == {"params": {"n_points": 2, "n_undominated": 1},
                               "macs": {"n_points": 2, "n_undominated": 2}}
    # equal on both coordinates is not domination
    rec = {"params": [_pt("a", "p1", 10.0, 30.0, 0.8)], "macs": [_pt("d", "p4", 10.0, 30.0, 0.8)]}
    OP.dominance(rec)
    assert rec["params"][0]["dominated_on_macs"] == []
