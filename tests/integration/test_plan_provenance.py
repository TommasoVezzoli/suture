"""
===============================================================================
File:               test_plan_provenance.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        A plan may not be built from a sensitivity table measured on the
                    evaluation split (`docs/PROTOCOL.md` §2.6). `build_plan.py`
                    exits on such a table and on one that does not say where it was
                    measured; the option that overrides this stamps the plan.

                    Runs on the `_toy` network: no checkpoint, dataset or GPU.
===============================================================================
"""

from __future__ import annotations

import csv
import json
import sys

import pytest

import tests.integration.toy_registry_model  # noqa: F401 — registers `_toy`
from suture.adapters import registry as R


def _fixture(tmp_path, *, provenance, metric="l2"):
    """A minimal but complete sensitivity directory for `_toy`."""
    model = R.get("_toy")
    net = model.build(device="cpu")
    admitted = model.prunable_set(net, device="cpu")
    assert admitted, "the toy must admit at least one producer"
    d = tmp_path / "sens"
    d.mkdir()
    (d / "prunable__toy.json").write_text(json.dumps(
        {"model": "_toy", "admitted": admitted, "rejected": []}))
    rows = [{"model": "_toy", "seed": "", "layer": it["conv_name"],
             "c_out": 8, "keep": 4, "ratio": 0.5, "arm": "full",
             "selection_metric": metric, "split": "planning",
             "damage_pp": 1.0, "params_removed": 100}
            for it in admitted]
    with open(d / "sensitivity__toy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cell = {"model": "_toy", "arm": "full", "metric": metric,
            "scores_sha256": None}
    if provenance is not None:
        cell["split"] = provenance["role"]
        cell["split_provenance"] = provenance
    (d / "cell.json").write_text(json.dumps(cell))
    return d


PLANNING = {"role": "planning", "split_name": "_toy-pool", "n_images": 16,
            "sha256": "deadbeef0000", "split_seed": 20260905}
EVALUATION = {"role": "evaluation", "split_name": "_toy-fixed-batch",
              "n_images": 16, "sha256": "", "split_seed": None}


def _panel(tmp_path, admitted, *, metric="obc_greedy"):
    """A one-seed score panel whose keep-set is not `l2`'s, so that a candidate
    cut with the default criterion would show.
    """
    layers = {
        it["conv_name"]: {
            "c_out": int(it["c_out"]),
            "scores": {metric: [float(i) for i in range(int(it["c_out"]))]},
        } for it in admitted}
    path = tmp_path / "panel.json"
    path.write_text(json.dumps({"model": "_toy", "seed": "", "layers": layers}))
    return path


def _build(tmp_path, sens_dir, *extra, _drop_budget=False):
    from scripts.build_plan import main
    out = tmp_path / "plan.json"
    rule = [] if _drop_budget else ["--budget", "5"]
    argv = ["build_plan.py", "--model", "_toy",
            "--sensitivity", str(sens_dir / "sensitivity__toy.csv"),
            *rule, "--out", str(out), *extra]
    old, sys.argv = sys.argv, argv
    try:
        main()
    finally:
        sys.argv = old
    return json.loads(out.read_text())


# ---------------------------------------------------------------------------
# The refusal
# ---------------------------------------------------------------------------
def test_an_evaluation_split_table_is_refused(tmp_path):
    d = _fixture(tmp_path, provenance=EVALUATION)
    with pytest.raises(SystemExit, match="REFUSED"):
        _build(tmp_path, d)


def test_a_table_that_does_not_name_its_split_is_refused(tmp_path):
    d = _fixture(tmp_path, provenance=None)
    with pytest.raises(SystemExit, match="does not record which split"):
        _build(tmp_path, d)


# ---------------------------------------------------------------------------
# The two ways through
# ---------------------------------------------------------------------------
def test_a_planning_split_table_builds_and_is_stamped(tmp_path):
    d = _fixture(tmp_path, provenance=PLANNING)
    doc = _build(tmp_path, d)
    assert doc["proto"] == "B"
    p = doc["provenance"]
    assert p["plan_provenance_role"] == "planning"
    assert p["plan_provenance_split"] == "_toy-pool"
    # Which images, not only which role.
    assert p["plan_provenance_sha256"] == "deadbeef0000"
    assert p["plan_provenance_split_seed"] == 20260905


def test_the_override_is_explicit_and_stamps_the_plan(tmp_path):
    d = _fixture(tmp_path, provenance=EVALUATION)
    doc = _build(tmp_path, d, "--allow-eval-split-provenance")
    assert doc["proto"] == "A"
    assert doc["provenance"]["plan_provenance_role"] == "evaluation"


# ---------------------------------------------------------------------------
# The operating point is chosen under the same constraint
# ---------------------------------------------------------------------------
def test_exactly_one_of_budget_and_target_is_required(tmp_path):
    d = _fixture(tmp_path, provenance=PLANNING)
    with pytest.raises(SystemExit, match="exactly ONE operating-point rule"):
        _build(tmp_path, d, "--target-damage-pp", "1.0")


def test_candidates_are_repaired_under_the_tables_own_ridge(tmp_path):
    """An operating point chosen under one repair and reported under another is a
    different point, so the measured candidates take the table's ridge or nothing."""
    from scripts.build_plan import main
    d = _fixture(tmp_path, provenance=PLANNING)
    cell = json.loads((d / "cell.json").read_text())
    (d / "cell.json").write_text(json.dumps({**cell, "l2": 0.001}))
    for form, match in (("relative", "measured under ridge"), (None, "pass --ridge-form")):
        argv = ["build_plan.py", "--model", "_toy",
                "--sensitivity", str(d / "sensitivity__toy.csv"),
                "--target-damage-pp", "1.0", "--out", str(tmp_path / "p.json")]
        argv += [] if form is None else ["--ridge-form", form]
        old, sys.argv = sys.argv, argv
        try:
            with pytest.raises(SystemExit, match=match):
                main()
        finally:
            sys.argv = old


def test_an_accuracy_target_needs_a_planning_split_table(tmp_path):
    """The override does not extend to a searched operating point."""
    from scripts.build_plan import main
    d = _fixture(tmp_path, provenance=EVALUATION)
    argv = ["build_plan.py", "--model", "_toy",
            "--sensitivity", str(d / "sensitivity__toy.csv"),
            "--target-damage-pp", "1.0", "--ridge-form", "absolute", "--allow-eval-split-provenance",
            "--out", str(tmp_path / "p.json")]
    old, sys.argv = sys.argv, argv
    try:
        with pytest.raises(SystemExit, match="planning-provenance"):
            main()
    finally:
        sys.argv = old


# ---------------------------------------------------------------------------
# A candidate is cut with the criterion of its table
# ---------------------------------------------------------------------------
def test_a_non_l2_table_measures_candidates_with_its_own_keep_set(tmp_path,
                                                                  monkeypatch):
    """`--target-damage-pp` cuts every candidate before evaluating it. Cut under
    another criterion than the table's, the penalties and the measured damage
    would refer to different filters, and nothing would fail.
    """
    from scripts import build_plan
    from suture.engine.selection import panel_digest

    d = _fixture(tmp_path, provenance=PLANNING, metric="obc_greedy")
    admitted = json.loads((d / "prunable__toy.json").read_text())["admitted"]
    panel = _panel(tmp_path, admitted)
    (d / "cell.json").write_text(json.dumps({
        **json.loads((d / "cell.json").read_text()),
        "metric": "obc_greedy", "scores_sha256": panel_digest(panel)}))

    seen = []

    def _spy(model, *, plan=None, arm="none", seed=None, **kw):
        seen.append({"plan": plan, "metric": kw.get("metric"),
                     "eval_split": kw.get("eval_split")})
        # Dense first, then each candidate; a constant metric keeps the search
        # deterministic and the assertion about the CUT, not about the damage.
        return {"metric": 1.0 if plan is None else 0.995, "params": 1000,
                "metric_name": "accuracy", "n_images": 16,
                "eval_split_name": "_toy-pool"}

    monkeypatch.setattr(build_plan_registry(), "run_cell_in_fresh_process", _spy)
    argv = ["build_plan.py", "--model", "_toy",
            "--sensitivity", str(d / "sensitivity__toy.csv"),
            "--target-damage-pp", "1.0", "--ridge-form", "absolute", "--metric", "obc_greedy",
            "--budget-grid", "1.0", "2.0", "3.0",
            "--scores", str(panel), "--out", str(tmp_path / "p.json")]
    old, sys.argv = sys.argv, argv
    try:
        build_plan.main()
    finally:
        sys.argv = old

    cand = [c for c in seen if c["plan"]]
    assert cand, "no candidate was measured"
    # 1. every measurement read the planning split.
    assert {c["eval_split"] for c in seen} == {"planning"}
    # 2. the surgery scored nothing.
    assert {c["metric"] for c in cand} == {"l2"}
    # 3. and the keep-set actually came from the panel: an explicit `keep` on
    #    every item, holding the panel's top-k and not the weight scorer's.
    for c in cand:
        for item in c["plan"]:
            assert "keep" in item, "the candidate was cut without the panel"
            k = int(item["keep_count"])
            assert sorted(item["keep"]) == sorted(range(8 - k, 8))
    # 4. the plan records what it was measured under.
    doc = json.loads((tmp_path / "p.json").read_text())
    assert doc["operating_point"]["selection_metric"] == "obc_greedy"
    assert doc["operating_point"]["scores_sha256"] == panel_digest(panel)


def build_plan_registry():
    """The `registry` module object `build_plan.main` resolves at call time."""
    from suture.adapters import registry
    return registry


def test_a_panel_digest_that_is_not_the_tables_is_refused(tmp_path):
    from suture.engine.selection import panel_digest
    d = _fixture(tmp_path, provenance=PLANNING, metric="obc_greedy")
    admitted = json.loads((d / "prunable__toy.json").read_text())["admitted"]
    panel = _panel(tmp_path, admitted)
    (d / "cell.json").write_text(json.dumps({
        **json.loads((d / "cell.json").read_text()),
        "metric": "obc_greedy", "scores_sha256": "not_the_panel"}))
    with pytest.raises(SystemExit, match="not the panel the sensitivity"):
        _build(tmp_path, d, "--metric", "obc_greedy", "--scores", str(panel))


def test_a_non_native_metric_without_a_panel_is_refused_on_the_measured_route(
        tmp_path):
    from scripts.build_plan import main
    d = _fixture(tmp_path, provenance=PLANNING, metric="obc_greedy")
    argv = ["build_plan.py", "--model", "_toy",
            "--sensitivity", str(d / "sensitivity__toy.csv"),
            "--target-damage-pp", "1.0", "--ridge-form", "absolute", "--out", str(tmp_path / "p.json")]
    old, sys.argv = sys.argv, argv
    try:
        with pytest.raises(SystemExit, match="it needs the panel"):
            main()
    finally:
        sys.argv = old


# ---------------------------------------------------------------------------
# The adapter contract: a role that cannot be served is refused, never faked
# ---------------------------------------------------------------------------
def test_an_adapter_refuses_a_role_it_cannot_serve():
    spec = R.get("_toy")
    net = spec.build(device="cpu")
    assert spec.evaluate(net, device="cpu")["split"] == "evaluation"
    with pytest.raises(SystemExit, match="no 'planning' slice"):
        spec.evaluate(net, device="cpu", split="planning")


# ---------------------------------------------------------------------------
# The probe grid must carry EXACT keep counts, not a rounded ratio
# ---------------------------------------------------------------------------
def test_keep_points_round_trips_exactly_on_every_width():
    """Going from a keep count to a ratio and back is exact only when `c_out`
    divides evenly, and fails on 103 of the 128 widths in [2, 129], so
    `--keep-points` carries the counts themselves.
    """
    from suture.engine.sensitivity import _layer_cuts

    for c_out in range(2, 130):
        want = sorted({max(1, min(c_out - 1, round(c_out * (i + 1) / 8)))
                       for i in range(7)})
        cuts = _layer_cuts(c_out, ratios=[0.25, 0.5, 0.75], keep_points=7)
        assert sorted(k for _, k in cuts) == want, c_out
        # every probe is a real cut
        assert all(1 <= k < c_out for _, k in cuts), c_out


def test_width_21_is_exact_where_the_ratio_round_trip_was_not():
    from suture.engine.sensitivity import _layer_cuts
    from suture.algo.scoring import resolve_keep_count

    cuts = _layer_cuts(21, ratios=[], keep_points=7)
    assert sorted(k for _, k in cuts) == [3, 5, 8, 10, 13, 16, 18]
    # and the ratios alone would not give them.
    assert any(resolve_keep_count(21, ratio=r) != k for r, k in cuts)


def test_a_shared_ratio_grid_also_carries_its_resolved_keep():
    from suture.engine.sensitivity import _layer_cuts

    from suture.algo.scoring import resolve_keep_count

    cuts = _layer_cuts(21, ratios=[0.25, 0.5, 0.75], keep_points=None)
    # The shared grid's keep is `resolve_keep_count`'s, resolved once and carried.
    assert cuts == [(r, resolve_keep_count(21, ratio=r))
                    for r in (0.25, 0.5, 0.75)]
    assert all(1 <= k < 21 for _, k in cuts)


# ---------------------------------------------------------------------------
# The knapsack's step must fit the penalty column's units
# ---------------------------------------------------------------------------
def test_a_step_coarser_than_the_median_option_is_refused(tmp_path):
    """More than half the options would round to zero steps, and the
    allocator's choice among them would be arbitrary."""
    d = _fixture(tmp_path, provenance=PLANNING)
    rows = list(csv.DictReader((d / "sensitivity__toy.csv").open()))
    for r in rows:
        r["damage_pp"] = 0.0005                     # finer than the default step
    with open(d / "sensitivity__toy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit, match="coarser than the MEDIAN option"):
        _build(tmp_path, d)
    # ...and `auto` rescales it instead of refusing.
    doc = _build(tmp_path, d, "--penalty-step", "auto", "--budget-grid", "1.0")
    assert doc["plan"]


# ---------------------------------------------------------------------------
# The calibration size is checked by the drivers, not by `calibrate`
# ---------------------------------------------------------------------------
@pytest.mark.needs("cifar10")
def test_the_order_may_be_drawn_past_the_frozen_calibration_prefix():
    """Drawing past the frozen calibration prefix is served, and the prefix is the
    repair's draw: the held-out probes of the diagnostics are read there."""
    from suture.adapters import registry as R
    from networks.splits import calibration_indices, frozen_order

    spec = R.get("resnet20")
    n_fit, n_probe, bs = spec.default_calib_batches, 4, spec.default_calib_batch
    draw = spec.calibrate(n_batches=n_fit + n_probe, batch_size=bs, seed=0,
                          device="cpu")
    assert len(draw) == n_fit + n_probe
    # and the prefix is still the frozen calibration draw.
    order = frozen_order("resnet20", 50_000)
    assert order[:n_fit * bs] == calibration_indices("resnet20", 50_000)


def test_the_repair_drivers_still_refuse_an_oversized_calibration():
    from suture.engine.sensitivity import _assert_frozen_calib

    _assert_frozen_calib("resnet20", 16, 32)         # the frozen 512
    with pytest.raises(SystemExit, match="frozen calibration draw is 512"):
        _assert_frozen_calib("resnet20", 32, 32)


# ---------------------------------------------------------------------------
# A panel is read for exactly the checkpoint the run cuts
# ---------------------------------------------------------------------------
def test_panel_for_seed_selects_the_checkpoint_and_refuses_a_mismatch():
    from suture.engine.selection import panel_for_seed

    layers = {"conv": {"c_out": 4, "scores": {"l2": [0.0, 1.0, 2.0, 3.0]}}}
    multi = {"seeds": {"0": {"layers": layers}, "7": {"layers": {}}}}
    assert panel_for_seed(multi, 0) is layers
    with pytest.raises(SystemExit, match="no seed 42"):
        panel_for_seed(multi, 42)
    # A single-checkpoint detector's panel is keyed "" and read with seed None.
    assert panel_for_seed({"seeds": {"": {"layers": layers}}}, None) is layers
    # A flat panel holding checkpoint 0 serves seed 0: zero is not "absent".
    assert panel_for_seed({"seed": 0, "layers": layers}, 0) is layers
    assert panel_for_seed({"seed": None, "layers": layers}, None) is layers
    with pytest.raises(SystemExit, match="asked for 7"):
        panel_for_seed({"seed": 0, "layers": layers}, 7)
