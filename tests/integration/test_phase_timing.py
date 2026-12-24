"""
===============================================================================
File:               test_phase_timing.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The time each phase of a repair takes, as `ladder.py`
                    records it. A cost missed during a run cannot be recovered
                    later, so two things are checked:

                      * every phase of the repair is reported, and
                        `arm='none'` reports no solve;
                      * the phases add up to the elapsed time around them.
===============================================================================
"""

from __future__ import annotations

import time

import pytest

from tests.integration import toy_registry_model as toy

ADAPTER = "tests.integration.toy_registry_model"


def _plan():
    model = toy.build()
    return [dict(it, ratio=0.5) for it in toy.prunable_set(model)]


# ---------------------------------------------------------------------------
# The primitive
# ---------------------------------------------------------------------------
def test_accumulate_into_is_additive_and_tolerates_a_none_bucket():
    from suture.utils.phase_timer import accumulate_into

    bucket: dict = {}
    for _ in range(3):
        with accumulate_into(bucket, "solve"):
            pass
    assert set(bucket) == {"solve"}
    assert bucket["solve"] >= 0.0
    with accumulate_into(None, "solve"):        # must not raise
        pass


def test_as_dict_reports_the_unaccounted_remainder():
    from suture.utils.phase_timer import PhaseTimer

    pt = PhaseTimer()
    with pt("capture"):
        time.sleep(0.01)
    time.sleep(0.01)                            # deliberately outside any phase
    d = pt.as_dict()
    assert d["capture"] >= 0.009
    assert d["total"] >= d["capture"]
    assert d["unaccounted"] > 0.0


# ---------------------------------------------------------------------------
# The repair's own split
# ---------------------------------------------------------------------------
def test_repair_reports_every_phase_and_accounts_for_its_wall_clock():
    from suture.engine.decomposition import repair_plan_sequential

    model = toy.build()
    model.eval()
    calib = toy.calibrate(n_batches=2, batch_size=4)
    plan = _plan()          # outside the timed region: it re-traces the model
    timings: dict = {}
    t0 = time.perf_counter()
    repair_plan_sequential(model, plan, calib, arm="full", decompose=True,
                           post_bn_fn=toy.post_bn_fn, progress=False,
                           timings=timings, selection="l2", ridge_form="absolute")
    wall = time.perf_counter() - t0
    assert set(timings) == {"snapshot", "surgery", "capture", "solve", "diagnostic"}
    # The invariant that matters: nothing heavy sits outside a bracket. The
    # unbracketed `post_bn_fn` call (a cold import inside the adapter) failed this
    # by two orders of magnitude before A6 fixed it.
    assert sum(timings.values()) >= 0.75 * wall


def test_the_zero_shot_arm_reports_no_solve():
    """`arm='none'` needs no statistics, so `solve` and `capture` are absent.

    That is the control the repaired arms' timings are read against: the
    difference between the two rows is the repair and nothing else.
    """
    from suture.engine.decomposition import repair_plan_sequential

    model = toy.build()
    model.eval()
    timings: dict = {}
    repair_plan_sequential(model, _plan(), toy.calibrate(n_batches=1, batch_size=4),
                           arm="none", decompose=False, post_bn_fn=toy.post_bn_fn,
                           progress=False, timings=timings, selection="l2", ridge_form="absolute")
    assert set(timings) == {"snapshot", "surgery"}


def test_timings_are_optional_and_change_nothing():
    """The uninstrumented call must stay the same code path."""
    from suture.engine.decomposition import repair_plan_sequential

    outs = []
    for timings in (None, {}):
        model = toy.build()
        model.eval()
        reports = repair_plan_sequential(
            model, _plan(), toy.calibrate(n_batches=2, batch_size=4), arm="full",
            decompose=True, post_bn_fn=toy.post_bn_fn, progress=False,
            timings=timings, selection="l2", ridge_form="absolute")
        outs.append([rec["residual"]["J"]
                     for rep in reports for rec in rep["consumers"].values()])
    assert outs[0] == pytest.approx(outs[1], rel=0, abs=0)


# ---------------------------------------------------------------------------
# The cell, through the fresh process, and the ladder's columns
# ---------------------------------------------------------------------------
def test_a_cell_returns_the_phase_split_and_the_ladder_turns_it_into_columns():
    from suture.adapters import registry as R
    from scripts.ladder import REPAIR_PHASES, TIMING_PHASES, timing_columns

    res = R.run_cell_in_fresh_process("_toy", metric="l2", plan=_plan(), arm="full",
                                      adapter_module=ADAPTER, timeout=600, ridge_form="absolute")
    t = res["timings"]
    # `evaluate` is the phase that dominated the old single `seconds` column and
    # is exactly what a method-cost figure must exclude.
    assert t["evaluate"] > 0.0
    assert t["total"] >= t["evaluate"]

    cols = timing_columns(res)
    assert all(f"t_{ph}" in cols for ph in TIMING_PHASES)
    assert cols["t_child_total"] == t["total"]
    assert cols["t_repair"] == pytest.approx(
        sum(t.get(ph, 0.0) for ph in REPAIR_PHASES), abs=1e-3)
    # The whole point of the split: the repair is not the cell.
    assert "t_evaluate" not in [f"t_{ph}" for ph in REPAIR_PHASES]


def test_the_normalisation_lookup_is_charged_to_whoever_asked_for_it():
    """`t_capture` must not move when only the diagnostic is switched off.

    Under the default `varcorr_sigma='captured'` the arms read the capture's own
    variance and want no normalisation layer, so the `post_bn_fn` lookup happens only
    because the diagnostic wants `dense_sigma2`. It is the adapter's code and can be
    slow, so charging it to `capture` would overstate the cost of the repair.

    The invariant is a consistency one, which is why it is testable at all: the
    repair's core cost cannot depend on whether the instrument is running.
    """
    from suture.engine.decomposition import repair_plan_sequential

    plan = _plan()
    core = {}
    for decompose in (True, False):
        model = toy.build()
        model.eval()
        timings: dict = {}
        repair_plan_sequential(
            model, plan, toy.calibrate(n_batches=2, batch_size=4), arm="full",
            decompose=decompose, varcorr_sigma="captured",
            post_bn_fn=toy.post_bn_fn, progress=False, timings=timings, selection="l2", ridge_form="absolute")
        core[decompose] = timings
    # With the instrument on, the lookup lands in `diagnostic`; with it off it does
    # not happen at all. Either way it is never in `capture`.
    assert "capture" in core[True] and "capture" in core[False]
    assert core[True]["capture"] == pytest.approx(core[False]["capture"], rel=4.0)
    assert core[True].get("diagnostic", 0.0) > 0.0
    assert core[False].get("diagnostic", 0.0) == pytest.approx(0.0, abs=0.5)


def test_varcorr_bn_charges_the_lookup_to_the_repair_instead():
    """Under `varcorr_sigma='bn'` the arms DO need the norm, so it is the repair's.

    The other half of the attribution rule: the lookup is the repair's cost exactly
    when the repair is what asked for it.
    """
    from suture.engine.decomposition import repair_plan_sequential

    model = toy.build()
    model.eval()
    timings: dict = {}
    repair_plan_sequential(
        model, _plan(), toy.calibrate(n_batches=2, batch_size=4), arm="full_var",
        decompose=False, varcorr_sigma="bn", post_bn_fn=toy.post_bn_fn,
        progress=False, timings=timings, selection="l2", ridge_form="absolute")
    assert timings.get("capture", 0.0) > 0.0
    # Nothing asked for a decomposition, so the instrument's bucket stays empty.
    assert timings.get("diagnostic", 0.0) == pytest.approx(0.0, abs=0.5)


def test_a_cell_reports_a_synchronised_intervention_and_both_totals():
    """`t_intervention` is the exact figure; `t_repair_impl` includes the deep copy.

    `t_intervention` must be at least the implemented repair: it brackets
    calibrate through repair with a synchronise on each side, so on a GPU it also
    absorbs the launch-queue drain that the per-phase buckets cannot see.
    """
    from suture.adapters import registry as R
    from scripts.ladder import REPAIR_PHASES_IMPL, timing_columns

    res = R.run_cell_in_fresh_process("_toy", metric="l2", plan=_plan(), arm="full",
                                      adapter_module=ADAPTER, timeout=600, ridge_form="absolute")
    cols = timing_columns(res)
    assert cols["t_sync_device"] == "none"          # the fixture is CPU-only
    assert cols["t_intervention"] is not None
    assert cols["t_repair_impl"] >= cols["t_repair"]
    assert cols["t_repair_impl"] == pytest.approx(
        sum(res["timings"].get(ph, 0.0) for ph in REPAIR_PHASES_IMPL), abs=1e-3)
    assert cols["t_intervention"] >= cols["t_repair_impl"] - 1e-3


def test_a_dense_cell_reports_no_intervention():
    """No plan, no intervention — the column is empty rather than zero.

    Zero would read as "the repair was free"; empty reads as "there was none".
    """
    from suture.adapters import registry as R
    from scripts.ladder import timing_columns

    res = R.run_cell_in_fresh_process("_toy", metric="l2", adapter_module=ADAPTER, timeout=600, ridge_form="absolute")
    assert timing_columns(res)["t_intervention"] is None


def test_timing_columns_on_a_pre_a6_row_are_empty_not_absent():
    """A resumed pre-A6 CSV must still get the columns, holding `None`.

    `write_csv` unions the keys across all rows, so an absent key would drop the
    column for the whole file rather than for the one legacy row.
    """
    from scripts.ladder import TIMING_PHASES, timing_columns

    cols = timing_columns({})
    assert all(cols[f"t_{ph}"] is None for ph in TIMING_PHASES)
    assert cols["t_repair"] is None and cols["t_child_total"] is None
    assert cols["t_repair_impl"] is None and cols["t_intervention"] is None
