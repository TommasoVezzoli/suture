"""
===============================================================================
File:               test_fill_variant_matrix.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The driver that fills absent repair variants at operating
                    points that already exist.

                    Every test here is about REFUSING or about reconstructing
                    a command exactly.  The driver's whole reason to exist is
                    that the alternative -- re-running the plan builder -- can
                    silently redefine an operating point, so the guards are the
                    product and the measurement is the side effect.
===============================================================================
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"
sys.path.insert(0, str(ROOT))


def _mod():
    spec = importlib.util.spec_from_file_location(
        "fillvm", ROOT / "scripts" / "fill_variant_matrix.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FV = _mod()

# The matcher lives in `results_layout`, so that is where `plans_dir` is patched.
from thesis import results_layout as RL  # noqa: E402

# SimpleCNN's live selector panel, digested from the file rather than pinned, so
# a re-measurement that rewrites the panel does not strand these tests.
PANEL = RL.inputs_dir("simplecnn") / "filter_scores_simplecnn.json"
DIGEST = RL.sha256(PANEL, short=12)


# --- plan matching ---------------------------------------------------------

def _plan(tmp, name, budget, param_red, body=None):
    d = tmp / "plans"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(json.dumps({
        "plan": body or [{"conv_name": "c1", "keep_count": 4, "ratio": 0.5}],
        "operating_point": {"penalty_budget_pp": budget},
        "cost": {"param_red_pct": param_red}}))
    return p


def test_a_cell_that_matches_no_committed_plan_is_refused(tmp_path, monkeypatch):
    """The alternative is guessing, and a guessed plan means the measured
    accuracies belong to a different cut from the compression printed beside
    them -- a defect this repository has already shipped once."""
    monkeypatch.setattr(RL, "plans_dir", lambda k, objective="params": tmp_path / "plans")
    _plan(tmp_path, "plan_tau1.json", 0.5, 10.0)
    with pytest.raises(SystemExit, match="no committed plan"):
        FV._find_plan("resnet20", tmp_path / "budget_0.5", 99.0)


def test_the_plan_must_match_on_BOTH_budget_and_realised_compression(tmp_path,
                                                                     monkeypatch):
    """Either alone has been wrong before: a derived table once rebuilt a plan
    filename from the damage target and printed the parent plan's compression
    against a different plan's accuracies, off by up to 1 pp."""
    monkeypatch.setattr(RL, "plans_dir", lambda k, objective="params": tmp_path / "plans")
    _plan(tmp_path, "plan_tau1.json", 0.5, 10.0)
    # right budget, wrong compression
    with pytest.raises(SystemExit):
        FV._find_plan("resnet20", tmp_path / "budget_0.5", 12.0)
    # right compression, wrong budget
    with pytest.raises(SystemExit):
        FV._find_plan("resnet20", tmp_path / "budget_0.9", 10.0)
    # both right
    assert FV._find_plan("resnet20", tmp_path / "budget_0.5", 10.0).name \
        == "plan_tau1.json"


def test_several_targets_selecting_the_SAME_plan_are_accepted(tmp_path,
                                                              monkeypatch):
    """Deduplication is expected: several damage targets often select one plan.
    Identical bodies are one plan, so this must not be refused."""
    monkeypatch.setattr(RL, "plans_dir", lambda k, objective="params": tmp_path / "plans")
    _plan(tmp_path, "plan_tau1.json", 0.5, 10.0)
    _plan(tmp_path, "plan_tau1.5.json", 0.5, 10.0)
    assert FV._find_plan("resnet20", tmp_path / "budget_0.5", 10.0) is not None


def test_two_DIFFERENT_plans_matching_one_cell_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(RL, "plans_dir", lambda k, objective="params": tmp_path / "plans")
    _plan(tmp_path, "plan_tau1.json", 0.5, 10.0)
    _plan(tmp_path, "plan_tau2.json", 0.5, 10.0,
          body=[{"conv_name": "OTHER", "keep_count": 2, "ratio": 0.75}])
    with pytest.raises(SystemExit, match="DIFFERENT plans"):
        FV._find_plan("resnet20", tmp_path / "budget_0.5", 10.0)


# --- the panel is located by CONTENT, not by path --------------------------

def test_a_digest_matching_no_panel_is_refused():
    with pytest.raises(SystemExit, match="0 panel"):
        FV._find_panel("0" * 12)


def test_the_panel_is_found_by_its_content_digest():
    """SimpleCNN's live panel is under results_final/ and the other three are
    under pipeline/. A digest needs no special case; a path rule would."""
    assert FV._find_panel(DIGEST) == PANEL
    assert "results_final" in str(PANEL)


# --- what the matrix reports as owed ---------------------------------------

def _manifest(tmp, points):
    return {"measurements": {"allocated": [
        {"cell": "results_final/x/allocated/budget_1.0",
         "stamp": {"metric": "obc_greedy", "scores_sha256": DIGEST,
                   "l2": 1e-3, "varcorr_sigma": "captured",
                   "calib_batches": None, "calib_batch": None},
         "points": points}]}}


def test_a_complete_cell_produces_no_job(tmp_path, monkeypatch):
    man = _manifest(tmp_path, [{"seed": None, "param_red_pct": 10.0,
                                "variants": list(FV.VARIANTS)}])
    monkeypatch.setattr(FV, "manifest_path", lambda k: tmp_path / "m.json")
    (tmp_path / "m.json").write_text(json.dumps(man))
    assert FV.jobs("resnet20") == []


def test_variants_absent_on_only_SOME_instances_still_produce_a_job(tmp_path,
                                                                    monkeypatch):
    """A multi-instance cell can be complete on one trained instance and not
    another. Reporting the cell as done because one instance has everything
    would leave a median resting on a different set of instances per variant."""
    man = _manifest(tmp_path, [
        {"seed": "0", "param_red_pct": 10.0, "variants": list(FV.VARIANTS)},
        {"seed": "7", "param_red_pct": 10.0, "variants": ["none", "full"]},
    ])
    monkeypatch.setattr(FV, "manifest_path", lambda k: tmp_path / "m.json")
    (tmp_path / "m.json").write_text(json.dumps(man))
    js = FV.jobs("resnet20")
    assert len(js) == 1
    assert js[0]["missing"] == ["mean_shift", "mean_var", "full_var"]
    # Seeds stay in the spelling the CSV used (strings); `command()`
    # stringifies regardless, so the driver is indifferent and the test says so
    # rather than asserting a type the manifest never carried.
    assert [str(x) for x in js[0]["seeds"]] == ["7"], \
        "only the incomplete instance is re-measured"


def test_the_missing_list_keeps_the_ledger_order(tmp_path, monkeypatch):
    man = _manifest(tmp_path, [{"seed": None, "param_red_pct": 10.0,
                                "variants": ["full_var", "none"]}])
    monkeypatch.setattr(FV, "manifest_path", lambda k: tmp_path / "m.json")
    (tmp_path / "m.json").write_text(json.dumps(man))
    assert FV.jobs("resnet20")[0]["missing"] == ["mean_shift", "mean_var", "full"]


# --- command reconstruction ------------------------------------------------

def _cell(tmp, **stamp):
    """The cell directory with its own `cell.json`, as `ladder.py` leaves it."""
    d = tmp / "budget_1.0"
    d.mkdir(parents=True, exist_ok=True)
    (d / "cell.json").write_text(json.dumps(stamp))
    return d


def test_the_command_carries_every_guard_from_the_cells_own_stamp(tmp_path,
                                                                  monkeypatch):
    """The selector default is the Euclidean norm, and a plan allocated
    under greedy elimination but cut with it was worth 8.8 pp. Nothing here may
    be defaulted; it all comes off the stamp the cell already recorded."""
    monkeypatch.setattr(RL, "plans_dir", lambda k, objective="params": tmp_path / "plans")
    _plan(tmp_path, "plan_tau1.json", 1.0, 10.0)
    job = {"cell": _cell(tmp_path), "param_red_pct": 10.0,
           "missing": ["mean_shift", "mean_var"], "seeds": [0, 7, 42],
           "stamp": {"metric": "obc_greedy", "scores_sha256": DIGEST,
                     "l2": 1e-3, "varcorr_sigma": "captured",
                     "calib_batches": None, "calib_batch": None}}
    cmd = FV.command("resnet20", job, "cuda")
    assert "--metric" in cmd and cmd[cmd.index("--metric") + 1] == "obc_greedy"
    assert "--scores" in cmd
    assert cmd[cmd.index("--l2") + 1] == "0.001"
    # a cell silent on the ridge form ran under the absolute one
    assert cmd[cmd.index("--ridge-form") + 1] == "absolute"
    assert cmd[cmd.index("--varcorr-sigma") + 1] == "captured"
    assert cmd[cmd.index("--device") + 1] == "cuda"
    # the absent variants only -- never a re-measurement of what exists
    i = cmd.index("--arms")
    assert cmd[i + 1:i + 3] == ["mean_shift", "mean_var"]
    # the SAME directory, so ladder.py resumes rather than starting a new cell
    assert cmd[cmd.index("--out-dir") + 1] == str(tmp_path / "budget_1.0")
    # every trained instance the cell holds
    j = cmd.index("--seeds")
    assert cmd[j + 1:j + 4] == ["0", "7", "42"]


def test_the_ridge_form_comes_from_the_cells_own_cell_json(tmp_path, monkeypatch):
    """The manifest stamp omits the ridge form. Read from it, every relative
    cell was re-measured under `--ridge-form absolute`, which `ladder.py` then
    refuses against the cell it resumes."""
    monkeypatch.setattr(RL, "plans_dir", lambda k, objective="params": tmp_path / "plans")
    _plan(tmp_path, "plan_tau1.json", 1.0, 10.0)
    job = {"cell": _cell(tmp_path, ridge_form="relative"), "param_red_pct": 10.0,
           "missing": ["mean_var"], "seeds": [],
           "stamp": {"metric": "obc_greedy", "scores_sha256": DIGEST, "l2": 1e-3,
                     "varcorr_sigma": "captured"}}
    cmd = FV.command("resnet20", job, "cpu")
    assert cmd[cmd.index("--ridge-form") + 1] == "relative"


def test_a_null_calibration_setting_is_left_to_the_adapter(tmp_path, monkeypatch):
    """The two drivers in this repository hold OPPOSITE calibration defaults,
    so a null must be passed as a null and not as one driver's idea of one."""
    monkeypatch.setattr(RL, "plans_dir", lambda k, objective="params": tmp_path / "plans")
    _plan(tmp_path, "plan_tau1.json", 1.0, 10.0)
    base = {"metric": "obc_greedy", "scores_sha256": DIGEST, "l2": 1e-3,
            "varcorr_sigma": "captured"}
    job = {"cell": _cell(tmp_path), "param_red_pct": 10.0,
           "missing": ["mean_var"], "seeds": [],
           "stamp": {**base, "calib_batches": None, "calib_batch": None}}
    assert "--calib-batches" not in FV.command("resnet20", job, "cpu")

    job["stamp"] = {**base, "calib_batches": 8, "calib_batch": 32}
    cmd = FV.command("resnet20", job, "cpu")
    assert cmd[cmd.index("--calib-batches") + 1] == "8"
    assert cmd[cmd.index("--calib-batch") + 1] == "32"
