"""
===============================================================================
File:               test_plan_restriction.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Two options that relax a check: `build_plan.py`'s list of allowed
                    layers, which changes which plan is built, and `ladder.py`'s
                    `--selection-ablation`, which lets a plan be cut with another
                    criterion than its own. Both must be recorded in the output.
===============================================================================
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2] / "thesis"
_PY = Path(__import__("sys").executable)
from thesis.results_layout import inputs_dir  # noqa: E402
_IN = inputs_dir("yolo_nas_pose_n")
_TABLE = _IN / "sensitivity_yolo_nas_pose_n.csv"
_PANEL = _IN / "filter_scores_yolo.json"
_CKPT = Path.home() / ".cache/torch/hub/checkpoints/yolo_nas_pose_n_coco_pose.pth"
_needs_table = pytest.mark.skipif(not (_TABLE.is_file() and _PANEL.is_file()),
                                  reason="YOLO-NAS-Pose-N's inputs are absent")
_needs_model = pytest.mark.skipif(not _CKPT.is_file(),
                                  reason="YOLO-NAS-Pose-N's checkpoint is absent, and the plan's cost builds it")


def _layers() -> list[str]:
    import csv
    return sorted({r["layer"] for r in csv.DictReader(_TABLE.open())})


def _reach(tmp_path, n_ok: int, model: str = "yolo_nas_pose_n") -> Path:
    """A reachability file over the live table's producers: the first `n_ok`
    are computable under `obc_greedy`, every one under `l2`."""
    layers = _layers()
    p = tmp_path / "panel.reachability.json"
    p.write_text(json.dumps({
        "model": model, "metrics": ["l2", "obc_greedy"], "n_producers": len(layers),
        "producers": [{"layer": n, "l2": "ok",
                       "obc_greedy": "ok" if i < n_ok else "refused"}
                      for i, n in enumerate(layers)]}))
    return p


def _build_plan(*args, out):
    return subprocess.run(
        [str(_PY), str(_REPO.parent / "scripts/build_plan.py"),
         "--model", "yolo_nas_pose_n", "--sensitivity", str(_TABLE),
         "--metric", "obc_greedy", "--scores", str(_PANEL),
         "--out", str(out), *args],
        capture_output=True, text=True, cwd=_REPO)


# ---------------------------------------------------------------------------
# build_plan.py — the candidate allow-list
# ---------------------------------------------------------------------------
@_needs_table
@_needs_model
def test_the_allow_list_restricts_the_candidates_and_is_recorded(tmp_path):
    """A plan over a subset is not comparable with one over the full set, so the
    restriction is written into the plan's provenance."""
    out = tmp_path / "plan.json"
    reach = _reach(tmp_path, 40)
    r = _build_plan("--budget", "1.0", "--layers-from-reachability", str(reach),
                    "--reachable-for", "obc_greedy", out=out)
    assert r.returncode == 0, r.stderr[-2000:]
    n = len(_layers())
    assert f"restricted to the 40 of {n}" in r.stderr
    doc = json.loads(out.read_text())
    cr = doc["provenance"]["candidate_restriction"]
    assert cr["n_candidates"] == 40 and cr["n_table_layers"] == n
    assert cr["reachable_for"] == "obc_greedy"
    allowed = set(_layers()[:40])
    assert {it["conv_name"] for it in doc["plan"]} <= allowed
    assert doc["provenance"]["damage_units"] == "pp"


@_needs_table
@_needs_model
def test_an_allow_list_that_restricts_nothing_is_announced(tmp_path):
    r = _build_plan("--budget", "1.0", "--layers-from-reachability",
                    str(_reach(tmp_path, len(_layers()))),
                    "--reachable-for", "obc_greedy", out=tmp_path / "plan.json")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "restricted NOTHING" in r.stderr


@_needs_table
def test_allow_list_refusals(tmp_path):
    out = tmp_path / "plan.json"
    reach = _reach(tmp_path, 40)
    both = _build_plan("--budget", "1.0", "--layers", "a",
                       "--layers-from-reachability", str(reach), out=out)
    assert both.returncode != 0 and "not both" in both.stderr

    unknown = _build_plan("--budget", "1.0", "--layers", "no.such.layer", out=out)
    assert unknown.returncode != 0 and "not in the table" in unknown.stderr

    wrong_metric = _build_plan("--budget", "1.0", "--layers-from-reachability",
                               str(reach), "--reachable-for", "taylor", out=out)
    assert wrong_metric.returncode != 0 and "does not report" in wrong_metric.stderr

    other = tmp_path / "other"
    other.mkdir()
    wrong_model = _build_plan("--budget", "1.0", "--layers-from-reachability",
                              str(_reach(other, 40, model="resnet20")), out=out)
    assert wrong_model.returncode != 0 and "written for" in wrong_model.stderr


# ---------------------------------------------------------------------------
# ladder.py — the selection-ablation mode
# ---------------------------------------------------------------------------
def test_ladder_exposes_selection_ablation_and_it_is_not_force():
    src = (_REPO.parent / "scripts/ladder.py").read_text()
    assert '"--selection-ablation"' in src
    # Its own branch, before the refusal, and not part of --force, which records
    # nothing.
    assert "if mismatch and args.selection_ablation:" in src
    assert "args.force or args.selection_ablation" not in src
    # both selectors, in the stamp and on every row
    assert '"plan_metric": (plan_doc.get("metric") if plan_doc else None)' in src
    assert '"plan_metric": (plan_doc.get("metric") if plan_doc else "")' in src
    assert '"selection_ablation": int(bool(args.selection_ablation))' in src
    # and no additivity line
    assert "if predicted is not None and args.selection_ablation:" in src
    assert "ADDITIVITY: NOT REPORTED" in src


def test_ladder_ablation_covers_the_selector_only():
    """A divergence that is not the selector is refused."""
    src = (_REPO.parent / "scripts/ladder.py").read_text()
    assert "--selection-ablation covers the SELECTOR only" in src
    assert "set(mismatch) - {\"metric\", \"scores_sha256\"}" in src
