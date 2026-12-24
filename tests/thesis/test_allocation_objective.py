"""
===============================================================================
File:               test_allocation_objective.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The second allocation objective. Under `--objective macs`
                    the knapsack's cost is the counted single-layer
                    table, the plan records the objective, and a plan built
                    under the default objective carries no trace of it, so every
                    committed parameter plan keeps its form. SimpleCNN at a
                    fixed budget: nothing is evaluated.
===============================================================================
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"
SENS = ROOT / "results_final/simplecnn/sensitivity"


def _build(tmp_path, *extra):
    out = tmp_path / f"plan{'_'.join(extra)}.json"
    subprocess.run([sys.executable, "../scripts/build_plan.py", "--model", "simplecnn",
                    "--sensitivity", str(SENS / "sensitivity_simplecnn.csv"),
                    "--wiring", str(SENS / "prunable_simplecnn.json"),
                    "--ridge-form", "relative", "--metric", "obc_greedy",
                    "--scores", str(SENS / "filter_scores_simplecnn.json"),
                    "--budget", "5.0", "--out", str(out), *extra],
                   cwd=ROOT, check=True, capture_output=True)
    return json.loads(out.read_text())


@pytest.mark.needs("simplecnn")
def test_the_macs_objective_prices_options_from_the_counted_table(tmp_path):
    doc = _build(tmp_path, "--objective", "macs")
    with (SENS / "single_layer_macs_simplecnn.csv").open(newline="") as fh:
        table = {(r["layer"], int(r["keep"])): int(r["macs_removed"])
                 for r in csv.DictReader(fh)}
    chosen = sum(table[(it["conv_name"], int(it["keep_count"]))] for it in doc["plan"])
    assert doc["predicted_macs_removed"] == chosen
    assert doc["provenance"]["objective"] == "macs"
    assert doc["provenance"]["objective_cost_sha256"]


@pytest.mark.needs("simplecnn")
def test_the_default_objective_leaves_a_parameter_plan_unchanged_in_form(tmp_path):
    doc = _build(tmp_path)
    assert "objective" not in doc["provenance"]
    assert "predicted_params_removed" in doc and "predicted_macs_removed" not in doc
