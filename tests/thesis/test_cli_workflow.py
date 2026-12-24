"""
===============================================================================
File:               test_cli_workflow.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Gates for `engine.workflow`, `engine.pipeline` and the CLI.

                    Three claims are load-bearing and each is tested against
                    the fault it exists to prevent:

                      * `Config` is LOADED, never defaulted. A value the cell
                        does not carry must read `None`, because
                        `docs/PROTOCOL.md` only stays enforceable while each
                        protocol constant has exactly one home.
                      * `pipeline` RAISES where the two checkouts genuinely
                        differ, rather than approximating. A near-match that
                        behaves differently is found in a result; an import
                        error is found immediately.
                      * `cli/__main__.py` is INERT ON IMPORT. Without its
                        guard it ran `main()` during a package walk, argparse
                        found no arguments and the interpreter exited -- which
                        made a checkpoint stage produce no output at all.

                    Nothing here writes. The CLI's read commands are exercised
                    on the real committed tree; none of them can touch
                    `results_final/`.
===============================================================================
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2] / "thesis"


# ---------------------------------------------------------------------------
# Config: loaded, never invented
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["simplecnn", "resnet20", "yolo_nas_pose_n",
                                   "rfdetr_large"])
def test_config_values_come_from_the_live_cell(model):
    """Every value is read from the cell that stamps the sensitivity table.

    SimpleCNN's is under `results_final/`, the other networks' under `pipeline/`.
    """
    from thesis.workflow import load_config
    from thesis.results_layout import cell_path

    c = load_config(model)
    cell = json.loads(cell_path(model).read_text())
    assert c.l2 == cell["l2"]
    assert c.selection == cell["metric"], "the cell spells the selector `metric`"
    assert c.scores_sha256 == cell["scores_sha256"]
    assert c.keep_points == cell["keep_points"]
    assert c.split == cell["split"] == "planning"
    assert c.source["cell"] == str(cell_path(model).relative_to(ROOT))


def test_every_live_table_is_on_the_grid_its_config_reports():
    """A `ratios` stamp beside `keep_points` is the default the run never used.

    Checked against the TABLE, not the stamp: every row's ratio must be one the
    Config admits, so a stale stamp cannot be repeated as the grid.
    """
    import csv
    from thesis.workflow import load_config
    from thesis.results_layout import inputs_dir

    for model in ("simplecnn", "resnet20", "yolo_nas_pose_n", "rfdetr_large"):
        c = load_config(model)
        rows = list(csv.DictReader(next(inputs_dir(model).glob("sensitivity_*.csv")).open()))
        per_layer = {}
        for r in rows:
            per_layer.setdefault((r.get("seed", ""), r["layer"]), set()).add(r["ratio"])
        if c.keep_points is not None:
            assert c.ratios == (), f"{model}: a keep grid must not report ratios"
            assert {len(v) for v in per_layer.values()} == {c.keep_points}
        else:
            assert {float(r["ratio"]) for r in rows} == set(c.ratios)


def test_a_value_the_cell_lacks_is_none_not_a_default(monkeypatch):
    """THE POINT OF THE WHOLE MODULE. Absent must read absent.

    Supplying a plausible default would put a second home under a frozen
    protocol constant, and two homes drift toward whichever number looks
    better. No committed cell lacks a selector any more, so the absence is
    constructed rather than found.
    """
    from thesis import workflow
    from thesis import results_layout

    # Inside the repository, because the Config records its cell RELATIVE to
    # the root and a path outside it has no such form.
    cell = ROOT / "outputs" / "_test_absent_cell.json"
    cell.parent.mkdir(exist_ok=True)
    cell.write_text(json.dumps({"model": "simplecnn", "l2": 0.001}))
    monkeypatch.setattr(results_layout, "cell_path", lambda _m: cell)
    try:
        c = workflow.load_config("simplecnn")
    finally:
        cell.unlink(missing_ok=True)
    assert c.selection is None and c.scores_sha256 is None and c.keep_points is None


def test_config_is_frozen():
    """A protocol constant that can be reassigned after loading is not frozen."""
    from thesis.workflow import load_config

    c = load_config("resnet20")
    with pytest.raises(Exception):
        c.l2 = 0.5


@pytest.mark.parametrize("model", ["simplecnn", "resnet20",
                                   "yolo_nas_pose_n", "rfdetr_large"])
def test_every_model_loads_and_reports_its_stages(model):
    from thesis.workflow import STAGES, load_config, stages

    c = load_config(model)
    assert c.model == model and c.display and c.measure
    st = stages(model)
    assert set(st) == set(STAGES)
    # the committed tree has all five for every network
    assert all(st[s]["present"] for s in STAGES), st


def test_stages_reads_and_never_writes(tmp_path):
    """A status command that mutates the evidence tree is not a status command."""
    from thesis.workflow import stages

    before = sorted(p.name for p in (ROOT / "results_final" / "resnet20").iterdir())
    stages("resnet20")
    after = sorted(p.name for p in (ROOT / "results_final" / "resnet20").iterdir())
    assert before == after


# ---------------------------------------------------------------------------
# pipeline: delegates, and refuses where the repos differ
# ---------------------------------------------------------------------------

class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.c = nn.Conv2d(8, 5, 3, padding=1)

    def forward(self, x):
        return self.c(self.bn(self.p(x)))


SIZE = (1, 3, 16, 16)
PLAN = [{"conv_name": "p", "post_bn_name": "bn", "keep_count": 4,
         "next_layer_names": [{"name": "c", "offset": 0, "length": 8}]}]


def test_cost_reports_buffers_beside_parameters():
    """BatchNorm running statistics are in the checkpoint and surgery resizes
    them; a parameter count alone understates the file."""
    from suture.engine.pipeline import cost

    c = cost(_Net().eval(), SIZE)
    assert c["buffers"] > 0
    assert c["params"] != c["buffers"]
    assert 0 < c["conv_macs"] <= c["macs_full"]
    assert "macs_aten" not in c, "the authority is opt-in; a sweep must not pay for it"


def test_prune_refuses_the_greedy_selection():
    """It chooses filters from calibration Grams a zero-shot cut never captures."""
    from suture.engine.pipeline import prune

    with pytest.raises(ValueError, match="obc_greedy"):
        prune(_Net().eval(), PLAN, selection="obc_greedy")


def test_compensate_refuses_varcorr_as_a_flag():
    """Variance correction is an ARM here, reached through
    `decomposition.repair_plan_sequential(arm='full_var')`, which captures the
    unrestricted moments that arm needs. Accepting it as a flag would report
    one arm's number under another arm's name."""
    from suture.engine.pipeline import compensate

    calib = [torch.randn(2, 3, 16, 16) for _ in range(2)]
    with pytest.raises(NotImplementedError, match="arm"):
        compensate(_Net().eval(), PLAN, calib, selection="l2", varcorr=True,
                   ridge_form="absolute")


def test_prune_and_compensate_both_shrink_the_model():
    from suture.engine.pipeline import compensate, cost, prune

    dense = cost(_Net().eval(), SIZE)
    _, pruned = prune(_Net().eval(), PLAN, selection="l2", input_size=SIZE)
    assert pruned["params"] < dense["params"]
    assert pruned["buffers"] < dense["buffers"], "the BatchNorm was resized too"

    calib = [torch.randn(2, 3, 16, 16) for _ in range(4)]
    _, reports, after = compensate(_Net().eval(), PLAN, calib, selection="l2",
                                   l2=1e-4, input_size=SIZE, ridge_form="absolute")
    assert len(reports) == 1
    assert after["params"] == pruned["params"]


# ---------------------------------------------------------------------------
# the CLI
# ---------------------------------------------------------------------------

def test_cli_entry_module_is_inert_on_import():
    """REGRESSION. `cli/__main__.py` without its `if __name__` guard ran `main()`
    during a package walk: argparse found no arguments and the interpreter
    exited, so the checkpoint's module-import stage produced NO OUTPUT and read
    as silence rather than failure."""
    import importlib

    mod = importlib.import_module("thesis.cli.__main__")
    assert hasattr(mod, "main")


def _run(*args):
    return subprocess.run([sys.executable, "-m", "thesis.cli", *args],
                          capture_output=True, text=True, cwd=ROOT.parent)


def test_cli_models_lists_every_registered_network():
    r = _run("models")
    assert r.returncode == 0, r.stderr[-500:]
    for m in ("simplecnn", "resnet20", "yolo_nas_pose_n", "rfdetr_large"):
        assert m in r.stderr


def test_cli_status_emits_json_on_stdout():
    """Human output goes to stderr because `super_gradients` swallows stdout;
    only the record goes to stdout, so a pipe stays parseable."""
    r = _run("status", "--model", "resnet20", "--json")
    assert r.returncode == 0, r.stderr[-500:]
    doc = json.loads(r.stdout)
    assert doc["manifest"]["present"] is True


def test_cli_rejects_an_unknown_model():
    r = _run("status", "--model", "not_a_model")
    assert r.returncode != 0
    assert "invalid choice" in (r.stderr + r.stdout)


# ---------------------------------------------------------------------------
# reproduction: the code still PRODUCES the committed evidence
# ---------------------------------------------------------------------------

@pytest.mark.needs("resnet20")
def test_a_committed_plan_rebuilds_identically():
    """`results_final/` being byte-identical proves the evidence was not
    EDITED. It does not prove the code still PRODUCES it. Those are different
    claims and only the second matters if anyone re-runs anything.

    One plan here, because each rebuild is a subprocess; the full sweep is
    `scripts/verify_reproduction.py --all-plans`, which reproduces every plan
    but the hand-chosen single-layer demonstration, which is not an allocation.

    ALLOCATION only. No accuracy is re-measured; every AP in the ledger
    still rests on its GPU run.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "verify_reproduction", ROOT / "scripts" / "verify_reproduction.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    plan = ROOT / "results_final" / "resnet20" / "plans" / "plan_tau0.5.json"
    assert plan.is_file()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ok, note = mod._rebuild("resnet20", plan, Path(tmp) / "out.json")
    assert ok, f"the allocation no longer reproduces: {note}"
