"""
===============================================================================
File:               results_layout.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The one place that knows where a result lives: one
                    directory per model under `results_final/`, one per
                    cross-model measurement, and one function per kind of
                    artefact. A reader never builds a `results_final/` path by
                    string concatenation; a path that cannot be expressed here
                    means the layout is wrong, not the caller.

                    A model's locked inputs are never copied. SimpleCNN's live
                    in `results_final/simplecnn/sensitivity/`, the other three
                    networks' in `pipeline/`, and `inputs_dir` resolves both.
                    `build_plan.py` finds `cell.json` and
                    `prunable_<model>.json` by name beside the sensitivity CSV,
                    so a second copy would be a second thing that can drift.
===============================================================================
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from suture.utils.jsonio import plan_digest, sha256  # noqa: F401 — read from here

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "results_final"
PIPELINE = ROOT / "pipeline"

# --- the four models -------------------------------------------------------
# `key`      the canonical directory name under results_final/ and the name a
#            script takes on the command line.
# `model`    the registry name, which is also the `ladder_<model>.csv` stem.
# `display`  what the thesis body prints. Never a repository name.
# `pipeline` the locked-input directory under pipeline/, or None where the inputs
#            live in results_final/ (`sensitivity_in_results`).
# `legacy`   a directory alias that `key_of` also accepts.
MODELS: dict[str, dict] = {
    "simplecnn": {
        "model": "simplecnn",
        "display": "SimpleCNN",
        "measure": "top-1 accuracy",
        "task": "CIFAR-10 classification",
        # No `pipeline/` directory: SimpleCNN's inputs live in results_final/,
        # and `inputs_dir` resolves them.
        "pipeline": None,
        "legacy": "rung1_simplecnn",
        "seeds": [None],
        "sensitivity_in_results": True,
    },
    "resnet20": {
        "model": "resnet20",
        "display": "ResNet-20",
        "measure": "top-1 accuracy",
        "task": "CIFAR-10 classification",
        "pipeline": "rung2_resnet20",
        "legacy": "rung2_resnet20",
        "seeds": [0],
        "sensitivity_in_results": False,
    },
    "yolo_nas_pose_n": {
        "model": "yolo_nas_pose_n",
        "display": "YOLO-NAS-Pose-N",
        "measure": "OKS average precision",
        "task": "COCO human pose",
        "pipeline": "rung3_yolo_nas_pose",
        "legacy": "rung3_yolo_nas_pose",
        "seeds": [None],
        "sensitivity_in_results": False,
    },
    "rfdetr_large": {
        "model": "rfdetr_large",
        "display": "RF-DETR-Large",
        "measure": "box average precision",
        "task": "COCO detection",
        "pipeline": "rung4_rfdetr_large",
        "legacy": "rung4_rfdetr_large",
        "seeds": [None],
        "sensitivity_in_results": False,
    },
}

ORDER = ["simplecnn", "resnet20", "yolo_nas_pose_n", "rfdetr_large"]
DETECTORS = ["yolo_nas_pose_n", "rfdetr_large"]
CLASSIFIERS = ["simplecnn", "resnet20"]

# The measure's floor. A destroyed classifier scores chance, not zero; a
# destroyed detector's average precision does approach zero.
FLOOR = {"simplecnn": 0.10, "resnet20": 0.10,
         "yolo_nas_pose_n": 0.0, "rfdetr_large": 0.0}

# Every repair variant, in the order the ledger reports them.
VARIANTS = ["none", "mean_shift", "mean_var", "full", "full_var"]

def key_of(name: str) -> str:
    """Resolve a model key from a canonical key, a registry name, a `legacy` alias or
    a display name. Raises `KeyError` for anything else."""
    if name in MODELS:
        return name
    for k, m in MODELS.items():
        if name in (m["model"], m["legacy"], m["display"]):
            return k
    raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")


def spec(name: str) -> dict:
    """The `MODELS` row for any name `key_of` accepts."""
    return MODELS[key_of(name)]


# --- per-model directories -------------------------------------------------

def model_dir(name: str) -> Path:
    return FINAL / key_of(name)


def sensitivity_dir(name: str, arm: str | None = None) -> Path:
    """The single-layer sensitivity measurement's directory.

    `arm=None` is the primary table, the one the allocation reads. A named arm is
    a re-measurement of the same grid under one repair variant, used by the
    mechanism analysis.
    """
    d = model_dir(name) / "sensitivity"
    return d if arm is None else d / arm


#: The allocation objectives: what the knapsack maximises at a damage budget.
#: Parameters removed is the protocol's; multiply-accumulates removed is the
#: second objective, whose plans and cells live beside the first under `_macs`.
OBJECTIVES = ("params", "macs")


def _objective_suffix(objective: str) -> str:
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown allocation objective {objective!r}; known: {OBJECTIVES}")
    return "" if objective == "params" else f"_{objective}"


def plans_dir(name: str, objective: str = "params") -> Path:
    return model_dir(name) / f"plans{_objective_suffix(objective)}"


def allocated_dir(name: str, budget: str | float | None = None,
                  objective: str = "params") -> Path:
    d = model_dir(name) / f"allocated{_objective_suffix(objective)}"
    return d if budget is None else d / f"budget_{budget}"


def calibration_draw_dir(name: str, draw: int, cell: str | None = None,
                         objective: str = "params") -> Path:
    """A replicate calibration draw's cells (`splits.calibration_order`, draw >= 1).

    One directory per committed allocated cell, under the same name, so a replicate
    and the cell it replicates pair by name. A replicate prices the choice of draw
    and never stands in for the protocol cell. Each objective has its own tree, as
    its cells do: the two objectives reuse budget names.
    """
    if int(draw) < 1:
        raise ValueError(f"draw {draw!r}: the protocol draw (0) lives in allocated/")
    d = model_dir(name) / f"calibration_draws{_objective_suffix(objective)}" / f"draw_{int(draw)}"
    return d if cell is None else d / cell


def is_calibration_draw_dir(path: os.PathLike | str) -> bool:
    """Whether `path` lies inside some model's replicate-draw tree."""
    p = Path(path).resolve()
    trees = {f"calibration_draws{_objective_suffix(o)}" for o in OBJECTIVES}
    return any(parent.name in trees and parent.parent.parent == FINAL
               for parent in p.parents)


def diagnostics_dir(name: str) -> Path:
    return model_dir(name) / "diagnostics"


def latency_path(name: str) -> Path:
    """The latency readout (`scripts/latency.py`): a diagnostics file, so the
    manifest digests it; it evaluates nothing."""
    return diagnostics_dir(name) / "latency.json"


def gpu_speedup_path(name: str) -> Path:
    """The paired GPU timing (`scripts/gpu_speedup.py`): each network against
    the dense one in the same process; a diagnostics file, it evaluates nothing."""
    return diagnostics_dir(name) / "gpu_speedup.json"


def manifest_path(name: str) -> Path:
    return model_dir(name) / "manifest.json"


def ladder_csv_name(name: str) -> str:
    return f"ladder_{spec(name)['model']}.csv"


# --- cross-model -----------------------------------------------------------

CROSS = FINAL / "cross_model"


def cross_dir(topic: str) -> Path:
    """One of the cross-model measurement directories.

    Named topics, never a free-form string, so a typo creates no new folder.
    """
    known = {"conditional_predictability", "derived_tables"}
    if topic not in known:
        raise KeyError(f"unknown cross-model topic {topic!r}; known: {sorted(known)}")
    return CROSS / topic


# --- locked inputs, which stay where they are ------------------------------

def inputs_dir(name: str) -> Path:
    """Where a model's live locked inputs are: the sensitivity table and its
    `cell.json`, the wiring, the selector panel and the planning-split dense point.

    Every reader of those inputs goes through here, never through a path built on
    `pipeline/`. SimpleCNN's inputs are under `results_final/` and the other three
    networks' under `pipeline/`, so a hard-coded `pipeline/` path would read the
    wrong table, selector or wiring for SimpleCNN without failing.
    """
    sp = spec(name)
    return sensitivity_dir(name) if sp["sensitivity_in_results"] else PIPELINE / sp["pipeline"]


def cell_path(name: str) -> Path:
    """The `cell.json` that stamps the live sensitivity table with its selector,
    panel digest, grid and split: the one place a model's protocol is recorded."""
    return inputs_dir(name) / "cell.json"


def wiring_path(name: str) -> Path:
    """The live `prunable_<model>.json`: the admitted producers and their consumers."""
    return inputs_dir(name) / f"prunable_{key_of(name)}.json"


# --- which plan an allocated cell ran ---------------------------------------

def objective_of_cell(cell: os.PathLike | str) -> str:
    """The allocation objective an allocated cell belongs to, read off its directory."""
    parent = Path(cell).parent.name
    for objective in OBJECTIVES:
        if parent == f"allocated{_objective_suffix(objective)}":
            return objective
    return "params"


def plan_of_cell(name: str, cell: os.PathLike | str, param_red_pct: float) -> Path:
    """The committed plan an allocated cell ran, matched two ways.

    The directory is `budget_<b>`, so the plan's allocator budget must be `b`,
    and the plan's realised compression must be the compression the cell measured
    on its repaired variants. Matching on both guards against pairing one plan's
    compression with another plan's accuracies, which a plan filename rebuilt
    from the damage target can do without anything failing.

    Raises:
        ValueError: no committed plan matches both, or two different plans do.
    """
    cell = Path(cell)
    budget = float(cell.name.split("_", 1)[1])
    hits = []
    for p in sorted(plans_dir(name, objective_of_cell(cell)).glob("plan_tau*.json")):
        d = json.loads(p.read_text())
        op, cost = d.get("operating_point") or {}, d.get("cost") or {}
        if (abs(float(op.get("penalty_budget_pp", -1)) - budget) < 1e-9
                and abs(float(cost.get("param_red_pct", -1)) - param_red_pct) < 5e-4):
            hits.append(p)
    if not hits:
        raise ValueError(
            f"{cell}: no committed plan has budget {budget} AND realised "
            f"compression {param_red_pct}. Refusing to guess which plan it ran.")
    # Several targets often select one plan; they are the same file's siblings
    # only if their cuts agree, which is what this checks.
    if len({plan_digest(json.loads(p.read_text())["plan"]) for p in hits}) != 1:
        raise ValueError(f"{cell}: {len(hits)} DIFFERENT plans match: {hits}")
    return hits[0]


# --- resolving a recorded path that the layout has since moved -------------
#
# A cell records the plan file it ran as a path, and that record is never
# rewritten, so a reader that follows it has to be told where the file is now.
# `results_final/_migration/mapping.json` is the committed record of the move
# and the only thing allowed to answer. Only paths it lists are resolved: any
# other path comes back unchanged, and the caller still handles a missing file.

_MIGRATION = FINAL / "_migration" / "mapping.json"
_LEGACY_MAP: dict[str, str] | None = None


def resolve_legacy(path: os.PathLike | str) -> Path:
    """Map a recorded `results_final/...` path to where the file is now.

    An existing file is returned as is; otherwise the path is looked up in the
    migration mapping, loaded once, and returned unchanged if it is not listed.
    """
    global _LEGACY_MAP
    p = Path(path)
    if p.is_file():
        return p
    if _LEGACY_MAP is None:
        _LEGACY_MAP = {}
        if _MIGRATION.is_file():
            import json as _json
            for row in _json.loads(_MIGRATION.read_text())["rows"]:
                _LEGACY_MAP[row["src"]] = row["dst"]
    try:
        rel = p.resolve().relative_to(FINAL) if p.is_absolute() \
            else Path(*p.parts[1:]) if p.parts and p.parts[0] == "results_final" else None
    except ValueError:
        rel = None
    if rel is None:
        return p
    moved = _LEGACY_MAP.get(str(rel))
    return FINAL / moved if moved else p
