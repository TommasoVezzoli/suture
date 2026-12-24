"""
===============================================================================
File:               workflow.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        One model's frozen protocol constants, and which of its
                    pipeline stages exist on disk.

                    `Config` is only ever loaded, never written. Every value
                    comes from a committed artefact: the protocol constants
                    from the model's `cell.json` (located by
                    `results_layout.cell_path`) and the identity from
                    `results_layout.spec`. No protocol value may change
                    in response to an accuracy result
                    (`docs/PROTOCOL.md`), and that is enforceable only
                    while each value has exactly one home, so nothing here
                    supplies a default for a protocol value: a field the cell
                    does not carry is `None`, and a caller that needs it must
                    say so.

                    `stages` reports what exists on disk for a model. It reads;
                    it never runs or writes anything.
===============================================================================
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent

__all__ = ["Config", "load_config", "stages", "STAGES"]

#: The pipeline's stages, in order; `stages()` reports which exist for a model.
STAGES: tuple[str, ...] = ("wiring", "sensitivity", "plans", "allocated", "manifest")


@dataclass(frozen=True)
class Config:
    """One model's identity and its frozen protocol constants.

    Every field is read from a committed artefact. `None` means the model's cell
    does not carry that value, not that a default applies.
    """

    model: str
    display: str
    measure: str
    task: str
    inputs_dir: str
    #: Protocol constants, read from the model's `cell.json`.
    l2: float | None = None
    ridge_form: str | None = None
    selection: str | None = None          # the cell spells this `metric`
    scores_sha256: str | None = None
    keep_points: int | None = None
    calib_seed: int | None = None
    calib_batches: int | None = None
    calib_batch: int | None = None
    split: str | None = None
    seeds: tuple = ()
    ratios: tuple = ()
    source: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return (f"{self.display} [{self.model}] measure={self.measure} "
                f"selection={self.selection} l2={self.l2} ridge_form={self.ridge_form}")


def load_config(model: str) -> Config:
    """Assemble a `Config` from what is already committed for `model`.

    The cell stores the selector under the key `metric`, a word this repository
    also uses for the task metric. The engine calls the concept `selection`, so
    the translation happens here, once, at the boundary.
    """
    from suture.engine.compensation import LEGACY_RIDGE_FORM
    from thesis.results_layout import cell_path as _cell_path, inputs_dir, spec

    sp = spec(model)
    cell_path = _cell_path(model)
    cell = json.loads(cell_path.read_text()) if cell_path.is_file() else {}
    return Config(
        model=model,
        display=sp["display"],
        measure=sp["measure"],
        task=sp["task"],
        inputs_dir=str(inputs_dir(model).relative_to(ROOT)),
        l2=cell.get("l2"),
        # A cell that does not record its ridge form ran under the absolute one.
        ridge_form=cell.get("ridge_form", LEGACY_RIDGE_FORM) if cell else None,
        selection=cell.get("metric"),
        scores_sha256=cell.get("scores_sha256"),
        keep_points=cell.get("keep_points"),
        calib_seed=cell.get("calib_seed"),
        calib_batches=cell.get("calib_batches"),
        calib_batch=cell.get("calib_batch"),
        split=cell.get("split"),
        seeds=tuple(sp.get("seeds") or ()),
        # `keep_points` replaces the shared ratio grid. Some cells also stamp the
        # default `ratios` beside `keep_points` although their table is on the
        # keep grid, so `ratios` is dropped whenever `keep_points` is set.
        ratios=() if cell.get("keep_points") is not None else tuple(cell.get("ratios") or ()),
        source={"cell": str(cell_path.relative_to(ROOT)) if cell_path.is_file()
                else None,
                "layout": "suture/utils/results_layout.py"},
    )


def stages(model: str) -> dict:
    """What exists on disk for `model`, stage by stage.

    Read-only: this reports the state of the committed tree and does not decide
    what to run next. A stage is "present" when its artefact exists, which does
    not mean the artefact is current.

    Returns:
        ``{stage: {'present': bool, ...}}`` for every name in `STAGES`. Each entry
        also carries ``path`` (repository-relative, or None) where the stage has
        one location, ``n`` for ``plans`` and ``allocated``, and ``cells``, the
        allocated cell directory names, for ``allocated``.
    """
    from thesis.results_layout import (
        allocated_dir, inputs_dir, manifest_path, plans_dir,
    )

    pipe = inputs_dir(model)
    plans = plans_dir(model)
    alloc = allocated_dir(model, "").parent if True else None
    out: dict[str, dict] = {}

    wiring = list(pipe.glob("prunable_*.json"))
    out["wiring"] = {"present": bool(wiring),
                     "path": str(wiring[0].relative_to(ROOT)) if wiring else None}
    sens = list(pipe.glob("sensitivity_*.csv"))
    out["sensitivity"] = {"present": bool(sens),
                          "path": str(sens[0].relative_to(ROOT)) if sens else None}
    p = sorted(plans.glob("plan_*.json")) if plans.is_dir() else []
    out["plans"] = {"present": bool(p), "n": len(p),
                    "path": str(plans.relative_to(ROOT)) if plans.is_dir() else None}
    cells = sorted(c for c in alloc.iterdir() if c.is_dir()) if alloc.is_dir() else []
    out["allocated"] = {"present": bool(cells), "n": len(cells),
                        "cells": [c.name for c in cells]}
    mp = manifest_path(model)
    out["manifest"] = {"present": mp.is_file(),
                       "path": str(mp.relative_to(ROOT)) if mp.is_file() else None}
    return out
