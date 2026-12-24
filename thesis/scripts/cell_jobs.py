"""
===============================================================================
File:               cell_jobs.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Helpers for the scripts that run committed cells again with something
                    added around the evaluation: the networks of a model with the settings
                    that rebuild them, the job for each and the score it must reproduce.

                    Nothing runs here. `latency.networks` checks each plan against its
                    cell, and the job is the one `run_cell_in_fresh_process` builds,
                    captured instead of run. A script's own worker must be defined in its
                    `__main__`, or the spawned process cannot unpickle it.
===============================================================================
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import ladder_csv_name  # noqa: E402


def script(name: str):
    """Another script of `scripts/`, loaded as a module."""
    sp = importlib.util.spec_from_file_location(f"_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def networks(key: str) -> list[dict]:
    """Dense, then every allocated cell of both objectives, each with its plan
    and settings (`latency.networks`, without its trailing dense repeat)."""
    nets = script("latency").networks(key, script("fill_variant_matrix"))
    return [n for n in nets if n["name"] != "dense_repeat"]


def cell_kwargs(net: dict, device: str) -> dict:
    """The `run_cell_in_fresh_process` arguments that rebuild `net`'s cell; the
    dense network takes the first allocated cell's, which a dense cell ignores."""
    s = net["settings"]
    kw = dict(seed=net["seed"], device=device, metric=s.get("metric", "l2"),
              ridge_form=s.get("ridge_form", "relative"))
    if net["cell"] is None:
        return kw
    stamp = json.loads((ROOT / net["cell"] / "cell.json").read_text())
    return dict(kw, plan=net["plan"], l2=s["l2"], varcorr_sigma=s["varcorr_sigma"],
                target=s["target"], calib_seed=s["calib_seed"],
                calib_batches=s["calib_batches"], calib_batch=s["calib_batch"],
                decompose=stamp["decompose"])


def capture_job(key: str, **kw) -> tuple[dict, float]:
    """The job `run_cell_in_fresh_process` builds for these arguments, and its
    timeout, captured instead of run."""
    from suture.adapters import registry
    from suture.utils import isolated_runner
    got = {}
    real = isolated_runner._run_in_fresh_process
    isolated_runner._run_in_fresh_process = (
        lambda target, args, timeout, label: got.update(job=args[0], timeout=timeout))
    try:
        registry.run_cell_in_fresh_process(key, **kw)
    finally:
        isolated_runner._run_in_fresh_process = real
    return got["job"], got["timeout"]


def committed(key: str, net: dict, arm: str) -> tuple[float, int | None]:
    """The committed score of `arm` at `net` (the dense reference for the dense
    network) and the committed parameter count (None for dense)."""
    cell = ROOT / (net["cell"] or networks(key)[1]["cell"])
    rows = list(csv.DictReader((cell / ladder_csv_name(key)).open()))
    seed = None if net["seed"] is None else str(net["seed"])
    rows = [r for r in rows if (r["seed"] or None) == seed]
    if net["cell"] is None:
        vals = {float(r["baseline"]) for r in rows}
        if len(vals) != 1:
            raise SystemExit(f"  ! {cell}: {sorted(vals)} as the dense reference")
        return vals.pop(), None
    row = next(r for r in rows if r["arm"] == arm)
    return float(row["metric"]), int(row["params"])


def tag(net: dict) -> str:
    """A file-name-safe name for one network: `dense`, `params_budget_5.0`, ..."""
    return net["name"].replace("/", "_")
