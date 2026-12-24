"""
===============================================================================
File:               single_layer_macs.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The multiply-accumulates each single-layer cut removes, for every
                    producer and keep count of the sensitivity table, counted by
                    `flops.aten_macs`. This is the cost column of `build_plan.py --objective
                    macs`. The sensitivity table's own count comes from module hooks, which
                    miss the attention products.

                    Each cut is the one the sensitivity run made. A count depends on shapes
                    alone, so one checkpoint stands for all. The counter keeps its autograd
                    graph, so RF-DETR-Large counts one cut per process. Resumable.

                    Writes `<inputs_dir>/single_layer_macs_<model>.csv`.

Usage (from thesis/):
    python scripts/single_layer_macs.py --model resnet20
===============================================================================
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import cell_path, inputs_dir, spec, wiring_path  # noqa: E402

COLUMNS = ["layer", "c_out", "keep", "ratio", "macs_dense", "macs_cut", "macs_removed"]
#: Cuts counted per child process: memory grows with each count (see the header).
CHUNK = {"rfdetr_large": 1}
DEFAULT_CHUNK = 64


def out_path(key: str) -> Path:
    return inputs_dir(key) / f"single_layer_macs_{spec(key)['model']}.csv"


def _sensitivity_csv(key: str) -> Path:
    return inputs_dir(key) / f"sensitivity_{spec(key)['model']}.csv"


def options(key: str) -> list[dict]:
    """Every distinct (layer, keep) the sensitivity table measured, in table order."""
    seen, out = set(), []
    with _sensitivity_csv(key).open(newline="") as fh:
        for r in csv.DictReader(fh):
            k = (r["layer"], int(r["keep"]))
            if k not in seen:
                seen.add(k)
                out.append({"layer": r["layer"], "c_out": int(r["c_out"]),
                            "keep": int(r["keep"]), "ratio": float(r["ratio"])})
    return out


def _done(path: Path) -> set[tuple[str, int]]:
    if not path.is_file():
        return set()
    with path.open(newline="") as fh:
        return {(r["layer"], int(r["keep"])) for r in csv.DictReader(fh)}


def _panel(key: str):
    """The selector panel the sensitivity table was measured with, found by digest."""
    sp = importlib.util.spec_from_file_location("_fill", ROOT / "scripts" / "fill_variant_matrix.py")
    fv = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(fv)
    stamp = json.loads(cell_path(key).read_text())
    return fv._find_panel(stamp["scores_sha256"]), stamp["metric"]


def worker(key: str, todo: list[dict], device: str) -> list[dict]:
    """Count the dense network once, then each cut on a fresh copy of it."""
    from suture.adapters import registry as R
    from suture.algo.pruning import apply_plan_surgery
    from suture.engine.selection import apply_panel, load_panel, panel_for_seed
    from suture.utils.flops import aten_macs

    rspec = R.get(spec(key)["model"])
    seed = 0 if key == "resnet20" else None
    dense = rspec.build(seed=seed, device=device).eval()
    size = tuple(rspec.input_size)
    macs_dense = int(aten_macs(dense, size, device)["total"])
    wiring = {it["conv_name"]: it for it in json.loads(wiring_path(key).read_text())["admitted"]}
    panel_path, metric = _panel(key)
    panel = panel_for_seed(load_panel(panel_path), seed)
    rows = []
    for o in todo:
        plan = apply_panel([dict(wiring[o["layer"]], ratio=o["ratio"], keep_count=o["keep"])],
                           panel, metric)
        model = copy.deepcopy(dense)
        apply_plan_surgery(model, plan, device=device)
        cut = int(aten_macs(model.eval(), size, device)["total"])
        rows.append({**o, "macs_dense": macs_dense, "macs_cut": cut,
                     "macs_removed": macs_dense - cut})
        del model
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--worker", nargs=2, type=int, metavar=("START", "STOP"),
                    help=argparse.SUPPRESS)
    args = ap.parse_args()
    key = args.model
    out = out_path(key)
    todo_all = options(key)

    if args.worker:
        start, stop = args.worker
        rows = worker(key, todo_all[start:stop], args.device)
        new = not out.is_file()
        with out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerows(rows)
        return 0

    done = _done(out)
    pending = [i for i, o in enumerate(todo_all) if (o["layer"], o["keep"]) not in done]
    chunk = CHUNK.get(key, DEFAULT_CHUNK)
    print(f"=== {spec(key)['display']}: {len(todo_all)} cut(s), {len(pending)} to count, "
          f"{chunk} per process", flush=True)
    # Contiguous runs of pending indices, each split into chunks.
    runs, i = [], 0
    while i < len(pending):
        j = i
        while j + 1 < len(pending) and pending[j + 1] == pending[j] + 1 and j + 1 - i < chunk:
            j += 1
        runs.append((pending[i], pending[j] + 1))
        i = j + 1
    for start, stop in runs:
        p = subprocess.run([sys.executable, __file__, "--model", key, "--device", args.device,
                            "--worker", str(start), str(stop)], capture_output=True, text=True)
        if p.returncode != 0:
            print((p.stdout + p.stderr)[-2000:], flush=True)
            raise SystemExit(f"  ! the worker for cuts {start}-{stop} failed")
        print(f"  counted cuts {start}-{stop - 1}", flush=True)
    # Rewrite in table order, so the committed file has one byte form.
    with out.open(newline="") as fh:
        got = {(r["layer"], int(r["keep"])): r for r in csv.DictReader(fh)}
    missing = [o for o in todo_all if (o["layer"], o["keep"]) not in got]
    if missing:
        raise SystemExit(f"  ! {len(missing)} cut(s) missing after the run")
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(got[(o["layer"], o["keep"])] for o in todo_all)
    print(f"  wrote {out.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
