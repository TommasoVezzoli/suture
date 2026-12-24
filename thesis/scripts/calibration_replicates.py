r"""
===============================================================================
File:               calibration_replicates.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Run every allocated cell again on other calibration images. Everything
                    but the draw is the cell's own, read from its stamp by
                    `fill_variant_matrix.command`. The replicate draws are disjoint from the
                    protocol's, from the planning split and from each other.

                    Draw 1 runs all five variants: the unrepaired one must reproduce the
                    cell exactly, which `calibration_draws.py` checks. Further draws run the
                    four repaired variants. A relaunch measures only what is absent. Run
                    each cell on the device it was measured on (the detectors on cuda, the
                    CIFAR networks on cpu).

Usage (from thesis/):
    python scripts/calibration_replicates.py --model rfdetr_large --draws 1 2 --device cuda
    python scripts/calibration_replicates.py --model rfdetr_large --draws 1 2 --device cuda \
        --objective macs
    python scripts/calibration_replicates.py --model simplecnn --draws 1 --device cpu --dry-run
===============================================================================
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import (  # noqa: E402
    OBJECTIVES, VARIANTS, calibration_draw_dir, manifest_path, objective_of_cell, spec,
)

LOGS = ROOT / "logs" / "calibration_replicates"
REPAIRED = [v for v in VARIANTS if v != "none"]


def _fill_module():
    """`fill_variant_matrix` owns the cell-to-command builder; do not reimplement it."""
    sp = importlib.util.spec_from_file_location(
        "_fill", ROOT / "scripts" / "fill_variant_matrix.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def jobs(key: str, objective: str = "params") -> list[dict]:
    """One job per committed allocated cell of one objective, in order of compression."""
    man = json.loads(manifest_path(key).read_text())
    group = "allocated" if objective == "params" else f"allocated_{objective}"
    out = []
    for cell in man["measurements"][group]:
        pts = cell.get("points", [])
        if not pts:
            continue
        seeds = sorted({p["seed"] for p in pts if p["seed"] is not None}, key=int)
        out.append({"cell": ROOT / cell["cell"], "stamp": cell.get("stamp", {}),
                    "param_red_pct": pts[0]["param_red_pct"], "seeds": seeds})
    return sorted(out, key=lambda j: j["param_red_pct"])


def command(fv, key: str, job: dict, draw: int, device: str) -> list[str]:
    """The committed cell's own command, with only the draw, the arms and the
    directory changed."""
    arms = list(VARIANTS) if draw == 1 else REPAIRED
    cmd = fv.command(key, {**job, "missing": arms}, device)
    i = cmd.index("--out-dir")
    cmd[i + 1] = str(calibration_draw_dir(key, draw, job["cell"].name,
                                          objective_of_cell(job["cell"])))
    return cmd + ["--calib-draw", str(draw)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--draws", type=int, nargs="+", required=True)
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--objective", default="params", choices=OBJECTIVES)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if min(args.draws) < 1:
        raise SystemExit("  ! replicate draws are numbered from 1; 0 is the protocol's")

    fv = _fill_module()
    js = jobs(args.model, args.objective)
    print(f"=== {spec(args.model)['display']}, {args.objective} objective: "
          f"{len(js)} cell(s) x draws {args.draws}")
    failures = 0
    for draw in args.draws:
        for j in js:
            cmd = command(fv, args.model, j, draw, args.device)
            if args.dry_run:
                print("  " + " ".join(cmd[1:]).replace(str(ROOT) + "/", ""))
                continue
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True)
            obj = "" if args.objective == "params" else f".{args.objective}"
            log = LOGS / f"{args.model}{obj}.draw{draw}.{j['cell'].name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("$ " + " ".join(cmd) + "\n\n" + p.stdout + p.stderr)
            ok = p.returncode == 0
            failures += 0 if ok else 1
            print(f"  {'ok  ' if ok else 'FAIL'} draw {draw} {j['cell'].name:<14} "
                  f"({time.time() - t0:.0f} s)  -> {log.relative_to(ROOT)}", flush=True)
            if not ok:
                print("       " + (p.stdout + p.stderr).strip().splitlines()[-1][:160])
    print(f"  {failures} cell(s) FAILED" if failures else "  done")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
