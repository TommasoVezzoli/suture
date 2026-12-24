"""
===============================================================================
File:               variant_plans.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Plans built for the variants other than the solve, so that the variants
                    can be compared on plans that were not tuned for it. Written under
                    `outputs/variant_plans/`.

                    The plans are allocated from the single-layer tables measured without the
                    solve (no repair, and the mean shift), each operating point is chosen
                    under the table's own variant, and every plan is evaluated under that
                    variant and under the solve. The rest is steps 4 and 5 of
                    `remeasure.sh`. ResNet-20 and the two detectors have both tables.

                    A relaunch resumes. Do not change the code while it runs.

Usage (from thesis/):
    python scripts/variant_plans.py --model yolo_nas_pose_n rfdetr_large --device cuda
    python scripts/variant_plans.py --model resnet20 --device cpu --dry-run
===============================================================================
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import inputs_dir, model_dir  # noqa: E402

OUT = ROOT / "outputs" / "variant_plans"
LOGS = ROOT / "logs" / "variant_plans"
SUMMARY = ROOT / "logs" / "variant_plans.log"

# `remeasure.sh`'s settings, which the committed plans and cells ran under.
SEL = ["--ridge-form", "relative", "--metric", "obc_greedy"]
GRID = "0.02 0.05 0.1 0.15 0.2 0.3 0.5 0.75 1 1.5 2 3 5 7.5 10 15".split()
TAUS = "0.25 0.5 1 1.5 2 3 4 5 7.5 10 15 20".split()
SETUP = {  # panel file, seeds, accuracy targets
    "resnet20": ("filter_scores_resnet20.json", ["0"], TAUS),
    "yolo_nas_pose_n": ("filter_scores_yolo.json", [], TAUS),
    "rfdetr_large": ("filter_scores_rfdetr_large.json", [],
                     "1 1.5 2 3 4 5 7.5 10 15 20".split()),
}
TABLES = ("none", "mean_shift")      # the variant each table was measured under


def _step(label: str, log: str, cmd: list, dry: bool) -> bool:
    """Run one command, keep its whole output, record one summary line."""
    shown = " ".join(str(c) for c in cmd[1:]).replace(str(ROOT) + "/", "")
    if dry:
        print("  " + shown)
        return True
    LOGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    path = LOGS / f"{log}.log"
    with path.open("a") as fh:
        fh.write(f"### {time.strftime('%F %T')} {shown}\n{p.stdout}{p.stderr}\n")
    line = (f"{time.strftime('%F %T')}  {label:<40} "
            f"{'ok' if p.returncode == 0 else f'FAILED ({p.returncode})'}  "
            f"{(time.time() - t0) / 60:.0f} min  -> {path.relative_to(ROOT)}")
    print(line, flush=True)
    with SUMMARY.open("a") as fh:
        fh.write(line + "\n")
    return p.returncode == 0


def run(key: str, device: str, dry: bool) -> int:
    panel, seeds, taus = SETUP[key]
    inp = inputs_dir(key)
    failures = 0
    for table in TABLES:
        sens = model_dir(key) / "sensitivity" / table / f"sensitivity_{key}.csv"
        base = OUT / key / table
        plans, cand = base / "plans", base / "plans" / "candidates.json"
        if not dry:
            plans.mkdir(parents=True, exist_ok=True)
        # 4. The first target measures the candidate ladder under the table's
        # own variant; the others read it.
        for t in taus:
            flag = ["--candidates", cand] if cand.is_file() else ["--candidates-out", cand]
            ok = _step(f"{key} {table} plan tau{t}", f"{key}.{table}.plans",
                       [sys.executable, "-u", ROOT.parent / "scripts" / "build_plan.py",
                        "--model", key, "--sensitivity", sens,
                        "--wiring", inp / f"prunable_{key}.json", *SEL,
                        "--scores", inp / panel, "--measure-arm", table,
                        "--target-damage-pp", t, "--budget-grid", *GRID, *flag,
                        "--device", device, "--out", plans / f"plan_tau{t}.json"], dry)
            if not ok and not cand.is_file() and not dry:
                failures += 1
                break                 # no candidate ladder: nothing further can run
        # 5. One cell per distinct plan, under the table's variant and the solve.
        seen = {}
        for p in sorted(glob.glob(str(plans / "plan_tau*.json"))):
            seen.setdefault(json.load(open(p))["operating_point"]["penalty_budget_pp"], p)
        for b, p in sorted(seen.items()):
            ok = _step(f"{key} {table} cell budget_{b}", f"{key}.{table}.cells",
                       [sys.executable, "-u", ROOT.parent / "scripts" / "ladder.py",
                        "--model", key, "--plan-json", p, *SEL, "--scores", inp / panel,
                        "--arms", table, "full",
                        *(["--seeds", *seeds] if seeds else []),
                        "--device", device, "--out-dir", base / "allocated" / f"budget_{b}"],
                       dry)
            failures += not ok
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, choices=list(SETUP))
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    failures = sum(run(key, args.device, args.dry_run) for key in args.model)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
