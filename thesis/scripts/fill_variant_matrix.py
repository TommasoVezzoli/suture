"""
===============================================================================
File:               fill_variant_matrix.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Measure the repair variants a committed cell does not hold yet, on the
                    plan it already ran. No plan is written.

                    Every setting comes from the cell: the criterion, the ridge and the
                    calibration settings from its stamp, the score file by matching its
                    digest, and the plan by its budget and its measured compression. A cell
                    that does not resolve to exactly one plan is skipped with a message. The
                    output directory is the cell's own, so `ladder.py` resumes it.

Usage (from thesis/):
    python scripts/fill_variant_matrix.py --dry-run
    python scripts/fill_variant_matrix.py --model yolo_nas_pose_n --device cuda
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.compensation import LEGACY_RIDGE_FORM  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    ORDER, VARIANTS, manifest_path, plan_of_cell, sensitivity_dir, sha256, spec,
)

LOGS = ROOT / "outputs" / "logs"


def _find_panel(digest: str) -> Path:
    """The selector panel with this content digest, wherever it lives.

    Located by CONTENT, not by path: SimpleCNN's live panel sits beside its
    frozen-protocol sensitivity table under results_final/, and the other three
    sit in pipeline/.  A path rule would need a special case; a digest does not.
    """
    hits = []
    for pat in (ROOT / "pipeline").glob("*/filter_scores_*.json"), \
               (ROOT / "results_final").glob("*/sensitivity/filter_scores_*.json"):
        for p in pat:
            if p.name.endswith(".reachability.json"):
                continue
            if sha256(p, short=len(digest)) == digest:
                hits.append(p)
    if len(hits) != 1:
        raise SystemExit(f"  ! {len(hits)} panel(s) match digest {digest}: {hits}")
    return hits[0]


def _find_plan(key: str, cell: Path, param_red_pct: float) -> Path:
    try:
        return plan_of_cell(key, cell, param_red_pct)
    except ValueError as exc:
        raise SystemExit(f"  ! {exc}")

def jobs(key: str) -> list[dict]:
    man = json.loads(manifest_path(key).read_text())
    by_cell: dict[str, dict] = {}
    for cell in man["measurements"]["allocated"]:
        for pt in cell.get("points", []):
            miss = [v for v in VARIANTS if v not in pt["variants"]]
            if not miss:
                continue
            e = by_cell.setdefault(cell["cell"], {
                "cell": ROOT / cell["cell"], "stamp": cell.get("stamp", {}),
                "param_red_pct": pt["param_red_pct"], "seeds": set(), "missing": set()})
            e["missing"].update(miss)
            e["seeds"].add(pt["seed"])
    out = []
    for e in by_cell.values():
        out.append({**e,
                    "missing": [v for v in VARIANTS if v in e["missing"]],
                    "seeds": sorted((s for s in e["seeds"] if s is not None),
                                    key=int) or []})
    return sorted(out, key=lambda e: e["param_red_pct"])


def command(key: str, job: dict, device: str) -> list[str]:
    st = job["stamp"]
    # The manifest stamp omits the ridge form, so it is read off the cell.
    cell = json.loads((job["cell"] / "cell.json").read_text())
    cmd = [sys.executable, str(ROOT.parent / "scripts" / "ladder.py"),
           "--model", spec(key)["model"],
           "--plan-json", str(_find_plan(key, job["cell"], job["param_red_pct"])),
           "--metric", st["metric"],
           "--scores", str(_find_panel(st["scores_sha256"])),
           "--l2", str(st["l2"]),
           "--ridge-form", cell.get("ridge_form", LEGACY_RIDGE_FORM),
           "--varcorr-sigma", st["varcorr_sigma"],
           "--arms", *job["missing"],
           "--device", device,
           "--out-dir", str(job["cell"])]
    if job["seeds"]:
        cmd += ["--seeds", *[str(s) for s in job["seeds"]]]
    # The two drivers hold OPPOSITE calibration defaults, so a value the cell
    # recorded is passed back explicitly and a null is left to the adapter,
    # which is what the cell itself did.
    for flag, k in (("--calib-batches", "calib_batches"),
                    ("--calib-batch", "calib_batch")):
        if st.get(k) is not None:
            cmd += [flag, str(st[k])]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="*", default=ORDER)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    total, failures = 0, 0
    for key in args.model:
        js = jobs(key)
        if not js:
            print(f"=== {spec(key)['display']}: variant matrix already complete")
            continue
        n = sum(len(j["missing"]) * max(1, len(j["seeds"])) for j in js)
        total += n
        print(f"=== {spec(key)['display']}: {len(js)} cell(s), {n} measurement(s)")
        for j in js:
            cmd = command(key, j, args.device)
            if args.dry_run:
                print("  " + " ".join(cmd[1:]).replace(str(ROOT) + "/", ""))
                continue
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True)
            ok = p.returncode == 0
            failures += 0 if ok else 1
            # Keep the child's log whether it succeeded or not. Discarding a
            # successful one throws away the route-gap check, the additivity
            # line and the calibration sizes -- everything needed to answer
            # "was this cell measured under the protocol I think it was"
            # without re-running it.
            log = LOGS / f"fill_{key}_{j['cell'].name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(
                "$ " + " ".join(cmd) + "\n\n" + p.stdout + p.stderr)
            print(f"  {'ok  ' if ok else 'FAIL'} {j['cell'].name:<14} "
                  f"-{j['param_red_pct']:.3f} % {'+'.join(j['missing'])} "
                  f"({time.time() - t0:.0f} s)  -> {log.relative_to(ROOT)}")
            if not ok:
                print("       " + (p.stdout + p.stderr).strip().splitlines()[-1][:160])
    print(f"\n  {total} measurement(s){' planned' if args.dry_run else ''}"
          f"{f', {failures} cell(s) FAILED' if failures else ''}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
