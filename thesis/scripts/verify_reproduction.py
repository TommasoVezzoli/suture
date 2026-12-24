"""
===============================================================================
File:               verify_reproduction.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Allocate every committed plan again with the current code and require it
                    to come back identical.

                    A plan records what it was built from (sensitivity table, wiring,
                    criterion, budget and step), so the allocation is table arithmetic and
                    takes seconds per plan. The network is loaded only to count the
                    parameters a plan removes, so the checkpoints are needed; a dataset and a
                    GPU are not. `operating_point` is left out of the
                    comparison: it records how the budget was chosen, and the plan is rebuilt
                    at that budget. No accuracy is measured again.

Usage (from thesis/):
    python scripts/verify_reproduction.py --all-plans
    python scripts/verify_reproduction.py --model resnet20
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

#: Recorded by the builder, not reproduced by it: how the budget was chosen.
IGNORED_FIELDS = {"operating_point"}


def _say(msg: str = "") -> None:
    """stderr: importing a detector adapter reconfigures logging and
    swallows stdout, so a tee'd log of this script would come back blank."""
    print(msg, file=sys.stderr, flush=True)


def _scores_for(model: str, sha: str | None) -> Path | None:
    """The selector panel whose digest the plan recorded.

    Matched by DIGEST, never by filename. A panel with the right name and
    the wrong contents is exactly the substitution this check exists to catch.
    """
    from thesis.results_layout import inputs_dir

    if not sha:
        return None
    for cand in sorted(inputs_dir(model).glob("*.json")):
        try:
            doc = json.loads(cand.read_text())
        except Exception:
            continue
        if isinstance(doc, dict) and str(doc.get("sha256", ""))[:12] == sha[:12]:
            return cand
    # NO FILENAME FALLBACK. An earlier version of this function returned the
    # first `filter_scores*.json` when no digest matched, which handed the
    # builder a panel the plan was never allocated under -- precisely the
    # substitution the digest match exists to catch, and it made three models
    # report a false difference. If the digest is not found, say so.
    return None


def _rebuild(model: str, plan_path: Path, out: Path) -> tuple[bool, str]:
    from thesis.results_layout import resolve_legacy

    doc = json.loads(plan_path.read_text())
    pv = doc.get("provenance") or {}
    # Not every plan is an allocation. The single-layer demonstration names
    # one hand-chosen producer at one frozen ratio; there is no budget to solve
    # and nothing for the allocator to reproduce. Say that, rather than
    # reporting a missing input the plan never had.
    if pv.get("setting", "").startswith("single-layer"):
        return False, ("cannot rebuild: single-layer demonstration, chosen by "
                       "hand, not allocated")
    # A plan can record its inputs under an earlier directory name, which
    # `resolve_legacy` maps to the current one.
    sens = resolve_legacy(ROOT / pv.get("sensitivity_source", ""))
    wiring = resolve_legacy(ROOT / pv.get("wiring_source", ""))
    note = ""
    if not sens.is_file() or not wiring.is_file():
        return False, f"inputs missing: {pv.get('sensitivity_source')}"
    budget = pv.get("penalty_budget_pp")
    if budget is None:
        return False, "no penalty_budget_pp recorded; cannot rebuild"

    # Relative paths, with cwd=ROOT: the plan records `sensitivity_source` exactly
    # as it was given, and an absolute path would read as a difference.
    cmd = [sys.executable, str(ROOT.parent / "scripts" / "build_plan.py"),
           "--model", model,
           "--sensitivity", str(sens.relative_to(ROOT)),
           "--wiring", str(wiring.relative_to(ROOT)),
           "--budget", str(budget), "--out", str(out)]
    step = pv.get("penalty_step_pp")
    if step is not None:
        cmd += ["--penalty-step", str(step)]
    sel = pv.get("selection_metric")
    if sel:
        cmd += ["--metric", sel]
    sc = _scores_for(model, pv.get("scores_sha256"))
    if sc:
        cmd += ["--scores", str(sc.relative_to(ROOT))]
    if pv.get("seed") is not None:
        cmd += ["--seed", str(pv["seed"])]
    if pv.get("objective"):
        cmd += ["--objective", pv["objective"]]

    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0 or not out.is_file():
        return False, f"builder failed ({proc.returncode}): {proc.stderr[-300:]}"

    got = json.loads(out.read_text())

    # THE PLAN IS THE ARTEFACT. `cost` is an ANNOTATION computed at write
    # time by whichever counter existed then, so a corrected counter makes it
    # differ without the allocation having moved. Judge them separately: a
    # changed plan is a regression, a changed annotation is a dated record.
    if got.get("plan") != doc.get("plan"):
        return False, (f"THE PLAN CHANGED: {len(got.get('plan', []))} layers vs "
                       f"{len(doc.get('plan', []))}")

    notes = []
    cost_diffs = sorted(k for k in set(got.get("cost", {})) | set(doc.get("cost", {}))
                        if got["cost"].get(k) != doc["cost"].get(k))
    if cost_diffs:
        notes.append("annotation differs: " + ", ".join(cost_diffs[:4]))
    # The rebuild passes the resolved paths, so `provenance` can differ by those two
    # strings while naming the same files. That is accepted only when nothing else
    # differs and both paths resolve to the same file.
    pa, pb = dict(got.get("provenance") or {}), dict(doc.get("provenance") or {})
    moved = []
    for key in ("sensitivity_source", "wiring_source"):
        if pa.get(key) != pb.get(key):
            # `note` is set only when the pipeline fallback fired, and then these
            # two keys differ BY CONSTRUCTION: the fixture names a directory that
            # no longer exists and the rebuild names the committed copy.
            if note or resolve_legacy(ROOT / str(pb.get(key))) == (ROOT / str(pa.get(key))):
                moved.append(key)
                pa.pop(key, None)
                pb.pop(key, None)
    if moved:
        notes.append(("relocated input: " if note else "pre-migration path: ")
                     + ", ".join(moved))
    if pa != pb:
        keys = sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))
        return False, "provenance differs: " + ", ".join(keys[:4])

    other = sorted(k for k in (set(got) | set(doc)) - IGNORED_FIELDS
                   - {"plan", "cost", "provenance"}
                   if got.get(k) != doc.get(k))
    if other:
        return False, "fields differ: " + ", ".join(other[:4])
    return True, (note + f"{len(doc['plan'])} layers, "
                  + ("; ".join(notes) + "; " if notes else ""))


def main() -> int:
    from thesis.results_layout import OBJECTIVES, ORDER, plans_dir

    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--model", choices=ORDER)
    ap.add_argument("--all-plans", action="store_true",
                    help="every committed plan, not one per model")
    ap.add_argument("--plan", type=Path, default=None,
                    help="one plan file, wherever it lives")
    args = ap.parse_args()

    # A group is (label, the model its plans belong to or None, the paths).
    # None means "read it from the plan", and a plan may legitimately not name
    # one: the single-layer demonstration records no model because it is not an
    # allocation. That is a SKIP decided by `_rebuild`, not a failure decided
    # here — the first version of this branch reported it as a differing plan.
    if args.plan:
        groups = [("--plan", None, [args.plan])]
    else:
        # Both allocation objectives; a model with no second-objective plans
        # contributes no group for it.
        groups = [(m if obj == "params" else f"{m} ({obj})", m,
                   sorted(plans_dir(m, obj).glob("plan_*.json"))[:None if args.all_plans else 1])
                  for m in ([args.model] if args.model else list(ORDER))
                  for obj in OBJECTIVES if obj == "params" or plans_dir(m, obj).is_dir()]

    ok = bad = skipped = 0
    with tempfile.TemporaryDirectory() as tmp:
        for label, group_model, plans in groups:
            _say(f"  {label}  ({len(plans)} plan(s))")
            for p in plans:
                m = group_model or (json.loads(p.read_text()).get("provenance")
                                    or {}).get("model")
                good, note = _rebuild(m, p, Path(tmp) / f"{m}_{p.stem}.json")
                if good:
                    ok += 1
                    _say(f"      OK   {p.name:26s} {note}identical")
                elif "cannot rebuild" in note or "inputs missing" in note:
                    skipped += 1
                    _say(f"      --   {p.name:26s} {note}")
                else:
                    bad += 1
                    _say(f"      FAIL {p.name:26s} {note}")

    _say()
    _say(f"  {ok} reproduced, {bad} differ, {skipped} not rebuildable")
    _say("  ALLOCATION only. No accuracy was re-measured; every AP in the "
         "ledger still rests on its GPU run.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
