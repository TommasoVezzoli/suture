"""
===============================================================================
File:               objective_points.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Every allocated point under both allocation objectives: its plan, the
                    parameters and multiply-accumulates it removes, and the score, loss and
                    recovered share of each variant. Writes
                    results_final/cross_model/derived_tables/objective_points.json.

                    The two objectives share the budgets, the targets, the criterion and the
                    repair, and differ in what the knapsack maximises. They are compared
                    within a network through measured points only: a point is dominated by
                    another that removes at least as much at a score at least as high, and
                    is strictly better in one of the two. Two points holding the same plan
                    never dominate each other.

                    The cells are read by `operating_point_variants.py`.

Usage (from thesis/):
    python scripts/objective_points.py
===============================================================================
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.jsonio import write_json  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    OBJECTIVES, ORDER, VARIANTS, allocated_dir, cross_dir, spec,
)

OUT = cross_dir("derived_tables") / "objective_points.json"
PRIMARY = "full"        # the variant declared primary in advance: the solve
PLANES = (("macs", "mac_red_pct"), ("params", "param_red_pct"))


def _opv():
    sp = importlib.util.spec_from_file_location(
        "opv", ROOT / "scripts" / "operating_point_variants.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def points(opv, key: str, objective: str) -> list[dict]:
    data = opv._collect(key, objective)
    macs = opv._mac_by_cell(key, objective)
    cells = sorted({c for c, _s in data["rows"]})
    out = []
    for cell in cells:
        members = {s: arms for (c, s), arms in data["rows"].items() if c == cell}
        if any("none" not in arms or "full" not in arms for arms in members.values()):
            raise SystemExit(f"  ! {key} {objective} {cell}: a trained instance lacks the "
                             f"`none` or `full` variant, so loss and recovery are undefined.")
        metric, loss, recov = {}, {}, {}
        for v in VARIANTS:
            ms, ls, rs = [], [], []
            for s, arms in members.items():
                if v not in arms:
                    continue
                base, none, m = data["dense"][s], arms["none"][0], arms[v][0]
                ms.append(m)
                ls.append(100.0 * (base - m))
                if base - none > 0:
                    rs.append(100.0 * (m - none) / (base - none))
            if ms:
                metric[v] = statistics.median(ms)
                loss[v] = statistics.median(ls)
                recov[v] = statistics.median(rs) if rs else None
        red = statistics.median(arms["full"][1] for arms in members.values())
        stamp = json.loads((allocated_dir(key, objective=objective) / cell / "cell.json")
                           .read_text())
        out.append({"cell": cell, "plan_sha256": stamp.get("plan_sha256"),
                    "param_red_pct": red, "mac_red_pct": macs.get(cell),
                    "n_instances": len(members), "metric": metric, "loss_pp": loss,
                    "recovered_pct": recov})
    return sorted(out, key=lambda p: p["param_red_pct"])


def dominance(rec: dict) -> dict:
    """Mark each point of one network with the measured points dominating it on
    each plane, and the other objective's points holding its plan; return the
    count of undominated points per plane and objective."""
    pts = [(o, p) for o in OBJECTIVES for p in rec.get(o, [])]
    summary = {}
    for o, p in pts:
        p["same_plan_as"] = sorted(f"{o2}/{q['cell']}" for o2, q in pts
                                   if o2 != o and q["plan_sha256"] == p["plan_sha256"])
    for plane, x in PLANES:
        for o, p in pts:
            if p[x] is None or PRIMARY not in p["metric"]:
                p[f"dominated_on_{plane}"] = None
                continue
            s = p["metric"][PRIMARY]
            p[f"dominated_on_{plane}"] = sorted(
                f"{o2}/{q['cell']}" for o2, q in pts
                if q["plan_sha256"] != p["plan_sha256"] and q[x] is not None
                and PRIMARY in q["metric"] and q[x] >= p[x] and q["metric"][PRIMARY] >= s
                and (q[x] > p[x] or q["metric"][PRIMARY] > s))
        summary[plane] = {o: {"n_points": sum(1 for o2, _ in pts if o2 == o),
                              "n_undominated": sum(1 for o2, p in pts if o2 == o
                                                   and p[f"dominated_on_{plane}"] == [])}
                          for o in OBJECTIVES if o in rec}
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    opv = _opv()
    models = {}
    for key in ORDER:
        rec = {"display_name": spec(key)["display"], "measure": spec(key)["measure"]}
        for objective in OBJECTIVES:
            pts = points(opv, key, objective)
            if pts:
                rec[objective] = pts
        if any(o in rec for o in OBJECTIVES):
            rec["dominance"] = dominance(rec)
            models[key] = rec
    write_json(args.out, {
        "_produced_by": "scripts/objective_points.py",
        "_warning": "DERIVED. Regenerate, never edit.",
        "quantity": "every allocated point under each allocation objective: parameters "
                    "removed (repaired variant), multiply-accumulates removed (flops."
                    "aten_macs, null where not counted on the cell's plan), and each "
                    "variant's score, loss and recovered share, within instance then median",
        "models": models})
    for key, rec in models.items():
        print(f"  {rec['display_name']:<16} " + ", ".join(
            f"{o} {len(rec[o])} point(s)" for o in OBJECTIVES if o in rec))
        for plane, by_obj in rec["dominance"].items():
            print(f"  {'':<16} undominated on the {plane} plane: " + ", ".join(
                f"{o} {d['n_undominated']} of {d['n_points']}" for o, d in by_obj.items()))
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
