"""
===============================================================================
File:               variant_built_plans.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Does the share the solve recovers depend on the plans having been built
                    for it? Writes
                    results_final/cross_model/derived_tables/variant_built_plans.json and .md
                    from the committed cells and from the cells of `variant_plans.py`.

                    Three families of plans per network, with the same objective, criterion,
                    ridge, calibration images, budgets and targets:
                      solve       the committed plans, priced and chosen after the solve;
                      none        priced and chosen under no repair;
                      mean_shift  priced and chosen under the mean shift.
                    Every plan is scored under its own variant and under the solve on the
                    identical cut.

                    How to read it was fixed before any score was: the solve's recovered
                    share on the plans built for no repair against its share on its own
                    plans, and its margin over the mean shift likewise, over the range of
                    compression both families span. A margin under 1 point is not read as an
                    order. The compression quoted is the solve row's.

                    The appendix table (`--tex`) lists every plan of the two other families.

Usage (from thesis/):
    python scripts/variant_built_plans.py
===============================================================================
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.jsonio import write_json  # noqa: E402
from thesis.results_layout import (allocated_dir, cross_dir, plan_digest,  # noqa: E402
                                        plans_dir, spec)

OUT = cross_dir("derived_tables") / "variant_built_plans.json"
TEX = ROOT / "latex" / "sections" / "generated" / "app_variant_built.tex"
VP = ROOT / "outputs" / "variant_plans"
KEYS = ("resnet20", "yolo_nas_pose_n", "rfdetr_large")
SOLVE = "full"
VARIANTS = ("none", "mean_shift")        # the variants a plan family is built for
# Below this unrepaired loss the appendix prints no share: it would divide by
# almost nothing (the floor of the allocation table and of the mechanism).
FLOOR_PP = 0.5


def _opv():
    sp = importlib.util.spec_from_file_location(
        "opv", ROOT / "scripts" / "operating_point_variants.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _families(key: str) -> list[tuple[str, Path, Path]]:
    return [(SOLVE, allocated_dir(key), plans_dir(key))] + [
        (v, VP / key / v / "allocated", VP / key / v / "plans") for v in VARIANTS]


def _targets(plans: Path) -> dict[str, list[float]]:
    """Plan digest -> the accuracy targets whose plan file holds that cut."""
    out: dict[str, list[float]] = {}
    for p in sorted(plans.glob("plan_tau*.json")):
        doc = json.loads(p.read_text())
        out.setdefault(plan_digest(doc["plan"]), []).append(
            float(doc["operating_point"]["target_damage_pp"]))
    return {d: sorted(t) for d, t in out.items()}


def _family(opv, key: str, built_for: str, cells: Path, plans: Path) -> tuple[float, list]:
    data = opv._collect(key, base=cells)
    seeds = set(data["dense"])
    if len(seeds) != 1:
        raise SystemExit(f"  ! {key} {built_for}: {len(seeds)} trained instances; one expected")
    (seed,) = seeds
    dense = data["dense"][seed]
    targets = _targets(plans)
    points = []
    for (cell, s), arms in sorted(data["rows"].items()):
        stamp = json.loads((cells / cell / "cell.json").read_text())
        digest = stamp.get("plan_sha256")
        if digest not in targets:
            raise SystemExit(f"  ! {key} {built_for} {cell}: its plan {digest} is in no plan "
                             f"file under {plans.relative_to(ROOT)}")
        if SOLVE not in arms or (built_for != SOLVE and built_for not in arms):
            raise SystemExit(f"  ! {key} {built_for} {cell}: holds {sorted(arms)}, which lacks "
                             f"the solve or the variant the plan was built for")
        metric = {v: m for v, (m, _r) in arms.items()}
        full = metric[SOLVE]
        rec = {"cell": str((cells / cell).relative_to(ROOT)), "plan_sha256": digest,
               "accuracy_targets_pp": targets[digest],
               "params": data["params"][(cell, s)][SOLVE],
               "param_red_pct": arms[SOLVE][1],
               "metric": metric,
               "loss_pp": {v: round(100.0 * (dense - m), 4) for v, m in metric.items()},
               "solve_minus_pp": {v: round(100.0 * (full - m), 4)
                                  for v, m in metric.items() if v in VARIANTS},
               "recovered_pct": None}
        if "none" in metric and dense - metric["none"] > 0:
            rec["recovered_pct"] = round(
                100.0 * (full - metric["none"]) / (dense - metric["none"]), 3)
        points.append(rec)
    return dense, sorted(points, key=lambda p: p["param_red_pct"])


def _span(vals: list[float]) -> list[float] | None:
    return [min(vals), max(vals)] if vals else None


def _summary(solve_pts: list, var_pts: list, variant: str) -> dict:
    """The fixed reading: the quantity over the parameter reductions both families span."""
    def q(p):
        return p["recovered_pct"] if variant == "none" else p["solve_minus_pp"]["mean_shift"]

    xs, xv = [p["param_red_pct"] for p in solve_pts], [p["param_red_pct"] for p in var_pts]
    lo, hi = max(min(xs), min(xv)), min(max(xs), max(xv))
    inside = (lambda pts: [p for p in pts if lo <= p["param_red_pct"] <= hi]) if lo <= hi \
        else (lambda pts: [])
    ins, inv = inside(solve_pts), inside(var_pts)
    return {
        "quantity": ("recovered_pct: the share of no repair's loss the solve recovers"
                     if variant == "none" else
                     "solve_minus_pp: the solve's score minus the mean shift's, in pp"),
        "overlap_param_red_pct": [lo, hi] if lo <= hi else None,
        "built_for_variant": {
            "n_plans": len(var_pts), "n_in_overlap": len(inv),
            "range_in_overlap": _span([q(p) for p in inv if q(p) is not None]),
            "range_all_plans": _span([q(p) for p in var_pts if q(p) is not None]),
            "solve_above_variant": sum(p["solve_minus_pp"][variant] > 0 for p in var_pts),
            "solve_above_by_1pp": sum(p["solve_minus_pp"][variant] >= 1.0 for p in var_pts)},
        "built_for_solve": {
            "n_plans": len(solve_pts), "n_in_overlap": len(ins),
            "range_in_overlap": _span([q(p) for p in ins if q(p) is not None]),
            "range_all_plans": _span([q(p) for p in solve_pts if q(p) is not None]),
            "solve_above_variant": sum(p["solve_minus_pp"][variant] > 0 for p in solve_pts),
            "solve_above_by_1pp": sum(p["solve_minus_pp"][variant] >= 1.0 for p in solve_pts)},
    }


def _fmt(v, d=1, unit=""):
    return "n/a" if v is None else f"{v:.{d}f}{unit}"


def _markdown(doc: dict) -> str:
    L = ["# Plans built for the other variants", "",
         "DERIVED by `scripts/variant_built_plans.py`; regenerate, never edit. "
         "One calibration draw (the protocol's). Compression and parameters are the solve "
         "row's. Recovered: the share of no repair's loss the solve recovers.", ""]
    for key, rec in doc["models"].items():
        L += [f"## {rec['display_name']}", "",
              f"Dense: {rec['dense_metric']} ({rec['metric_name']}), "
              f"{rec['params_dense']:,} parameters.", ""]
        for v in VARIANTS:
            s = rec["summary"][v]
            ov = s["overlap_param_red_pct"]
            unit, d = ((" %", 1) if v == "none" else (" pp", 2))
            L.append(f"- **Built for {v.replace('_', ' ')}**: overlap with the solve-built plans "
                     + ("none" if ov is None else f"{ov[0]:.3f} to {ov[1]:.3f} % of parameters")
                     + f"; {s['quantity'].split(':')[0]} in the overlap "
                     f"{_fmt((s['built_for_variant']['range_in_overlap'] or [None])[0], d)} to "
                     f"{_fmt((s['built_for_variant']['range_in_overlap'] or [None, None])[1], d, unit)}"
                     f" ({s['built_for_variant']['n_in_overlap']} of "
                     f"{s['built_for_variant']['n_plans']} plans), against "
                     f"{_fmt((s['built_for_solve']['range_in_overlap'] or [None])[0], d)} to "
                     f"{_fmt((s['built_for_solve']['range_in_overlap'] or [None, None])[1], d, unit)}"
                     f" on the solve's own plans ({s['built_for_solve']['n_in_overlap']} of "
                     f"{s['built_for_solve']['n_plans']}); the solve is above {v.replace('_', ' ')} "
                     f"at {s['built_for_variant']['solve_above_variant']} of "
                     f"{s['built_for_variant']['n_plans']} plans built for it, by 1 pp or more at "
                     f"{s['built_for_variant']['solve_above_by_1pp']}.")
        L.append("")
        for fam, pts in rec["families"].items():
            L += [f"### Built for {fam.replace('_', ' ').replace('full', 'the solve')}", "",
                  "| cell | targets (pp) | parameters | removed | no repair | mean shift | solve "
                  "| solve − no repair (pp) | solve − mean shift (pp) | recovered |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for p in pts:
                m, sm = p["metric"], p["solve_minus_pp"]
                L.append(f"| `{Path(p['cell']).name}` | {', '.join(f'{t:g}' for t in p['accuracy_targets_pp'])} "
                         f"| {p['params']:,} | {p['param_red_pct']:.3f} % "
                         f"| {_fmt(m.get('none'), 6)} | {_fmt(m.get('mean_shift'), 6)} "
                         f"| {_fmt(m.get(SOLVE), 6)} | {_fmt(sm.get('none'), 2)} "
                         f"| {_fmt(sm.get('mean_shift'), 2)} | {_fmt(p['recovered_pct'], 1, ' %')} |")
            L.append("")
    return "\n".join(L) + "\n"


def _latex(doc: dict) -> str:
    """The appendix table: every plan built for no repair or for the mean shift."""
    name = {"none": "No repair", "mean_shift": "Mean shift"}
    L = ["% Generated from the experiment results; do not edit by hand.", "",
         "\\subsection{Plans built for the other repair variants}",
         "\\label{app:variant-built}", "",
         "Tables~\\ref{tab:app-variant-built-none} and~\\ref{tab:app-variant-built-mean-shift} "
         "list the plans built for no repair and for the mean-shift correction instead of the "
         "solve (Section~\\ref{sec:res-repair}), with the solve's selector, ridge, calibration "
         "draw, budgets and targets, each scored on the evaluation split under its own variant "
         "and under the solve on the same cut.", ""]
    for v in VARIANTS:
        rec = v == "none"
        cols = "@{}lrrrr" + ("r" if rec else "") + "@{}"
        L += ["\\begin{table}[!ht]", "\\centering\\small", f"\\begin{{tabular}}{{{cols}}}",
              "\\toprule",
              "\\textbf{Network} & \\textbf{\\shortstack[r]{Params\\\\removed}} & "
              f"\\textbf{{{name[v]}}} & \\textbf{{Solve}} & "
              "\\textbf{\\shortstack[r]{Solve minus\\\\variant (pp)}}"
              + (" & \\textbf{Recovered}" if rec else "") + " \\\\",
              "\\midrule"]
        for k, (key, m) in enumerate(doc["models"].items()):
            if k:
                L.append("\\addlinespace")
            for i, p in enumerate(m["families"][v]):
                row = [m["display_name"] if i == 0 else "",
                       f"${p['param_red_pct']:.3f}\\,\\%$", f"${p['metric'][v]:.4f}$",
                       f"${p['metric'][SOLVE]:.4f}$", f"${p['solve_minus_pp'][v]:.2f}$"]
                if rec:
                    row.append("---" if p["loss_pp"]["none"] < FLOOR_PP
                               else f"${p['recovered_pct']:.1f}\\,\\%$")
                L.append(" & ".join(row) + " \\\\")
        cap = ("Plans built for no repair: the score without repair and after the solve, "
               "the solve's margin in points of each network's measure, and the share of the "
               f"unrepaired loss it recovers. A dash marks an unrepaired loss below "
               f"${FLOOR_PP:g}\\pp$, where the share would divide by almost nothing."
               if rec else
               "Plans built for the mean-shift correction, evaluation split: the score with "
               "the correction and after the solve on the same cut, and the solve's margin in "
               "points of each network's measure.")
        L += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{cap}}}",
              f"\\label{{tab:app-variant-built-{v.replace('_', '-')}}}", "\\end{table}", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tex", dest="tex_out", default=str(TEX))
    args = ap.parse_args()
    opv = _opv()
    costs = json.loads((cross_dir("derived_tables") / "mac_costs.json").read_text())["models"]
    doc = {"_produced_by": "scripts/variant_built_plans.py",
           "_warning": "DERIVED. Regenerate, never edit.",
           "question": "does the share the solve recovers depend on the plans having been "
                       "built for it?",
           "reading": "fixed before any variant-built score was read: "
                      "the summary ranges over the overlap; one calibration draw, so a margin "
                      "under 1 pp is not read as an order; the selector is the solve's in "
                      "every family",
           "models": {}}
    for key in KEYS:
        fams, dense = {}, set()
        for built_for, cells, plans in _families(key):
            d, pts = _family(opv, key, built_for, cells, plans)
            dense.add(d)
            fams[built_for] = pts
        if len(dense) != 1:
            raise SystemExit(f"  ! {key}: the families report different dense references "
                             f"{sorted(dense)}; they were not measured in one harness")
        sp = spec(key)
        doc["models"][key] = {
            "display_name": sp["display"], "metric_name": sp["measure"],
            "dense_metric": dense.pop(), "params_dense": costs[key]["params_dense"],
            "families": fams,
            "summary": {v: _summary(fams[SOLVE], fams[v], v) for v in VARIANTS}}
    out = Path(args.out)
    write_json(out, doc)
    out.with_suffix(".md").write_text(_markdown(doc))
    Path(args.tex_out).write_text(_latex(doc))
    for key, rec in doc["models"].items():
        for v in VARIANTS:
            s = rec["summary"][v]
            print(f"  {rec['display_name']:<16} built for {v:<10} overlap "
                  f"{s['overlap_param_red_pct']}: variant-built {s['built_for_variant']['range_in_overlap']}"
                  f" ({s['built_for_variant']['n_in_overlap']}), solve-built "
                  f"{s['built_for_solve']['range_in_overlap']} ({s['built_for_solve']['n_in_overlap']})")
    print(f"  wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} and its .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
