"""
===============================================================================
File:               calibration_draws.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        How far each variant's score moves when only the calibration images
                    change, at every allocated point. Writes
                    results_final/cross_model/derived_tables/calibration_draws.json.

                    It reads every allocated cell (draw 0) and the replicates
                    `calibration_replicates.py` measured for it. The unrepaired variant
                    reads no calibration image, so its row must be the same in every draw;
                    if it is not, something other than the draw changed and the table is
                    refused.

                    The spread of a variant at a point is its largest score minus its
                    smallest over the draws. For each pair of variants the table also lists
                    the points where their order is not the same in every draw, with the
                    margin in each. The protocol's draw remains the reported score.

                    The chapter's table goes to `--tex`.

Usage (from thesis/):
    python scripts/calibration_draws.py
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.jsonio import write_json  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    ORDER, VARIANTS, calibration_draw_dir, cross_dir, ladder_csv_name, manifest_path,
    sha256, spec,
)

OUT = cross_dir("derived_tables") / "calibration_draws.json"
TEX = ROOT / "latex" / "sections" / "generated" / "res_draws_table.tex"
REPAIRED = ("mean_shift", "mean_var", "full", "full_var")
# The paired margins the chapter's table prints beside the spreads, first minus
# second, in points of the measure, from the protocol draw at every point.
MARGINS = (("full", "mean_var"), ("full_var", "full"))
MAX_DRAW = 9            # replicate directories are looked for up to this draw


def _rows(path: Path) -> dict[tuple[str, str], dict]:
    """A cell's rows keyed on (arm, seed); the seed is '' for a one-instance network."""
    with path.open(newline="") as fh:
        return {(r["arm"], r["seed"]): r for r in csv.DictReader(fh)}


def check_unrepaired(protocol: dict, replicate: dict, where: str) -> None:
    """Refuse a replicate whose `none` rows differ from the protocol cell's."""
    for (arm, seed), r in replicate.items():
        if arm != "none":
            continue
        p = protocol.get((arm, seed))
        if p is None:
            raise SystemExit(f"  ! {where}: a `none` row for seed {seed!r} has no "
                             f"protocol counterpart.")
        if (r["metric"], r["params"]) != (p["metric"], p["params"]):
            raise SystemExit(
                f"  ! {where}, seed {seed!r}: the unrepaired score is {r['metric']} "
                f"({r['params']} parameters) against the protocol cell's {p['metric']} "
                f"({p['params']}). The unrepaired variant reads no calibration data, "
                f"so the replicate was measured under something other than the draw. "
                f"Refusing to write the table.")


def order_pairs(by_draw: dict[int, dict[str, float]]) -> list[dict]:
    """Every pair of variants measured in at least two draws, with its margin
    (first minus second, in points of the measure) in each draw that measures
    both, and whether the order is held, reversed or tied."""
    out = []
    for a, b in itertools.combinations(VARIANTS, 2):
        margins = {d: 100.0 * (s[a] - s[b]) for d, s in sorted(by_draw.items())
                   if a in s and b in s}
        if len(margins) < 2:
            continue
        signs = {(m > 0) - (m < 0) for m in margins.values()}
        state = "tied" if 0 in signs else ("reversed" if len(signs) > 1 else "held")
        out.append({"pair": [a, b], "state": state,
                    "margin_pp": {str(d): round(m, 6) for d, m in margins.items()}})
    return out


def _cell(key: str, cell: dict, objective: str = "params") -> dict | None:
    name = Path(cell["cell"]).name
    csv_name = ladder_csv_name(key)
    protocol = _rows(ROOT / cell["cell"] / csv_name)
    reps, digests = {}, {}
    for draw in range(1, MAX_DRAW + 1):
        path = calibration_draw_dir(key, draw, name, objective) / csv_name
        if path.is_file():
            reps[draw] = _rows(path)
            check_unrepaired(protocol, reps[draw], f"{key} {objective} {name} draw {draw}")
            digests[str(draw)] = sha256(path, short=12)
    if not reps:
        return None
    seeds = sorted({s for (_a, s) in protocol})
    variants = {}
    for v in VARIANTS:
        by_seed = []
        for s in seeds:
            scores = [float(protocol[(v, s)]["metric"])] if (v, s) in protocol else []
            scores += [float(r[(v, s)]["metric"]) for r in reps.values() if (v, s) in r]
            if len(scores) > 1:
                by_seed.append((scores, 100.0 * (max(scores) - min(scores))))
        if by_seed:
            variants[v] = {"n_draws": min(len(sc) for sc, _ in by_seed),
                           "spread_pp": statistics.median(sp for _, sp in by_seed)}
    pairs, scores = [], {}
    for s in seeds:
        by_draw = {0: {v: float(protocol[(v, s)]["metric"]) for v in VARIANTS
                       if (v, s) in protocol}}
        for draw, rows in reps.items():
            by_draw[draw] = {v: float(rows[(v, s)]["metric"]) for v in VARIANTS
                             if (v, s) in rows}
        pairs += [{"seed": s, **p} for p in order_pairs(by_draw)]
        scores[s] = {str(d): sc for d, sc in sorted(by_draw.items())}
    point = cell["points"][0]
    return {"cell": name, "plan_sha256": cell.get("plan", {}).get("plan_sha256"),
            "param_red_pct": point["param_red_pct"], "draws": [0] + sorted(reps),
            "n_instances": len(seeds), "replicate_csv_sha256": digests,
            "variants": variants,
            # every draw's score per variant, per trained instance ('' on a
            # one-instance network): what a figure of the margins reads
            "scores": scores,
            "order": {"n_pairs": len(pairs),
                      "n_reversed": sum(p["state"] == "reversed" for p in pairs),
                      "n_tied": sum(p["state"] == "tied" for p in pairs),
                      "not_held": [p for p in pairs if p["state"] != "held"]}}


def table(key: str, objective: str = "params") -> dict | None:
    man = json.loads(manifest_path(key).read_text())
    group = "allocated" if objective == "params" else f"allocated_{objective}"
    cells = [c for c in (_cell(key, cell, objective) for cell in man["measurements"][group])
             if c is not None]
    if not cells:
        return None
    cells.sort(key=lambda c: c["param_red_pct"])
    summary = {}
    for v in VARIANTS:
        sp = [c["variants"][v]["spread_pp"] for c in cells if v in c["variants"]]
        if sp:
            summary[v] = {"n_points": len(sp), "median_spread_pp": statistics.median(sp),
                          "max_spread_pp": max(sp)}
    reversed_ = [p for c in cells for p in c["order"]["not_held"] if p["state"] == "reversed"]
    by_pair: dict[str, int] = {}
    for p in reversed_:
        by_pair["/".join(p["pair"])] = by_pair.get("/".join(p["pair"]), 0) + 1
    order = {"n_pairs": sum(c["order"]["n_pairs"] for c in cells),
             "n_reversed": len(reversed_),
             "n_tied": sum(c["order"]["n_tied"] for c in cells),
             "reversed_by_pair": dict(sorted(by_pair.items())),
             # the widest protocol-draw margin any reversal overturned
             "max_reversed_protocol_margin_pp": max(
                 (abs(p["margin_pp"]["0"]) for p in reversed_ if "0" in p["margin_pp"]),
                 default=None)}
    margins = {}
    for a, b in MARGINS:
        per_cell = []
        for c in cells:
            # protocol draw, within each trained instance, then the median
            ms = [100.0 * (sc["0"][a] - sc["0"][b]) for sc in c["scores"].values()
                  if a in sc["0"] and b in sc["0"]]
            if ms:
                per_cell.append(statistics.median(ms))
        margins[f"{a}-{b}"] = {"n_points": len(per_cell),
                               "median_pp": statistics.median(per_cell),
                               "min_pp": min(per_cell), "max_pp": max(per_cell)}
    return {"display_name": spec(key)["display"], "measure": spec(key)["measure"],
            "n_points": len(cells), "cells": cells, "summary": summary, "order": order,
            "margins": margins}


def _pp(x: float) -> str:
    return "0.00" if abs(x) < 0.005 else f"{x:+.2f}"


def to_tex(models: dict, models_macs: dict) -> str:
    """One row per network and objective: the protocol draw's paired margin of each
    pair over the points, its smallest, median and largest value. The spreads and
    the reversed pairs are stated in the text."""

    def rows(ts):
        return [f"{t['display_name']} & "
                + cells(t["margins"]["full-mean_var"]) + " & "
                + cells(t["margins"]["full_var-full"]) + r" \\" for t in ts.values()]

    def cells(m):
        return " & ".join(f"${_pp(m[k])}$" for k in ("min_pp", "median_pp", "max_pp"))

    lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{\textbf{\shortstack{Solve minus the\\mean-and-variance\\correction (pp)}}}"
             r" & \multicolumn{3}{c}{\textbf{\shortstack{Solve with the\\variance correction\\minus the solve (pp)}}} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"\textbf{Network} & smallest & median & largest & smallest & median & largest \\",
             r"\midrule",
             r"\multicolumn{7}{@{}l}{\emph{Parameter objective}} \\", *rows(models),
             r"\addlinespace",
             r"\multicolumn{7}{@{}l}{\emph{Multiply-accumulate objective}} \\", *rows(models_macs)]
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Difference between the scores of two repair variants on the same "
              r"cut, in points of each network's measure, main calibration draw, evaluation "
              r"split. The difference is taken at every allocated operating point of a "
              r"network and objective; the columns give its smallest, median and largest "
              r"value over those points. A positive difference means the first variant "
              r"scores higher.}",
              r"\label{tab:res-draws}", r"\end{table}"]
    tex = "\n".join(lines)
    for i, line in enumerate(tex.splitlines(), 1):
        if line.count("$") % 2:
            raise SystemExit(f"  ! unbalanced math mode on generated line {i}: {line[:90]}")
    return tex


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tex", dest="tex_out", default=str(TEX))
    args = ap.parse_args()
    models = {k: t for k in ORDER if (t := table(k)) is not None}
    models_macs = {k: t for k in ORDER if (t := table(k, "macs")) is not None}
    doc = {"_produced_by": "scripts/calibration_draws.py",
           "_warning": "DERIVED. Regenerate, never edit.",
           "quantity": "spread of each variant's score across calibration draws (protocol "
                       "draw 0 and its replicates), largest minus smallest, in points of "
                       "the network's measure; within each trained instance, then the "
                       "median across instances. Plan, keep-sets and settings fixed; the "
                       "unrepaired variant is checked identical across draws",
           "models": models, "models_macs": models_macs}
    write_json(args.out, doc)
    Path(args.tex_out).write_text("% Generated from the experiment results; do not edit by hand.\n\n"
                              + to_tex(models, models_macs) + "\n")
    for k, t in [*models.items(), *models_macs.items()]:
        s = ", ".join(f"{v} {d['median_spread_pp']:.2f}/{d['max_spread_pp']:.2f}"
                      for v, d in t["summary"].items())
        print(f"  {t['display_name']:<16} {t['n_points']} point(s); median/max spread pp: {s}")
        o = t["order"]
        print(f"  {'':<16} variant order: {o['n_reversed']} of {o['n_pairs']} pair(s) "
              f"reversed, {o['n_tied']} tied; {o['reversed_by_pair']}")
    print(f"  wrote {args.out}")
    print(f"  wrote {args.tex_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
