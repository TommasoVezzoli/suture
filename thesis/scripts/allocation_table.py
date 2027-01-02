"""
===============================================================================
File:               allocation_table.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        What the budget allocator builds, and how far its additive assumption
                    holds, on the four networks.

                    For each budget the table gives the number of admitted layers the plan
                    cuts and the compression it reaches. The allocator treats the sum of
                    the single-layer damages as the damage of the plan; the table compares
                    the two through

                        r_add = damage of the joint cut / sum of single-layer damages,

                    which is above 1 where the sum under-predicts. Both terms come from the
                    plan file: the same plan, the planning split and the `full` repair. It
                    says nothing about the evaluation split.

                    The ratio is unstable where the denominator is small, so the table
                    gives the number of plans under-predicted and the largest miss in
                    points first, then the median ratio over the plans predicted at
                    FLOOR_PP or more.

Usage (from thesis/):
    python scripts/allocation_table.py
===============================================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.jsonio import write_json  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    ORDER, cross_dir, plans_dir, spec, wiring_path,
)

FLOOR_PP = 0.5          # the ratio is also given over plans predicted at least this


def _admitted(key: str) -> int:
    """How many producers the admission test accepted for this network."""
    return len(json.loads(wiring_path(key).read_text())["admitted"])


def _per_seed_ratio(doc: dict) -> tuple[list, float | None]:
    """r_add within each checkpoint, then the median across checkpoints.

    Each checkpoint's prediction is the sum of its own single-layer damages for the
    plan's cuts, negative readings counted as zero as the allocator counts them; its
    realised damage is its own joint cut on the planning split. So no ratio mixes
    two checkpoints. With one checkpoint this is the plan's own ratio.
    """
    op = doc["operating_point"]
    grid = next(t for t in op["grid"] if t["penalty_budget_pp"] == op["penalty_budget_pp"])
    seeds = ["" if sd is None else str(sd) for sd in op["measure_seeds"]]
    damage = {}
    with open(ROOT / doc["provenance"]["sensitivity_source"]) as f:
        for r in csv.DictReader(f):
            damage[(r["seed"], r["layer"], int(r["keep"]))] = float(r["damage_pp"])
    ratios = []
    for sd, real in zip(seeds, grid["realised_damage_pp_per_seed"], strict=True):
        pred = sum(max(0.0, damage[(sd, it["conv_name"], int(it["keep_count"]))])
                   for it in doc["plan"])
        ratios.append(real / pred if pred > 0 else None)
    if len(seeds) == 1 and abs(pred - doc["predicted_damage_pp"]) > 1e-3:
        raise SystemExit(f"  ! the per-checkpoint prediction {pred:.4f} does not "
                         f"reproduce the plan's {doc['predicted_damage_pp']}")
    defined = [x for x in ratios if x is not None]
    return ratios, (statistics.median(defined) if defined else None)


def points(key: str, objective: str = "params") -> list[dict]:
    """Every committed plan of one objective, deduplicated on (budget, realised compression).

    Two filename tags can name one plan, so dedupe on what the plan IS, not
    on what it is called. Both quantities come from the plan artefact itself.
    """
    seen, rows = set(), []
    for p in sorted(plans_dir(key, objective).glob("plan_tau*.json")):
        doc = json.loads(p.read_text())
        op = doc["operating_point"]
        stamp = (op["penalty_budget_pp"], round(op["param_red_pct"], 4))
        if stamp in seen:
            continue
        seen.add(stamp)
        per_seed, r_add = _per_seed_ratio(doc)
        rows.append({
            "penalty_budget_pp": op["penalty_budget_pp"],
            "n_layers_cut": len(doc["plan"]),
            "param_red_pct": op["param_red_pct"],
            "predicted_damage_pp": doc["predicted_damage_pp"],
            "realised_damage_pp": op["realised_damage_pp"],
            # Undefined, not zero, where the prediction is non-positive.
            "r_add": r_add,
            "r_add_per_seed": per_seed,
            "measured_on": op.get("measured_on"),
            "measure_arm": op.get("measure_arm"),
        })
    rows.sort(key=lambda r: r["penalty_budget_pp"])
    return rows


def summarise(key: str, objective: str = "params") -> dict:
    rows = points(key, objective)
    if not rows:
        return {"model": key, "display_name": spec(key)["display"], "rows": []}
    # Matchedness is ASSERTED, not assumed. It is the one property that
    # makes r_add an additivity measurement rather than a split comparison.
    bad = [r for r in rows if r["measured_on"] != "planning"
           or r["measure_arm"] != "full"]
    if bad:
        raise SystemExit(
            f"  ! {key} ({objective}): {len(bad)} point(s) are not planning-split/full-arm, "
            "so the ratio would compare two different quantities")
    ratios = [r["r_add"] for r in rows if r["r_add"] is not None]
    above = [r["r_add"] for r in rows
             if r["r_add"] is not None and r["predicted_damage_pp"] >= FLOOR_PP]
    return {
        "model": key,
        "objective": objective,
        "display_name": spec(key)["display"],
        "n_admitted": _admitted(key),
        "n_points": len(rows),
        "layers_cut_min": min(r["n_layers_cut"] for r in rows),
        "layers_cut_max": max(r["n_layers_cut"] for r in rows),
        "param_red_min": min(r["param_red_pct"] for r in rows),
        "param_red_max": max(r["param_red_pct"] for r in rows),
        "predicted_min": min(r["predicted_damage_pp"] for r in rows),
        "predicted_max": max(r["predicted_damage_pp"] for r in rows),
        "realised_min": min(r["realised_damage_pp"] for r in rows),
        "realised_max": max(r["realised_damage_pp"] for r in rows),
        "gap_min": min(r["realised_damage_pp"] - r["predicted_damage_pp"] for r in rows),
        "gap_max": max(r["realised_damage_pp"] - r["predicted_damage_pp"] for r in rows),
        # The miss of largest size, signed: positive where the sum under-predicts.
        "gap_largest": max((r["realised_damage_pp"] - r["predicted_damage_pp"] for r in rows),
                           key=abs),
        "n_under": sum(r["realised_damage_pp"] > r["predicted_damage_pp"] for r in rows),
        "r_add_min": min(ratios), "r_add_max": max(ratios),
        "n_ratio_defined": len(ratios),
        "floor_pp": FLOOR_PP,
        "n_above_floor": len(above),
        "r_add_above_floor_min": min(above) if above else None,
        "r_add_above_floor_max": max(above) if above else None,
        "r_add_above_floor_median": statistics.median(above) if above else None,
        "rows": rows,
    }


def _rows_tex(tables: list[dict]) -> list[str]:
    out = []
    for t in tables:
        if not t["rows"]:
            continue
        out.append(
            f"{t['display_name']} & "
            f"${t['n_under']}$ of ${t['n_points']}$ & "
            f"${t['gap_largest']:+.2f}$ & "
            f"${t['r_add_above_floor_median']:.2f}$ \\\\")
    return out


def to_tex(tables: list[dict], tables_macs: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]", r"\centering\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        (r"\textbf{Network} & \textbf{\shortstack[r]{Plans the sum\\under-predicts}} & "
         r"\textbf{\shortstack[r]{Largest\\miss (pp)}} & "
         r"\textbf{\shortstack[r]{Realised over\\predicted, median}} \\"),
        r"\midrule",
        r"\multicolumn{4}{@{}l}{\emph{Parameter objective}} \\",
        *_rows_tex(tables),
        r"\addlinespace",
        r"\multicolumn{4}{@{}l}{\emph{Multiply-accumulate objective}} \\",
        *_rows_tex(tables_macs),
    ]
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Predicted against realised drop at every plan of each objective, "
        r"planning split, after the closed-form solve. The predicted drop is the sum of "
        r"the single-layer drops of a plan's cuts, the realised drop that of the cuts "
        r"made together; the miss is realised minus predicted, in points of the "
        r"network's own measure, so a positive miss means the sum under-predicted. The "
        r"largest miss is the one of largest size, with its sign. The last column is the median "
        r"over the plans predicted to drop at least " + f"${FLOOR_PP:g}" + r"\pp$, "
        r"since below that the ratio divides by almost nothing.}",
        r"\label{tab:res-allocation}", r"\end{table}",
    ]
    tex = "\n".join(lines)
    # An unbalanced $ produced a table that looked right in every other way
    # and would not have compiled. `check_tables.py` counts COLUMNS and says
    # nothing about math mode, so the generator checks its own output.
    for i, line in enumerate(tex.splitlines(), 1):
        if line.count("$") % 2:
            raise SystemExit(
                f"  ! unbalanced math mode on generated line {i}: {line[:90]}")
    return tex


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(ORDER))
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--tex-out", type=Path, default=None)
    args = ap.parse_args()

    tables = [summarise(k) for k in args.models]
    tables_macs = [summarise(k, "macs") for k in args.models]
    out = args.json_out or (cross_dir("derived_tables") /
                            "allocation_additivity.json")
    write_json(out, {
        "_produced_by": "scripts/allocation_table.py",
        "_warning": "DERIVED. Regenerate, never edit.",
        "quantity": "what the allocator recruits, and realised joint damage "
                    "over summed single-layer damage, both on the planning "
                    "split under the `full` arm",
        "models": {t["model"]: t for t in tables},
        "models_macs": {t["model"]: t for t in tables_macs},
    }, indent=1)

    tex = args.tex_out or (ROOT / "latex" / "sections" /
                           "generated" / "res_allocation_table.tex")
    tex.parent.mkdir(parents=True, exist_ok=True)
    tex.write_text(
        "% Generated from the experiment results; do not edit by hand.\n\n"
        + to_tex(tables, tables_macs) + "\n")

    for t in tables + tables_macs:
        if not t["rows"]:
            print(f"  {t['model']:<18} no committed plans")
            continue
        print(f"  {t['display_name']:<18} {t['objective']:<6} {t['n_points']:2d} points  "
              f"cuts {t['layers_cut_min']:2d}-{t['layers_cut_max']:2d} of "
              f"{t['n_admitted']:3d}  "
              f"r_add {t['r_add_min']:.2f}-{t['r_add_max']:.2f}x, "
              f"predicted >= {FLOOR_PP:g} pp: {t['r_add_above_floor_min']:.2f}-"
              f"{t['r_add_above_floor_max']:.2f}x over {t['n_above_floor']}")
    print(f"  wrote {out.relative_to(ROOT)}")
    print(f"  wrote {tex.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
