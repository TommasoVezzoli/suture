"""
===============================================================================
File:               operating_point_variants.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Every repair variant at the canonical operating points, as JSON. Its
                    readers and column labels serve the other table scripts.

                    All the variants are shown in a fixed order, and the recovered share is
                    always the plain solve's, whether or not another variant scored higher.
                    The points are chosen on compression alone (the mildest, the median, the
                    upper quartile and the deepest), so no score enters the choice; the
                    manifest records them.

Usage (from thesis/):
    python scripts/operating_point_variants.py
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import (  # noqa: E402
    ORDER, VARIANTS, allocated_dir, cross_dir,
    ladder_csv_name, manifest_path, spec,
)

PRIMARY = "full"          # declared in advance, never chosen after the fact
# Two-line headers, and they are not cosmetic: on one line the variant table
# nearly fills the 455.24 pt text block (439.33 pt with the earlier, shorter labels,
# measured with \savebox, never estimated).
TEX_LABEL = {"none": r"No\\repair", "mean_shift": r"Mean\\shift",
             "mean_var": r"Mean and\\variance", "full": r"Solve",
             "full_var": r"Solve with\\variance"}


def _collect(key: str, objective: str = "params", base: Path | None = None) -> dict:
    """Every allocated row, keyed (CELL, seed) -> {variant: (metric, params)}.

    `base` reads the `budget_*` cells of another directory (the plans built for
    the other variants, `variant_built_plans.py`) through this same reader.

    Keyed on the cell, not on `param_red_pct`.  The repaired variants
    carry a few hundred more parameters than `none` at the identical plan --
    the solve writes a bias vector onto consumers that had none -- so grouping
    by compression splits one operating point into two, each holding a
    different subset of the variants.  That silently emptied the recovered
    column, whose denominator needs `none` and a repaired variant from the SAME
    point.
    """
    out, dense, params = {}, {}, {}
    root = base if base is not None else allocated_dir(key, objective=objective)
    for path in sorted(glob.glob(str(Path(root) / "budget_*" / ladder_csv_name(key)))):
        cell = Path(path).parent.name
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("point_kind") != "allocated":
                    continue
                dense[r.get("seed", "")] = float(r["baseline"])
                out.setdefault((cell, r.get("seed", "")), {})[r["arm"]] = (
                    float(r["metric"]), round(float(r["param_red_pct"]), 6))
                params.setdefault((cell, r.get("seed", "")), {})[r["arm"]] = int(r["params"])
    # `params`: each variant's absolute parameter count, for a table that prints totals.
    return {"rows": out, "dense": dense, "params": params}


def _mac_by_cell(key: str, objective: str = "params") -> dict[str, float]:
    """The multiply-accumulate reduction at each cell, from the MAC table.

    Keyed on the CELL, like everything else here, never on `param_red_pct`:
    the repaired variants carry more parameters than the uncompensated one at
    the same cut, so compression is not a key. Absent table -> no column, which
    is why this returns {} rather than raising: the accuracy tables must not
    stop regenerating because a cost measurement has not been run.
    """
    path = cross_dir("derived_tables") / "mac_costs.json"
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text())
    rec = doc.get("models", {}).get(key, {})
    # `_collect` keys a cell by its directory NAME. A cost counts only if it was
    # measured on the plan the cell holds now: a re-run reuses the directory name.
    out = {}
    for p in rec.get("points" if objective == "params" else f"points_{objective}", []):
        stamp = ROOT / p["cell"] / "cell.json"
        if stamp.is_file() and p.get("plan_sha256") == json.loads(
                stamp.read_text()).get("plan_sha256"):
            out[Path(p["cell"]).name] = p["mac_red_pct"]
    return out


def table(key: str) -> dict:
    man = json.loads(manifest_path(key).read_text())
    macs = _mac_by_cell(key)
    canon = man.get("canonical_operating_points", {}).get("param_red_pct", [])
    data = _collect(key)
    sp = spec(key)

    rows = []
    for target in canon:
        # The compression a point is identified by is the PRIMARY variant's,
        # which is the conservative one and the one the thesis prints.
        members = [(k, v) for k, v in data["rows"].items()
                   if PRIMARY in v and abs(v[PRIMARY][1] - target) < 1e-6]
        if not members:
            continue
        per_variant: dict[str, list] = {}
        recov: dict[str, list] = {}
        drop: dict[str, list] = {}
        for (_cell, seed), arms in members:
            base = data["dense"][seed]
            # REFUSE rather than substitute the dense metric. Falling back to
            # `base` makes `lost` zero, which the guard below then turns into a
            # silently absent recovery column -- and recovery is the column the
            # chapter leans on hardest.
            if "none" not in arms:
                raise SystemExit(
                    f"  ! {_cell} seed {seed!r} has no `none` arm, so the "
                    f"recovery denominator is undefined. Recovery is the share "
                    f"of the UNREPAIRED loss the solve returns; run the `none` "
                    f"arm for this cell (scripts/fill_variant_matrix.py) "
                    f"rather than reporting the column without it.")
            none = arms["none"][0]
            lost = base - none
            for v, (m, _p) in arms.items():
                per_variant.setdefault(v, []).append(m)
                drop.setdefault(v, []).append(100.0 * (base - m))
                if lost > 0:
                    recov.setdefault(v, []).append(100.0 * (m - none) / lost)
        # One cut, so one multiply-accumulate count, shared by every variant
        # and by every trained instance of this point.
        mac = sorted({macs[c] for (c, _s), _v in members if c in macs})
        rows.append({
            "param_red_pct": target,
            "mac_red_pct": mac[0] if len(mac) == 1 else None,
            "n_instances": len({s for (_c, s), _v in members}),
            "metric": {v: float(np.median(x)) for v, x in per_variant.items()},
            "task_recovery_pct": {v: float(np.median(x)) for v, x in recov.items()},
            "drop_pp": {v: float(np.median(x)) for v, x in drop.items()},
            # How far the trained instances disagree on each variant's loss:
            # null with one instance, where it is undefined.
            "drop_spread_pp": ({v: float(max(x) - min(x)) for v, x in drop.items()}
                               if len(members) > 1 else None),
            "missing": [v for v in VARIANTS if v not in per_variant],
        })
    return {
        "model": key, "display_name": sp["display"], "measure": sp["measure"],
        "dense": sorted(set(data["dense"].values())),
        "primary_variant": PRIMARY,
        "primary_note": "declared in advance; the recovered share is the plain "
                        "solve's at every point, whether or not the "
                        "variance-corrected variant scored higher there",
        "point_selection": man.get("canonical_operating_points", {}).get("rule"),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=ORDER)
    args = ap.parse_args()

    out = cross_dir("derived_tables") / "operating_point_variants.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tables = {k: table(k) for k in args.models}
    out.write_text(json.dumps(tables, indent=1) + "\n")

    for k, t in tables.items():
        miss = sorted({v for r in t["rows"] for v in r["missing"]})
        print(f"  {t['display_name']:<18} {len(t['rows'])} canonical point(s)"
              + (f", still absent: {', '.join(miss)}" if miss else ", complete"))
    print(f"  wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
