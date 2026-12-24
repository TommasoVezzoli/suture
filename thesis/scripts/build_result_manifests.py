"""
===============================================================================
File:               build_result_manifests.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        One `manifest.json` per network under `results_final/`, and the tree's
                    `README.md`.

                    A manifest lists what exists for a network: its checkpoint and dense
                    reference, the admitted producers, the score file, the sensitivity
                    tables, the plans, the measurements and the canonical operating points.
                    Every entry is found on disk and digested. Nothing is measured, and no
                    number appears that a committed file does not already hold.

                    The inputs of the method stay where they are (`pipeline/`, and
                    `results_final/simplecnn/sensitivity/`); the manifest names their path
                    and digest.

Usage (from thesis/):
    python scripts/build_result_manifests.py
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import (  # noqa: E402
    FINAL, ORDER, VARIANTS, allocated_dir,
    diagnostics_dir, ladder_csv_name, manifest_path,
    inputs_dir, model_dir, plan_digest, plan_of_cell, plans_dir,
    sensitivity_dir, sha256, spec,
)


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def _digest(p: Path) -> dict:
    return {"path": _rel(p), "sha256": sha256(p, short=12), "bytes": p.stat().st_size}


def _ladder_summary(path: Path) -> dict:
    """What one cell's CSV holds: its points, variants, seeds and compression.

    Reads; never recomputes.  `param_red_pct` is the realised compression the
    cell measured off the finished pruned network, which is the only
    compression the thesis ever prints.
    """
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {"rows": 0}
    # A point is keyed on (point, seed), not on `param_red_pct`.
    # The repaired variants can carry more parameters than `none` at the
    # identical plan, because the solve writes a bias vector onto consumers
    # that had none (a convolution followed by BatchNorm usually has bias=False);
    # how many depends on the plan (RESULT_MATRIX.md prints the range).
    # Keying on compression therefore split every cell into two "points" and
    # reported a complete variant set as incomplete.
    pts = {}
    for r in rows:
        key = (r["point"], r["seed"])
        e = pts.setdefault(key, {"variants": {}, "kind": r.get("point_kind", "")})
        e["variants"][r["arm"]] = round(float(r["param_red_pct"]), 6)
        if r["arm"] == "full":
            e["drop_solve"] = round(float(r["damage_pp"]), 4)
    return {
        "rows": len(rows),
        "measure": rows[0]["metric_name"],
        "baseline": float(rows[0]["baseline"]),
        "selector": rows[0].get("selection_metric"),
        "plan_selector": rows[0].get("plan_metric") or None,
        "points": [
            {"point": k[0], "seed": k[1] or None, "kind": v["kind"],
             # the compression the thesis prints is the REPAIRED variant's,
             # which is the conservative one; `none`'s is given beside it.
             "param_red_pct": v["variants"].get("full",
                                                next(iter(v["variants"].values()))),
             "param_red_pct_uncompensated": v["variants"].get("none"),
             "drop_pp_solve": v.get("drop_solve"),
             "variants": sorted(v["variants"],
                                key=lambda a: (a not in VARIANTS,
                                               VARIANTS.index(a) if a in VARIANTS else 0)),
             "complete": set(VARIANTS) <= set(v["variants"])}
            for k, v in sorted(pts.items())],
    }


def _cells(parent: Path, key: str) -> list[dict]:
    out = []
    if not parent.is_dir():
        return out
    name = ladder_csv_name(key)
    for d in sorted(parent.iterdir()):
        if not d.is_dir():
            continue
        csv_path = d / name
        rec = {"cell": _rel(d)}
        stamp = d / "cell.json"
        if stamp.is_file():
            st = json.loads(stamp.read_text())
            rec["stamp"] = {k: st.get(k) for k in
                            ("metric", "scores_sha256", "plan_metric", "l2",
                             "varcorr_sigma", "calib_batches", "calib_batch",
                             "selection_ablation")}
        if csv_path.is_file():
            rec.update(_ladder_summary(csv_path))
            rec["csv"] = _rel(csv_path)
        # Which plan produced these numbers. A committed cell's stamp does
        # not name it, so it is resolved on budget AND realised compression, and
        # a stamp that DOES name it must agree or this refuses to write.
        if d.name.startswith("budget_") and rec.get("points"):
            p = plan_of_cell(key, d, rec["points"][0]["param_red_pct"])
            digest = plan_digest(json.loads(p.read_text())["plan"])
            stamped = (json.loads(stamp.read_text()).get("plan_sha256")
                       if stamp.is_file() else None)
            if stamped is not None and stamped != digest:
                raise SystemExit(f"  ! {d}: its stamp names plan {stamped} but "
                                 f"its budget and compression resolve {_rel(p)} "
                                 f"[{digest}]. Refusing to write a manifest.")
            rec["plan"] = {"path": _rel(p), "plan_sha256": digest}
        out.append(rec)
    return out


def build(key: str) -> dict:
    sp = spec(key)
    md = model_dir(key)

    man: dict = {
        "model": key,
        "registry_name": sp["model"],
        "display_name": sp["display"],
        "task": sp["task"],
        "measure": sp["measure"],
        "trained_instances": sp["seeds"],
        "generated_by": "scripts/build_result_manifests.py",
    }

    # --- locked inputs, named where they live ------------------------------
    pdir = inputs_dir(key)
    inputs: dict = {"inputs_dir": _rel(pdir) if pdir.is_dir() else None,
                    "note": "the inputs are never copied; build_plan.py "
                            "resolves cell.json and prunable_<model>.json as "
                            "siblings of the CSV. SimpleCNN's are in "
                            "results_final/, the others in pipeline/"}
    if pdir.is_dir():
        for pat, label in (("sensitivity_*.csv", "sensitivity_table"),
                           ("filter_scores_*.json", "selector_panel"),
                           ("prunable_*.json", "wiring"),
                           ("dense_*.json", "planning_split_dense")):
            hits = [p for p in sorted(pdir.glob(pat))
                    if not p.name.endswith(".reachability.json")]
            if len(hits) == 1:
                inputs[label] = _digest(hits[0])
    man["inputs"] = inputs

    # --- the live sensitivity table ----------------------------------------
    sens: dict = {}
    primary = sensitivity_dir(key)
    if primary.is_dir():
        hits = sorted(primary.glob(f"sensitivity_{sp['model']}.csv"))
        if hits:
            sens["primary"] = _digest(hits[0])
            sens["primary_is_authoritative"] = bool(sp["sensitivity_in_results"])
        for arm_dir in sorted(p for p in primary.iterdir() if p.is_dir()):
            h = sorted(arm_dir.glob(f"sensitivity_{sp['model']}.csv"))
            if h:
                sens[f"variant_{arm_dir.name}"] = _digest(h[0])
    if not sens.get("primary") and inputs.get("sensitivity_table"):
        sens["primary"] = inputs["sensitivity_table"]
        sens["primary_is_authoritative"] = True
    man["sensitivity"] = sens

    # --- plans --------------------------------------------------------------
    def _plans(pl: Path):
        return ({"dir": _rel(pl),
                 "candidates": _digest(pl / "candidates.json")
                 if (pl / "candidates.json").is_file() else None,
                 "manifest": _digest(pl / "tau_curve_manifest.json")
                 if (pl / "tau_curve_manifest.json").is_file() else None,
                 "files": sorted(p.name for p in pl.glob("plan_*.json"))}
                if pl.is_dir() else None)
    man["plans"] = _plans(plans_dir(key))
    # The second allocation objective, only where it has been run, so a manifest
    # without it keeps its form.
    if plans_dir(key, "macs").is_dir():
        man["plans_macs"] = _plans(plans_dir(key, "macs"))

    # --- the measurement cells ----------------------------------------------
    man["measurements"] = {
        "allocated": _cells(allocated_dir(key), key),
    }
    if allocated_dir(key, objective="macs").is_dir():
        man["measurements"]["allocated_macs"] = _cells(
            allocated_dir(key, objective="macs"), key)

    # --- canonical operating points -----------------------------------------
    # The four the variant tables print: the mildest, the median, the upper
    # quartile and the deepest. Chosen on compression alone, so that no accuracy
    # is seen before the choice.
    pts = sorted({p["param_red_pct"]
                  for c in man["measurements"]["allocated"]
                  for p in c.get("points", [])})
    if pts:
        # These index the SORTED LIST OF MEASURED POINTS; they do not
        # interpolate a quantile. `int(0.75 * (n - 1))` coincides with the
        # conventional 75th-percentile position at some counts (n = 9) and
        # falls one below it at others (n = 10), so it has no quantile name
        # and the rule states the formula instead. The computation is not
        # changed: these four points were declared before the comparison and
        # moving them would re-select the chapter's tables.
        mid = pts[len(pts) // 2]
        deep = pts[max(0, int(0.75 * (len(pts) - 1)))]
        chosen = sorted({pts[0], mid, deep, pts[-1]})
        man["canonical_operating_points"] = {
            "rule": "four measured points chosen BY POSITION in the sorted "
                    "list of measured compressions, never by interpolating a "
                    "quantile: the mildest, the middle point (upper of the "
                    "two when the count is even), the point at index "
                    "floor(0.75 * (n - 1)), and the deepest. That index is "
                    "an upper-range preselected point and carries no quantile "
                    "name -- it coincides with the conventional 75th "
                    "percentile at some counts and sits one below it at "
                    "others. Selected on the compression axis alone, so no "
                    "accuracy is seen first",
            "purpose": "which four of N points the chapter's variant tables "
                       "print. NOT a headline and NOT the diagnostic points.",
            "param_red_pct": chosen,
        }

    # --- the diagnostic operating points -------------------------------------
    # The points the architecture profile and the propagation trace run at: the
    # most compressed whose loss is under 5 points, and the most compressed
    # under 10. The choice is on the loss, since a mild cut shows nothing and a
    # destroyed network shows noise; taking a maximum over the qualifying set
    # holds even where the loss is not monotone in compression.
    drops = {}
    for cell in man["measurements"]["allocated"]:
        for pt in cell.get("points", []):
            if pt.get("drop_pp_solve") is None:
                continue
            drops.setdefault(Path(cell["cell"]).name,
                             {"pr": pt["param_red_pct"], "d": []}
                             )["d"].append(pt["drop_pp_solve"])
    if drops:
        import statistics
        rows = [(v["pr"], statistics.median(v["d"]), c) for c, v in drops.items()]
        picked = {}
        for thr in (5.0, 10.0):
            ok = [r for r in rows if r[1] < thr]
            if ok:
                pr, d, cell = max(ok)
                picked[f"under_{int(thr)}pp"] = {
                    "cell": cell, "param_red_pct": pr,
                    "drop_pp_solve": round(d, 4)}
        man["diagnostic_operating_points"] = {
            "rule": "the MOST COMPRESSED allocated point whose solve accuracy "
                    "drop is still under the threshold; thresholds 5 and 10 "
                    "percentage points",
            "purpose": "where the architecture profile, activation propagation "
                       "and any cached bundle are measured.",
            "relation_to_the_headline":
                "NOT the headline. The thesis headline is ONE cell on ONE "
                "network, named with its figures in results_final/RESULTS.md; "
                "the deepest point of a network is a STRESS TEST, not the "
                "headline. budget_5.0 is NOT the headline on every network: "
                "the directory name is a PLANNING-split penalty budget, not a "
                "promise about evaluation loss, and on this model it may "
                "select a far deeper loss. The chapter's four-setting "
                "representative table uses `under_5pp` below, which IS an "
                "evaluation-loss rule.",
            "measure_variant": "full",
            "points": picked,
        }

    # --- diagnostics ----------------------------------------------------------
    dd = diagnostics_dir(key)
    man["diagnostics"] = ([_digest(p) for p in sorted(dd.glob("*.json"))]
                          if dd.is_dir() else [])

    # --- completeness of the variant matrix ---------------------------------
    missing = []
    for c in man["measurements"]["allocated"]:
        for p in c.get("points", []):
            if not p["complete"]:
                missing.append({"cell": c["cell"], "seed": p["seed"],
                                "param_red_pct": p["param_red_pct"],
                                "have": p["variants"],
                                "missing": [v for v in VARIANTS
                                            if v not in p["variants"]]})
    man["variant_matrix"] = {
        "required": VARIANTS,
        "complete": not missing,
        "incomplete_points": missing,
    }
    return man


README = """\
# `results_final/`: the measured evidence, one directory per network

Every number the thesis prints is stated in [`RESULTS.md`](RESULTS.md) or in a generated table it
names. This file says where a result is; `RESULTS.md` says what it means.

```
results_final/
  RESULTS.md                     every number the thesis prints, with its source
  <network>/                     simplecnn, resnet20, yolo_nas_pose_n, rfdetr_large
    manifest.json                what exists for this network, with file digests
    sensitivity/                 the single-layer measurements; `none/` and `mean_shift/` hold the
                                 same grid under those two variants
    plans/                       candidates.json and one plan_tau<t>.json per accuracy target
    allocated/budget_<b>/        one directory per measured plan: a CSV row per repair variant
    diagnostics/                 conditional covariance and other measurements without a score
  cross_model/
    conditional_predictability/  recovery_table_<network>.{json,md}
    derived_tables/              the tables the scripts compute from the measurements
  _migration/                    where files recorded under an older path are now
```

## Finding a result

Start from `<network>/manifest.json`. It names the pretrained source, the dense reference, the filter
scores, every sensitivity table, every plan, and every measured plan with the repair variants it has.

## Reading it correctly

- **Operation counts are not in the CSV files.** Their `macs_*` and `mac_*_red_pct` columns come from
  a simpler counter used during the runs. Every operation count and reduction the thesis prints comes
  from `cross_model/derived_tables/mac_costs.json`.
- **The planning split is not the evaluation split.** Sensitivity tables and `candidates.json` are
  measured on images used to choose the plans. Reported scores come from `allocated/`.
- **Paths go through `thesis/results_layout.py`.** It is the only module that knows this layout. A
  result records the plan file it ran and that record is never rewritten, so
  `results_layout.resolve_legacy` maps an older path to the current one, using
  `_migration/mapping.json`.
- **The inputs exist once.** The sensitivity tables of ResNet-20 and both detectors are in
  `../pipeline/`; SimpleCNN's are in `simplecnn/sensitivity/`. Each manifest gives the path and the
  digest.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=ORDER)
    ap.add_argument("--no-readme", action="store_true")
    args = ap.parse_args()

    for key in args.models:
        man = build(key)
        out = manifest_path(key)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(man, indent=1) + "\n")
        vm = man["variant_matrix"]
        n_pts = sum(len(c.get("points", [])) for c in man["measurements"]["allocated"])
        print(f"  {key:<16} {n_pts:>3} allocated point(s), variant matrix "
              f"{'COMPLETE' if vm['complete'] else str(len(vm['incomplete_points'])) + ' incomplete'}"
              f" -> {_rel(out)}")

    if not args.no_readme:
        (FINAL / "README.md").write_text(README)
        print(f"  wrote {_rel(FINAL / 'README.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
