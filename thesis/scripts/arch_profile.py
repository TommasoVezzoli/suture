"""
===============================================================================
File:               arch_profile.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Where the saving of a plan comes from: parameters and
                    multiply-accumulates of every convolution and linear layer, dense and
                    pruned, at one committed operating point.

                    Nothing is evaluated or repaired. It runs two forward passes on zeros,
                    with the surgery in between.

                    Writes `results_final/<model>/diagnostics/arch_profile_<cell>.json`,
                    which the figures read.

Usage (from thesis/):
    python scripts/arch_profile.py --model resnet20
    python scripts/arch_profile.py --model rfdetr_large --budget 7.5 --device cuda
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import (  # noqa: E402
    allocated_dir, diagnostics_dir, ladder_csv_name, manifest_path, spec,
)


def _fill_module():
    s = importlib.util.spec_from_file_location(
        "fillvm", ROOT / "scripts" / "fill_variant_matrix.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _diagnostic_budgets(key: str) -> list[str]:
    """The two operating points the diagnostics run at, read off the manifest: the
    most compressed allocated point whose solve loses under 5 points on the
    evaluation split, and the most compressed under 10.

    The choice is on the accuracy drop: a diagnostic at a mild cut shows nothing,
    and one at a destroyed network shows noise. The number in a cell's directory
    name is a penalty budget on the planning split, not this drop.
    """
    man = json.loads(manifest_path(key).read_text())
    pts = (man.get("diagnostic_operating_points") or {}).get("points") or {}
    if not pts:
        raise SystemExit(f"  ! no diagnostic points for {key}; run "
                         f"scripts/build_result_manifests.py")
    out = []
    for v in pts.values():
        b = v["cell"].split("_", 1)[1]
        if b not in out:
            out.append(b)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--budget", default=None,
                    help="one allocated cell; the default is both diagnostic "
                         "points from the manifest -- the most compressed "
                         "point under a 5 pp solve drop and the most "
                         "compressed under 10 pp")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    key = args.model
    sp = spec(key)
    budgets = [args.budget] if args.budget else _diagnostic_budgets(key)
    rc = 0
    for budget in budgets:
        rc |= _one(key, sp, budget, args)
    return rc


def _one(key, sp, budget, args) -> int:
    import torch
    from suture.algo.pruning import apply_plan_surgery
    from thesis.engine import registry as R
    from thesis.engine.selection import apply_panel, load_panel, panel_for_seed
    from thesis.engine.layer_profile import layer_costs

    cell = allocated_dir(key, budget)
    if not cell.is_dir():
        raise SystemExit(f"  ! no such cell: {cell}")
    stamp = json.loads((cell / "cell.json").read_text())
    rows = list(csv.DictReader((cell / ladder_csv_name(key)).open()))
    # The FIRST trained instance, since a structural profile does not vary with
    # the trained weights except through the panel, which is per instance.
    seed = next((int(r["seed"]) for r in rows if r["seed"]), None)
    ref = next(r for r in rows if r["arm"] == "full"
               and (r["seed"] or None) == (None if seed is None else str(seed)))

    fv = _fill_module()
    plan_path = fv._find_plan(key, cell, round(float(ref["param_red_pct"]), 6))
    panel_path = fv._find_panel(stamp["scores_sha256"])
    plan_doc = json.loads(plan_path.read_text())

    rspec = R.get(sp["model"])
    example = torch.zeros(rspec.input_size, device=args.device)

    model = rspec.build(seed=seed, device=args.device)
    model.eval()
    dense = layer_costs(model, example)
    # `verify`, not `module_costs`: a committed profile must be REFUSED if
    # its partition disagrees with `flops.aten_macs`, the multiply-accumulate
    # authority, or if parameter coverage is not 100 %.
    from thesis.engine.module_costs import verify
    whole_dense = verify(model, rspec.input_size, device=args.device)
    # Captured BEFORE surgery: `model` is narrowed in place below, so a
    # parameter count taken afterwards is the pruned one and a coverage
    # ratio built on it reads above 100 %.
    import torch.nn as _nn
    _dense_convlin = sorted(n for n, mo in model.named_modules()
                            if isinstance(mo, (_nn.Conv2d, _nn.ConvTranspose2d, _nn.Linear)))
    _dense_whole_params = int(sum(p.numel() for p in model.parameters()))

    plan = apply_panel(plan_doc["plan"], panel_for_seed(load_panel(panel_path), seed),
                       stamp["metric"])
    # One consumer state shared across the plan, and the consumer specs passed
    # whole:
    #   * a per-item loop re-slices a consumer fed by a SECOND pruned producer
    #     against the original axis instead of the one the first cut left;
    #   * a spec carries `offset`, `length`, `kind` and, on SimpleCNN's folded
    #     convolution-to-linear edge, `patch` -- flattening it to a name cut 1
    #     input feature where fc1 owns 64 per conv2 channel.
    # `apply_plan_surgery` handles both; see its docstring.
    apply_plan_surgery(model, plan, device=args.device)
    pruned = layer_costs(model, example)
    whole_pruned = verify(model, rspec.input_size, device=args.device)

    by = {r["layer"]: r for r in pruned}
    # The RETAINED WIDTH is read off the plan, never inferred from the
    # parameter ratio. A producer whose INPUT was also cut loses parameters on
    # both axes, so `c_out * params_pruned / params` understates its retained
    # width -- measured wrong at 8 of 16 pruned layers on YOLO-NAS-Pose-N, with
    # every number plausible and nothing raising.
    keep_of = {i["conv_name"]: len(i["keep"]) for i in plan}
    records = []
    for r in dense:
        p = by.get(r["layer"])
        records.append({**r,
                        "params_pruned": (p or {}).get("params", 0),
                        "macs_pruned": (p or {}).get("macs", 0),
                        "is_producer": r["layer"] in keep_of,
                        "keep_count": keep_of.get(r["layer"])})

    # No whole-model reduction is computed here: `layer_costs` covers convolutions
    # and linear layers only, so normalisation parameters are missing from both sides,
    # and the biases the solve adds are not counted. The cell measured the whole
    # reduction on the finished network, and it is quoted from there.
    out = diagnostics_dir(key)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"arch_profile_budget_{budget}.json"
    doc = {
        "model": key, "display_name": sp["display"], "seed": seed,
        "cell": str(cell.relative_to(ROOT)),
        "plan": str(plan_path.relative_to(ROOT)),
        "selector": {"metric": stamp["metric"],
                     "scores_sha256": stamp["scores_sha256"]},
        "input_size": list(rspec.input_size),
        "param_red_pct_cell": float(ref["param_red_pct"]),
        "note": "structural only: no repair is run, so the bias vectors the "
                "solve writes onto consumers that had none are NOT counted here. "
                "The cell's own parameter count is the one the thesis prints.",
        "totals": {
            "params_dense_weighted_layers": sum(r["params"] for r in records),
            "params_pruned_weighted_layers": sum(r["params_pruned"] for r in records),
            # quoted from the cell, never recomputed -- see the note above
        "param_red_pct_whole_model_from_cell": float(ref["param_red_pct"]),
        "params_whole_model_from_cell": int(ref["params"]),
            "macs_dense": sum(r["macs"] for r in records),
            "macs_pruned": sum(r["macs_pruned"] for r in records),
        },
        # THE COMPLETE ACCOUNTING, and the one to quote. `totals` above is
        # hook-based and covers only traced Conv2d/Linear layers: on
        # RF-DETR-Large that is 116 of 180 modules, 83.74 % of the parameters
        # and 47.103 G of the 62.783 G. These figures cover 100 % of the
        # parameters and partition the ATen-level multiply-accumulate total
        # exactly, attention included. Both are written for one release so they
        # can be diffed; `totals` goes when nothing reads it.
        "whole_model": {
            "params_dense": whole_dense["params_total"],
            "params_pruned": whole_pruned["params_total"],
            "macs_dense": whole_dense["macs_total"],
            "macs_pruned": whole_pruned["macs_total"],
            "param_red_pct": round(100.0 * (1 - whole_pruned["params_total"]
                                            / whole_dense["params_total"]), 4),
            "mac_red_pct": round(100.0 * (1 - whole_pruned["macs_total"]
                                          / whole_dense["macs_total"]), 4),
            "coverage_dense": whole_dense["coverage"],
            "coverage_pruned": whole_pruned["coverage"],
            "per_module_params_dense": whole_dense["params"],
            "per_module_macs_dense": whole_dense["macs"],
            "per_module_params_pruned": whole_pruned["params"],
            "per_module_macs_pruned": whole_pruned["macs"],
        },
        "layers": records,
    }
    t = doc["totals"]
    removed = t["params_dense_weighted_layers"] - t["params_pruned_weighted_layers"]
    # Over weighted layers only -- the profile's own denominator.
    t["param_red_pct_weighted_layers"] = 100 * removed / t["params_dense_weighted_layers"]
    t["mac_red_pct"] = 100 * (1 - t["macs_pruned"] / t["macs_dense"])
    t["denominator_note"] = (
        "param_red_pct_weighted_layers is over Conv2d and Linear parameters "
        "ONLY, in both numerator and denominator, and is NOT comparable with "
        "any figure the thesis prints. The comparable whole-model reduction is "
        "param_red_pct_whole_model_from_cell, quoted from the cell that "
        "measured it off the finished pruned network.")

    # COVERAGE. `layer_costs` hooks modules, so a layer is recorded only if its
    # __call__ actually fires in one traced forward pass.  That is not every
    # weighted layer: nn.MultiheadAttention runs its projections functionally,
    # so its out_proj never fires, and the attention products are no module at
    # all.  Recorded here so no reader can mistake these totals for whole-model
    # ones -- on RF-DETR-Large the profile sees 116 of 180 Conv/Linear modules
    # and 83.7 % of the parameters.
    _seen = {r["layer"] for r in records}
    t["coverage"] = {
        "conv_linear_modules_in_model": len(_dense_convlin),
        "modules_traced": len(_seen),
        "modules_not_traced": [n for n in _dense_convlin if n not in _seen],
        "params_traced": t["params_dense_weighted_layers"],
        "params_whole_model": _dense_whole_params,
        "params_coverage_pct": round(100.0 * t["params_dense_weighted_layers"] / _dense_whole_params, 2),
        "note": "macs_dense here counts only the traced Conv2d and Linear layers. "
                "It is not the count the thesis prints, which is in "
                "results_final/cross_model/derived_tables/mac_costs.json and "
                "also counts attention products. On RF-DETR-Large the two differ "
                "by about 15.7 G.",
    }
    path.write_text(json.dumps(doc, indent=1) + "\n")

    print(f"  {sp['display']} at budget {budget}, {len(plan)} pruned layer(s)")
    print(f"  {len(records)} weighted layer(s): "
          f"{sum(1 for r in records if r['kind'] == 'conv')} conv, "
          f"{sum(1 for r in records if r['kind'] == 'linear')} linear")
    t = doc["totals"]
    print(f"  parameters -{t['param_red_pct_weighted_layers']:.3f} % over the "
          f"{t['params_dense_weighted_layers']:,} weighted-layer parameters "
          f"(NOT the thesis's denominator)")
    print(f"  the comparable whole-model figure is the CELL's: "
          f"-{t['param_red_pct_whole_model_from_cell']:.3f} %")
    print(f"  multiply-accumulates -{t['mac_red_pct']:.3f} % (weighted layers)")
    print(f"  wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
