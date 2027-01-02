"""
===============================================================================
File:               build_plan.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Choose how much of each layer to prune. The measured single-layer
                    damages (`sensitivity.py`) become the options of a multiple-choice
                    knapsack: an option's cost is what the cut removes, its penalty the
                    damage measured for it, and `suture.algo.allocation.spdy_allocate`
                    picks at most one option per layer under a penalty budget. The plan is
                    written as JSON for `ladder.py`.

                    There are two ways to fix the operating point:

                      --budget            spend a given penalty budget. The budget bounds
                                          the sum of single-layer damages, and the joint
                                          cut usually costs more than that sum.
                      --target-damage-pp  build a plan at each budget of a grid, cut,
                                          repair and evaluate each one, and keep the most
                                          compressed whose measured damage is within the
                                          target.

                    Both use the planning split only. A plan chosen on the evaluation split
                    would report its own selection, so a table measured there, or one that
                    does not say where it was measured, is refused
                    (`docs/PROTOCOL.md` §2.6).

                    The criterion and the score file the table was measured with are read
                    from its `cell.json` and written into the plan, so `ladder.py` can
                    refuse to run the plan with other filters. The planning split is
                    labelled: the repair reads no labels, the choice of plan does.

Usage:
    # an accuracy target, met on the planning split
    python scripts/build_plan.py --model resnet20 \
        --sensitivity sensitivity_resnet20.csv --target-damage-pp 1.0 \
        --metric obc_greedy --scores filter_scores_resnet20.json \
        --ridge-form relative --device cuda --out plan.json

    # a penalty budget
    python scripts/build_plan.py --model resnet20 \
        --sensitivity sensitivity_resnet20.csv --budget 10 --out plan.json
===============================================================================
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def P(*a):
    print(*a, file=sys.stderr, flush=True)


def main() -> int:
    from thesis.engine.compensation import LEGACY_RIDGE_FORM
    from suture.engine.ranking import RIDGE_FORMS
    from thesis.engine.sensitivity import _seeds_for
    from suture.algo.allocation import spdy_allocate
    from suture.algo.scoring import resolve_keep_count
    from thesis.engine import registry as R

    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--model", required=True, choices=R.available())
    ap.add_argument("--sensitivity", required=True,
                    help="the damage table from scripts/sensitivity.py")
    ap.add_argument("--budget", type=float, default=None,
                    help="total summed single-layer damage allowed, in pp. The "
                         "joint cut usually costs more than the sum. Mutually "
                         "exclusive with --target-damage-pp.")
    ap.add_argument("--target-damage-pp", type=float, default=None,
                    help="the accuracy target: keep the most compressed candidate "
                         "whose measured damage is within this many pp. Every "
                         "candidate is measured on the planning split.")
    ap.add_argument("--budget-grid", nargs="+", type=float, default=None,
                    help="the penalty budgets --target-damage-pp searches over "
                         "(default: ten multiples of the target, 0.02 to 1.5). "
                         "Each one is allocated and measured.")
    ap.add_argument("--l2", type=float, default=1e-3,
                    help="the repair's ridge coefficient for --target-damage-pp's "
                         "measured candidates. Must match the run that will "
                         "report at this operating point.")
    ap.add_argument("--ridge-form", default=None, choices=list(RIDGE_FORMS),
                    help="how --l2 sets the ridge (suture.engine.ranking.RIDGE_FORMS). "
                         "Required with --target-damage-pp, and refused unless it "
                         "is the sensitivity table's own")
    ap.add_argument("--measure-arm", default="full",
                    help="the repair each --target-damage-pp candidate is measured "
                         "under; use the one that will be reported.")
    ap.add_argument("--allow-eval-split-provenance", action="store_true",
                    help="build the plan from a table measured on the evaluation "
                         "split, which is refused by default. The plan is stamped "
                         "`proto: A`; its accuracy is biased by its own selection.")
    ap.add_argument("--penalty-step", default="0.01",
                    help="knapsack step, in the units of the penalty column. "
                         "Should be at or below the noise of that column. 'auto' "
                         "takes the median option / 20. A step coarser than the "
                         "median option is refused.")
    ap.add_argument("--layers", nargs="*", default=None,
                    help="allocate over these producers only. The others are "
                         "dropped before the allocator sees the table, and the "
                         "restriction is recorded in the plan.")
    ap.add_argument("--layers-from-reachability", default=None,
                    help="a <panel>.reachability.json from `filter_scores.py "
                         "--dry-run`: take the allow-list as the producers on which "
                         "--reachable-for can be computed. Not with --layers.")
    ap.add_argument("--reachable-for", default=None,
                    help="the criterion --layers-from-reachability is read for: "
                         "the one the plan will be cut with. Default: the table's.")
    ap.add_argument("--wiring", default=None,
                    help="prunable_<model>.json from the sensitivity run. Default: "
                         "beside --sensitivity. Falls back to re-tracing the model.")
    ap.add_argument("--seed", type=int, default=None,
                    help="which seed's rows to allocate on (default: pool every seed "
                         "by taking the median damage per (layer, ratio)). The "
                         "checkpoints candidates are measured on are --measure-seeds.")
    ap.add_argument("--measure-seeds", nargs="*", type=int, default=None,
                    help="which checkpoints --target-damage-pp measures each "
                         "candidate on; the median decides. Default: every "
                         "checkpoint the model has.")
    ap.add_argument("--metric", default=None,
                    help="the criterion the candidates are cut with. Default: the "
                         "one the sensitivity table was measured with; any other "
                         "is refused.")
    ap.add_argument("--scores", default=None,
                    help="the score file from scripts/filter_scores.py, required "
                         "for any criterion but 'l2' and 'wvr'. Its digest must "
                         "match the one the sensitivity run recorded.")
    ap.add_argument("--candidates-out", default=None,
                    help="write the measured candidates to this JSON. They do not "
                         "depend on the target, so one measurement serves every "
                         "target.")
    ap.add_argument("--candidates", default=None,
                    help="read the candidates from a --candidates-out file instead "
                         "of measuring them. Refused if they were measured under "
                         "other settings.")
    ap.add_argument("--objective", default="params", choices=("params", "macs"),
                    help="what the knapsack maximises at the damage budget: "
                         "parameters removed, or whole-network multiply-accumulates "
                         "removed, read from the single_layer_macs_<model>.csv "
                         "beside the sensitivity table "
                         "(thesis/scripts/single_layer_macs.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--timeout", type=float, default=None)
    args = ap.parse_args()

    if (args.budget is None) == (args.target_damage_pp is None):
        raise SystemExit(
            "give exactly ONE operating-point rule:\n"
            "  --budget              spend a predicted penalty budget\n"
            "  --target-damage-pp    the most compressed candidate whose measured "
            "damage meets an accuracy target")

    sens_path = Path(args.sensitivity)
    rows = list(csv.DictReader(sens_path.open()))
    if not rows:
        raise SystemExit(f"{sens_path} is empty.")
    arms = {r["arm"] for r in rows}
    if len(arms) > 1:
        raise SystemExit(f"  ! {sens_path} mixes arms {sorted(arms)}. Two arms' "
                         f"tables are two tables; allocate on one.")
    arm = arms.pop()
    # The criterion is read from the table, never declared again here, and written
    # into the plan: options measured on one set of filters and cut on another
    # would still line up column by column.
    metrics = {r.get("selection_metric") or "l2" for r in rows}
    if len(metrics) > 1:
        raise SystemExit(f"  ! {sens_path} mixes selection metrics "
                         f"{sorted(metrics)}. Two selections are two tables; "
                         f"allocate on one.")
    selection_metric = metrics.pop()
    # Which score file those keep-sets came from is recorded in the run's own stamp.
    sens_cell_path = sens_path.parent / "cell.json"
    sens_cell = (json.loads(sens_cell_path.read_text())
                 if sens_cell_path.is_file() else None)
    scores_sha256 = (sens_cell or {}).get("scores_sha256")
    # The ridge the table's repaired cuts were measured under.
    table_ridge = ((sens_cell or {}).get("l2"),
                   (sens_cell or {}).get("ridge_form", LEGACY_RIDGE_FORM))

    # --- where the table was measured -----------------------------------------
    # A stamp that records no split is read as the evaluation split.
    prov = (sens_cell or {}).get("split_provenance")
    prov_role = (prov or {}).get("role") or "evaluation"
    if prov_role != "planning":
        why = ("does not record which split it was measured on"
               if prov is None else
               f"records the {prov_role!r} role")
        if not args.allow_eval_split_provenance:
            raise SystemExit(
                f"  ! REFUSED: {sens_cell_path} {why}.\n"
                f"    A plan built from it would be chosen on the split it is "
                f"scored on (docs/PROTOCOL.md §2.6).\n"
                f"    Measure the table again with `scripts/sensitivity.py --split "
                f"planning` (the default), or pass --allow-eval-split-provenance "
                f"to study that bias.")
        P(f"  --allow-eval-split-provenance: {sens_cell_path} {why}. The plan is "
          f"\n    stamped `proto: A` and its accuracy is biased by its selection.")
    else:
        P(f"  table measured on {prov['n_images']} images of {prov['split_name']} "
          f"[{prov.get('sha256')}], split seed {prov.get('split_seed')}")
    # `proto` in the plan file: "B" when the table was measured on the planning
    # split, "A" when on the evaluation split.
    proto = "B" if prov_role == "planning" else "A"
    if selection_metric != "l2" and not scores_sha256:
        P(f"  ! {sens_path} was selected by {selection_metric!r} but "
          f"{sens_cell_path} records no panel digest. The plan will carry the "
          f"metric with no provenance for the scores behind it.")
    P(f"  selection {selection_metric!r}"
      + (f" [panel {scores_sha256}]" if scores_sha256 else ""))

    # --- the candidates are cut with the table's own criterion ----------------
    # Otherwise the penalties would refer to one set of filters and the measured
    # damage to another, and nothing would fail.
    from thesis.engine.selection import (
        NATIVE_METRICS, apply_panel, load_panel, panel_digest, panel_for_seed)

    measure_metric = args.metric or selection_metric
    if measure_metric != selection_metric:
        raise SystemExit(
            f"  ! --metric {measure_metric!r} disagrees with the sensitivity "
            f"table's {selection_metric!r}. The table's per-layer options were "
            f"MEASURED under its own selector; realising them under another one "
            f"is a different cut at the same channel counts. Drop --metric, or "
            f"rebuild the table.")
    panel = panel_sha = None
    if args.scores:
        panel_path = Path(args.scores)
        if not panel_path.is_file():
            raise SystemExit(f"--scores: no such file {panel_path}")
        panel, panel_sha = load_panel(panel_path), panel_digest(panel_path)
        if panel.get("model") != args.model:
            raise SystemExit(f"--scores was computed for {panel.get('model')!r}, "
                             f"not {args.model!r}.")
        if scores_sha256 and panel_sha != scores_sha256:
            raise SystemExit(
                f"  ! --scores digest {panel_sha} is not the panel the sensitivity "
                f"table was measured with ({scores_sha256}). Scores "
                f"recomputed on another device can reorder a near tie and "
                f"change which filters survive.")
        P(f"  candidates are cut with panel {panel_path} [{panel_sha}]")
    elif measure_metric not in NATIVE_METRICS:
        # A --budget build cuts nothing, so only the measured route needs the file.
        if args.target_damage_pp is not None:
            raise SystemExit(
                f"  ! the table was selected by {measure_metric!r}, which is not one "
                f"of the weight-only scorers {list(NATIVE_METRICS)} and so cannot be "
                f"scored inside the surgery. --target-damage-pp cuts each "
                f"candidate, so it needs the panel: pass --scores "
                f"(digest {scores_sha256}).")
        P(f"  the table was selected by {measure_metric!r} and no --scores was "
          f"given. --budget cuts nothing, but ladder.py will "
          f"need --metric {measure_metric} --scores <panel>.")
    if args.seed is not None:
        rows = [r for r in rows if r["seed"] == str(args.seed)]
        if not rows:
            raise SystemExit(f"no rows for --seed {args.seed} in {sens_path}.")

    # --- wiring: the same records the sensitivity run cut and forwarded --------
    wiring_path = Path(args.wiring) if args.wiring else \
        sens_path.parent / f"prunable_{args.model}.json"
    if wiring_path.is_file():
        wiring = {it["conv_name"]: it
                  for it in json.loads(wiring_path.read_text())["admitted"]}
        P(f"  wiring from {wiring_path} ({len(wiring)} admitted producers)")
    else:
        P(f"  {wiring_path} absent — re-tracing {args.model} "
          f"(cuts and runs every candidate layer)")
        spec = R.get(args.model)
        model = spec.build(seed=args.seed, device=args.device)
        wiring = {it["conv_name"]: it
                  for it in spec.prunable_set(model, device=args.device)}

    # --- the (cost, penalty) tables the knapsack takes -------------------------
    # cost    = parameters the cut removed, counted by the surgery.
    # penalty = the measured single-layer damage in pp, after the repair.
    by_layer: dict[str, dict[float, list[dict]]] = collections.defaultdict(
        lambda: collections.defaultdict(list))
    for r in rows:
        by_layer[r["layer"]][float(r["ratio"])].append(r)

    # --- the multiply-accumulate objective's cost column -------------------------
    # From `aten_macs`, not the table's own `macs_total_removed`: that column comes
    # from module hooks, which miss the attention products.
    macs_cost = macs_source = macs_sha = None
    if args.objective == "macs":
        from thesis.engine.jsonio import sha256 as _sha
        macs_source = sens_path.parent / f"single_layer_macs_{args.model}.csv"
        if not macs_source.is_file():
            raise SystemExit(f"  ! --objective macs needs {macs_source}: run "
                             f"thesis/scripts/single_layer_macs.py --model {args.model}")
        with macs_source.open(newline="") as fh:
            macs_cost = {(r["layer"], int(r["keep"])): float(r["macs_removed"])
                         for r in csv.DictReader(fh)}
        macs_sha = _sha(macs_source, short=12)
        P(f"  objective: multiply-accumulates removed, from {macs_source} [{macs_sha}]")

    # --- the candidate restriction ---------------------------------------------
    # Applied before the allocator sees the table, so that it solves the restricted
    # problem and spends the whole budget on it.
    allow = None
    if args.layers and args.layers_from_reachability:
        raise SystemExit("  ! give --layers or --layers-from-reachability, not both.")
    if args.layers_from_reachability:
        rpath = Path(args.layers_from_reachability)
        if not rpath.is_file():
            raise SystemExit(f"--layers-from-reachability: no such file {rpath}")
        doc = json.loads(rpath.read_text())
        if doc.get("model") != args.model:
            raise SystemExit(
                f"  ! {rpath} was written for {doc.get('model')!r}, not "
                f"{args.model!r}. A reachability file is a property of a model's "
                f"wiring.")
        reach_for = args.reachable_for or measure_metric
        if reach_for not in doc.get("metrics", []):
            raise SystemExit(
                f"  ! {rpath} does not report {reach_for!r} "
                f"(it has {doc.get('metrics')}). Re-run filter_scores.py --dry-run "
                f"with the criterion the allow-list is for.")
        allow = {r["layer"] for r in doc["producers"] if r.get(reach_for) == "ok"}
        P(f"  candidate set restricted to the {len(allow)} of "
          f"{len(doc['producers'])} producer(s) on which {reach_for!r} is "
          f"computable, per {rpath}")
        if len(allow) == len(doc["producers"]):
            P(f"    that restricted NOTHING: {reach_for!r} reaches every producer. "
              f"--reachable-for names the criterion the plan will be cut with.")
    elif args.layers:
        allow = set(args.layers)
        unknown = allow - set(by_layer)
        if unknown:
            raise SystemExit(f"  ! --layers not in the table: {sorted(unknown)}")
        P(f"  candidate set restricted to {len(allow)} named producer(s)")

    layer_options, skipped = [], []
    for name in sorted(by_layer):
        if name not in wiring:
            skipped.append((name, "not in the admitted prunable set"))
            continue
        if allow is not None and name not in allow:
            skipped.append((name, "outside the --layers allow-list"))
            continue
        opts = []
        for ratio in sorted(by_layer[name]):
            group = by_layer[name][ratio]
            penalty = statistics.median(float(g["damage_pp"]) for g in group)
            c_out = int(group[0]["c_out"])
            # The keep count that was measured, read off the table: going from a
            # rounded ratio back to a count is not exact on every width. A table
            # without the column falls back to the ratio.
            keeps = {int(g["keep"]) for g in group if g.get("keep")}
            if len(keeps) > 1:
                raise SystemExit(
                    f"  ! {name} @ ratio {ratio} was measured at several keep "
                    f"counts {sorted(keeps)}. One (layer, ratio) is one option; "
                    f"allocate on one table.")
            keep = (keeps.pop() if keeps
                    else resolve_keep_count(c_out, ratio=ratio,
                                            groups=wiring[name].get("groups", 1)))
            if macs_cost is None:
                cost = statistics.median(float(g["params_removed"]) for g in group)
            elif (name, keep) in macs_cost:
                cost = macs_cost[(name, keep)]
            else:
                raise SystemExit(f"  ! {macs_source} has no count for {name} at keep "
                                 f"{keep}; re-run thesis/scripts/single_layer_macs.py")
            opts.append({"cost": max(0.0, cost), "penalty": penalty,
                         "ratio": ratio, "keep_count": keep,
                         "c_out": c_out, "n_replicates": len(group)})
        if opts:
            layer_options.append((name, opts))
    for name, why in skipped:
        P(f"  ! skipping {name}: {why}")

    # --- the knapsack's step must fit the scale of the penalties ---------------
    # A step as coarse as the median option rounds most of the table to zero steps,
    # and the choice among those options becomes arbitrary.
    _pens = sorted(o["penalty"] for _, os_ in layer_options for o in os_
                   if o["penalty"] > 0)
    _med = statistics.median(_pens) if _pens else 0.0
    if str(args.penalty_step).lower() == "auto":
        penalty_step = max(_med / 20.0, 1e-12) if _med else 0.01
        P(f"  --penalty-step auto -> {penalty_step:.3g} "
          f"(median option {_med:.3g}, in the table's own units)")
    else:
        penalty_step = float(args.penalty_step)
        if _med and penalty_step > _med:
            raise SystemExit(
                f"  ! --penalty-step {penalty_step:g} is coarser than the MEDIAN "
                f"option penalty ({_med:.3g}) in this table's units. More than "
                f"half the options would round to zero steps and the allocator's "
                f"choice among them would be arbitrary. Pass --penalty-step auto, or "
                f"a value at or below {_med:.3g}.")
    args.penalty_step = penalty_step
    # The penalty column's unit, read off the table, for every message and record.
    _units_seen = {r.get("damage_units") for r in rows if r.get("damage_units")}
    if len(_units_seen) > 1:
        raise SystemExit(f"  ! {sens_path} mixes damage units {sorted(_units_seen)}. "
                         f"Two units are two tables; allocate on one.")
    _unit = (_units_seen.pop() if _units_seen
             else "pp")

    P(f"  {len(layer_options)} layer(s) x "
      f"{sum(len(o) for _, o in layer_options)} option(s), "
      f"step {penalty_step:g} {_unit}, arm '{arm}'")

    def allocate_at(budget: float, *, strict: bool = True):
        """`(alloc, plan)` at one penalty budget.

        With `strict=False` a budget that buys no layer returns `(None, None)`,
        which the low end of a grid can legitimately do.
        """
        a = spdy_allocate(layer_options, budget, penalty_step=args.penalty_step)
        if not a["chosen"]:
            cheapest = min(o["penalty"] for _, os_ in layer_options for o in os_)
            if not strict:
                P(f"  [budget {budget:>7.3f} {_unit}] selects nothing (cheapest option "
                  f"{cheapest:.3f} pp) — skipped")
                return None, None
            raise SystemExit(
                f"  ! the allocator chose nothing under a {budget} pp budget; the "
                f"cheapest option costs {cheapest:.3f} pp.")
        pl = []
        for nm in sorted(a["chosen"]):
            opt, item = a["chosen"][nm], wiring[nm]
            pl.append({
                "conv_name": nm,
                "next_layer_names": item["next_layer_names"],
                "post_bn_name": item.get("post_bn_name"),
                "ratio": float(opt["ratio"]),
                "keep_count": int(opt["keep_count"]),
                "_single_layer_damage_pp": round(float(opt["penalty"]), 4),
                **({"groups": item["groups"]} if item.get("groups", 1) > 1 else {}),
                **({"coupled": item["coupled"]} if item.get("coupled") else {}),
            })
        return a, pl

    # --- which budget: given, or searched for under an accuracy target ----------
    operating_point: dict
    if args.budget is not None:
        budget = float(args.budget)
        alloc, plan = allocate_at(budget)
        operating_point = {
            "rule": "penalty-budget",
            "penalty_budget_pp": budget,
            "penalty_budget_units": _unit,
            "note": "the budget bounds the PREDICTED summed damage, not the "
                    "realised damage of the joint cut",
        }
        P(f"  budget {budget} {_unit} (predicted, spent)")
    else:
        target = float(args.target_damage_pp)
        # The grid reaches far below the target on purpose: a budget bounds the sum
        # of single-layer damages, and the joint cut can cost several times that sum,
        # so the budget that meets a target T is usually well below T.
        grid = sorted(args.budget_grid if args.budget_grid else
                      [round(f * target, 6) for f in
                       (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)])
        P(f"\n  searching for the most compressed candidate whose measured damage "
          f"stays within {target} pp, on the planning split, repair "
          f"{args.measure_arm!r}")
        if args.ridge_form is None:
            raise SystemExit("  ! --target-damage-pp repairs every candidate: pass "
                             "--ridge-form, the sensitivity table's own.")
        if table_ridge[0] is not None and (args.l2, args.ridge_form) != table_ridge:
            raise SystemExit(
                f"  ! the table was measured under ridge {table_ridge} (l2, form) "
                f"and the candidates would be repaired under "
                f"{(args.l2, args.ridge_form)}: an operating point chosen under one "
                f"repair and reported under another is a different point.")
        if proto != "B":
            raise SystemExit(
                "  ! --target-damage-pp needs a planning-provenance sensitivity "
                "table; --allow-eval-split-provenance does not extend to it.")
        # Every checkpoint by default: the table pooled them all by the median.
        spec_m = R.get(args.model)
        if args.measure_seeds:
            cand_seeds = _seeds_for(spec_m, args.measure_seeds)
        elif args.seed is not None:
            cand_seeds = [args.seed]          # the table was narrowed; match it
        else:
            cand_seeds = list(spec_m.seeds)   # (None,) for a single checkpoint
        P(f"  measuring on checkpoint(s) {cand_seeds} (median decides)")
        # With a panel the keep-set is resolved here and written into the plan
        # item, so the surgery scores nothing; send the registry default rather
        # than a stream name it could not score, as ladder.py does.
        ekw = dict(device=args.device, timeout=args.timeout,
                   eval_split="planning", l2=args.l2, ridge_form=args.ridge_form,
                   metric=(measure_metric if panel is None else "l2"),
                   # The second objective ranks candidates by the authority's
                   # realised count; the first ranks by parameters and needs none.
                   **({"cost_authority": True} if args.objective == "macs" else {}))
        # The measured candidates do not depend on the target, which only decides
        # which of them is chosen, so one measurement serves every target.
        reused = None
        if args.candidates:
            reused = json.loads(Path(args.candidates).read_text())
            want = {"model": args.model, "metric": measure_metric,
                    "scores_sha256": panel_sha, "measure_arm": args.measure_arm,
                    "measure_seeds": [sd for sd in cand_seeds],
                    "sensitivity_source": str(sens_path),
                    "penalty_step_pp": penalty_step,
                    "l2": args.l2, "ridge_form": args.ridge_form,
                    "objective": args.objective}
            # A ladder recorded before the ridge was stamped ran under the
            # absolute form and cannot be checked on its coefficient; one with no
            # objective was allocated by parameters, the protocol's objective.
            held = {**{"ridge_form": LEGACY_RIDGE_FORM, "l2": args.l2,
                       "objective": "params"}, **reused}
            bad = {k: (held.get(k), v) for k, v in want.items()
                   if held.get(k) != v}
            if bad:
                raise SystemExit(
                    f"  ! {args.candidates} was measured under {bad} (recorded, "
                    f"asked for). Measured candidates are only reusable under "
                    f"the conditions they were measured in.")
            trials = reused["grid"]
            P(f"  reusing {len(trials)} measured candidate(s) from "
              f"{args.candidates} (nothing measured again)")
            for t in trials:
                P(f"  [budget {t['penalty_budget_pp']:>7.3f} {_unit}] "
                  f"{t['n_layers']:3d} layer(s)  predicted "
                  f"{t['predicted_damage_pp']:6.3f}  REALISED "
                  f"{t['realised_damage_pp']:+7.3f} pp  params "
                  f"-{t['param_red_pct']:.1f} %  "
                  f"{'meets' if t['realised_damage_pp'] <= target else 'over'} "
                  f"{target} pp")
                # Derived for this target; the stored flag answers another one.
                t["meets_target"] = bool(t["realised_damage_pp"] <= target)
            dense = {}

        # The dense network on the planning split; every damage below is against it.
        if reused is None:
            dense = {sd: R.run_cell_in_fresh_process(args.model, seed=sd, **ekw)
                     for sd in cand_seeds}
            for sd, d in dense.items():
                P(f"  [dense] seed {sd}: {d['metric_name']} {d['metric']:.4f} over "
                  f"{d['n_images']} images of {d['eval_split_name']}")
            trials = []
        for b in (grid if reused is None else []):
            a_b, p_b = allocate_at(b, strict=False)
            if p_b is None:
                continue
            dmg, red, mred = [], [], []
            for sd in cand_seeds:
                # Per seed: each checkpoint has its own scores in the file.
                cell_plan = (p_b if panel is None else
                             apply_panel(p_b, panel_for_seed(panel, sd),
                                         measure_metric))
                r = R.run_cell_in_fresh_process(
                    args.model, plan=cell_plan, arm=args.measure_arm, seed=sd, **ekw)
                dmg.append((dense[sd]["metric"] - r["metric"]) * 100.0)
                red.append(100.0 * (dense[sd]["params"] - r["params"])
                           / dense[sd]["params"])
                if args.objective == "macs":
                    mred.append(100.0 * (dense[sd]["macs_aten"] - r["macs_aten"])
                                / dense[sd]["macs_aten"])
            realised = statistics.median(dmg)
            trials.append({"penalty_budget_pp": b, "n_layers": len(p_b),
                           "predicted_damage_pp": round(
                               float(a_b["total_penalty"]), 4),
                           "realised_damage_pp": round(realised, 4),
                           "realised_damage_pp_per_seed": [round(d, 4) for d in dmg],
                           "param_red_pct": round(statistics.median(red), 3),
                           **({"mac_red_pct": round(statistics.median(mred), 3)}
                              if mred else {}),
                           "meets_target": bool(realised <= target),
                           "n_seeds": len(cand_seeds)})
            P(f"  [budget {b:>7.3f} {_unit}] {len(p_b):3d} layer(s)  predicted "
              f"{a_b['total_penalty']:6.3f}  REALISED {realised:+7.3f} pp  "
              f"params -{trials[-1]['param_red_pct']:.1f} %  "
              f"{'meets' if realised <= target else 'over'} {target} pp")
        if not trials:
            raise SystemExit(
                f"  ! no budget on the grid {grid} selects any layer at all; the "
                f"cheapest option costs "
                f"{min(o['penalty'] for _, os_ in layer_options for o in os_):.3f} "
                f"pp. Widen --budget-grid upward.")
        # Written before the target decides anything, so that a target no budget
        # meets does not discard the measurements.
        if args.candidates_out:
            cpath = Path(args.candidates_out)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps({
                "proto": "B",
                "what": "measured candidates: realised damage per penalty budget "
                        "on the planning split. Every accuracy target selects the "
                        "most compressed among these.",
                "model": args.model,
                "metric": measure_metric,
                "scores_sha256": panel_sha,
                "measure_arm": args.measure_arm,
                "measure_seeds": [sd for sd in cand_seeds],
                "sensitivity_source": str(sens_path),
                "penalty_step_pp": penalty_step,
                "l2": args.l2, "ridge_form": args.ridge_form,
                # Only for the second objective, so a parameter ladder keeps its form.
                **({"objective": args.objective} if args.objective != "params" else {}),
                "measured_on": "planning",
                "dense": {str(sd): d["metric"] for sd, d in dense.items()},
                "grid": trials,
            }, indent=1))
            P(f"  wrote candidate ladder {cpath} ({len(trials)} measured)")
        winners = [t for t in trials if t["meets_target"]]
        if not winners:
            lo = min(trials, key=lambda t: t["penalty_budget_pp"])
            # Cuts whose single-layer damage reads <= 0 are free to the allocator, so
            # it takes them at any budget. When budget 0 already buys some, no grid
            # reaches below what they cost.
            free = spdy_allocate(layer_options, 0.0,
                                 penalty_step=args.penalty_step)["chosen"]
            if free:
                raise SystemExit(
                    f"  ! no budget on the grid {grid} realises damage within "
                    f"{target} pp on the planning slice (best "
                    f"{min(t['realised_damage_pp'] for t in trials):+.3f} pp).\n"
                    f"    The target is unreachable on this table, and a lower grid cannot "
                    f"help: at budget 0 the allocator already takes {len(free)} "
                    f"cut(s) whose single-layer damage reads <= 0, and the lowest "
                    f"budget measured ({lo['penalty_budget_pp']:g}, "
                    f"{lo['n_layers']} layers) realised "
                    f"{lo['realised_damage_pp']:+.3f} pp.")
            ratio = (lo["realised_damage_pp"] / lo["predicted_damage_pp"]
                     if lo["predicted_damage_pp"] > 0 else 4.0)
            suggest = sorted({round(lo["penalty_budget_pp"] * f, 4)
                              for f in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)})
            raise SystemExit(
                f"  ! no budget on the grid {grid} realises damage within "
                f"{target} pp on the planning slice (best "
                f"{min(t['realised_damage_pp'] for t in trials):+.3f} pp).\n"
                f"    The grid is too high, which does not make the target "
                f"unreachable. Its lowest point ({lo['penalty_budget_pp']:g}) "
                f"already realised {lo['realised_damage_pp']:+.3f} pp, and the "
                f"realised damage is ~{ratio:.1f}x the predicted one on this "
                f"table, so the budget that meets {target} pp is near "
                f"{target / max(ratio, 1e-9):.3g}.\n"
                f"    Retry with: --budget-grid "
                f"{' '.join(f'{b:g}' for b in suggest)}")
        # The most compressed candidate on the grid, ranked on what the objective
        # maximises and not on the budget, which is only a prediction.
        rank = "mac_red_pct" if args.objective == "macs" else "param_red_pct"
        best = max(winners, key=lambda t: t[rank])
        budget = float(best["penalty_budget_pp"])
        alloc, plan = allocate_at(budget)
        operating_point = {
            "rule": "accuracy-target",
            "rule_note": "largest compression AMONG THE CANDIDATE BUDGETS on the "
                         "grid; the grid is not a continuous search",
            "target_damage_pp": target,
            "selection_metric": measure_metric,
            "scores_sha256": panel_sha,
            "measured_on": "planning",
            "measure_arm": args.measure_arm,
            "measure_seeds": [sd for sd in cand_seeds],
            "l2": args.l2, "ridge_form": args.ridge_form,
            "penalty_budget_pp": budget,
            "realised_damage_pp": best["realised_damage_pp"],
            "param_red_pct": best["param_red_pct"],
            **({"mac_red_pct": best["mac_red_pct"], "ranked_on": rank}
               if args.objective == "macs" else {}),
            "grid": trials,
            "note": "realised damage is measured on the planning split; the "
                    "damage on the evaluation split is a separate measurement",
        }
        P(f"\n  chose budget {budget} {_unit}: realised "
          f"{best['realised_damage_pp']:+.3f} pp against a {target} pp target on "
          f"the planning split, -{best['param_red_pct']:.1f} % parameters")

    # --- what the joint cut costs ----------------------------------------------
    from thesis.engine.flops import realized_plan_cost
    spec = R.get(args.model)
    model = spec.build(seed=args.seed, device=args.device)
    cost = realized_plan_cost(model, plan, input_size=tuple(spec.input_size),
                              device=args.device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "plan": plan,
        # Read off the sensitivity table.
        "metric": selection_metric,
        "scores_sha256": scores_sha256,
        # Marks `metric` as read from the table, so `ladder.py` can enforce it.
        "metric_source": "sensitivity-table",
        "proto": proto,
        "operating_point": operating_point,
        "provenance": {
            "model": args.model,
            "built_by": "scripts/build_plan.py",
            "allocator": "suture.algo.allocation.spdy_allocate",
            "sensitivity_source": str(sens_path),
            "sensitivity_arm": arm,
            "selection_metric": selection_metric,
            # A plan built over a subset is not comparable with one built over the
            # full set.
            "candidate_restriction": (None if allow is None else {
                "n_candidates": len(allow),
                "n_table_layers": len(by_layer),
                "source": (args.layers_from_reachability
                           or f"--layers ({len(allow)} named)"),
                "reachable_for": (args.reachable_for if args.layers_from_reachability
                                  else None),
                "layers": sorted(allow)}),
            "damage_units": _unit,
            "scores_sha256": scores_sha256,
            "sensitivity_cell": sens_cell,
            "wiring_source": str(wiring_path) if wiring_path.is_file() else "re-traced",
            "seed": args.seed,
            "penalty_budget_pp": budget,
            "penalty_step_pp": args.penalty_step,
            "n_candidate_layers": len(layer_options),
            "labels": "the sensitivity table reads labels; the repair does not",
            # Which images the damage was measured on.
            "plan_provenance_split": (prov or {}).get("split_name"),
            "plan_provenance_role": prov_role,
            "plan_provenance_sha256": (prov or {}).get("sha256"),
            "plan_provenance_n_images": (prov or {}).get("n_images"),
            "plan_provenance_split_seed": (prov or {}).get("split_seed"),
            # Only for the second objective, so every parameter plan keeps its form.
            **({"objective": args.objective,
                "objective_cost_source": str(macs_source),
                "objective_cost_sha256": macs_sha} if args.objective != "params" else {}),
        },
        "predicted_damage_pp": round(float(alloc["total_penalty"]), 4),
        f"predicted_{args.objective}_removed": int(round(float(alloc["total_cost"]))),
        "cost": cost,
    }, open(out_path, "w"), indent=1)

    P(f"\n  chose {len(plan)} of {len(layer_options)} layer(s)")
    for it in plan:
        P(f"    {it['conv_name'][-46:]:>46s}  ratio {it['ratio']:<6} "
          f"keep {it['keep_count']:4d}  damage {it['_single_layer_damage_pp']:+6.3f} pp")
    P(f"\n  predicted summed damage {alloc['total_penalty']:.3f} {_unit} "
      f"against a {budget} pp budget")
    P(f"  predicted {'parameters' if args.objective == 'params' else 'multiply-accumulates'} "
      f"removed (summed options) {int(alloc['total_cost']):,}")
    P(f"  joint cost, priced by realized_plan_cost:")
    P(f"    params  {cost['params0']:,} -> {cost['params_final']:,} "
      f"({cost['param_red_pct']:.1f} %)")
    P(f"    convMAC {cost['macs0']/1e9:.4f}G -> {cost['macs_final']/1e9:.4f}G "
      f"({cost['mac_red_pct']:.1f} %)")
    # The line above counts convolutions only; the linear layers follow.
    if cost.get('macs_linear0'):
        P(f"    linMAC  {cost['macs_linear0']/1e9:.4f}G -> "
          f"{cost['macs_linear_final']/1e9:.4f}G "
          f"({100.0 * cost['macs_linear_removed'] / cost['macs_linear0']:.1f} %)")
        P(f"    TOTAL   {cost['macs_total0']/1e9:.4f}G -> "
          f"{cost['macs_total_final']/1e9:.4f}G "
          f"({cost['mac_total_red_pct']:.1f} %)")
    P(f"  wrote {out_path}  [planned on "
      f"{(prov or {}).get('split_name', 'an unrecorded split')}]")
    P("\n  The predicted damage is a sum of single-layer damages, and the joint cut "
      "\n  usually costs more. scripts/ladder.py measures it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
