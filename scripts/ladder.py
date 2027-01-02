"""
===============================================================================
File:               ladder.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Cut a network with a plan, repair it with each variant and evaluate it.

                    The variants (`none`, `mean_shift`, `mean_var`, `full`, `full_var`)
                    share the plan and the kept filters and differ only in what the repair
                    writes back, so a difference between two rows is a difference between
                    two repairs. Each (variant, seed) runs in its own process, after a
                    dense evaluation in the same set-up.

                    One output directory holds one cell. Rows are keyed on (point, arm,
                    seed), which cannot tell two plans, ridges or criteria apart, so
                    `cell.json` records the settings and a run with other settings in the
                    same directory is refused. A run with the same settings resumes.

                    `seconds` is the whole cell, evaluation included, and is not the cost of
                    the repair. The `t_*` columns split it by phase:

                      t_repair        calibration images, cut, capture and solve
                      t_repair_impl   the same, plus the copy of each consumer taken before
                                      the cut
                      t_intervention  the repair with the device synchronised around it, the
                                      one to quote on a GPU, with --no-decompose

Usage:
    # every variant, on one plan
    python scripts/ladder.py --model resnet20 --plan-json plan.json \
        --metric obc_greedy --scores filter_scores_resnet20.json \
        --ridge-form relative --seeds 0 --device cuda --out-dir outputs/resnet20

    # the same plan with other filters
    python scripts/ladder.py --model resnet20 --plan-json plan.json \
        --selection-ablation --metric l2 --ridge-form relative \
        --arms none full --seeds 0 --out-dir outputs/resnet20_l2
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# The timing columns are defined once, for this driver and `sensitivity.py`.
from thesis.engine.sensitivity import (  # noqa: E402,F401
    P, REPAIR_PHASES, REPAIR_PHASES_IMPL, TIMING_PHASES, _LEGACY_CELL_DEFAULTS,
    _assert_frozen_calib, _seeds_for, timing_columns, write_csv)
from thesis.engine.decomposition import ROUTE_GAP_GATE  # noqa: E402
from thesis.engine.compensation import LEGACY_RIDGE_FORM  # noqa: E402
from suture.engine.ranking import RIDGE_FORMS  # noqa: E402
from thesis.engine.selection import PANEL_METRICS  # noqa: E402
from thesis.engine.jsonio import plan_digest, write_json  # noqa: E402


def _load_plan(path: Path) -> tuple[list[dict], dict]:
    """The plan's cut list, and the whole plan file."""
    doc = json.loads(path.read_text())
    return doc["plan"], doc


def _stamp_conflicts(prev: dict, cell: dict) -> dict:
    """Every protocol key on which an existing stamp and this run disagree.

    `points`, `arms` and `seeds` are contents, re-derived from the CSV, so they
    are not compared. A key missing from an older stamp reads as the default it ran
    at, except `plan_sha256`, which has none: it is added on the next write.
    """
    return {k: (prev.get(k, _LEGACY_CELL_DEFAULTS.get(k)), v)
            for k, v in cell.items()
            if k not in ("points", "arms", "seeds")
            and not (k == "plan_sha256" and k not in prev)
            and prev.get(k, _LEGACY_CELL_DEFAULTS.get(k)) != v}


def _plan_ridge_conflict(plan_doc: dict | None, l2: float, ridge_form: str):
    """The ridge a plan's sensitivity table was repaired under, if it is not this one.

    The allocator chose among options whose damage was measured with a repair, so
    realising the plan under another ridge reports a point nobody allocated. The
    plan carries its table's stamp; a plan that records none returns `None`.
    """
    table = ((plan_doc or {}).get("provenance") or {}).get("sensitivity_cell") or {}
    if table.get("l2") is None:
        return None
    held = (table["l2"], table.get("ridge_form", LEGACY_RIDGE_FORM))
    return None if held == (l2, ridge_form) else held


def _restamp_from_csv(stamp: Path, csv_path: Path) -> None:
    """Rewrite the stamp's contents keys from the CSV, which is what the cell holds.

    Everything else in the stamp (the settings, the digests, the plan's
    provenance) is left as written.
    """
    if not (stamp.is_file() and csv_path.is_file()):
        return
    doc = json.loads(stamp.read_text())
    seen: dict[str, list] = {"points": [], "arms": [], "seeds": []}
    for r in csv.DictReader(csv_path.open()):
        for k, col in (("points", "point"), ("arms", "arm"), ("seeds", "seed")):
            if r[col] not in [str(v) for v in seen[k]]:
                seen[k].append(r[col])
    # The CSV holds strings; the stamp holds what they mean. An unseeded
    # model's seed is `null`, not `""`, and a checkpoint seed is an int.
    seen["seeds"] = [None if s == "" else int(s) for s in seen["seeds"]]
    doc.update(seen)
    stamp.write_text(json.dumps(doc, indent=1))


def main() -> int:
    from thesis.engine.decomposition import REPAIR_ARMS
    from thesis.engine import registry as R

    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--model", required=True, choices=R.available())
    ap.add_argument("--selection-ablation", action="store_true",
                    help="cut the plan with another criterion than the one it was "
                         "built with: the same layers and keep counts, so the same "
                         "compression, and other filters. Recorded in cell.json "
                         "and on every row; the plan's predicted damage is not "
                         "reported, since it refers to the other filters.")
    ap.add_argument("--plan-json", required=True,
                    help="the plan from scripts/build_plan.py")
    ap.add_argument("--arms", nargs="+", default=list(REPAIR_ARMS),
                    choices=list(REPAIR_ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[])
    ap.add_argument("--target", default="propagated", choices=("propagated", "dense"))
    ap.add_argument("--varcorr-sigma", default="captured", choices=("captured", "bn"))
    ap.add_argument("--l2", type=float, default=1e-3, help="ridge coefficient")
    ap.add_argument("--ridge-form", required=True, choices=list(RIDGE_FORMS),
                    help="how --l2 sets the ridge (suture.engine.ranking.RIDGE_FORMS); "
                         "stamped into cell.json, and a mismatch is refused")
    ap.add_argument("--metric", required=True, choices=list(PANEL_METRICS),
                    help="the criterion that decides which filters are kept, at the "
                         "count the plan sets. 'l2' and 'wvr' are scored from the "
                         "weights during the cut; every other one needs --scores.")
    ap.add_argument("--scores", default=None,
                    help="a score file from scripts/filter_scores.py, required "
                         "for any criterion but 'l2' and 'wvr'")
    ap.add_argument("--no-decompose", action="store_true",
                    help="skip the mean/correlation decomposition, which measures "
                         "the repair and is never written back. Use it to time the "
                         "repair; the per-consumer files then hold no "
                         "decomposition, and it is a cell of its own.")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--calib-batches", type=int, default=None)
    ap.add_argument("--calib-batch", type=int, default=None)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--calib-draw", type=int, default=0,
                    help="a replicate set of calibration images "
                         "(networks.splits.calibration_order), disjoint from the "
                         "protocol's and from the planning split; 0, the default, "
                         "is the protocol's. Its cell lives under "
                         "thesis.results_layout.calibration_draw_dir.")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    # The calibration size is part of the protocol (`docs/PROTOCOL.md` §2). It is
    # checked here and not inside `calibrate`, whose image order held-out readers
    # draw past.
    _assert_frozen_calib(args.model, args.calib_batches, args.calib_batch)

    spec = R.get(args.model)
    seeds = _seeds_for(spec, args.seeds)

    # --- the selection axis ---------------------------------------------------
    # Without --scores the surgery scores the weights itself. With it the kept
    # filters are resolved here, per seed, and written into the plan items.
    from thesis.engine.selection import (
        NATIVE_METRICS, apply_panel, check_panel_ridge, load_panel, panel_digest, panel_for_seed)
    panel = panel_sha = None
    if args.scores:
        panel_path = Path(args.scores)
        if not panel_path.is_file():
            raise SystemExit(f"--scores: no such file {panel_path}")
        panel, panel_sha = load_panel(panel_path), panel_digest(panel_path)
        if panel.get("model") != args.model:
            raise SystemExit(f"--scores was computed for {panel.get('model')!r}, "
                             f"not {args.model!r}.")
        check_panel_ridge(panel, args.metric, l2=args.l2, ridge_form=args.ridge_form)
        P(f"  selection panel {panel_path} [{panel_sha}], metric {args.metric!r}")
    elif args.metric not in NATIVE_METRICS:
        raise SystemExit(
            f"--metric {args.metric!r} is not one of the weight-only scorers "
            f"{list(NATIVE_METRICS)}, so it cannot be scored inside the surgery. "
            f"Build a panel with scripts/filter_scores.py and pass --scores.")

    out = Path(args.out_dir)
    # A replicate draw never writes into a protocol cell, nor the other way round:
    # one stamp would then cover rows from two sets of calibration images.
    from thesis.results_layout import is_calibration_draw_dir
    if bool(args.calib_draw) != is_calibration_draw_dir(out):
        raise SystemExit(
            f"  ! --calib-draw {args.calib_draw} with --out-dir {out}: a replicate "
            f"draw writes only under results_layout.calibration_draw_dir, and the "
            f"protocol draw never does.")
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"ladder_{args.model}.csv"

    # --- the point -------------------------------------------------------------
    plan_path = Path(args.plan_json).resolve()
    if not plan_path.is_file():
        raise SystemExit(f"--plan-json: no such file {plan_path}")
    plan, plan_doc = _load_plan(plan_path)
    points: list[tuple[str, list[dict], dict]] = [
        ("allocated", plan, {"kind": "allocated", "source": str(plan_path)})]

    # --- the plan's own selection must be the run's selection ------------------
    # The plan's options were measured on one set of filters. Cut on another, the
    # table still lines up and the predicted damage refers to a cut that never
    # happened, so a mismatch is refused.
    if plan_doc:
        want_metric = plan_doc.get("metric", _LEGACY_CELL_DEFAULTS["metric"])
        want_sha = plan_doc.get("scores_sha256")
        mismatch = {}
        if want_metric != args.metric:
            mismatch["metric"] = (want_metric, args.metric)
        # A digest is compared only when the plan records one.
        if want_sha is not None and want_sha != panel_sha:
            mismatch["scores_sha256"] = (want_sha, panel_sha)
        # Enforced where the plan says its criterion was read from the table; a plan
        # without that marker gets a warning.
        derived = plan_doc.get("metric_source") == "sensitivity-table"
        # `--selection-ablation` declares the divergence: it is stamped into
        # `cell.json` and every row. `--force` overrides without recording it.
        if mismatch and args.selection_ablation:
            if set(mismatch) - {"metric", "scores_sha256"}:
                raise SystemExit(
                    f"  ! --selection-ablation covers the SELECTOR only; "
                    f"{sorted(set(mismatch) - {'metric', 'scores_sha256'})} is a "
                    f"different divergence and is not sanctioned by it.")
            P(f"  SELECTION ABLATION: the plan was allocated under {want_metric!r} "
              f"and is cut under {args.metric!r}. The layers, the keep counts and "
              f"the compression are the same; only the kept filters differ. The "
              f"plan's predicted damage refers to the other filters and is not "
              f"reported.")
        elif mismatch and derived and not args.force:
            raise SystemExit(
                f"  ! {args.plan_json} was allocated under {mismatch} (recorded, "
                f"actual). The plan's per-layer options were measured on the "
                f"recorded selection; running it under another one silently "
                f"realises a different cut at the same channel counts. Pass the "
                f"matching --metric/--scores, --selection-ablation if the "
                f"divergence is the experiment, or --force.")
        if mismatch and not derived:
            P(f"  ! {args.plan_json} records {mismatch} (recorded, actual) and "
              f"does not say that its criterion was read from the table. Check that "
              f"the plan's sensitivity table was selected by {args.metric!r}.")

    # --- the plan's table must have been repaired under the run's ridge --------
    plan_ridge = _plan_ridge_conflict(plan_doc, args.l2, args.ridge_form)
    if plan_ridge is not None and not args.force:
        raise SystemExit(
            f"  ! {args.plan_json} was allocated from a table repaired under ridge "
            f"{plan_ridge} (l2, form); this run repairs under "
            f"{(args.l2, args.ridge_form)}. Rebuild the plan from a table "
            f"measured under the run's ridge, or --force.")

    # --- the cell stamp: one cell per directory, refused not warned ------------
    cell = {"model": args.model, "target": args.target, "l2": args.l2,
            "ridge_form": args.ridge_form,
            "varcorr_sigma": args.varcorr_sigma, "max_samples": args.max_samples,
            "calib_seed": args.calib_seed, "calib_batches": args.calib_batches,
            # Only when it is a replicate, so every protocol cell's stamp, and its
            # resume, stay exactly as they were.
            **({"calib_draw": args.calib_draw} if args.calib_draw else {}),
            "calib_batch": args.calib_batch,
            "metric": args.metric, "scores_sha256": panel_sha,
            # `metric` is what this run cut with, `plan_metric` what the plan was
            # allocated under. They differ only under --selection-ablation.
            "plan_metric": (plan_doc.get("metric") if plan_doc else None),
            # Which cut. The digest is of the cut list, not of the file, so a
            # rewritten cost annotation does not read as another plan.
            "plan_sha256": (plan_digest(plan_doc["plan"]) if plan_doc else None),
            "selection_ablation": bool(args.selection_ablation),
            # A cell without the decomposition is another cell: merged with one that
            # has it, the table would have holes.
            "decompose": not args.no_decompose,
            "points": [n for n, _, _ in points], "arms": list(args.arms),
            "seeds": list(seeds)}
    stamp = out / "cell.json"
    prev = json.loads(stamp.read_text()) if stamp.is_file() else None
    if prev is not None:
        differing = _stamp_conflicts(prev, cell)
        if differing and not args.force:
            raise SystemExit(
                f"  ! {out} already holds a different cell {differing}. Rows are keyed "
                f"on (point, arm, seed) alone and cannot express one — pass a separate "
                f"--out-dir.")
    # `points`, `arms` and `seeds` state what the cell holds, which is what the CSV
    # holds and not what this run asked for: a run can fail part-way, or add one
    # variant to four. The request goes in `invocations`, and the contents are
    # derived from the CSV once the rows are written (`_restamp_from_csv`).
    cell["invocations"] = (list(prev.get("invocations", [])) if prev else []) + [
        {"arms": list(args.arms), "points": [n for n, _, _ in points],
         "seeds": list(seeds)}]
    for k in ("points", "arms", "seeds"):
        cell[k] = list(prev.get(k, [])) if prev else []
    stamp.write_text(json.dumps(cell, indent=1))

    done: dict[tuple, dict] = {}
    if csv_path.is_file() and not args.force:
        for r in csv.DictReader(csv_path.open()):
            done[(r["seed"], r["point"], r["arm"])] = r
        P(f"  resuming: {len(done)} row(s) already in {csv_path.name}")

    P(f"[{args.model}] {len(points)} point(s) x {len(args.arms)} arm(s) x "
      f"{len(seeds)} seed(s) = {len(points)*len(args.arms)*len(seeds)} cell(s), "
      f"plus {len(seeds)} dense")

    # With a panel the keep-set is explicit and the surgery never scores, so send
    # the registry default rather than a stream name it could not resolve.
    # The stamp is derived again in a `finally`: rows are written after every
    # evaluation, so a run that fails part-way leaves some behind.
    try:
        kw = dict(metric=(args.metric if panel is None else "l2"),
                  l2=args.l2, ridge_form=args.ridge_form, device=args.device,
                  target=args.target,
                  varcorr_sigma=args.varcorr_sigma, max_samples=args.max_samples,
                  calib_batches=args.calib_batches, calib_batch=args.calib_batch,
                  calib_seed=args.calib_seed, calib_draw=args.calib_draw,
                  timeout=args.timeout,
                  decompose=not args.no_decompose)

        rows: list[dict] = list(done.values())
        baselines: dict = {}
        for seed in seeds:
            tag = args.model if seed is None else f"{args.model}/seed{seed}"
            t0 = time.time()
            base = R.run_cell_in_fresh_process(args.model, seed=seed, **kw)
            baselines[seed] = base
            _bt = base.get("timings") or {}
            P(f"  [dense] {tag}: {base['metric_name']} {base['metric']:.4f} over "
              f"{base['n_images']} images, {base['params']:,} params "
              f"({time.time()-t0:.1f}s; eval {_bt.get('evaluate')}s)")

        gaps = []
        for seed in seeds:
            base = baselines[seed]
            tag = args.model if seed is None else f"{args.model}/seed{seed}"
            for point_name, point_plan, meta in points:
                for arm in args.arms:
                    key = ("" if seed is None else str(seed), point_name, arm)
                    if key in done:
                        continue
                    # Per seed: each checkpoint has its own scores in the file.
                    cell_plan = (point_plan if panel is None else
                                 apply_panel(point_plan, panel_for_seed(panel, seed),
                                             args.metric))
                    t0 = time.time()
                    res = R.run_cell_in_fresh_process(
                        args.model, plan=cell_plan, arm=arm, seed=seed, **kw)
                    if res["route_gap_max"] is not None:
                        gaps.append(res["route_gap_max"])
                    rows.append({
                        "model": args.model, "seed": "" if seed is None else seed,
                        "point": point_name, "point_kind": meta["kind"],
                        "ratio": meta.get("ratio", ""), "arm": arm,
                        "target": args.target, "selection_metric": args.metric,
                        # The criterion the plan was allocated under; it differs
                        # from `selection_metric` only under --selection-ablation.
                        "plan_metric": (plan_doc.get("metric") if plan_doc else ""),
                        "selection_ablation": int(bool(args.selection_ablation)),
                        "metric_name": base["metric_name"],
                        "baseline": round(base["metric"], 6),
                        "metric": round(res["metric"], 6),
                        "damage_pp": round((base["metric"] - res["metric"]) * 100, 4),
                        "n_layers": res["n_layers"],
                        "params": res["params"],
                        "param_red_pct": round(
                            100.0 * (base["params"] - res["params"]) / base["params"], 3),
                        "macs_conv": res["macs_conv"],
                        # Convolutions only; `mac_total_red_pct` adds the linear
                        # layers, which are most of a transformer.
                        "mac_red_pct": (None if not res["macs_conv"] else round(
                            100.0 * (base["macs_conv"] - res["macs_conv"])
                            / base["macs_conv"], 3)),
                        "macs_linear": res.get("macs_linear"),
                        "macs_total": res.get("macs_total"),
                        "mac_total_red_pct": (
                            None if not res.get("macs_total") else round(
                                100.0 * (base["macs_total"] - res["macs_total"])
                                / base["macs_total"], 3)),
                        "n_images": res["n_images"],
                        "n_calib_images": res["n_calib_images"],
                        "route_gap_max": res["route_gap_max"],
                        # The whole cell: process start, imports, build, repair,
                        # cost and evaluation. The `t_*` columns split it.
                        "seconds": round(time.time() - t0, 1),
                        **timing_columns(res),
                    })
                    P(f"  [{tag}] {point_name:>12s} / {arm:<10s} "
                      f"{base['metric_name']} {res['metric']:.4f}  "
                      f"damage {rows[-1]['damage_pp']:+7.3f} pp  "
                      f"params {rows[-1]['param_red_pct']:+.1f} %  "
                      f"({rows[-1]['seconds']}s"
                      + (f"; repair {rows[-1]['t_repair_impl']}s "
                         f"(sync {rows[-1]['t_intervention']}s), "
                         f"eval {rows[-1]['t_evaluate']}s)"
                         if rows[-1].get("t_repair") is not None else ")"))
                    write_csv(csv_path, rows)
                    # A consumer whose unrepaired error is exactly zero has an
                    # undefined `mean_share`, which `write_json` writes as `null`.
                    write_json(out / f"consumers_{point_name}_{arm}"
                                     f"{'' if seed is None else f'_seed{seed}'}.json",
                               res.get("consumers", []))

        write_csv(csv_path, rows)
        P(f"\n  wrote {csv_path} ({len(rows)} rows)")
    finally:
        _restamp_from_csv(stamp, csv_path)

    # --- predicted vs realised, on an allocated plan ---------------------------
    # The pair says how far single-layer damages add up on this network.
    predicted = plan_doc.get("predicted_damage_pp")
    if predicted is not None and args.selection_ablation:
        # The prediction is the summed damage of the filters the other criterion
        # chose; against this run's damage it would compare two different cuts.
        P(f"\n  ADDITIVITY: NOT REPORTED — this is a selection ablation, so the "
          f"plan's predicted {predicted:.2f} pp refers to the "
          f"{plan_doc.get('metric')!r} keep-set and this run realised the "
          f"{args.metric!r} one.")
        predicted = None
    if predicted is not None:
        realised = [r for r in rows if r["point"] == "allocated" and r["arm"] == "full"]
        if realised:
            got = statistics.median(float(r["damage_pp"]) for r in realised)
            P(f"\n  ADDITIVITY on {args.model}: predicted {predicted:.2f} pp summed "
              f"single-layer damage, realised {got:.2f} pp (arm 'full', "
              f"{len(realised)} seed(s))")

    if gaps:
        worst = max(gaps)
        verdict = ("OK" if worst < ROUTE_GAP_GATE
                   else "the two routes to the same error disagree")
        P(f"\n  worst two-route disagreement: {worst:.2e} ({verdict}, "
          f"gate {ROUTE_GAP_GATE:.0e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
