"""
===============================================================================
File:               sensitivity.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Single-layer sensitivity: cut each prunable layer alone at a
                    grid of probe sizes, repair it, evaluate it in a fresh
                    process, and record the damage against a dense baseline
                    measured in the same harness. `scripts/build_plan.py`
                    consumes the table, and the allocator does nothing but spend
                    it; its grid is the allocator's resolution.

                    The table consumes labels: the repair is label-free, but the
                    operating point that selects the layers is not. It is
                    measured on the planning split, held out from the
                    calibration draw, not on the split a plan is reported on,
                    since measuring it there would select against the reported
                    measure (`docs/PROTOCOL.md` §2.6); `--split
                    evaluation` reproduces that behaviour, stamps the directory
                    as such, and produces a table `build_plan.py` refuses without
                    an explicit opt-in. Planning-split damage is a ranking
                    signal, not the same quantity as evaluation-split damage.

                    The calibration size is frozen protocol and is asserted here
                    (`_assert_frozen_calib`): no protocol value may change in
                    response to an accuracy result.
===============================================================================
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from suture.engine.decomposition import ROUTE_GAP_GATE
from suture.engine.compensation import LEGACY_RIDGE_FORM

#: The phase columns, in the order they occur inside the cell. `t_evaluate` is
#: not part of the method; `t_repair` below is what a comparison with
#: fine-tuning may quote.
TIMING_PHASES: tuple[str, ...] = (
    "build", "calibrate", "snapshot", "surgery", "capture", "solve",
    "diagnostic", "cost", "evaluate", "unaccounted",
)

#: The phases that are the repair's algorithmic core. `diagnostic` is the
#: instrument's cost, and `evaluate` / `cost` / `build` are not the method at all.
#: Which member dominates depends on the network.
REPAIR_PHASES: tuple[str, ...] = ("calibrate", "surgery", "capture", "solve")

#: The core plus the pre-cut deep copy, which the implementation needs because
#: the capture runs on the model as it was before the cut. The core is the
#: algorithmic number; this is the implemented one, the figure to compare with a
#: real fine-tune's wall clock.
REPAIR_PHASES_IMPL: tuple[str, ...] = REPAIR_PHASES + ("snapshot",)


def P(*a):
    """Progress to stderr, since `super_gradients` redirects stdout into its own sink."""
    print(*a, file=sys.stderr, flush=True)


def timing_columns(res: dict) -> dict:
    """`res['timings']` as `t_<phase>` columns, plus the two derived totals.

    Written for every row including `arm='none'`, where `t_solve` is 0.0 by
    construction and `t_capture` is 0.0 whenever the decomposition is off: the
    zero-shot arm needs no statistics, so its columns are the control the
    repaired arms' are read against.

    `t_child_total` is the child's own wall clock and is smaller than the
    driver's `seconds`, which also carries the process spawn and the child's
    imports; their difference is the harness, not the method.

    Three repair figures answer different questions:

      `t_repair`        the algorithmic core: calibrate + surgery + capture +
                        solve. Per-phase, and so approximate on a GPU.
      `t_repair_impl`   the core plus the pre-cut deep copy the implementation
                        needs; the number to set beside a fine-tune's wall clock.
      `t_intervention`  synchronised on both sides, spanning calibrate through
                        repair: on a GPU the only figure not subject to
                        launch-queue misattribution (`t_sync_device` says whether
                        a synchronise happened). It includes the residual
                        diagnostic, so it slightly over-estimates the repair
                        unless the cell ran `--no-decompose`.
    """
    t = res.get("timings") or {}
    cols = {f"t_{ph}": t.get(ph) for ph in TIMING_PHASES}
    cols["t_repair"] = (round(sum(t.get(ph, 0.0) for ph in REPAIR_PHASES), 3)
                        if t else None)
    cols["t_repair_impl"] = (
        round(sum(t.get(ph, 0.0) for ph in REPAIR_PHASES_IMPL), 3) if t else None)
    cols["t_intervention"] = res.get("t_intervention")
    cols["t_sync_device"] = res.get("sync_device")
    cols["t_child_total"] = t.get("total")
    return cols


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write `rows` to `path`, the columns in first-seen order across all rows."""
    if not rows:
        P(f"  (nothing to write to {path})")
        return
    cols: list[str] = []
    for row in rows:
        for key in row:
            if key not in cols:
                cols.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _layer_cuts(c_out: int, *, ratios, keep_points, groups: int = 1
                ) -> list[tuple[float, int]]:
    """The `(ratio, keep_count)` probes for one producer, shared or per width.

    Returns the keep count, not just the ratio: a ratio is a lossy encoding of a
    cut, since `keep -> ratio -> keep` round-trips exactly only when `c_out`
    divides evenly, so the keep count is carried explicitly from here to the plan
    item and the CSV, and `ratio` is kept as a readable label.

    The two grids are different experiments. `ratios` (with `keep_points=None`)
    is a shared grid: every layer is probed at the same fractions, so the table's
    columns line up across layers, but `resolve_keep_count` quantises each
    fraction to the layer's width. `keep_points=K` is a per-layer grid of K evenly
    spaced keep counts in `[1, c_out-1]` (per group when the producer is cut in
    `groups` equal groups), which gives the allocator options that exist on the
    layer and spends the same number of cells per layer whatever its width. The
    grid is the allocator's resolution (`docs/PROTOCOL.md` §2.7), and the
    table records which one it was.
    """
    from suture.algo.scoring import resolve_keep_count

    if c_out < 2:
        return []
    if keep_points is None:
        # The shared grid resolves its keep count here too, so the table records
        # the cut that was made rather than one re-derived from a rounded label.
        out, seen = [], set()
        for r in ratios:
            kp = resolve_keep_count(c_out, ratio=float(r), groups=groups)
            if 1 <= kp < c_out and kp not in seen:
                seen.add(kp)
                out.append((float(r), int(kp)))
        return out
    k = int(keep_points)
    # Evenly spaced keep counts, endpoints excluded (keeping 0 or all is not a
    # cut), per group when the producer is cut in equal groups.
    per = c_out // groups
    if per < 2:
        return []
    keeps = sorted({groups * max(1, min(per - 1, round(per * (i + 1) / (k + 1))))
                    for i in range(k)})
    return [(round(1.0 - kp / c_out, 6), int(kp)) for kp in keeps]


def _assert_frozen_calib(model: str, n_batches, batch_size) -> None:
    """Refuse a repair calibrated on more images than the protocol freezes.

    Lives in the drivers rather than the adapters: `calibrate` hands out images in
    the frozen order and some callers read held-out images past the prefix on
    purpose, while a cap here knows the caller is fitting a repair.
    """
    from suture.adapters import registry as _R

    spec = _R.get(model)
    row = spec.splits.SPLITS.get(model) if spec.splits is not None else None
    if row is None or row.calib_kind == "all":
        return
    nb = spec.default_calib_batches if n_batches is None else int(n_batches)
    bs = spec.default_calib_batch if batch_size is None else int(batch_size)
    if nb * bs > row.n_calib:
        raise SystemExit(
            f"  ! {model}: --calib-batches {nb} x --calib-batch {bs} = {nb*bs} "
            f"images, and the frozen calibration draw is {row.n_calib} "
            f"(docs/PROTOCOL.md §2, networks/splits.py). Raising it changes "
            f"the protocol.")


def _seeds_for(spec, requested) -> list:
    """Which trained checkpoints to sweep. `(None,)` = the model has just one."""
    if spec.seeds == (None,):
        return [None]
    if not requested:
        return [spec.seeds[0]]
    unknown = [s for s in requested if s not in spec.seeds]
    if unknown:
        raise SystemExit(f"--seeds {unknown} not available for {spec.name}; "
                         f"it has {list(spec.seeds)}.")
    return list(requested)


# How a `cell.json` stamp that lacks a key reads: the value a stamp without it
# was run at, which is what a resume compares against. A stamp with no `split`
# was measured on the evaluation split, and one with no `ridge_form` under the
# absolute ridge; reading silence as anything else would relabel what a table
# measured, or refuse every resume.
_LEGACY_CELL_DEFAULTS = {"metric": "l2", "scores_sha256": None,
                         "decompose": True, "split": "evaluation",
                         "ridge_form": LEGACY_RIDGE_FORM, "coupling": []}


def add_coupling_arguments(parser) -> None:
    """The flags that let layers be cut together, for the drivers that admit layers."""
    parser.add_argument("--depthwise", action="store_true",
                        help="cut depthwise convolutions with the layer before them")
    parser.add_argument("--streams", action="store_true",
                        help="cut all the layers added into a skip path together")


def coupling(args) -> dict[str, bool]:
    """The flags of `add_coupling_arguments` that were given, for `prunable_set`."""
    return {name: True for name in ("depthwise", "streams") if getattr(args, name, False)}


def run(args) -> int:
    """Measure the table `args` describes and write it to `args.out_dir`.

    `args` is the namespace `scripts/sensitivity.py` parses; every field it
    reads is a flag that runbook names.
    """
    from suture.adapters import registry as R
    from suture.engine.selection import (NATIVE_METRICS, apply_panel,
                                        panel_digest, panel_for_seed)

    # `--ratios` defaults to None so "not given" can be told from "given the
    # default value"; that is what keeps `--keep-points` and `--ratios` exclusive.
    if args.ratios is None:
        args.ratios = [0.25, 0.5, 0.75]
    if args.keep_points is not None and args.keep_points < 1:
        raise SystemExit("--keep-points must be >= 1")

    # Raising a calibration size is a protocol change, not a flag
    # (`docs/PROTOCOL.md` §3.1).
    _assert_frozen_calib(args.model, args.calib_batches, args.calib_batch)

    spec = R.get(args.model)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"sensitivity_{args.model}.csv"
    seeds = _seeds_for(spec, args.seeds)

    # --- the plan-provenance axis -------------------------------------------
    # The split role is declared here, asserted inside the cell by the adapter
    # and reported back by it, so a directory's stamp records what was measured
    # rather than what was asked for (`docs/PROTOCOL.md` §2.6).
    _splits = spec.splits

    if args.split == "planning":
        if args.max_samples is not None:
            raise SystemExit(
                "  ! --max-samples is refused with --split planning. Its size "
                "is part of the protocol (networks/splits.py: n_plan), and a "
                "truncated split is another split.")
        # Refused here as well as in the adapter, so a model with no planning
        # slice costs nothing to discover.
        if _splits is None:
            raise SystemExit(f"no data-split row for {args.model!r}: its spec "
                             f"declares no frozen data roles, so it has no "
                             f"planning slice.")
        _splits.eval_role_split(args.model, "planning")
        P(f"  provenance: {_splits.describe(args.model)}")
    else:
        P("  --split evaluation: this table is measured on the split results are "
          "\n    reported on (docs/PROTOCOL.md §2.6). The stamp records it and "
          "\n    scripts/build_plan.py refuses the table unless told otherwise.")

    # --- the selection axis ---------------------------------------------------
    # Two routes, decided here and nowhere else. Without --scores, `metric` rides
    # through to `prune_producer_layer`, which scores the weight itself. With
    # --scores, the keep-set is resolved here from the panel and written into the
    # plan item, so the surgery never scores anything and the panel is the
    # authority.
    panel = panel_sha = None
    if args.scores:
        from suture.engine.selection import check_panel_ridge, load_panel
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

    # --- the admitted prunable set, by prune-then-forward ---------------------
    P(f"[{args.model}] tracing and admitting the prunable set "
      f"(probe ratio {args.probe_ratio})")
    model = spec.build(seed=seeds[0], device=args.device)
    # Through the adapter, never `conv_prunable_set` directly: which producer
    # kinds a network admits is a property of the model, and a conv-only call
    # would miss every Linear producer of a transformer.
    admitted, rejected = spec.prunable_set(
        model, probe_ratio=args.probe_ratio, device=args.device,
        with_rejects=True, **coupling(args))
    wiring = {it["conv_name"]: it for it in admitted}
    (out / f"prunable_{args.model}.json").write_text(json.dumps(
        {"model": args.model, "probe_ratio": args.probe_ratio,
         "input_size": list(spec.input_size), "admitted": admitted,
         "rejected": rejected}, indent=1))
    P(f"  admitted {len(admitted)} producer(s), rejected {len(rejected)}; "
      f"wiring written to {out / f'prunable_{args.model}.json'}")

    layers = args.layers or [it["conv_name"] for it in admitted]
    if args.layers_from_scores:
        if panel is None:
            raise SystemExit("  ! --layers-from-scores needs --scores.")
        scored = set(panel_for_seed(panel, seeds[0]))
        dropped = [n for n in layers if n not in scored]
        if dropped:
            P(f"  --layers-from-scores: {len(dropped)} of {len(layers)} producer(s) "
              f"are not in the panel and are DROPPED from the sweep — the selector "
              f"does not reach them, and a per-layer fallback to another metric "
              f"would make a mixed criterion (docs/PROTOCOL.md §5.1):")
            for n in dropped:
                P(f"      {n}")
        layers = [n for n in layers if n in scored]
        if not layers:
            raise SystemExit("  ! --layers-from-scores left no producers at all.")
        P(f"  sweeping {len(layers)} producer(s), the panel's own set")
    missing = [n for n in layers if n not in wiring]
    if missing:
        raise SystemExit(f"--layers not in the admitted set: {missing}")

    # `--keep-points` replaces the shared ratio grid, so the stamp records no
    # ratios then rather than a default the run never used.
    cell = {"model": args.model, "arm": args.arm,
            "ratios": None if args.keep_points is not None else list(args.ratios),
            "seeds": [s for s in seeds], "max_samples": args.max_samples,
            "l2": args.l2, "ridge_form": args.ridge_form, "calib_seed": args.calib_seed,
            "calib_batches": args.calib_batches, "calib_batch": args.calib_batch,
            "metric": args.metric, "scores_sha256": panel_sha,
            # Which option set the allocator will get: a shared ratio grid and a
            # per-layer keep grid are two different tables and must not be merged.
            "keep_points": args.keep_points,
            # Which layers may be cut together (`--depthwise`, `--streams`).
            "coupling": sorted(coupling(args)),
            # Rows are keyed on (seed, layer, ratio) and cannot express which
            # images the damage was measured on, so two provenances in one
            # directory are refused, like two arms or two selections.
            "split": args.split}
    stamp = out / "cell.json"
    if stamp.is_file():
        prev = json.loads(stamp.read_text())
        # An absent key reads as the value that stamp was run at
        # (`_LEGACY_CELL_DEFAULTS`), not as None.
        differing = {k: (prev.get(k, _LEGACY_CELL_DEFAULTS.get(k)), v)
                     for k, v in cell.items()
                     if k not in ("ratios", "seeds", "split_provenance")
                     and prev.get(k, _LEGACY_CELL_DEFAULTS.get(k)) != v}
        if differing and not args.force:
            raise SystemExit(
                f"  ! {out} already holds a different cell {differing}. Rows are keyed "
                f"on (layer, ratio) alone and cannot express one — use a separate "
                f"--out-dir, or --force to overwrite.")
    stamp.write_text(json.dumps(cell, indent=1))

    done: dict[tuple, dict] = {}
    if csv_path.is_file() and not args.force:
        for r in csv.DictReader(csv_path.open()):
            done[(r["seed"], r["layer"], r["ratio"])] = r
        P(f"  resuming: {len(done)} row(s) already in {csv_path.name}")

    rows: list[dict] = list(done.values())
    _per_layer = {n: _layer_cuts(int(wiring[n]["c_out"]), ratios=args.ratios,
                                 keep_points=args.keep_points,
                                 groups=wiring[n].get("groups", 1))
                  for n in layers}
    n_todo = len(seeds) * sum(len(v) for v in _per_layer.values()) + len(seeds)
    if args.keep_points is None:
        P(f"  {n_todo} evaluation(s) to run = {len(seeds)} seed(s) x "
          f"({len(layers)} layer(s) x {len(args.ratios)} ratio(s) + 1 dense)")
        P(f"  the allocator's resolution is this grid: {args.ratios}. A plan can "
          f"only be a\n    combination of these cuts, so the operating point is "
          f"quantised by the TABLE.")
    else:
        _n = sorted({len(v) for v in _per_layer.values()})
        _r = sorted({r for v in _per_layer.values() for r, _ in v})
        P(f"  {n_todo} evaluation(s) to run = {len(seeds)} seed(s) x "
          f"({len(layers)} layer(s) x {args.keep_points} keep-point(s) + 1 dense)")
        P(f"  per-layer grid: {_n} point(s) per layer, {len(_r)} distinct ratio(s) "
          f"across the set")

    # With a panel the keep-set is explicit and the surgery never consults
    # `metric`, so the worker gets a weight-only name rather than a stream name
    # it could not score.
    kw = dict(metric=(args.metric if panel is None else "l2"), l2=args.l2,
              ridge_form=args.ridge_form, device=args.device, max_samples=args.max_samples,
              calib_batches=args.calib_batches, calib_batch=args.calib_batch,
              calib_seed=args.calib_seed, timeout=args.timeout,
              eval_split=args.split)

    baselines: dict = {}
    for seed in seeds:
        tag = args.model if seed is None else f"{args.model}/seed{seed}"
        # The dense point is measured here, in this harness, first: every damage
        # figure below is a difference against this row, never against a
        # baseline read from a document.
        t0 = time.time()
        base = R.run_cell_in_fresh_process(args.model, seed=seed, **kw)
        baselines[seed] = base
        P(f"  [dense] {tag}: {base['metric_name']} {base['metric']:.4f} over "
          f"{base['n_images']} images of {base['eval_split_name']} "
          f"({base['eval_split']}), {base['params']:,} params "
          f"({time.time()-t0:.1f}s)")
        # Taken from the child's report, not from the request, so an adapter that
        # accepted `planning` and evaluated something else is caught.
        if base["eval_split"] != args.split:
            raise SystemExit(
                f"  ! asked for the {args.split!r} role and the adapter reports "
                f"{base['eval_split']!r}. Refusing: the provenance a plan file "
                f"records must be what was measured.")

    # The measured provenance, written into the stamp once the first cell has
    # confirmed it. `build_plan.py` reads it from here and refuses an
    # evaluation-split table without an explicit opt-in.
    _b0 = baselines[seeds[0]]
    cell["split_provenance"] = {
        "role": _b0["eval_split"], "split_name": _b0["eval_split_name"],
        "n_images": _b0["n_images"], "sha256": _b0["eval_split_sha256"],
        "split_seed": (_splits.SPLIT_SEED if args.split == "planning" else None),
    }
    stamp.write_text(json.dumps(cell, indent=1))

    gaps = []
    for seed in seeds:
        base = baselines[seed]
        tag = args.model if seed is None else f"{args.model}/seed{seed}"
        for name in layers:
            item = wiring[name]
            c_out = int(item["c_out"])
            for ratio, keep in _layer_cuts(c_out, ratios=args.ratios,
                                           keep_points=args.keep_points,
                                           groups=item.get("groups", 1)):
                key = ("" if seed is None else str(seed), name, str(ratio))
                if key in done:
                    continue
                # `keep_count` on the item, not just `ratio`: it is the exact cut,
                # and the surgery gives it precedence.
                plan = [dict(item, ratio=float(ratio), keep_count=int(keep))]
                if panel is not None:
                    plan = apply_panel(plan, panel_for_seed(panel, seed),
                                       args.metric)
                t0 = time.time()
                res = R.run_cell_in_fresh_process(
                    args.model, plan=plan, arm=args.arm, seed=seed, **kw)
                damage = (base["metric"] - res["metric"]) * 100.0
                if res["route_gap_max"] is not None:
                    gaps.append(res["route_gap_max"])
                rows.append({
                    "model": args.model, "seed": "" if seed is None else seed,
                    "layer": name, "c_out": c_out, "keep": keep, "ratio": ratio,
                    "arm": args.arm, "selection_metric": args.metric,
                    # Which images this damage figure is a difference over.
                    "split": args.split,
                    "split_name": base["eval_split_name"],
                    "metric_name": base["metric_name"],
                    "baseline": round(base["metric"], 6),
                    "metric": round(res["metric"], 6),
                    "damage_pp": round(damage, 4),
                    "params": res["params"],
                    "params_removed": base["params"] - res["params"],
                    "macs_conv": res["macs_conv"],
                    "macs_conv_removed": (None if res["macs_conv"] is None
                                          else base["macs_conv"] - res["macs_conv"]),
                    # `macs_conv` counts convolutions only; on a network whose
                    # producers are Linear, `macs_total_removed` measures the cut.
                    "macs_total": res.get("macs_total"),
                    "macs_total_removed": (
                        None if res.get("macs_total") is None
                        else base["macs_total"] - res["macs_total"]),
                    "n_images": res["n_images"],
                    "n_calib_images": res["n_calib_images"],
                    "route_gap_max": res["route_gap_max"],
                    "seconds": round(time.time() - t0, 1),
                    # The phase columns, so a cost question about the
                    # calibration can be answered from the table
                    # (`docs/PIPELINE.md` §4). Read `t_calibrate` off a pruned
                    # row: the dense cell takes no calibration draw.
                    **timing_columns(res),
                })
                P(f"  [{tag}] {name[-42:]:>42s} r={ratio:<5} keep {keep:4d}/{c_out:<4d} "
                  f"{base['metric_name']} {res['metric']:.4f}  damage {damage:+7.3f} pp  "
                  f"-{rows[-1]['params_removed']:,} params  ({rows[-1]['seconds']}s)")
                write_csv(csv_path, rows)

    write_csv(csv_path, rows)
    json.dump({s if s is not None else "": {k: v for k, v in b.items()
                                            if k not in ("consumers", "extra")}
               for s, b in baselines.items()},
              open(out / f"dense_{args.model}.json", "w"), indent=1)

    P(f"\n  wrote {csv_path} ({len(rows)} rows) and "
      f"{out / f'dense_{args.model}.json'}")
    if gaps:
        worst = max(gaps)
        verdict = ("OK" if worst < ROUTE_GAP_GATE
                   else "INVESTIGATE — the moment path disagrees with itself")
        P(f"  worst two-route disagreement: {worst:.2e} ({verdict}, "
          f"gate {ROUTE_GAP_GATE:.0e})")
    else:
        P("  no two-route gap reported (arm 'none' computes no decomposition).")
    P("  this table consumes LABELS. The repair is label-free; the operating point "
      "\n    it feeds is not. State that wherever the plan is quoted.")
    if args.split == "planning":
        P(f"  provenance: {cell['split_provenance']['n_images']} images of "
          f"{cell['split_provenance']['split_name']} "
          f"[{cell['split_provenance']['sha256']}], seed "
          f"{cell['split_provenance']['split_seed']}."
          f"\n    Held out from the calibration images, not from the checkpoint's "
          f"training, so it ranks\n    the layers and its damage is not the "
          f"evaluation split's.")
    else:
        P("  this table was measured on the split results are reported on; "
          "build_plan.py refuses it\n    without --allow-eval-split-provenance.")
    return 0
