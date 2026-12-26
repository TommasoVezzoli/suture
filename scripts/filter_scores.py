"""
===============================================================================
File:               filter_scores.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Score every filter of a network once, under one or more importance
                    criteria, and write the scores to a file that every later step reads.

                    `sensitivity.py`, `build_plan.py` and `ladder.py` take the file through
                    `--scores` and keep the highest-scoring filters of each layer. The
                    scores are computed once because they are float sums over calibration
                    images: recomputed on another device, a near tie can resolve the other
                    way and a different set of filters survives. Every later step records
                    the digest of the file it read.

                    Scores belong to a checkpoint, so a network with several checkpoints
                    has one set per seed, and a layer of another width is refused.

                    The gradient criteria read labels. The repair never does, so a run
                    that prunes by one of them has to say so.

Usage:
    python scripts/filter_scores.py --model resnet20 --seeds 0 \
        --metrics obc_greedy l2 --ridge-form relative \
        --wiring prunable_resnet20.json --out filter_scores_resnet20.json

    # check the file's weight-only scores against the surgery's own choice
    python scripts/filter_scores.py --model resnet20 --seeds 0 \
        --metrics obc_greedy l2 --ridge-form relative \
        --wiring prunable_resnet20.json --out filter_scores_resnet20.json \
        --verify-native
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from suture.engine.sensitivity import P, _seeds_for  # noqa: E402


def _verify_native(model_name: str, seed, items, layers, ratios, *,
                   device: str) -> list[str]:
    """Compare the file's `l2` and `wvr` keep-sets with `prune_producer_layer`'s.

    The scores and the surgery compute these two criteria in separate code, both
    folding the BatchNorm scale into the weight. The comparison is on the kept
    filters, which is what a cut uses, at every ratio given.
    """
    import copy

    import torch

    from suture.algo.pruning import prune_producer_layer
    from suture.adapters import registry as R
    from suture.engine.selection import NATIVE_METRICS, keep_from_panel

    spec = R.get(model_name)
    model = spec.build(seed=seed, device=device)
    model.eval()
    bad: list[str] = []
    for metric in NATIVE_METRICS:
        for it in items:
            name, c_out = it["conv_name"], int(it["c_out"])
            if metric not in layers[name]["scores"]:
                continue
            for r in ratios:
                probe = copy.deepcopy(model)
                native, _, _ = prune_producer_layer(
                    probe, name, [], float(r),
                    post_bn_name=it.get("post_bn_name"), selection=metric,
                    device=device, groups=it.get("groups", 1),
                    coupled=it.get("coupled", ()))
                panel = keep_from_panel(layers, name, metric, c_out=c_out,
                                        ratio=float(r), groups=it.get("groups", 1))
                if sorted(int(i) for i in native) != panel:
                    bad.append(f"{metric} {name} r={r}: native "
                               f"{sorted(int(i) for i in native)} != panel {panel}")
                del probe
    del model
    torch.cuda.empty_cache() if device.startswith("cuda") else None
    return bad


def _reachability(model_name: str, items, metrics, *, device: str) -> list[dict]:
    """Which criteria can be computed on which producers, without computing any.

      `l2`, `random`       always.
      `wvr`                convolutions only; an `nn.Linear` has no spatial kernel.
      gradient criteria    need `calibrate_labelled` and `loss_fn` on the spec.
      calibrated criteria  every producer whose consumers' input spans fit.

    This costs one model build and a read of the wiring, so it is worth running
    before a long scoring run. It says that a criterion is defined on a layer,
    not that it is a good one.
    """
    from suture.engine._wiring import consumer_geometry, normalise_consumer_spec
    from suture.adapters import registry as R
    from suture.engine.selection import (CALIBRATED_METRICS, GRADIENT_METRICS,
                                        NATIVE_METRICS)
    from suture.utils.modules import get_layer

    spec = R.get(model_name)
    model = spec.build(seed=(spec.seeds[0] if spec.seeds != (None,) else None),
                       device=device)
    model.eval()
    has_labels = spec.calibrate_labelled is not None and spec.loss_fn is not None
    out = []
    for it in items:
        name, c_out = it["conv_name"], int(it["c_out"])
        producer = get_layer(model, name)
        is_4d = getattr(producer, "weight", None) is not None and \
            producer.weight.dim() == 4
        blockers = []
        entries = it.get("next_layer_names", [])
        if not entries:
            blockers.append("no consumer")
        for entry in entries:
            cs = normalise_consumer_spec(entry, c_out)
            geom = consumer_geometry(get_layer(model, cs["name"]))
            # A consumer that reads a concatenation is fine: the greedy takes the
            # producer's span and leaves the other branch free. A span that does
            # not fit the input at all is a wiring defect.
            if cs["offset"] < 0 or cs["offset"] + cs["length"] > geom["c_in"]:
                blockers.append(
                    f"{cs['name']}: span [{cs['offset']}, "
                    f"{cs['offset'] + cs['length']}) does not fit {geom['c_in']} "
                    f"input channels")
        row = {"layer": name, "c_out": c_out}
        for m in metrics:
            if m in NATIVE_METRICS:
                row[m] = "ok" if (m != "wvr" or is_4d) else "no: producer is not 4-D"
            elif m in GRADIENT_METRICS:
                row[m] = "ok" if has_labels else "no: spec has no calibrate_labelled/loss_fn"
            elif m in CALIBRATED_METRICS:
                row[m] = "ok" if not blockers else "no: " + "; ".join(blockers)
            else:                                  # `random`, the control
                row[m] = "ok"
        out.append(row)
    del model
    return out


def main() -> int:
    from suture.adapters import registry as R
    from suture.engine.compensation import RIDGE_FORMS
    from suture.engine.selection import (GRADIENT_METRICS, PANEL_METRICS,
                                        PANEL_VERSION, compute_panel, panel_digest)

    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--model", required=True, choices=R.available())
    ap.add_argument("--seeds", nargs="*", type=int, default=[],
                    help="checkpoints to score. The panel is per checkpoint.")
    ap.add_argument("--metrics", nargs="+", default=list(PANEL_METRICS),
                    choices=list(PANEL_METRICS))
    ap.add_argument("--wiring", default=None,
                    help="prunable_<model>.json from the sensitivity run. Without "
                         "it the admitted set is re-traced, which is not free.")
    ap.add_argument("--layers", nargs="*", default=None,
                    help="restrict to these producers (default: the whole set)")
    ap.add_argument("--calib-batches", type=int, default=None,
                    help="unlabelled batches for the Grams (obc_greedy, act_var); "
                         "default: the repair's own draw")
    ap.add_argument("--calib-batch", type=int, default=None)
    ap.add_argument("--grad-batches", type=int, default=128,
                    help="LABELLED batches for the gradient streams (128 x 32 = "
                         "4096 images)")
    ap.add_argument("--grad-batch", type=int, default=32)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--l2", type=float, default=1e-3,
                    help="ridge coefficient for the greedy-OBC eliminations; match "
                         "the repair's")
    ap.add_argument("--ridge-form", default=None, choices=list(RIDGE_FORMS),
                    help="how --l2 sets the ridge (engine.compensation.RIDGE_FORMS); "
                         "match the repair's. Required unless --dry-run")
    ap.add_argument("--saliency-weight", default="relative",
                    choices=("relative", "energy"))
    ap.add_argument("--probe-ratio", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-unreachable", action="store_true",
                    help="leave out the producers on which a requested criterion "
                         "cannot be computed, instead of stopping at the first "
                         "one. The producers left out are listed.")
    ap.add_argument("--dry-run", action="store_true",
                    help="report which criteria can be computed on each producer "
                         "and exit without computing any. Writes "
                         "<out>.reachability.json beside --out.")
    ap.add_argument("--verify-native", action="store_true",
                    help="check the panel's l2/wvr keep-sets against the surgery's "
                         "own at --verify-ratios")
    ap.add_argument("--verify-ratios", nargs="+", type=float,
                    default=[i / 16 for i in range(1, 16)])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.ridge_form is None and not args.dry_run:
        ap.error("--ridge-form is required: the obc_greedy ranking depends on it")

    spec = R.get(args.model)
    if args.calib_batches is None:
        args.calib_batches = spec.default_calib_batches
    if args.calib_batch is None:
        args.calib_batch = spec.default_calib_batch
    seeds = _seeds_for(spec, args.seeds)
    t_start = time.time()

    # --- the producer set -----------------------------------------------------
    if args.wiring:
        wiring_path = Path(args.wiring)
        if not wiring_path.is_file():
            raise SystemExit(f"--wiring: no such file {wiring_path}")
        items = json.loads(wiring_path.read_text())["admitted"]
        P(f"  wiring from {wiring_path} ({len(items)} admitted producers)")
    else:
        P(f"  re-tracing {args.model} (prune-then-forward, this is not free)")
        model = spec.build(seed=seeds[0], device=args.device)
        items = spec.prunable_set(model, device=args.device,
                                  probe_ratio=args.probe_ratio)
        wiring_path = None
        del model
    if args.layers:
        wanted = set(args.layers)
        missing = wanted - {it["conv_name"] for it in items}
        if missing:
            raise SystemExit(f"--layers not in the admitted set: {sorted(missing)}")
        items = [it for it in items if it["conv_name"] in wanted]

    # --- the reachable subset, when asked for ---------------------------------
    if args.skip_unreachable:
        reach = _reachability(args.model, items, args.metrics, device=args.device)
        bad = {r["layer"]: {m: r[m] for m in args.metrics if r[m] != "ok"}
               for r in reach if any(r[m] != "ok" for m in args.metrics)}
        if bad:
            P(f"  --skip-unreachable: dropping {len(bad)} of {len(items)} "
              f"producer(s) on which a requested metric is not computable:")
            for name, why in bad.items():
                P(f"      {name}: {why}")
            items = [it for it in items if it["conv_name"] not in bad]
        if not items:
            raise SystemExit("  ! --skip-unreachable left no producers at all.")

    P(f"[{args.model}] panel over {len(items)} producer(s) x {len(seeds)} seed(s): "
      f"{', '.join(args.metrics)}")

    # --- the dry run: can this panel be built at all? -------------------------
    if args.dry_run:
        reach = _reachability(args.model, items, args.metrics, device=args.device)
        for m in args.metrics:
            bad = [r for r in reach if r[m] != "ok"]
            P(f"  {m:<16s} {len(reach) - len(bad):3d}/{len(reach)} producer(s) "
              f"computable" + (f"  — first blocker: {bad[0]['layer']}: {bad[0][m]}"
                               if bad else ""))
        path = Path(str(args.out) + ".reachability.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"model": args.model, "metrics": list(args.metrics),
             "n_producers": len(reach), "producers": reach}, indent=1))
        P(f"  wrote {path}")
        P("  no scores were computed")
        return 0

    out_doc = {
        "panel_version": PANEL_VERSION,
        "model": args.model,
        "metrics": list(args.metrics),
        "config": {
            "wiring": None if wiring_path is None else str(wiring_path),
            "calib_batches": args.calib_batches, "calib_batch": args.calib_batch,
            "grad_batches": args.grad_batches, "grad_batch": args.grad_batch,
            "calib_seed": args.calib_seed, "l2": args.l2,
            "ridge_form": args.ridge_form,
            "saliency_weight": args.saliency_weight, "device": args.device,
        },
        "seeds": {},
    }

    for seed in seeds:
        tag = args.model if seed is None else f"{args.model}/seed{seed}"
        t0 = time.time()
        P(f"  [{tag}]")
        panel = compute_panel(args.model, seed=seed, items=items,
                              metrics=args.metrics,
                              calib_batches=args.calib_batches,
                              calib_batch=args.calib_batch,
                              calib_seed=args.calib_seed,
                              grad_batches=args.grad_batches,
                              grad_batch=args.grad_batch, l2=args.l2,
                              ridge_form=args.ridge_form,
                              saliency_weight=args.saliency_weight,
                              device=args.device, progress=True)
        out_doc["seeds"]["" if seed is None else str(seed)] = {
            "layers": panel["layers"]}
        P(f"  [{tag}] {len(panel['layers'])} producer(s) scored "
          f"({time.time()-t0:.1f}s)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=1))
    digest = panel_digest(out_path)
    P(f"\n  wrote {out_path}  sha256[:12] = {digest}")

    # --- the gate -------------------------------------------------------------
    if args.verify_native:
        P(f"\n  verifying panel l2/wvr against the surgery's own keep-sets at "
          f"{len(args.verify_ratios)} ratio(s) ...")
        bad_all: list[str] = []
        for seed in seeds:
            layers = out_doc["seeds"]["" if seed is None else str(seed)]["layers"]
            bad = _verify_native(args.model, seed, items, layers,
                                 args.verify_ratios, device=args.device)
            bad_all += [f"seed{seed}: {b}" for b in bad]
        if bad_all:
            for b in bad_all[:20]:
                P(f"    ! {b}")
            raise SystemExit(
                f"  ! {len(bad_all)} keep-set disagreement(s). The panel's "
                f"weight-only scoring convention differs from the surgery's — "
                f"nothing may be run on this panel until they agree.")
        P(f"    OK: every panel l2/wvr keep-set is identical to the surgery's "
          f"({len(seeds)} seed(s) x {len(items)} layer(s) x "
          f"{len(args.verify_ratios)} ratio(s)).")

    P(f"  total {time.time()-t_start:.1f}s")
    _labelled = [m for m in args.metrics if m in GRADIENT_METRICS]
    if _labelled:
        P(f"  {len(_labelled)} of these criteria read labels ({', '.join(_labelled)})")
    else:
        P(f"  no criterion in this file read a label ({', '.join(args.metrics)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
