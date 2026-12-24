"""
===============================================================================
File:               activation_propagation.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        How far the error of a cut travels through a network, with and
                    without the repair. The same batches run through the dense network
                    and through each compressed variant, and the output of every
                    convolution and linear layer is compared with the dense one.

                    The deviation is relative, so above 1 the error carries more energy
                    than the dense output. A cut producer has no dense counterpart of the
                    same width; it is recorded as unpaired and marked on the figure.

                    Forward passes only: no annotation is read and no score computed. The
                    images are held out from the repair, by default the tail of the
                    adapter's fixed calibration order. `--probe-split evaluation` reads
                    the evaluation images instead (detectors only).

                    Writes `results_final/<model>/diagnostics/activation_propagation_<cell>.json`.

Usage (from thesis/):
    python scripts/activation_propagation.py --model resnet20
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

from suture.utils.jsonio import write_json  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    allocated_dir, diagnostics_dir, ladder_csv_name, manifest_path, plans_dir, spec,
    wiring_path,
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
                    help="one allocated cell; the default is both "
                         "diagnostic points from the manifest")
    ap.add_argument("--single-layer", default=None, metavar="PRODUCER",
                    help="cut one admitted producer instead of an allocated "
                         "plan, for the single-layer demonstration. Requires "
                         "--ratio. Every protocol constant is taken from the "
                         "model's budget_5.0 cell, so the selector, ridge, "
                         "target and calibration draw are the thesis's.")
    ap.add_argument("--ratio", type=float, default=None,
                    help="removal fraction for --single-layer; must be one of "
                         "the seven frozen grid values")
    ap.add_argument("--variants", nargs="+", default=["none", "full"],
                    help="which compressed variants to profile against dense")
    ap.add_argument("--probe-split", default="training",
                    choices=["training", "evaluation"],
                    help="where the probe images come from. `training` is the "
                         "tail of the calibration order past the repair's own "
                         "images; `evaluation` is the evaluation split, on the "
                         "two detectors only")
    ap.add_argument("--probe-batches", type=int, default=None,
                    help="how many probe batches. Default 4 on the training "
                         "probe and the whole split on the evaluation probe, "
                         "where a smaller number is a smoke test")
    ap.add_argument("--probe-batch", type=int, default=2,
                    help="keep small: one batch of dense activations for every "
                         "layer is held at once")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write the trace here instead of the model's "
                         "diagnostics directory, so a reproduction check never "
                         "overwrites a committed trace")
    ap.add_argument("--scope", default="operators",
                    choices=["operators", "conv_linear", "owns_parameters"],
                    help="which modules to watch. `operators` (the default) is "
                         "the layers that carry the computation: convolutions, "
                         "transposed convolutions, linear maps and attention "
                         "blocks. `owns_parameters` adds every normalisation "
                         "and scalar, which accounts for 100 %% of the "
                         "parameters but interleaves each layer with its own "
                         "normalisation")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    key = args.model
    sp = spec(key)
    if args.single_layer or args.ratio is not None:
        if not (args.single_layer and args.ratio is not None):
            raise SystemExit("  ! --single-layer and --ratio are used together")
        if args.budget:
            raise SystemExit("  ! --single-layer replaces --budget; pass one")
        # The seven frozen fractions: keep k of 8, k = 1..7.
        grid = sorted(round(1 - k / 8, 3) for k in range(1, 8))
        if round(args.ratio, 3) not in grid:
            raise SystemExit(
                f"  ! ratio {args.ratio} is not on the frozen grid {grid}. "
                "Refusing to measure off it: the seven fractions are the "
                "protocol's resolution.")
        return _single(key, sp, args)
    budgets = [args.budget] if args.budget else _diagnostic_budgets(key)
    rc = 0
    for budget in budgets:
        rc |= _one(key, sp, budget, args)
    return rc


def _split_tag(args) -> str:
    """The file-name suffix of an evaluation-split trace: the training-probe
    names stay as they were, so no committed trace is overwritten."""
    return "_evaluation" if args.probe_split == "evaluation" else ""


class _EvaluationProbe:
    """The evaluation split's images, preprocessed as the evaluation reads them,
    in batches; re-iterable, because the trace walks the probe once per variant.

    Streamed, never held: 5,000 images at 640 or 704 px are tens of gigabytes.
    The evaluation's own preprocessing, so the probe is the images the score
    is read on: YOLO-NAS-Pose-N through `build_val_loader` (the letterbox),
    RF-DETR-Large through `preprocess_image` on the sorted `val2017` ids. No
    annotation is read beyond what enumerates the split, and no score is made.
    """

    def __init__(self, key: str, batch: int, limit: int | None, device: str):
        self.batch, self.device, self.loader, self.files = batch, device, None, None
        if key == "yolo_nas_pose_n":
            from networks.yolo_nas_pose_n.adapter import INPUT_PX
            from networks.yolo_nas_pose_n.runner import build_val_loader
            self.loader = build_val_loader(input_size=INPUT_PX, batch_size=batch,
                                           max_samples=limit)
            self.n_images, self.px = len(self.loader.dataset), INPUT_PX
        elif key == "rfdetr_large":
            from networks.rfdetr_large.adapter import INPUT_PX
            from networks.coco_boxes import coco_image_list
            _, _, self.files, _ = coco_image_list(limit=limit)
            self.n_images, self.px = len(self.files), INPUT_PX
        else:
            raise SystemExit(f"  ! --probe-split evaluation serves the two detectors "
                             f"only, not {key!r}")

    def __len__(self) -> int:
        return -(-self.n_images // self.batch)

    def __iter__(self):
        import torch
        if self.loader is not None:
            for b in self.loader:
                yield b[0].to(self.device)
            return
        from networks.rfdetr_large.boxes import preprocess_image
        for i in range(0, len(self.files), self.batch):
            yield torch.stack([preprocess_image(f, self.px)[0]
                               for f in self.files[i:i + self.batch]]).to(self.device)


def _probe(key, rspec, stamp, args, n_cb: int, n_bs: int):
    """The images the trace is read on, their count and their record.

    `training`: the tail of the calibration order past the repair's own
    `n_cb` batches, held in memory. `evaluation`: the evaluation split,
    streamed (`_EvaluationProbe`).
    """
    import torch
    seed = stamp.get("calib_seed", 0)
    if args.probe_split == "evaluation":
        limit = None if args.probe_batches is None else args.probe_batches * args.probe_batch
        probe = _EvaluationProbe(key, args.probe_batch, limit, args.device)
        return probe, probe.n_images, {
            "n_images": probe.n_images, "n_batches": len(probe), "split": "evaluation",
            "source": f"the evaluation split (val2017) at {probe.px} px, with the "
                      "evaluation's own preprocessing; disjoint from the calibration "
                      "pool, which is train2017",
            "seed": seed}
    n_batches = 4 if args.probe_batches is None else args.probe_batches
    n_extra = max(1, -(-n_batches * args.probe_batch // n_bs))
    pool = list(rspec.calibration_stream(
        first_batch=n_cb, n_batches=n_extra, batch_size=n_bs, seed=seed,
        device=args.device))
    if not pool:
        raise SystemExit(
            f"  ! this adapter's pool holds no batch past the {n_cb} calibration "
            f"batches, so the measurement would be made on the repair's own images.")
    tail = torch.cat([b.detach() for b in pool], dim=0)[:n_batches * args.probe_batch]
    probe = [tail[i:i + args.probe_batch]
             for i in range(0, tail.shape[0], args.probe_batch)]
    n_probe = int(tail.shape[0])
    return probe, n_probe, {
        "n_images": n_probe, "n_batches": len(probe),
        "source": f"the tail of the adapter's fixed calibration order, past the "
                  f"{n_cb * n_bs} images the repair was fitted on; disjoint by "
                  "construction",
        "calibration_images_skipped": n_cb * n_bs, "seed": seed}


def _single(key, sp, args) -> int:
    """One admitted producer cut alone, traced through the rest of the network.

    The single-layer demonstration. It answers the narrowest form of the
    question the thesis asks: physical removal changes a layer's output, and a
    closed-form re-solve of the survivors puts the downstream representation
    back. One cut, so nothing compounds and nothing is confounded by a plan.

    The producer and the fraction are chosen BEFORE the measurement and for
    stated structural reasons, never by trying several and keeping the best.

    Every protocol constant comes from an allocated cell of the model (all share them): the
    selector and its digest, the ridge, the reconstruction target, the variance
    convention and the calibration draw. So this is the thesis's repair on one
    layer, not a second method.
    """
    import torch
    from suture.engine.compensation import LEGACY_RIDGE_FORM
    from suture.engine.decomposition import repair_plan_sequential
    from suture.adapters import registry as R
    from suture.engine.selection import apply_panel, load_panel, panel_for_seed
    from suture.utils.layer_profile import activation_deviation

    cell = min(allocated_dir(key).glob("budget_*"))
    stamp = json.loads((cell / "cell.json").read_text())
    rows = list(csv.DictReader((cell / ladder_csv_name(key)).open()))
    seed = next((int(r["seed"]) for r in rows if r["seed"]), None)

    fv = _fill_module()
    panel_path = fv._find_panel(stamp["scores_sha256"])
    rspec = R.get(sp["model"])

    wiring = json.loads(wiring_path(key).read_text())["admitted"]
    entry = next((it for it in wiring if it["conv_name"] == args.single_layer), None)
    if entry is None:
        raise SystemExit(
            f"  ! {args.single_layer!r} is not an admitted producer of {key}. "
            f"Refusing to cut a layer the protocol never admitted.")
    c_out = int(entry["c_out"])
    keep = int(round(c_out * (1.0 - args.ratio)))
    if not 0 < keep < c_out:
        raise SystemExit(f"  ! ratio {args.ratio} leaves {keep} of {c_out} filters")
    plan_doc = {"plan": [dict(entry, ratio=args.ratio, keep_count=keep)]}

    n_cb = stamp.get("calib_batches") or rspec.default_calib_batches
    n_bs = stamp.get("calib_batch") or rspec.default_calib_batch
    probe, n_probe, probe_rec = _probe(key, rspec, stamp, args, n_cb, n_bs)

    # The plan is written out so the TASK SCORE for this same cut can be
    # measured by `ladder.py --plan-json`, from the artefact rather than from a
    # second construction of it. Activation deviation is not a task score, and
    # the demonstration needs both.
    plans_out = plans_dir(key)
    plans_out.mkdir(parents=True, exist_ok=True)
    tag0 = args.single_layer.replace(".", "_")
    plan_file = plans_out / f"plan_single_{tag0}_r{args.ratio}.json"
    write_json(plan_file, {
        "plan": plan_doc["plan"],
        "provenance": {
            "written_by": "scripts/activation_propagation.py --single-layer",
            "setting": "single-layer demonstration, NOT an allocated plan",
            "producer": args.single_layer, "ratio": args.ratio,
            "protocol_from_cell": str(cell.relative_to(ROOT)),
        }})
    print(f"  wrote {plan_file.relative_to(ROOT)}")

    dense = rspec.build(seed=seed, device=args.device)
    dense.eval()
    panel = panel_for_seed(load_panel(panel_path), seed)

    series = {}
    for variant in args.variants:
        model = rspec.build(seed=seed, device=args.device)
        model.eval()
        plan = apply_panel(plan_doc["plan"], panel, stamp["metric"])
        calib = rspec.calibrate(n_batches=n_cb, batch_size=n_bs,
                                seed=stamp.get("calib_seed", 0), device=args.device)
        repair_plan_sequential(model, plan, calib, arm=variant,
                               target=stamp.get("target", "propagated"),
                               selection=stamp["metric"], l2=stamp["l2"],
                               ridge_form=stamp.get("ridge_form", LEGACY_RIDGE_FORM),
                               varcorr_sigma=stamp["varcorr_sigma"],
                               device=args.device, decompose=False,
                               post_bn_fn=rspec.post_bn_fn, progress=False)
        series[variant] = activation_deviation(dense, model, probe, scope=args.scope,
                                               stop_at=rspec.selection_boundary)
        fin = [r["deviation"] for r in series[variant] if r["paired"]]
        print(f"  {variant:<10} {len(fin)} paired, "
              f"{sum(1 for r in series[variant] if not r['paired'])} unpaired; "
              f"median {sorted(fin)[len(fin) // 2]:.4f}, max {max(fin):.4f}")
        del model

    out = args.out_dir or diagnostics_dir(key)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.single_layer.replace(".", "_")
    # The probe size is IN THE NAME.  Without it, a convergence check
    # overwrites itself: three runs at three probe sizes all targeted one path
    # and only the last survived, so the check could not be reproduced from the
    # repository at all.  The plan warned "rename between runs"; a warning that
    # has to be obeyed by hand is not a fix.
    path = (out / f"activation_propagation_single_{tag}_r{args.ratio}"
                  f"_probe{n_probe}{_split_tag(args)}.json")
    write_json(path, {
        "model": key, "display_name": sp["display"], "seed": seed,
        "setting": "single-layer",
        "producer": args.single_layer, "ratio": args.ratio,
        "c_out": c_out, "keep_count": keep,
        "protocol_from_cell": str(cell.relative_to(ROOT)),
        "selector": {"metric": stamp["metric"],
                     "scores_sha256": stamp["scores_sha256"]},
        "ridge": {"l2": stamp["l2"],
                  "ridge_form": stamp.get("ridge_form", LEGACY_RIDGE_FORM)},
        "hook_scope": args.scope,
        "stopped_at": rspec.selection_boundary,
        "stopped_why": (None if rspec.selection_boundary is None else
                        "a selection made from the data inside the forward pass: past "
                        "it the compressed network's activations index different "
                        "objects from the dense one's"),
        "probe": probe_rec,
        "quantity": "||A_variant - A_dense||_F / ||A_dense||_F at every watched "
                    "module, both networks seeing the identical batches in the "
                    "identical order",
        "note": "one producer cut, so no compounding across a plan and no "
                "allocation effect. A module whose output width changed has no "
                "paired counterpart and carries paired=false; that is the cut "
                "itself, to be marked on a figure. This "
                "measures the representation. It is not a task score, and the "
                "task score for the same cut is measured separately.",
        "series": series})
    print(f"  wrote {path.relative_to(ROOT)}")
    return 0


def _one(key, sp, budget, args) -> int:
    import torch
    from suture.engine.compensation import LEGACY_RIDGE_FORM
    from suture.engine.decomposition import repair_plan_sequential
    from suture.adapters import registry as R
    from suture.engine.selection import apply_panel, load_panel, panel_for_seed
    from suture.utils.layer_profile import activation_deviation

    cell = allocated_dir(key, budget)
    stamp = json.loads((cell / "cell.json").read_text())
    rows = list(csv.DictReader((cell / ladder_csv_name(key)).open()))
    seed = next((int(r["seed"]) for r in rows if r["seed"]), None)
    ref = next(r for r in rows if r["arm"] == "full"
               and (r["seed"] or None) == (None if seed is None else str(seed)))

    fv = _fill_module()
    plan_path = fv._find_plan(key, cell, round(float(ref["param_red_pct"]), 6))
    panel_path = fv._find_panel(stamp["scores_sha256"])
    plan_doc = json.loads(plan_path.read_text())
    rspec = R.get(sp["model"])

    # --- the probe batches: PROVABLY DISJOINT from what the repair was fitted on
    #
    # The calibration set would flatter the repaired network: the solve
    # minimises very nearly the quantity measured here, on exactly those images.
    #
    # Every adapter hands out its calibration pool in one fixed order, a
    # seeded permutation on the classifiers, a sorted image-id prefix on the
    # detectors, and the repair takes the first `n_calib` of it. So asking for
    # the batches after the first `n_calib` images yields images the repair
    # never saw, with no second draw; the stream loads only those batches.
    n_cb = stamp.get("calib_batches") or rspec.default_calib_batches
    n_bs = stamp.get("calib_batch") or rspec.default_calib_batch
    probe, n_probe, probe_rec = _probe(key, rspec, stamp, args, n_cb, n_bs)

    dense = rspec.build(seed=seed, device=args.device)
    dense.eval()
    panel = panel_for_seed(load_panel(panel_path), seed)

    series = {}
    for variant in args.variants:
        model = rspec.build(seed=seed, device=args.device)
        model.eval()
        plan = apply_panel(plan_doc["plan"], panel, stamp["metric"])
        # Exactly the cell's own draw: the FIRST n_cb batches of the same
        # fixed order, which is what `ladder.py` passed when it measured it.
        calib = rspec.calibrate(n_batches=n_cb, batch_size=n_bs,
                                seed=stamp.get("calib_seed", 0),
                                device=args.device)
        repair_plan_sequential(model, plan, calib, arm=variant,
                               target=stamp.get("target", "propagated"),
                               selection=stamp["metric"], l2=stamp["l2"],
                               ridge_form=stamp.get("ridge_form", LEGACY_RIDGE_FORM),
                               varcorr_sigma=stamp["varcorr_sigma"],
                               device=args.device, decompose=False,
                               post_bn_fn=rspec.post_bn_fn, progress=False)
        series[variant] = activation_deviation(dense, model, probe, scope=args.scope,
                                               stop_at=rspec.selection_boundary)
        fin = [r["deviation"] for r in series[variant] if r["paired"]]
        print(f"  {variant:<10} {len(fin)} paired layer(s), "
              f"{sum(1 for r in series[variant] if not r['paired'])} unpaired; "
              f"deviation median {sorted(fin)[len(fin) // 2]:.4f}, "
              f"max {max(fin):.4f}")
        del model

    out = args.out_dir or diagnostics_dir(key)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"activation_propagation_budget_{budget}{_split_tag(args)}.json"
    write_json(path, {
        "model": key, "display_name": sp["display"], "seed": seed,
        "cell": str(cell.relative_to(ROOT)),
        "plan": str(plan_path.relative_to(ROOT)),
        "param_red_pct_cell": float(ref["param_red_pct"]),
        "ridge": {"l2": stamp["l2"],
                  "ridge_form": stamp.get("ridge_form", LEGACY_RIDGE_FORM)},
        "hook_scope": args.scope,
        "stopped_at": rspec.selection_boundary,
        "stopped_why": (None if rspec.selection_boundary is None else
                        "a selection made from the data inside the forward pass: past "
                        "it the compressed network's activations index different "
                        "objects from the dense one's"),
        "probe": probe_rec,
        "quantity": "||A_variant - A_dense||_F / ||A_dense||_F at every weighted "
                    "layer, both networks seeing the identical batches in the "
                    "identical order",
        "note": "a layer whose output width changed has no paired counterpart "
                "and is recorded with paired=false; those are the cut producers "
                "and are marked, never dropped",
        "series": series,
    })
    print(f"  wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
