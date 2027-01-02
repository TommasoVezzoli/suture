"""
===============================================================================
File:               calibration_check.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Does the repair generalise beyond the images it was fitted on, are
                    there enough of them, and how does the ridge change it? Answered per
                    consumer from second moments alone, with no evaluation.

                    Producers are cut one at a time on the dense network: those of a
                    committed plan at the plan's own keep-set (`--budget`), or every
                    admitted producer at half its width (`--admitted`). The statistics of
                    their consumers are captured on the calibration images and on a
                    held-out block of the same size, later in the same fixed order. The
                    repair is solved on nested prefixes (n/8 to n, and 2n, 4n with
                    `--max-multiple`) and, at n, over a grid of ridges in both forms. Each
                    solution is scored on both sets.

                    Reported per consumer: the relative residual ||Y - WX - b|| / ||Y||
                    without and with the repair, and `recovery`, 1 minus the squared ratio
                    of the two. A consumer behind a flatten is skipped.

                    The images are streamed in two passes that hook every consumer at once,
                    so host memory is one batch, the model and the statistics.

                    With `--max-multiple 4` the size rule (docs/PROTOCOL.md §3.1) is applied
                    and the script exits 3 when it does not select the size the protocol
                    uses. `--smoke N` stops each pass after N batches and writes nothing.

                    Writes `results_final/<model>/diagnostics/
                    calibration_check_{budget_<b>|admitted}[_x<k>].json`.

Usage (from thesis/):
    python scripts/calibration_check.py --model resnet20 --budget 5.0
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

from thesis.engine.jsonio import write_json  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    allocated_dir, diagnostics_dir, ladder_csv_name, spec,
)

RIDGES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)   # absolute λ
RELATIVE = (1e-4, 1e-3, 1e-2, 1e-1)       # α in λ = α · s
ADOPTED = (1e-3, "relative")              # the protocol's ridge (docs/PROTOCOL.md §3)
SPLITS = (8, 4, 2, 1)                     # the calibration prefixes: n/8, n/4, n/2, n


def P(*a) -> None:
    """To stderr: `super_gradients` swallows stdout on the pose network."""
    print(*a, file=sys.stderr, flush=True)


def mean_diag(acc) -> float:
    """Mean diagonal of the centred per-sample Gram of the kept rows only.

    The engine's relative ridge uses the whole input's (`ConsumerGramAccumulator.input_scale`).
    """
    n = float(acc.count)
    xbar = acc.x_sum / n
    return float((acc.XtX.diagonal().sum() - n * (xbar * xbar).sum()) / (n * acc.d_in))


def _fill_module():
    import importlib.util
    s = importlib.util.spec_from_file_location(
        "fill_variant_matrix", ROOT / "scripts" / "fill_variant_matrix.py")
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


def score(fit, held, consumer, keep_abs, l2: float, ridge_form: str) -> dict:
    """Solve on `fit`, score on `fit` and on `held`, with the engine's own code."""
    from suture.engine._wiring import new_consumer_like
    from thesis.engine.compensation import build_compensated_consumer, consumer_reconstruction_error
    comp = build_compensated_consumer(
        new_consumer_like(consumer, c_in=len(keep_abs)), fit, l2=l2,
        ridge_form=ridge_form, fit_bias=True)
    out = {}
    for tag, acc in (("in_sample", fit), ("held_out", held)):
        e0 = consumer_reconstruction_error(acc, consumer, keep_in=keep_abs)
        e1 = consumer_reconstruction_error(acc, comp)
        out[tag] = {"err_uncut": e0, "err_repaired": e1,
                    "recovery": 1.0 - (e1 / e0) ** 2 if e0 > 0 else None}
    return out


def capture(model, targets: list[dict], batches, accs: dict, on_batch=None) -> int:
    """One forward per batch, every target consumer hooked; returns the image count.

    Every call of a consumer is pooled, as the engine's own capture pools them.
    """
    import torch
    from thesis.engine.compensation import consumer_batch_rows

    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    seen: dict[str, list] = {}
    hooks = [t["module"].register_forward_hook(
        lambda _m, i, o, key=t["key"]: seen.setdefault(key, []).append((i[0], o)))
        for t in targets]
    n = 0
    try:
        with torch.no_grad():
            for b in batches:
                seen.clear()
                model(b.to(dev, dtype))
                for t in targets:
                    calls = seen.get(t["key"], [])
                    if not calls:
                        raise RuntimeError(f"the forward never reached {t['name']}")
                    for x, y in calls:
                        Xk, Yk, whole = consumer_batch_rows(
                            t["module"], t["geom"], x, y, t["row_idx"], t["partial"])
                        accs[t["key"]].update(Xk, Yk, whole=whole)
                seen.clear()
                n += int(b.shape[0])
                if on_batch is not None:
                    on_batch(n)
    finally:
        for h in hooks:
            h.remove()
    return n


def acc_bytes(d: int, c_out: int, d_whole: int) -> int:
    """Resident bytes of one accumulator, float64."""
    return 8 * (d * d + c_out * d + d + 2 * c_out + 2 * d_whole)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--model", required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--budget",
                       help="the allocated cell, e.g. 5.0 for `budget_5.0`")
    which.add_argument("--admitted", action="store_true",
                       help="every admitted producer, cut alone to half its width")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-multiple", type=int, default=1, choices=(1, 2, 4),
                    help="also fit on 2n and 4n images; the held-out block moves past them")
    ap.add_argument("--smoke", type=int, default=None, metavar="N",
                    help="stop each pass after N batches and write nothing (a "
                         "peak-memory measurement)")
    args = ap.parse_args()

    import torch
    from thesis.engine import registry as R
    from suture.engine._wiring import (
        channel_patch_rows, consumer_geometry, consumer_keep_abs,
        normalise_consumer_spec, producer_out_width)
    from thesis.engine.compensation import LEGACY_RIDGE_FORM
    from suture.engine.ranking import ConsumerGramAccumulator
    from thesis.engine.selection import apply_panel, load_panel, panel_for_seed
    from suture.utils.modules import get_layer

    key = args.model
    sp = spec(key)
    rspec = R.get(sp["model"])
    if args.admitted:
        cell = plan_path = None
        seed = rspec.seeds[0]
        stamp = {"l2": ADOPTED[0], "ridge_form": ADOPTED[1], "calib_seed": 0}
    else:
        cell = allocated_dir(key, args.budget)
        stamp = json.loads((cell / "cell.json").read_text())
        rows = list(csv.DictReader((cell / ladder_csv_name(key)).open()))
        seed = next((int(r["seed"]) for r in rows if r["seed"]), None)
        ref = next(r for r in rows if r["arm"] == "full"
                   and (r["seed"] or None) == (None if seed is None else str(seed)))
        fv = _fill_module()
        plan_path = fv._find_plan(key, cell, round(float(ref["param_red_pct"]), 6))
        panel_path = fv._find_panel(stamp["scores_sha256"])
        plan_doc = json.loads(plan_path.read_text())
    if rspec.calibration_stream is None:
        raise SystemExit(f"  ! {sp['model']} has no calibration stream")
    # The cell's own ridge, which every size is also scored under.
    cell_ridge = (float(stamp["l2"]), stamp.get("ridge_form", LEGACY_RIDGE_FORM))
    if cell_ridge[0] not in (RIDGES if cell_ridge[1] == "absolute" else RELATIVE):
        raise SystemExit(f"  ! the cell's ridge {cell_ridge} is not on the sweep")

    n_cb = stamp.get("calib_batches") or rspec.default_calib_batches
    n_bs = stamp.get("calib_batch") or rspec.default_calib_batch
    n = n_cb * n_bs
    k = args.max_multiple
    # Every prefix boundary must fall between batches; a Gram (a sum over
    # images, eval mode) does not depend on how the images are batched.
    bs = min(n_bs, n // SPLITS[0])
    if (n // SPLITS[0]) % bs:
        raise SystemExit(f"  ! {n} images do not split into {SPLITS[0]} prefixes of "
                         f"whole {bs}-image batches")
    sizes = [(f"n/{s}", n // s) for s in SPLITS] + [(f"{m}n", m * n) for m in (2, 4) if m <= k]
    at = {m: label for label, m in sizes}

    def stream(first_image: int, n_images: int):
        batches = rspec.calibration_stream(
            first_batch=first_image // bs, n_batches=n_images // bs, batch_size=bs,
            seed=stamp.get("calib_seed", 0), device=args.device)
        for i, b in enumerate(batches):
            if args.smoke is not None and i >= args.smoke:
                return
            yield b

    dense = rspec.build(seed=seed, device=args.device).eval()
    if args.admitted:
        from suture.algo.scoring import select_indices_to_prune
        from suture.engine.ranking import _weight_scores
        from thesis.results_layout import wiring_path
        plan = []
        for item in json.loads(wiring_path(key).read_text())["admitted"]:
            groups, c_out = int(item.get("groups", 1)), int(item["c_out"])
            keep, _ = select_indices_to_prune(
                _weight_scores(dense, item)["l2"],
                keep_count=groups * ((c_out // groups) // 2), groups=groups)
            plan.append({**item, "keep": keep})
    else:
        plan = apply_panel(plan_doc["plan"], panel_for_seed(load_panel(panel_path), seed),
                           stamp["metric"])

    targets, skipped = [], []
    for item in plan:
        keep = item.get("keep")
        if keep is None:
            raise SystemExit(f"  ! {item['conv_name']} carries no explicit keep-set")
        c_out = producer_out_width(get_layer(dense, item["conv_name"]))
        for entry in item.get("next_layer_names", []):
            s = normalise_consumer_spec(entry, c_out)
            if s.get("patch"):
                skipped.append({"producer": item["conv_name"], "consumer": s["name"],
                                "why": "flatten fold"})
                continue
            module = get_layer(dense, s["name"])
            geom = consumer_geometry(module)
            keep_abs = consumer_keep_abs(s, keep, geom["c_in"])
            rows_k = channel_patch_rows(keep_abs, geom["kh"], geom["kw"])
            d_whole = geom["c_in"] * geom["kh"] * geom["kw"]
            targets.append({
                "key": f"{item['conv_name']}->{s['name']}", "producer": item["conv_name"],
                "name": s["name"], "module": module, "geom": geom, "keep_abs": keep_abs,
                "row_idx": torch.tensor(rows_k, dtype=torch.long, device=args.device),
                "partial": len(rows_k) != d_whole,
                "bytes": 2 * acc_bytes(len(rows_k), geom["c_out"], d_whole)})
    gb = sum(t["bytes"] for t in targets) / 2 ** 30
    P(f"  {len(targets)} consumer(s), {len(skipped)} skipped; statistics resident: "
          f"{gb:.2f} GB on {args.device}; batches of {bs}; "
          f"held-out block from image {k * n}")

    def fresh():
        return {t["key"]: ConsumerGramAccumulator(
            len(t["row_idx"]), t["geom"]["c_out"], device=args.device) for t in targets}

    held = fresh()
    got = capture(dense, targets, stream(k * n, n), held)
    if args.smoke is None and got != n:
        raise SystemExit(f"  ! the held-out block held {got} images, not {n}")

    fit = fresh()
    records = {t["key"]: {"producer": t["producer"], "consumer": t["name"],
                          "by_size": {}, "by_size_adopted": {}} for t in targets}

    def at_boundary(seen: int) -> None:
        label = at.get(seen)
        if label is None:
            return
        for t in targets:
            rec, f, h = records[t["key"]], fit[t["key"]], held[t["key"]]
            rec["by_size"][label] = {"rows": f.count,
                                     **score(f, h, t["module"], t["keep_abs"], *cell_ridge)}
            rec["by_size_adopted"][label] = {
                "rows": f.count, **score(f, h, t["module"], t["keep_abs"], *ADOPTED)}
            if seen != n:
                continue
            kept, whole = mean_diag(f), f.input_scale()
            rec.update({
                "d_in": f.d_in, "rows": f.count, "rows_per_dim": f.count / f.d_in,
                "input_scale": kept, "input_scale_whole": whole,
                "by_ridge": {f"{lam:g}": score(f, h, t["module"], t["keep_abs"], lam,
                                               "absolute") for lam in RIDGES},
                "by_relative_ridge": {
                    f"{a:g}": {"l2": a * kept, **score(f, h, t["module"], t["keep_abs"],
                                                       a * kept, "absolute")}
                    for a in RELATIVE},
                "by_relative_ridge_whole": {
                    f"{a:g}": {"l2": a * whole, **score(f, h, t["module"], t["keep_abs"],
                                                        a, "relative")}
                    for a in RELATIVE}})
            for sweep in ("by_ridge", "by_relative_ridge", "by_relative_ridge_whole"):
                ins = [v["in_sample"]["err_repaired"] for v in rec[sweep].values()]
                if any(b < a * (1 - 1e-9) for a, b in zip(ins, ins[1:])):
                    raise SystemExit(f"  ! in-sample residual falls as the ridge grows on "
                                     f"{t['name']} ({sweep}): {ins}")
            c, a = rec["by_size"][label], rec["by_size_adopted"][label]
            P(f"  {t['name'][-44:]:<44} d={f.d_in:>5} rows/d={rec['rows_per_dim']:>8.1f}  "
                  f"held-out recovery: cell ridge {c['held_out']['recovery']:.3f}, "
                  f"adopted {a['held_out']['recovery']:.3f}")

    got = capture(dense, targets, stream(0, k * n), fit, on_batch=at_boundary)
    if args.smoke is not None:
        P(f"  smoke: {args.smoke} batch(es) per pass, nothing written")
        return 0
    if got != k * n or any(len(r["by_size"]) != len(sizes) for r in records.values()):
        raise SystemExit(f"  ! the calibration pass held {got} images, not {k * n}")

    rule = size_rule(records.values(), n) if k == 4 else None
    out = diagnostics_dir(key)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("calibration_check_" + ("admitted" if args.admitted else
                                          f"budget_{args.budget}")
                  + (f"_x{k}" if k > 1 else "") + ".json")
    write_json(path, {
        "model": key, "display_name": sp["display"], "seed": seed,
        "cell": None if cell is None else str(cell.relative_to(ROOT)),
        "plan": ("every admitted producer, cut alone to half its width by weight "
                 "norm, equally per head" if plan_path is None
                 else str(plan_path.relative_to(ROOT))),
        "size_rule": rule,
        "target": "local: each producer cut alone on the dense network",
        "calibration": {"images": n, "batch": bs,
                        "prefixes": [label for label, _ in sizes]},
        "held_out": {"images": n, "first_image": k * n,
                     "source": "a later block of the adapter's fixed calibration "
                               "order, disjoint from every calibration prefix"},
        "cell_ridge": {"l2": cell_ridge[0], "ridge_form": cell_ridge[1]},
        "adopted_ridge": {"l2": ADOPTED[0], "ridge_form": ADOPTED[1]},
        "by_size": "each prefix solved under the cell's ridge",
        "by_size_adopted": "each prefix solved under the adopted ridge",
        "ridges": list(RIDGES), "relative_ridges": list(RELATIVE),
        "relative_ridge": "l2 = alpha * mean diagonal of the centred per-sample Gram "
                          "of the KEPT inputs, fitted on the protocol's n images",
        "relative_ridge_whole": "l2 = alpha * mean variance of ALL the consumer's "
                                "inputs, the engine's relative form, fitted on the "
                                "protocol's n images",
        "quantity": "err = ||Y - W X - b|| / ||Y|| from second moments; "
                    "recovery = 1 - (err_repaired / err_uncut)^2",
        "consumers": list(records.values()), "skipped": skipped,
    })
    P(f"\n  wrote {path.relative_to(ROOT)} ({len(records)} consumer(s), "
          f"{len(skipped)} skipped)")
    if rule is not None:
        for key in rule["ridge_bound"]:
            P(f"  size rule leaves out {key}: in-sample recovery at n is not positive")
        P(f"  size rule: rise n->2n {rule['rise_n_2n']:.4f}, 2n->4n "
          f"{rule['rise_2n_4n']:.4f}: selects {rule['size']} images; the protocol uses {n}")
        if rule["size"] != n:
            return 3
    return 0


def size_rule(records, n: int, tol: float = 0.01) -> dict:
    """PROTOCOL §3.1: the smallest of n, 2n and 4n at which no consumer's held-out
    recovery (adopted ridge) rises by more than `tol` at the next size; 4n if none.

    A consumer whose in-sample recovery at n is not positive is left out. The solve
    fitted on those very images landing no closer than the unrepaired layer is
    something only the ridge can cause (the unrepaired weights are a feasible
    point), so its recovery weighs the ridge against a damage near zero and says
    nothing about how far the fit is from converging.
    """
    live, ridge_bound = [], []
    for r in records:
        rec = r["by_size_adopted"]["n/1"]["in_sample"]["recovery"]
        (live if rec is not None and rec > 0 else ridge_bound).append(r)

    def rise(a: str, b: str) -> tuple[float, str | None]:
        return max(((r["by_size_adopted"][b]["held_out"]["recovery"]
                     - r["by_size_adopted"][a]["held_out"]["recovery"], r["consumer"])
                    for r in live), default=(0.0, None))
    (r1, c1), (r2, c2) = rise("n/1", "2n"), rise("2n", "4n")
    size = n if r1 <= tol else 2 * n if r2 <= tol else 4 * n
    return {"rise_n_2n": r1, "worst_n_2n": c1, "rise_2n_4n": r2, "worst_2n_4n": c2,
            "tol": tol, "size": size,
            "ridge_bound": [f"{r['producer']}->{r['consumer']}" for r in ridge_bound]}


if __name__ == "__main__":
    sys.exit(main())
