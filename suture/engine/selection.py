"""
===============================================================================
File:               selection.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The selection panel: nine importance streams, computed for
                    any registered model on the dense network and handed to the
                    drivers as explicit keep-sets.

                      `l2`, `wvr`              weight only
                      `taylor`, `fisher_trace`,
                      `fisher_saliency`, `snr` weight and gradient statistics
                                               over a labelled draw
                      `act_var`                the consumer's input second moment
                      `obc_greedy`             greedy structured OBC over the
                                               consumers' calibration Grams
                      `random`                 a seeded permutation, the control

                    Only `l2` and `wvr` are in `algo.scoring.SCORERS`, because a
                    registered scorer takes a weight tensor and nothing else.
                    Every stream ends as a score vector, so
                    `select_indices_to_prune` is the one place a keep-set is
                    formed.

                    `l2` and `wvr` are scored on the BatchNorm-folded weight
                    wherever the plan item names a BatchNorm, as the surgery
                    does; the gradient streams use the raw weight, since the
                    scale already rides in through the backward pass. The panel
                    is computed once per (model, seed) on the dense model, and
                    every cell reads the same file: the repair rewrites
                    consumers only, so a producer's weights at its cut do not
                    depend on the arm or the operating point. Four of the nine
                    streams consume labels, so a run selected by this panel is
                    not label-free, just as the sensitivity table is not.
===============================================================================
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

# The panel, in the order the ablation reports it.
PANEL_METRICS: tuple[str, ...] = (
    "l2", "wvr", "obc_greedy", "taylor", "fisher_trace", "fisher_saliency",
    "snr", "act_var", "random",
)

# The two a driver can reach without a panel file, straight through
# `prune_producer_layer(selection=...)`. Everything else needs `--scores`.
NATIVE_METRICS: tuple[str, ...] = ("l2", "wvr")

# Streams that need a labelled draw, and so a spec with `calibrate_labelled`.
GRADIENT_METRICS: tuple[str, ...] = (
    "taylor", "fisher_trace", "fisher_saliency", "snr")

# Streams that need a calibration pass over the consumers' inputs.
CALIBRATED_METRICS: tuple[str, ...] = ("obc_greedy", "act_var")

PANEL_VERSION = 1


# ---------------------------------------------------------------------------
# Scoring one producer
# ---------------------------------------------------------------------------
def _weight_scores(model: nn.Module, item: dict) -> dict[str, torch.Tensor]:
    """`l2` and `wvr` on the producer's effective inference weight.

    Reproduces the surgery's own scoring (`algo.pruning.prune_producer_layer`):
    when the plan item names an `nn.BatchNorm2d`, the scores come off a folded
    copy and neither the conv nor the norm is touched. Layers whose outputs are
    added to the producer's are cut with it, so their scores are summed.
    `scripts/filter_scores.py --verify-native` checks the two against each other.
    """
    from suture.algo.pruning import inference_weight
    from suture.algo.scoring import get_l2_scores, get_wvr_scores
    from suture.utils.modules import get_layer

    weights = [inference_weight(model, get_layer(model, name), norm)
               for name, norm in _writers(model, item)]
    out = {"l2": sum(get_l2_scores(W) for W in weights)}
    # WVR is 4-D only; an `nn.Linear` producer has none, which is a refusal at
    # plan time rather than a silent substitution.
    if all(W.dim() == 4 for W in weights):
        out["wvr"] = sum(get_wvr_scores(W) for W in weights)
    return out


def _writers(model: nn.Module, item: dict) -> list[tuple[str, str | None]]:
    """``(layer, norm)`` for each layer whose filters produce the item's channels.

    The producer, then the coupled layers added to it. A depthwise layer follows
    the producer and writes no channel of its own.
    """
    from suture.algo.surgery import is_depthwise
    from suture.utils.modules import get_layer

    found = [(item["conv_name"], item.get("post_bn_name"))]
    for entry in item.get("coupled", ()):
        layer = get_layer(model, entry["name"])
        if isinstance(layer, (nn.Conv2d, nn.Linear)) and not is_depthwise(layer):
            found.append((entry["name"], entry.get("norm")))
    return found


def _gradient_scores(model: nn.Module, spec, items: Sequence[dict], *,
                     n_batches: int, batch_size: int, seed: int, device: str,
                     progress: bool = False) -> dict[str, dict[str, torch.Tensor]]:
    """`taylor` / `fisher_trace` / `fisher_saliency` / `snr` for every producer.

    One backward pass over the labelled draw serves all four streams and all
    producers: `accumulate_gradient_statistics` tracks every producer weight at
    once, and `compute_filter_importances` reduces each. The model stays in eval
    mode throughout, and the BatchNorm buffers are checked unchanged afterwards,
    so the pass cannot rewrite statistics the repair later reads.
    """
    from suture.algo.scoring import compute_filter_importances
    from suture.engine.importance import accumulate_gradient_statistics
    from suture.utils import bn_stats
    from suture.utils.modules import get_layer

    if spec.calibrate_labelled is None or spec.loss_fn is None:
        raise SystemExit(
            f"{spec.name} has no `calibrate_labelled`/`loss_fn` adapter, so the "
            f"gradient streams {list(GRADIENT_METRICS)} cannot be computed on it. "
            f"Restrict --metrics, or write the adapter — do not substitute a "
            f"weight-only score under a gradient name.")

    batches = spec.calibrate_labelled(n_batches=n_batches, batch_size=batch_size,
                                      seed=seed, device=device)
    writers = {it["conv_name"]: [name for name, _ in _writers(model, it)] for it in items}
    params = {f"{name}.weight": get_layer(model, name).weight
              for names in writers.values() for name in names}
    for p in params.values():
        p.requires_grad_(True)
    model.eval()
    before = bn_stats.snapshot_bn_state(model)
    stats = accumulate_gradient_statistics(
        model, batches, loss_fn=spec.loss_fn, params=params,
        progress_every=(16 if progress else None))
    # A forward through a train-mode BatchNorm would rewrite the running buffers
    # the repair later reads, so the state is checked rather than assumed.
    bn_stats.assert_bn_state_unchanged(
        model, before, what=f"the {spec.name} gradient-statistics pass")

    n = stats["n_batches"]
    out: dict[str, dict[str, torch.Tensor]] = {}
    for it in items:
        # Layers cut together lose the same channels, so their scores are summed.
        total: dict[str, torch.Tensor] = {}
        for name in writers[it["conv_name"]]:
            key = f"{name}.weight"
            scores = compute_filter_importances(params[key].detach(),
                                                stats["sum_g"][key] / n,
                                                stats["sum_g2"][key] / n)
            for k in GRADIENT_METRICS:      # `l2_energy` ranks as `l2` does
                if k in scores:
                    v = scores[k].detach().cpu()
                    total[k] = total[k] + v if k in total else v
        out[it["conv_name"]] = total
    model.zero_grad(set_to_none=True)
    for p in params.values():
        p.requires_grad_(False)
    return out


def _consumer_grams(model: nn.Module, item: dict, calib, *, device: str):
    """Full-width Grams for each of a producer's consumers, on the dense model.

    Returns the list `greedy_structured_obc_order_multi` wants, plus the first
    consumer's accumulator for the activation-variance read.
    """
    from suture.engine._wiring import consumer_geometry, normalise_consumer_spec
    from suture.engine.compensation import accumulate_consumer_grams
    from suture.utils.modules import get_layer

    orig_out = int(item["c_out"])
    specs = []
    for entry in item.get("next_layer_names", []):
        s_spec = normalise_consumer_spec(entry, orig_out)
        cmod = get_layer(model, s_spec["name"])
        # Two geometries. `geom` is the consumer's native input axis and sizes the
        # full-width Gram; `fold` reads the same consumer through its `patch` and
        # says how many Gram rows one producer channel owns. They differ only on a
        # conv -> flatten -> Linear edge, where reading the native geometry would
        # make the greedy rank single features as if they were channels.
        geom = consumer_geometry(cmod)
        fold = consumer_geometry(cmod, s_spec.get("patch"))
        # The Gram spans the consumer's whole input axis, and `span` tells the
        # greedy which row blocks are this producer's: every other channel of a
        # concatenated consumer stays a free variable, re-solved at each step, as
        # the repair re-solves it.
        acc = accumulate_consumer_grams(
            model, cmod, calib, keep_in=list(range(geom["c_in"])), device=device)
        specs.append({"accumulator": acc,
                      "k_per_channel": int(fold["kh"] * fold["kw"]),
                      "span": (int(s_spec["offset"]), int(s_spec["length"]))})
    if not specs:
        raise SystemExit(
            f"{item['conv_name']} has no consumer to calibrate on; the "
            f"calibrated streams cannot be computed for it.")
    return specs


@torch.no_grad()
def sampled_consumer_grams(model: nn.Module, items: Sequence[dict], images, positions: int):
    """`_consumer_grams` of every item, from one pass and ``positions`` outputs per image.

    Returns one list per item. The positions are drawn at random with a fixed seed, for
    each layer by itself, so they do not depend on the other items.
    """
    from suture.engine._wiring import consumer_geometry, normalise_consumer_spec
    from suture.engine.compensation import ConsumerGramAccumulator
    from suture.engine.dense_target import _inputs, _outputs, _positions
    from suture.utils.batches import run
    from suture.utils.modules import get_layer

    grams, found = {}, []
    for item in items:
        found.append([])
        for entry in item["next_layer_names"]:
            spec = normalise_consumer_spec(entry, int(item["c_out"]))
            layer = get_layer(model, spec["name"])
            whole, fold = consumer_geometry(layer), consumer_geometry(layer, spec.get("patch"))
            if spec["name"] not in grams:
                grams[spec["name"]] = ConsumerGramAccumulator(
                    d_in=whole["c_in"] * whole["kh"] * whole["kw"], c_out=whole["c_out"],
                    device=layer.weight.device)
            found[-1].append({"accumulator": grams[spec["name"]],
                              "k_per_channel": int(fold["kh"] * fold["kw"]),
                              "span": (int(spec["offset"]), int(spec["length"]))})

    def recorder(gram):
        draw = torch.Generator().manual_seed(0)

        def hook(layer, args, out):
            at = torch.randperm(_positions(layer, out), generator=draw)[:positions].to(out.device)
            gram.update(_inputs(layer, args[0], at), _outputs(layer, out, at))
        return hook

    handles = [get_layer(model, name).register_forward_hook(recorder(gram))
               for name, gram in grams.items()]
    try:
        for x in images:
            run(model, x)
    finally:
        for handle in handles:
            handle.remove()
    return found


def _act_var_from_gram(acc, k_per_channel: int, c_out: int,
                       offset: int = 0) -> torch.Tensor:
    """Per-producer-channel activation variance, read off an existing Gram.

    The consumer's im2col input *is* the producer's post-normalisation,
    post-activation output — that is the identity `accumulate_consumer_grams`
    already relies on — so the activation-variance statistic (Berisha et al.,
    2025) is ``E[x²] − E[x]²`` on the diagonal of a Gram that has already been
    paid for, averaged over the ``kh·kw`` patch rows one channel occupies. No
    second forward pass, and no architecture-specific hook on "the activation
    after the producer".
    """
    n = max(int(acc.count), 1)
    diag = torch.diagonal(acc.XtX) / n            # E[x²] per patch row
    mean = acc.x_sum / n                          # E[x]   per patch row
    var = (diag - mean * mean).clamp(min=0.0)
    # The Gram spans the consumer's whole input axis, so on a `cat` consumer the
    # producer's own rows start at `offset`; reshaping the full axis instead would
    # read another branch's channels as this producer's.
    lo = int(offset) * k_per_channel
    var = var[lo:lo + c_out * k_per_channel]
    return var.reshape(c_out, k_per_channel).mean(dim=1).float().cpu()


def _rank_scores(order_first_removed_first: Sequence[int], c_out: int) -> torch.Tensor:
    """A removal order as a score vector: last removed = most important.

    Integer ranks, so the induced keep-sets are exactly nested down the ratio
    grid and `select_indices_to_prune`'s argsort has no ties to break.
    """
    score = torch.zeros(c_out, dtype=torch.float64)
    removed = list(order_first_removed_first)
    for pos, ch in enumerate(removed):
        score[int(ch)] = float(pos)
    # Channels the elimination never reached (it stops at the floor) survive
    # everything that was removed, so they rank above the whole order.
    survivors = sorted(set(range(c_out)) - {int(c) for c in removed})
    for i, ch in enumerate(survivors):
        score[ch] = float(len(removed) + i)
    return score


def _random_scores(c_out: int, *, seed: int) -> torch.Tensor:
    """The control stream: a seeded permutation, as ranks.

    Seeded per (checkpoint seed, layer) by the caller, so the control is
    reproducible from the panel file alone and is nested across the ratio grid
    exactly as the scored streams are.
    """
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(c_out, generator=g).to(torch.float64)


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------
def compute_panel(model_name: str, *, seed=None, items: Sequence[dict],
                  metrics: Sequence[str] = PANEL_METRICS,
                  calib_batches: int = 8, calib_batch: int = 32,
                  calib_seed: int = 0, grad_batches: int = 128,
                  grad_batch: int = 32, l2: float = 1e-3, ridge_form: str,
                  saliency_weight: str = "relative", device: str = "cpu",
                  progress: bool = True) -> dict:
    """Every requested stream, for every producer in `items`, on one checkpoint.

    Returns ``{'model', 'seed', 'layers': {layer: {'c_out': int, 'scores':
    {metric: [float, ...]}}}}``. Scores are plain floats on purpose: the written
    file, not the code, is what every later cell reads.
    """
    from suture.engine.compensation import greedy_structured_obc_order_multi
    from suture.adapters import registry as R

    unknown = [m for m in metrics if m not in PANEL_METRICS]
    if unknown:
        raise SystemExit(f"unknown panel metric(s) {unknown}; "
                         f"known: {list(PANEL_METRICS)}")
    spec = R.get(model_name)
    model = spec.build(seed=seed, device=device)
    model.eval()

    per_layer: dict[str, dict[str, torch.Tensor]] = {
        it["conv_name"]: {} for it in items}

    # --- weight-only ------------------------------------------------------
    if {"l2", "wvr"} & set(metrics):
        for it in items:
            for k, v in _weight_scores(model, it).items():
                if k in metrics:
                    per_layer[it["conv_name"]][k] = v.detach().cpu()

    # --- gradient ---------------------------------------------------------
    if set(GRADIENT_METRICS) & set(metrics):
        if progress:
            print(f"  gradient statistics: {grad_batches} x {grad_batch} labelled "
                  f"images", flush=True)
        grads = _gradient_scores(model, spec, items, n_batches=grad_batches,
                                 batch_size=grad_batch, seed=calib_seed,
                                 device=device, progress=progress)
        for name, d in grads.items():
            for k, v in d.items():
                if k in metrics:
                    per_layer[name][k] = v

    # --- calibrated -------------------------------------------------------
    if set(CALIBRATED_METRICS) & set(metrics):
        calib = spec.calibrate(n_batches=calib_batches, batch_size=calib_batch,
                               seed=calib_seed, device=device)
        if progress:
            print(f"  calibration Grams: {sum(int(b.shape[0]) for b in calib)} "
                  f"unlabelled images", flush=True)
        for it in items:
            name, c_out = it["conv_name"], int(it["c_out"])
            cons = _consumer_grams(model, it, calib, device=device)
            if "act_var" in metrics:
                per_layer[name]["act_var"] = _act_var_from_gram(
                    cons[0]["accumulator"], cons[0]["k_per_channel"], c_out,
                    offset=cons[0].get("span", (0, c_out))[0])
            if "obc_greedy" in metrics:
                res = greedy_structured_obc_order_multi(
                    cons, l2=l2, ridge_form=ridge_form, fit_bias=True,
                    target_keep_channels=1,
                    saliency_weight=saliency_weight,
                    groups=int(it.get("groups", 1)))
                per_layer[name]["obc_greedy"] = _rank_scores(
                    res["removal_order"], c_out)
            if progress:
                print(f"    {name:<20s} c_out {c_out:3d}  "
                      f"{len(cons)} consumer(s)", flush=True)
        del calib

    # --- control ----------------------------------------------------------
    if "random" in metrics:
        for i, it in enumerate(items):
            # Deterministic in (checkpoint seed, layer position) so the control
            # is reproducible and differs across seeds and layers.
            per_layer[it["conv_name"]]["random"] = _random_scores(
                int(it["c_out"]), seed=1000 * (0 if seed is None else int(seed)) + i)

    missing = {n: sorted(set(metrics) - set(d))
               for n, d in per_layer.items() if set(metrics) - set(d)}
    if missing:
        raise SystemExit(f"panel incomplete — no scores produced for {missing}")

    return {
        "model": model_name,
        "seed": seed,
        "layers": {n: {"c_out": next(int(it["c_out"]) for it in items
                                     if it["conv_name"] == n),
                       "scores": {k: [float(x) for x in v.tolist()]
                                  for k, v in sorted(d.items())}}
                   for n, d in per_layer.items()},
    }


def load_panel(path: str | Path) -> dict:
    """A panel file as written by `scripts/filter_scores.py`."""
    return json.loads(Path(path).read_text())


def check_panel_ridge(panel: dict, metric: str, *, l2: float, ridge_form: str) -> None:
    """Refuse a run whose ridge is not the one its `obc_greedy` ranking used.

    The greedy ranks channels by the repair's own objective, ridge included, so a
    ranking made under one ridge and repaired under another selects for a
    problem the run does not solve. The other streams do not read the ridge.
    """
    from suture.engine.compensation import LEGACY_RIDGE_FORM
    if metric != "obc_greedy":
        return
    cfg = panel.get("config") or {}
    held = (cfg.get("l2"), cfg.get("ridge_form", LEGACY_RIDGE_FORM))
    if held != (l2, ridge_form):
        raise SystemExit(
            f"the panel's obc_greedy ranking was computed under ridge {held} "
            f"(l2, form) and this run repairs under {(l2, ridge_form)}. Recompute "
            f"the panel with scripts/filter_scores.py under the run's ridge.")


def panel_digest(path: str | Path) -> str:
    """First 12 hex of the file's SHA-256."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def panel_for_seed(panel: dict, seed) -> dict:
    """The `{layer: {...}}` block for one checkpoint, refusing a mismatch.

    A multi-seed panel holds ``{'seeds': {str(seed): {'layers': ...}}}``, the
    single-checkpoint detectors' under the key ``""`` (``seed=None``); a flat panel
    holds one ``'seed'`` and ``'layers'``. Raises SystemExit when the panel does
    not hold the requested seed.
    """
    key = "" if seed is None else str(seed)
    seeds = panel.get("seeds")
    if seeds is None:                       # a single-seed panel written flat
        # Absent and zero are different: seed 0 is a legitimate checkpoint, so
        # the absent case is tested explicitly rather than with `or`.
        held = panel.get("seed")
        if ("" if held is None else str(held)) != key:
            raise SystemExit(f"panel holds seed {held!r}, asked for {seed!r}")
        return panel["layers"]
    if key not in seeds:
        raise SystemExit(f"panel has no seed {seed!r}; it holds "
                         f"{sorted(seeds)}")
    return seeds[key]["layers"]


# ---------------------------------------------------------------------------
# Panel -> plan
# ---------------------------------------------------------------------------
def keep_from_panel(layers: dict, layer: str, metric: str, *, c_out: int,
                    ratio: float | None = None,
                    keep_count: int | None = None, groups: int = 1) -> list[int]:
    """The surviving output channels of one producer under one stream.

    Goes through `resolve_keep_count` and `select_indices_to_prune` — the same
    two functions the magnitude path uses — so a panel keep-set and a native
    keep-set differ in the *scores* and in nothing else.
    """
    from suture.algo.scoring import resolve_keep_count, select_indices_to_prune

    entry = layers.get(layer)
    if entry is None:
        raise SystemExit(f"panel has no scores for producer {layer!r}; it holds "
                         f"{sorted(layers)}")
    if int(entry["c_out"]) != int(c_out):
        raise SystemExit(
            f"panel says {layer} has c_out {entry['c_out']}, the wiring says "
            f"{c_out}. The panel was computed against a different model or a "
            f"different checkpoint — refusing rather than selecting from it.")
    if metric not in entry["scores"]:
        raise SystemExit(f"panel has no {metric!r} stream for {layer!r}; it holds "
                         f"{sorted(entry['scores'])}")
    scores = torch.tensor(entry["scores"][metric], dtype=torch.float64)
    n_keep = resolve_keep_count(c_out, keep_count=keep_count,
                                ratio=None if keep_count is not None else ratio,
                                groups=groups)
    keep, _ = select_indices_to_prune(scores, keep_count=n_keep, groups=groups)
    return keep


def apply_panel(plan: Sequence[dict], layers: dict, metric: str) -> list[dict]:
    """`plan` with an explicit `keep` on every item, chosen by `metric`.

    The item's `ratio` / `keep_count` still sizes the cut; the panel only decides
    which channels the cut takes. Call this after any step that rebuilds the
    items, or its keep-sets are lost.
    """
    out = []
    for item in plan:
        new = dict(item)
        name = item["conv_name"]
        # A wiring item carries `c_out`; an allocated plan item carries
        # `keep_count` instead, so the panel's width is taken there, and
        # cross-checked whenever the item does state one.
        entry = layers.get(name)
        if entry is None:
            raise SystemExit(f"panel has no scores for producer {name!r}; it holds "
                             f"{sorted(layers)}")
        c_out = int(item["c_out"]) if item.get("c_out") else int(entry["c_out"])
        new["keep"] = keep_from_panel(
            layers, name, metric, c_out=c_out,
            ratio=float(item.get("ratio", 0.0)) or None,
            keep_count=item.get("keep_count"), groups=item.get("groups", 1))
        new["selection_metric"] = metric
        out.append(new)
    return out
