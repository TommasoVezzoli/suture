"""
===============================================================================
File:               api.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Compress a PyTorch network of 2-D convolutions and linear
                    layers from Python:

                      result = compress(model, images, ratio=0.3)
                      result = repair(original, pruned, images)
                      result = compress_to_target(model, images, evaluate,
                                                  max_loss=0.02)

                    `compress` removes the share of filters it is told to and
                    needs only unlabelled images. `compress_to_target` finds
                    how much to remove from each layer, with the procedure of
                    the thesis: it measures each layer alone, allocates plans
                    at several budgets and keeps the most compressed one whose
                    measured loss is within the target. `find_prunable` lists
                    the layers that can be cut. None of them needs the network
                    to be in the registry.
===============================================================================
"""
from __future__ import annotations

import copy
import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from suture.utils.batches import cast, first, like_noise, run, tensors

__all__ = ["Compressed", "Repaired", "Searched", "compress", "compress_to_target",
           "find_prunable", "repair"]

#: The ridge of the thesis: relative to the mean variance of a consumer's input.
RIDGE = 1e-3
_RIDGE_FORM = "relative"
#: The ridges `repair` chooses from, one per layer, in the same units.
_RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)

#: Penalty budgets `compress_to_target` allocates at, as multiples of the target:
#: the thesis's grid of 0.02 to 15 points, read against its target of 5.
BUDGETS = (0.004, 0.01, 0.02, 0.03, 0.04, 0.06, 0.1, 0.15,
           0.2, 0.3, 0.4, 0.6, 1.0, 1.5, 2.0, 3.0)
#: What each refusal means. `algo.discovery.trace_candidates` gives the exact rules.
_REASONS = {
    "terminal": "no other layer reads its output, as for a final prediction",
    "untraced": "its output goes through an operation that is not followed, such as a product "
                "of two layers or a reshape of the channels",
    "sum_coupled": "its output is added to another tensor",
    "shared_consumer": "another layer feeds the same reader",
    "depthwise": "a depthwise convolution with no layer before it to be cut with",
    "grouped": "a grouped convolution",
    "grouped_consumer": "a grouped convolution reads it",
    "deconv_consumer": "a transposed convolution reads it",
    "multi_offset_consumer": "the same layer reads it more than once",
    "custom_forward": "it, or a layer that reads it, computes more than a convolution or a linear map",
}
#: The refusals that ``streams=True`` can lift.
_COUPLED = ("sum_coupled", "shared_consumer")
#: Layers with filters that are left alone, whatever the options.
_OTHER_LAYERS = (nn.Conv1d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)

#: Resolution of the summed penalty, as a fraction of the target (0.01 of 5 points).
_PENALTY_STEP = 0.002


@dataclass(frozen=True)
class Compressed:
    """What `compress` returns.

    Attributes:
        model:         the compressed network, in eval mode.
        plan:          one item per cut layer, with the filters it keeps.
        refused:       ``{layer: reason}`` for every layer that cannot be cut on
                       its own.
        params_before: parameters of the network as given, a layer whose weight is
                       computed at every call counting as an ordinary one.
        params_after:  parameters of the compressed network.
        repairs:       one record per repaired layer, in the order of the repair:
                       ``cut``, the layer that lost filters; ``layer``, the one that
                       reads it; ``error``, the part of its output that the repair
                       could not restore, from 0 (exact) to about 1 (nothing left);
                       and the ``samples`` and ``inputs`` of the fit. The error is
                       measured on the images given.
    """

    model: nn.Module
    plan: list[dict]
    refused: dict[str, str]
    params_before: int
    params_after: int
    repairs: list[dict] = field(default_factory=list)

    @property
    def params_removed(self) -> float:
        """Fraction of the parameters removed."""
        return 1.0 - self.params_after / self.params_before


@dataclass(frozen=True)
class Repaired:
    """What `repair` returns.

    Attributes:
        model:   the repaired network, in eval mode.
        repairs: one record per fitted layer, in the order they run: ``layer``;
                 ``error``, the part of the original output that the layer does not
                 give, from 0 (exact) to about 1 (nothing left), on images held out of
                 the fit; and the ``samples`` and ``inputs`` of the fit.
        skipped: ``{layer: reason}`` for the layers after the first cut that could not
                 be fitted and stay as they were.
    """

    model: nn.Module
    repairs: list[dict]
    skipped: dict[str, str]


@dataclass(frozen=True)
class Searched(Compressed):
    """What `compress_to_target` returns: a `Compressed` with its measurements.

    Attributes:
        score_before: score of the network as given.
        score_after:  score of the compressed network, on the same data.
        sensitivity:  one record per single-layer cut: ``layer``, ``keep``,
                      ``width``, ``loss`` and ``params_removed``.
        trials:       one record per whole plan measured: ``budget`` (summed
                      single-layer loss allowed), ``predicted_loss``, ``loss``,
                      ``params_removed`` (a fraction) and ``keep`` per layer.
    """

    score_before: float = math.nan
    score_after: float = math.nan
    sensitivity: list[dict] = field(default_factory=list)
    trials: list[dict] = field(default_factory=list)


def find_prunable(model: nn.Module, example, *, linear: bool = False,
                  streams: bool = False) -> tuple[list[dict], dict[str, str]]:
    """The layers of ``model`` whose filters can be removed, and why others cannot.

    Every candidate is cut on a copy of the network, which is run on random values: a
    layer is accepted only if the network then gives the same outputs, and its readers
    the same surviving inputs, as the whole network whose readers ignore the channels
    removed. ``linear=True`` also considers the output features of `nn.Linear` layers,
    and ``streams=True`` the layers whose outputs are added, cut together. An item's
    ``coupled`` names the layers that lose the same channels as its own; their reason in
    ``refused`` is ``cut_with: <layer>``.

    Args:
        model:   the network. It is not modified.
        example: the shape of an input, such as ``(1, 3, 224, 224)``, or a batch: a
                 tensor, or a dictionary of keyword arguments.

    Returns:
        ``(items, refused)``: plan items for `compress`, and ``{layer: reason}``
        for every layer that cannot be cut on its own.
    """
    from suture.algo.discovery import conv_prunable_set, linear_prunable_set
    from suture.algo.plain import make_plain

    probe = copy.deepcopy(model).eval()
    if next(probe.parameters()).dtype in (torch.float16, torch.bfloat16):
        probe.float()       # half precision rounds more than the test tolerates
    weight = next(probe.parameters())
    if isinstance(example, Sequence):
        example = torch.zeros(tuple(example))
    example = cast(like_noise(example), weight.device, weight.dtype)
    make_plain(probe, example)
    items, rejected = conv_prunable_set(probe, example, device=weight.device,
                                        with_rejects=True, fold_linear=True,
                                        depthwise=True, streams=streams)
    if linear:
        more, also = linear_prunable_set(probe, example, device=weight.device,
                                         with_rejects=True, streams=streams)
        items, rejected = items + more, rejected + also
    return items, {r["conv_name"]: _readable(r["reason"], streams) for r in rejected}


def _readable(reason: str, streams: bool) -> str:
    """``reason`` with each code, or an exception of the trial cut, explained in words."""
    if re.match(r"\w*Error\b", reason):
        return f"does_not_run: with this layer cut, the network fails ({reason})"
    codes = reason.split("|")
    known = [_REASONS.get(code.partition("(")[0]) for code in codes]
    if not all(known):
        return reason
    if not streams and set(codes) <= set(_COUPLED):
        known.append("streams=True cuts such layers together")
    return f"{reason}: {'; '.join(known)}"


def _ratio_of(item: dict, ratio) -> float:
    return float(ratio.get(item["conv_name"], 0.0) if isinstance(ratio, Mapping) else ratio)


def _greedy_scores(model: nn.Module, item: dict, images, n_keep: int, device) -> torch.Tensor:
    """Score one layer's filters by how little their removal costs the repair.

    The elimination stops at ``n_keep`` filters: later steps cannot change which
    ones survive.
    """
    from suture.engine.compensation import greedy_structured_obc_order_multi
    from suture.engine.selection import _consumer_grams, _rank_scores, _weight_scores

    readers = [reader for reader in _consumer_grams(model, item, images, device=device)
               if not reader["accumulator"].input_is_constant()]
    if not readers:         # nothing to learn from the images: the weights decide
        return _weight_scores(model, item)["l2"]
    order = greedy_structured_obc_order_multi(
        readers, l2=RIDGE, ridge_form=_RIDGE_FORM, target_keep_channels=n_keep,
        groups=int(item.get("groups", 1)))
    return _rank_scores(order["removal_order"], int(item["c_out"]))


def _params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _layers(item: dict) -> set[str]:
    return {item["conv_name"], *(entry["name"] for entry in item.get("coupled", ()))}


def _checked(images, net) -> list:
    """``images`` as a list of valid batches, on the device and in the dtype of ``net``."""
    if torch.is_tensor(images):
        raise TypeError("images must be a list of batches; put a single batch in a list: [x].")
    images = list(images)
    for k, batch in enumerate(images):
        if not (torch.is_tensor(batch) or isinstance(batch, Mapping)):
            raise TypeError(f"images[{k}] is a {type(batch).__name__}, not a tensor or a "
                            "dictionary of keyword arguments; give the inputs alone, as in "
                            "[x for x, _ in loader].")
        if not all(torch.isfinite(t).all() for t in tensors(batch) if t.is_floating_point()):
            raise ValueError(f"images[{k}] has values that are not finite.")
    if not images:
        raise ValueError("at least one batch of images is needed.")
    weight = next(net.parameters())
    return [cast(batch, weight.device, weight.dtype) for batch in images]


def _prepare(model, images, selection, linear, skip, streams):
    """A copy of the network, the images on its device and the layers to consider.

    Layers that compute their weight at every call hold it as an ordinary weight in
    the copy (`algo.plain`).
    """
    from suture.algo.plain import make_plain
    from suture.engine.compensation import SELECTIONS

    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}, got {selection!r}.")
    net = copy.deepcopy(model).eval()
    images = _checked(images, net)
    skip = set(skip)
    unknown = skip - {name for name, _ in net.named_modules()}
    if unknown:
        raise ValueError(f"skip names layers the network does not have: {sorted(unknown)}")
    example = first(images[0], 1)
    make_plain(net, example)
    items, refused = find_prunable(net, example, linear=linear, streams=streams)
    if not items:
        _warn_nothing_to_cut(net, refused, linear, streams)
    return net, images, [i for i in items if skip.isdisjoint(_layers(i))], refused


def _scores(net, item, images, selection, n_keep) -> torch.Tensor:
    """One layer's filter scores under ``selection``, valid down to ``n_keep``."""
    from suture.engine.selection import _weight_scores

    if selection == "obc_greedy":
        return _greedy_scores(net, item, images, n_keep, next(net.parameters()).device)
    scores = _weight_scores(net, item).get(selection)
    if scores is None:
        raise ValueError(f"selection={selection!r} does not score linear layers "
                         f"({item['conv_name']}); use 'obc_greedy' or 'l2'.")
    return scores


def _cut_and_repair(net, plan, images, repair, selection) -> list[dict]:
    """Cut ``plan`` out of ``net`` in place and repair it; return the engine's reports."""
    from suture.engine.decomposition import repair_plan_sequential

    reports = []
    trainable = {name: p.requires_grad for name, p in net.named_parameters()}
    if plan:
        reports = repair_plan_sequential(
            net, plan, images, arm=repair, selection=selection, l2=RIDGE,
            ridge_form=_RIDGE_FORM, decompose=False,
            device=next(net.parameters()).device, progress=False)
    # A rebuilt layer stays frozen if it was; a bias the repair adds follows its weight.
    for name, p in net.named_parameters():
        p.requires_grad_(trainable.get(name, trainable.get(f"{name.rpartition('.')[0]}.weight", True)))
    net.eval()
    return reports


def _first(names: list[str], n: int = 3) -> str:
    rest = len(names) - n
    return ", ".join(names[:n]) + (f" and {rest} more" if rest > 0 else "")


def _warn_nothing_to_cut(net, refused, linear, streams) -> None:
    reasons = Counter(why.partition(":")[0] for why in refused.values())
    text = [f"{n} x {why}" for why, n in reasons.most_common(3)]
    other = Counter(type(m).__name__ for m in net.modules() if isinstance(m, _OTHER_LAYERS))
    text += [f"{n} x {kind}, a kind of layer that is not supported" for kind, n in other.items()]
    advice = []
    if not linear and any(isinstance(m, nn.Linear) for m in net.modules()):
        advice.append("linear=True considers the linear layers")
    if not streams and any("streams=True" in why for why in refused.values()):
        advice.append("streams=True considers the layers whose outputs are added")
    warnings.warn("no layer of this network can be cut, so it comes back unchanged"
                  + (f" ({'; '.join(text)})" if text else "") + "."
                  + (f" Try again: {', and '.join(advice)}." if advice else ""), stacklevel=4)


def _repairs(reports) -> list[dict]:
    """The engine's reports as the records of `Compressed.repairs`."""
    return [{"cut": report["conv_name"], "layer": name, "error": fit["residual"]["rel"],
             "samples": fit["samples"], "inputs": fit["inputs"]}
            for report in reports for name, fit in report["consumers"].items()
            if fit["residual"] is not None]


def _warn_few_samples(reports) -> None:
    short = [f"{name} ({fit['samples']} samples for {fit['inputs']} inputs)"
             for report in reports for name, fit in report["consumers"].items()
             if fit.get("samples", math.inf) < fit.get("inputs", 0)]
    if short:
        warnings.warn(
            f"too few images to fit {_first(short)}. The repair can then be worse than "
            "none on new images: give more images, or leave out the layer before.",
            stacklevel=3)


def _warn_if_untrainable(model, net, x) -> None:
    """Warn when ``model`` runs in training mode and ``net``, cut from it, does not.

    A branch used only in training, such as an auxiliary classifier, is not seen by
    the trace and still expects the channels that were removed.
    """
    called = set()
    handles = [m.register_forward_hook(lambda m, *_: called.add(m)) for m in net.modules()]
    try:
        with torch.no_grad():
            run(net, first(x, 1))
    finally:
        for handle in handles:
            handle.remove()
    idle = [n for n, m in net.named_modules()
            if m not in called and any(True for _ in m.parameters(recurse=False))]

    def trains(network):
        try:
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                run(copy.deepcopy(network).train(), first(x, 2))
        except Exception:  # noqa: BLE001  (whether it runs is the question)
            return False
        return True

    if idle and trains(model) and not trains(net):
        warnings.warn(
            f"the compressed network works for inference but not in training mode: {_first(idle)} "
            "run only in training and still expect the removed channels. Remove these branches "
            "before training it further.", stacklevel=3)


def compress(model: nn.Module, images: Iterable[torch.Tensor], *,
             ratio: float | Mapping[str, float], selection: str = "obc_greedy",
             repair: str = "full", linear: bool = False, streams: bool = False,
             skip: Iterable[str] = ()) -> Compressed:
    """Remove filters from a copy of ``model`` and repair the layers that read them.

    Args:
        model:     a trained network. It is not modified.
        images:    batches of unlabelled inputs, preprocessed as for inference. A
                   batch is a tensor, or a dictionary of keyword arguments. They are
                   read several times, so a generator is stored first.
        ratio:     fraction of the filters to remove, the same for every
                   prunable layer, or ``{layer: fraction}`` to cut only the
                   layers it names.
        selection: which filters go: ``'obc_greedy'`` removes those whose loss
                   the repair can best make up for, ranked on the images;
                   ``'l2'`` (smallest weights) and ``'wvr'`` read only weights.
        repair:    ``'full'`` is the least-squares repair. ``'none'``,
                   ``'mean_shift'``, ``'mean_var'`` and ``'full_var'`` are the
                   other variants of `docs/PIPELINE.md`.
        linear:    also cut `nn.Linear` layers.
        streams:   also cut the skip paths: all the layers whose outputs are
                   added lose the same channels, and every layer that reads the
                   sum is repaired. The first of them names the group in
                   ``ratio`` and in the plan.
        skip:      layers to leave alone, with those that must be cut with them.

    Returns:
        A `Compressed`.

    Warns when no layer can be cut, when a layer is fitted on fewer samples than it
    has inputs, and when the network can no longer run in training mode because of a
    branch used only there.

    Raises:
        TypeError:  ``images`` is a single tensor, or a batch is neither a tensor
                    nor a dictionary.
        ValueError: no images, or images that are not finite; a ratio outside
                    [0, 1); a selection that is unknown or cannot score a linear
                    layer; a layer named in ``ratio`` that cannot be cut, or in
                    ``skip`` that the network does not have.
    """
    from suture.algo.scoring import resolve_keep_count, select_indices_to_prune

    skip = set(skip)
    net, images, items, refused = _prepare(model, images, selection, linear, skip, streams)
    if isinstance(ratio, Mapping):
        for name in sorted(set(ratio) - {item["conv_name"] for item in items}):
            why = refused.get(name, "no such layer, or a linear one without linear=True")
            if name not in refused and name in dict(net.named_modules()) and skip:
                why = "it is in skip, or must be cut with a layer that is"
            raise ValueError(f"{name!r} cannot be cut: {why}")

    # Every layer is ranked on the network as given, before anything is cut.
    plan = []
    for item in items:
        width, groups = int(item["c_out"]), int(item.get("groups", 1))
        n_keep = resolve_keep_count(width, ratio=_ratio_of(item, ratio), groups=groups)
        if n_keep == width:
            continue
        scores = _scores(net, item, images, selection, n_keep)
        keep, _ = select_indices_to_prune(scores, keep_count=n_keep, groups=groups)
        plan.append({**item, "keep": keep})

    before = _params(net)
    reports = _cut_and_repair(net, plan, images, repair, selection)
    if repair in ("full", "full_var"):
        _warn_few_samples(reports)
    if plan:
        _warn_if_untrainable(model, net, images[0])
    return Compressed(net, plan, refused, before, _params(net), _repairs(reports))


def repair(original: nn.Module, pruned: nn.Module, images: Iterable[torch.Tensor], *,
           kept: Mapping[str, Sequence[int]] | None = None, positions: int = 64,
           low_memory: bool = False) -> Repaired:
    """Repair a network that any tool has pruned, against the one it was pruned from.

    Every convolution and linear layer from the first cut onwards is fitted again, in
    the order they run, to give the output of the original layer. The two networks must
    have the same layers, under the same names, and differ only in the filters removed.
    Repair before any fine-tuning.

    Args:
        original:   the network before pruning. It is not modified.
        pruned:     the network after pruning. It is not modified.
        images:     batches of unlabelled inputs, preprocessed as for inference. A
                    batch is a tensor, or a dictionary of keyword arguments.
        kept:       ``{layer: indices of the filters it kept}``, only for the layers
                    where they cannot be read from the weights.
        positions:  outputs that the fit reads from each image and layer: pixels of a
                    feature map, or tokens. More is slower and more accurate.
        low_memory: hold one batch in memory at a time, not all. The result is the
                    same, and the network runs once per layer instead of once.

    Returns:
        A `Repaired`.

    Raises:
        TypeError:  ``images`` is a single tensor, or a batch is neither a tensor nor a
                    dictionary.
        ValueError: no images, or images that are not finite; networks with different
                    layers or with nothing cut; or filters that cannot be told from the
                    weights and are not in ``kept``.
    """
    from suture.algo.plain import make_plain
    from suture.engine.dense_target import find_kept, repair_to_original

    if positions < 1:
        raise ValueError(f"positions must be at least 1, got {positions!r}.")
    net = copy.deepcopy(pruned).eval()
    dense = copy.deepcopy(original).eval().to(next(net.parameters()).device)
    images = _checked(images, net)
    example = first(images[0], 1)
    make_plain(net, example)
    make_plain(dense, example)
    repairs, skipped = repair_to_original(
        dense, net, images, find_kept(dense, net, kept), positions=positions,
        ridges=_RIDGES, low_memory=low_memory)
    if not repairs and not skipped:
        raise ValueError("no layer lost filters or inputs, so there is nothing to repair.")
    return Repaired(net, repairs, skipped)


def _measured(evaluate, net: nn.Module) -> float:
    """``evaluate(net)`` as a finite number, refusing a call that trains the norms."""
    from suture.utils.bn_stats import assert_bn_state_unchanged, snapshot_bn_state

    held = snapshot_bn_state(net)
    with torch.no_grad():
        score = float(evaluate(net))
    net.eval()
    assert_bn_state_unchanged(net, held, what="evaluate()")
    if not math.isfinite(score):
        raise ValueError(f"evaluate() returned {score}; a finite score is needed.")
    return score


def compress_to_target(model: nn.Module, images: Iterable[torch.Tensor],
                       evaluate: Callable[[nn.Module], float], *, max_loss: float,
                       depths: int = 7, selection: str = "obc_greedy",
                       repair: str = "full", linear: bool = False,
                       streams: bool = False, skip: Iterable[str] = (), verbose: bool = False) -> Searched:
    """The most compressed network found whose score drops by at most ``max_loss``.

    1. Every prunable layer is cut alone to ``depths`` evenly spaced widths,
       repaired and scored.
    2. For each budget in `BUDGETS`, dynamic programming picks the cuts that
       remove the most parameters while their single-layer losses sum to at most
       that budget.
    3. Each distinct plan is cut, repaired and scored as a whole, because the
       losses of several layers do not simply add up. The plan that removes the
       most parameters among those within ``max_loss`` is returned.

    It scores the network about ``depths`` times per prunable layer, plus once
    per plan, so ``evaluate`` should be as fast as a stable score allows. The
    result was chosen on the data ``evaluate`` reads: report its score on other
    data.

    Args:
        model:    a trained network. It is not modified.
        images:   batches of unlabelled inputs, for the ranking and the repair.
        evaluate: ``(network) -> score``, higher is better, on held-out labelled
                  data that ``images`` does not contain. It must not train.
        max_loss: largest drop accepted, in the units of the score: 0.02 is two
                  points of an accuracy between 0 and 1.
        depths:   cuts measured per layer; the allocator can choose only these.
        selection, repair, linear, streams, skip: as in `compress`.
        verbose:  print each measurement.

    Returns:
        A `Searched`. When no plan meets the target its ``plan`` is empty, its
        ``model`` is an uncut copy, and ``trials`` shows what was measured.

    Raises:
        ValueError:   as `compress`, or a ``max_loss`` or ``depths`` that is not
                      positive, or a score that is not finite.
        RuntimeError: ``evaluate`` changed the BatchNorm statistics.
    """
    from suture.algo.allocation import spdy_allocate
    from suture.algo.scoring import select_indices_to_prune
    from suture.engine.sensitivity import _layer_cuts

    if not (max_loss > 0 and math.isfinite(max_loss)):
        raise ValueError(f"max_loss must be positive, got {max_loss!r}.")
    if depths < 1:
        raise ValueError(f"depths must be at least 1, got {depths!r}.")
    say = print if verbose else (lambda *_: None)
    dense, images, items, refused = _prepare(model, images, selection, linear, skip, streams)
    before, reference = _params(dense), _measured(evaluate, dense)
    say(f"original: score {reference:.4f}, {before:,} parameters")

    def measure(plan):
        net = copy.deepcopy(dense)
        reports = _cut_and_repair(net, plan, images, repair, selection)
        score = _measured(evaluate, net)
        return net, score, reference - score, reports

    # 1. each layer alone, its filters ranked once on the network as given
    sensitivity, options = [], []
    for item in items:
        name, width = item["conv_name"], int(item["c_out"])
        groups = int(item.get("groups", 1))
        widths = [n for _, n in _layer_cuts(width, ratios=None, keep_points=depths,
                                            groups=groups)]
        if not widths:
            continue
        scores = _scores(dense, item, images, selection, min(widths))
        menu = []
        for n_keep in widths:
            keep, _ = select_indices_to_prune(scores, keep_count=n_keep, groups=groups)
            cut = {**item, "keep": keep}
            net, _, loss, _ = measure([cut])
            removed = before - _params(net)
            sensitivity.append({"layer": name, "keep": n_keep, "width": width,
                                "loss": loss, "params_removed": removed})
            say(f"{name}: keep {n_keep}/{width}, loss {loss:+.4f}, "
                f"{removed:,} parameters removed")
            if removed > 0:
                # rounded, or a loss of exactly one step could occupy two
                menu.append({"cost": removed, "penalty": round(loss / max_loss, 9),
                             "cut": cut})
        if menu:
            options.append((name, menu))

    # 2 and 3. a plan per budget, each measured once as a whole
    trials, tried, best = [], set(), None
    for budget in BUDGETS:
        found = spdy_allocate(options, budget, penalty_step=_PENALTY_STEP)
        plan = [option["cut"] for option in found["chosen"].values()]
        key = frozenset((cut["conv_name"], len(cut["keep"])) for cut in plan)
        if not plan or key in tried:
            continue
        tried.add(key)
        net, score, loss, reports = measure(plan)
        trial = {"budget": budget * max_loss, "loss": loss,
                 "predicted_loss": found["total_penalty"] * max_loss,
                 "params_removed": 1.0 - _params(net) / before,
                 "keep": {cut["conv_name"]: len(cut["keep"]) for cut in plan}}
        trials.append(trial)
        # the tolerance absorbs the rounding of a difference of two scores
        met = loss <= max_loss * (1 + 1e-9)
        say(f"plan at budget {trial['budget']:.4g}: loss {loss:+.4f}, "
            f"{100 * trial['params_removed']:.1f} % of the parameters removed"
            f"{'' if met else ', over the target'}")
        if met and _params(net) < (before if best is None else _params(best[0])):
            best = (net, score, plan, reports)

    net, score, plan, reports = best or (dense, reference, [], [])
    if plan:
        _warn_if_untrainable(model, net, images[0])
    return Searched(net, plan, refused, before, _params(net), _repairs(reports),
                    score_before=reference, score_after=score, sensitivity=sensitivity, trials=trials)
