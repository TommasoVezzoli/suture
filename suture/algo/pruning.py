"""
===============================================================================
File:               pruning.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Model-level structured cut. `prune_producer_layer` removes
                    output channels from one Conv2d or Linear and, in the same
                    call, resizes the normalisation next to it and the input
                    axis of every layer that reads it. `apply_plan_surgery` runs
                    that cut over a whole plan, keeping track of how much of
                    each consumer's input axis earlier cuts already removed.

                    The surviving channels are either given explicitly (`keep`,
                    the form a selector's decision takes) or chosen by ranking
                    the producer with a `scoring.SCORERS` rule and keeping the
                    best `keep_count` (or `1 - ratio`). The wiring comes from
                    the caller, so nothing here depends on a particular network.
===============================================================================
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from suture.algo import scoring
from suture.algo.surgery import (
    BATCHNORM_TYPES,
    fold_bn_into_conv,
    is_depthwise,
    slice_channel_affine_norm,
    slice_conv_input,
    slice_conv_output,
    slice_depthwise,
    slice_linear_input,
    slice_linear_output,
)
from suture.engine import _wiring as wiring
from suture.utils.modules import get_layer, replace_layer


# -----------------------------------------------------------------------------
# Neighbours of the producer
# -----------------------------------------------------------------------------

def _slice_bn(bn: nn.Module, keep_indices) -> nn.Module:
    """Rebuild a BatchNorm1d/2d/3d with only the channels in `keep_indices`.

    Unlike `surgery.slice_channel_affine_norm`, this carries the running
    statistics, the batch counter and the train/eval flag. The flag matters: a
    new module starts in train mode, and an evaluated model holding one would
    switch to batch statistics and overwrite the running ones on the next
    forward.
    """
    bn_cls = None
    for candidate in BATCHNORM_TYPES:
        if isinstance(bn, candidate):
            bn_cls = candidate
            break
    target_device = bn.weight.device if bn.affine else 'cpu'
    rebuilt = bn_cls(num_features=len(keep_indices), eps=bn.eps,
                     momentum=bn.momentum, affine=bn.affine,
                     track_running_stats=bn.track_running_stats).to(target_device)
    index = torch.tensor(keep_indices, dtype=torch.long, device=target_device)
    with torch.no_grad():
        if bn.affine:
            rebuilt.weight.copy_(bn.weight[index])
            rebuilt.bias.copy_(bn.bias[index])
        if bn.track_running_stats:
            for buf in ('running_mean', 'running_var'):
                getattr(rebuilt, buf).copy_(getattr(bn, buf)[index])
            rebuilt.num_batches_tracked.copy_(bn.num_batches_tracked)
    rebuilt.train(bn.training)
    return rebuilt


def _slice_sibling_norm(model, norm_name, keep, device):
    """Resize the normalisation registered at `norm_name`, if there is one.

    BatchNorms go through `_slice_bn`; any other norm with one-dimensional
    affine parameters through `surgery.slice_channel_affine_norm`. Returns
    ``'batchnorm'``, ``'affine'`` or ``None`` (nothing was resized).
    """
    if not norm_name:
        return None
    norm = get_layer(model, norm_name)
    if isinstance(norm, BATCHNORM_TYPES):
        kind, rebuilt = 'batchnorm', _slice_bn(norm, keep)
    else:
        kind, rebuilt = 'affine', slice_channel_affine_norm(norm, keep)
        if rebuilt is None:
            return None
    replace_layer(model, norm_name, rebuilt.to(device))
    return kind


def slice_output(layer, keep):
    """New copy of a Conv2d, depthwise Conv2d or Linear with its output channels cut to `keep`."""
    if isinstance(layer, nn.Linear):
        return slice_linear_output(layer, keep)
    return (slice_depthwise if is_depthwise(layer) else slice_conv_output)(layer, keep)


def _check_coupled(model, layer_name, width, coupled):
    """Raise unless every coupled layer has the producer's width."""
    for entry in coupled:
        layer = get_layer(model, entry['name'])
        if (isinstance(layer, (nn.Conv2d, nn.Linear))
                and wiring.producer_out_width(layer) != width):
            raise ValueError(
                f"'{entry['name']}' has {wiring.producer_out_width(layer)} output "
                f"channels and '{layer_name}' has {width}; only layers of equal "
                "width can lose the same channels.")


def _slice_coupled(model, coupled, keep, device):
    """Cut every layer that shares the producer's channels to the same `keep`."""
    for entry in coupled:
        layer = get_layer(model, entry['name'])
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            replace_layer(model, entry['name'], slice_output(layer, keep).to(device))
            _slice_sibling_norm(model, entry.get('norm'), keep, device)
        else:
            _slice_sibling_norm(model, entry['name'], keep, device)


def slice_consumer_input(consumer, keep_abs, patch=None):
    """New copy of `consumer` with its input axis cut to `keep_abs`.

    `keep_abs` counts channels. A convolution, or a Linear that reads the
    channels directly, is sliced on them. A Linear behind a channel-major
    flatten (`patch=(kh, kw)`) reads `kh*kw` features per channel, so each
    kept channel is first expanded to its block of features with
    `wiring.channel_patch_rows`; slicing by channel index there would keep
    the wrong features and still produce a layer that runs.
    """
    if not isinstance(consumer, nn.Linear):
        return slice_conv_input(consumer, keep_abs)
    if patch is not None:
        channels = sorted(int(c) for c in keep_abs)
        keep_abs = wiring.channel_patch_rows(channels, int(patch[0]), int(patch[1]))
    return slice_linear_input(consumer, keep_abs)


# -----------------------------------------------------------------------------
# Validation and selection of the kept set
# -----------------------------------------------------------------------------

def _refuse_repeated_consumers(layer_name, specs):
    """Raise when one producer reaches the same consumer at several offsets."""
    names = [s['name'] for s in specs]
    tally = {n: names.count(n) for n in names}
    twice = sorted(n for n, k in tally.items() if k > 1)
    if twice:
        raise ValueError(
            f"'{layer_name}' reaches {twice} at more than one offset "
            f"(counts { {n: tally[n] for n in twice} }); slicing such a consumer "
            "once per entry would index an axis that is already cut, so this "
            "producer cannot be pruned here.")


def _validated_keep(layer_name, keep, width, groups):
    """Sort an explicit keep-set and check it against the producer's width."""
    chosen = sorted(int(i) for i in keep)
    if not chosen:
        raise ValueError(
            f"keep for '{layer_name}' must be a non-empty list of output-channel "
            "indices; an empty one would leave the layer with no channels.")
    distinct = len(set(chosen)) == len(chosen)
    if chosen[0] < 0 or chosen[-1] >= width or not distinct:
        raise ValueError(
            f"keep must hold distinct indices in [0,{width}); got {len(chosen)} "
            f"indices from {chosen[0]} to {chosen[-1]}.")
    scoring.check_group_balance(chosen, width, groups)
    return chosen


def inference_weight(model, layer, norm_name):
    """`layer`'s weight as it acts at inference: scaled by the BatchNorm2d after a Conv2d."""
    norm = get_layer(model, norm_name) if norm_name else None
    if isinstance(layer, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
        layer = fold_bn_into_conv(copy.deepcopy(layer), copy.deepcopy(norm).eval())
    return layer.weight.data.clone()


def _ranked_keep(model, target, norm_name, n_keep, selection, groups, linear, coupled):
    """Keep the `n_keep` best-ranked output channels of `target`.

    A Conv2d followed by a BatchNorm2d is ranked on a folded copy, so the score
    sees the weight that runs at inference; the live layers are not touched. The
    scores of the `coupled` layers whose filters write the same channels are added.
    """
    if linear and selection != 'l2':
        raise ValueError(
            f"a Linear producer can only be ranked by 'l2', not {selection!r}: WVR "
            "needs a spatial kernel. Give an explicit `keep` for any other "
            "selector.")
    writers = [(target, norm_name)]
    for entry in coupled:
        layer = get_layer(model, entry['name'])
        if isinstance(layer, (nn.Conv2d, nn.Linear)) and not is_depthwise(layer):
            writers.append((layer, entry.get('norm')))
    scores = sum(scoring.score_filters(inference_weight(model, layer, norm), selection)
                 for layer, norm in writers)
    chosen, _ = scoring.select_indices_to_prune(scores, keep_count=n_keep, groups=groups)
    return chosen


# -----------------------------------------------------------------------------
# Public entry points
# -----------------------------------------------------------------------------

def prune_producer_layer(
    model, layer_name, next_layer_names, ratio=None, *,
    keep=None, keep_count=None, post_bn_name=None, post_norm_name=None,
    selection='l2', device='cpu', consumer_states=None, groups=1, coupled=(),
):
    """
    Remove output channels from a Conv2d or Linear producer, in place.

    The producer at `layer_name` is cut, then the normalisation next to it,
    then the input axis of each consumer in `next_layer_names`. All checks run
    first: a call that raises leaves the model unchanged, and no module's
    train/eval flag is altered by a successful one.

    Which channels survive is decided by the first of these that is given:
    `keep` (explicit indices, the route for any selector or panel),
    `keep_count` (how many to keep) or `ratio` (fraction to remove). A count
    is turned into a number by `scoring.resolve_keep_count`, which the cost
    model also uses, so the network built and the network priced agree. When
    only a count is known, the producer is ranked by `selection`; a Conv2d
    with a BatchNorm2d after it is ranked on a folded copy, while the live
    convolution stays unfolded and the norm is resized beside it.

    Each entry of `next_layer_names` is either a consumer name (it reads the
    whole producer output as its whole input) or a dict
    ``{'name', 'offset', 'length'[, 'patch']}``: the producer fills channels
    ``[offset, offset + length)`` of a concatenated input, and only those are
    cut, or it reaches a Linear through a flatten (``patch``). A producer that
    appears twice in one consumer's input (as in ``cat([y, pool(y)])``) is
    refused, since slicing once per entry would apply original offsets to an
    axis that has already shrunk.

    Args:
        model:            the network; modified in place.
        layer_name:       dotted path of the producer (Conv2d or Linear).
        next_layer_names: consumer entries, as described above.
        ratio:            fraction of output channels to remove, in [0, 1).
        keep:             output-channel indices to keep.
        keep_count:       number of output channels to keep.
        post_bn_name, post_norm_name: the normalisation next to the producer;
                          two names for one slot, `post_bn_name` first.
        selection:        a `scoring.SCORERS` key, used only without `keep`.
                          Linear producers accept 'l2' only.
        device:           device of the rebuilt layers.
        consumer_states:  optional ``{consumer: original input indices still
                          present}``, shared across a sequence of cuts so that a
                          consumer fed by several producers is sliced on its
                          current axis. Updated in place.
        groups:           number of equal contiguous output groups that must
                          lose the same number of channels (attention value
                          heads, Linear producers only). An explicit `keep`
                          that is uneven across groups is refused.
        coupled:          the other layers that carry the same channels and must
                          lose the same ones, as ``{'name'[, 'norm']}`` entries:
                          a depthwise convolution after the producer, a layer
                          whose output is added to the producer's, or a norm on
                          their sum. Without `keep`, the scores of the layers
                          that are added are summed.

    Returns:
        ``(keep, None, stats)``: the sorted kept indices; ``None`` where a
        reconstruction error would go (the cut computes none, the repair does);
        and ``stats`` with ``keep_indices``, ``sibling_norm`` (``'batchnorm'``,
        ``'affine'`` or ``None``) and ``consumer_keep_abs`` (for each consumer,
        the positions kept on its input axis as it was before this cut).

    Raises:
        TypeError:  the producer is not a Conv2d or Linear.
        ValueError: a consumer listed twice, an invalid or uneven `keep`, no
                    way to size the cut, `groups` on a convolution, or a
                    selection other than 'l2' on a Linear.
    """
    norm_name = post_norm_name if post_bn_name is None else post_bn_name
    groups = groups or 1
    # New modules start in train mode. Every module's flag is recorded by path
    # and written back at the end; replacements keep their path.
    modes_before = {path: mod.training for path, mod in model.named_modules()}

    producer = get_layer(model, layer_name)
    width = wiring.producer_out_width(producer)
    linear = isinstance(producer, nn.Linear)
    if groups != 1 and not linear:
        raise ValueError(f"'{layer_name}' is a convolution; channel groups are "
                         "only for attention value projections.")
    specs = [wiring.normalise_consumer_spec(entry, width)
             for entry in (next_layer_names or [])]
    _refuse_repeated_consumers(layer_name, specs)
    coupled = list(coupled or ())
    _check_coupled(model, layer_name, width, coupled)

    if keep is not None:
        keep = _validated_keep(layer_name, keep, width, groups)
    elif keep_count is None and ratio is None:
        raise ValueError(
            f"prune_producer_layer: '{layer_name}' was given none of `keep` "
            "(indices), `keep_count` (how many) or `ratio` (fraction to remove).")
    else:
        n_keep = scoring.resolve_keep_count(width, keep_count=keep_count,
                                            ratio=ratio, groups=groups)
        keep = _ranked_keep(model, producer, norm_name, n_keep, selection,
                            groups, linear, coupled)

    cut = (slice_linear_output if linear else slice_conv_output)(producer, keep)
    replace_layer(model, layer_name, cut.to(device))
    stats = {'keep_indices': keep}
    stats['sibling_norm'] = _slice_sibling_norm(model, norm_name, keep, device)
    _slice_coupled(model, coupled, keep, device)

    # Offsets refer to the producer's original output axis; `consumer_states`
    # says what is left of each consumer's input. A consumer it does not list
    # is assumed uncut.
    kept_inputs = {}
    for spec in specs:
        name, patch = spec['name'], spec.get('patch')
        consumer = get_layer(model, name)
        width_in = wiring.consumer_geometry(consumer, patch)['c_in']
        present = consumer_states.get(name) if consumer_states is not None else None
        if present is None:
            present = list(range(width_in))
        positions, remaining = wiring.consumer_input_survivors(
            present, spec['offset'], spec['length'], keep)
        if consumer_states is not None:
            consumer_states[name] = remaining
        kept_inputs[name] = positions
        rebuilt = slice_consumer_input(consumer, positions, patch)
        replace_layer(model, name, rebuilt.to(device))

    for path, mod in model.named_modules():
        if path in modes_before:
            mod.training = modes_before[path]

    stats['consumer_keep_abs'] = kept_inputs
    return keep, None, stats


def prune_conv_layer(model, layer_name, next_layer_names, ratio=None, *,
                     post_bn_name=None, **kw):
    """`prune_producer_layer` restricted to a Conv2d producer.

    Takes the same arguments and returns the same triple; any other producer
    type raises TypeError before the model is touched.
    """
    producer = get_layer(model, layer_name)
    if isinstance(producer, nn.Conv2d):
        return prune_producer_layer(model, layer_name, next_layer_names, ratio,
                                    post_bn_name=post_bn_name, **kw)
    raise TypeError(f"prune_conv_layer: '{layer_name}' is a "
                    f"{type(producer).__name__}, not an nn.Conv2d; call "
                    "prune_producer_layer instead.")


def prune_linear_layer(model, layer_name, next_layer_names, ratio=None, *,
                       post_norm_name=None, **kw):
    """`prune_producer_layer` restricted to an nn.Linear producer.

    The output channels of a Linear are its `out_features`, the last axis of
    a ``[..., features]`` tensor. Its neighbouring norm is passed as
    `post_norm_name`; in a pre-norm transformer block the LayerNorm comes
    first, so there is nothing to fold before ranking. Returns the same triple
    as `prune_producer_layer`.
    """
    producer = get_layer(model, layer_name)
    if isinstance(producer, nn.Linear):
        return prune_producer_layer(model, layer_name, next_layer_names, ratio,
                                    post_norm_name=post_norm_name, **kw)
    raise TypeError(f"prune_linear_layer: '{layer_name}' is a "
                    f"{type(producer).__name__}, not an nn.Linear; use "
                    "prune_conv_layer for a convolution.")


def apply_plan_surgery(model, plan, *, device: str = "cpu",
                       selection: str | None = None) -> dict:
    """Cut every item of a plan, sharing one record of consumer input axes.

    This is the cutting half of `engine.decomposition.repair_plan_sequential`
    without the repair, for callers that need only the pruned shapes: the
    unrepaired network (`engine.pipeline`) and costing or profiling a plan.
    No calibration data is read.

    Consumer offsets are positions on the producer's original output axis.
    After one producer of a concatenated input has been cut, that axis is
    shorter and the next producer's offsets no longer point at the right
    channels. Cutting items one by one without a shared ``consumer_states``
    would therefore mis-slice every consumer with two pruned producers, which
    is how detector necks are wired; this function always shares it.

    Args:
        model:     the dense network; modified in place.
        plan:      items with ``conv_name``, ``next_layer_names`` and either a
                   ``keep`` set or a ``keep_count`` / ``ratio``.
        device:    device of the rebuilt layers.
        selection: ranking rule for items without ``keep``. It has no default
                   and is required if any such item exists, so a plan whose
                   keep-sets were never resolved is not cut silently by L2.

    Returns:
        ``{'consumer_states': ..., 'keep': {producer: [...]}, 'n_items': int}``.
    """
    # Listed first: the item count is read after the loop has run.
    plan = list(plan)
    unresolved = [item for item in plan if item.get("keep") is None]
    if unresolved and selection is None:
        raise ValueError(
            "apply_plan_surgery: some items have no explicit `keep` and no "
            "`selection` was given; resolve the keep-sets with the plan's panel "
            "(selection.apply_panel) or pass the selection the plan used.")
    consumer_states: dict[str, list[int]] = {}
    kept: dict[str, list[int]] = {}
    for item in plan:
        producer = item["conv_name"]
        chosen, _, _ = prune_producer_layer(
            model, producer, item.get("next_layer_names") or [], item.get("ratio"),
            keep=item.get("keep"),
            keep_count=item.get("keep_count"),
            post_bn_name=item.get("post_bn_name") or item.get("post_norm_name"),
            selection=selection or "l2",    # only read when the item has no keep
            device=device,
            consumer_states=consumer_states,
            groups=item.get("groups", 1),
            coupled=item.get("coupled", ()),
        )
        kept[producer] = list(chosen)
    return {"consumer_states": consumer_states, "keep": kept, "n_items": len(plan)}
