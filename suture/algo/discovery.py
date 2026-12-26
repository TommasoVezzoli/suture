"""
===============================================================================
File:               discovery.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Decides which producers of a network may be cut. A forward
                    trace (`utils.topology`) proposes each producer's consumers
                    and its following norm; a set of named rules drops the
                    producers whose wiring the surgery cannot express; and each
                    remaining producer is then cut on a copy of the network and
                    run on a fixed random batch. Only that last test admits: a
                    producer passes when the forward succeeds and the channels
                    its consumers keep arrive exactly as in the dense network,
                    which is the condition under which the repair is exact.
===============================================================================
"""
from __future__ import annotations

import contextlib
import copy
from typing import Sequence

import torch
import torch.nn as nn

from suture.algo.plain import has_own_forward
from suture.algo.surgery import is_depthwise
from suture.utils.batches import cast, run

#: Largest relative change of a consumer's surviving inputs that still admits a
#: cut. Channel-wise layers reproduce the survivors up to rounding error, while a
#: normalisation across channels shifts them by orders of magnitude more.
SURVIVOR_RTOL = 1e-4


# Prefilter: rules applied to the traced wiring before any cut is tried.

def trace_candidates(model: nn.Module, input_size, *, device: str = "cpu",
                     fold_linear: bool = False, depthwise: bool = False,
                     streams: bool = False):
    """Trace the network and sort its Conv2d producers into candidates and refusals.

    A refusal names every rule it breaks, joined by ``|``:

    ``depthwise`` / ``grouped``
        the producer is a grouped convolution, so its filters are not independent;
    ``sum_coupled``
        its output is added to another tensor, and cutting it would need a keep-set
        shared by the whole sum (`docs/METHOD.md` §8);
    ``terminal``
        nothing downstream reads its channels, as for an output head;
    ``untraced(op)``
        its channels go through ``op``, such as a product of two layers or a reshape,
        which the trace does not follow;
    ``deconv_consumer`` / ``grouped_consumer``
        a consumer is a transposed or grouped convolution, which the surgery does
        not re-slice;
    ``multi_offset_consumer``
        the same consumer reads it at more than one offset, as in a
        ``cat([y, pool(y), ...])`` block;
    ``shared_consumer``
        several producers each fill one consumer's entire input, so they could
        only be cut together;
    ``custom_forward``
        the producer or a consumer is a subclass that computes something other
        than its base class, which a rebuilt layer would lose
        (`algo.plain.make_plain` rewrites the common cases first);
    ``cut_with``
        the layer loses its channels together with the one named, whose item
        lists it under ``coupled``.

    Two options cut layers together instead of refusing them. With ``depthwise`` a
    depthwise convolution follows the layer before it: filter ``c`` reads only
    channel ``c``, so both lose the same ones, and the layers after it are the
    consumers. With ``streams`` the layers that meet in a sum, or that feed one
    consumer in turn, form one item.

    With ``fold_linear`` a convolution may also reach a Linear through a
    channel-major flatten (see `utils.topology.discover_consumers`). Returns
    ``(candidates, rejected)``; passing here admits nothing, `admit_prunable` does.
    """
    return _prefilter(model, input_size, nn.Conv2d, device=device,
                      fold_linear=fold_linear, depthwise=depthwise, streams=streams)


def linear_candidates(model: nn.Module, input_size, *, device: str = "cpu",
                      streams: bool = False):
    """`trace_candidates` for ``nn.Linear`` producers.

    The rules are the same; the two about grouped kernels never fire. In a
    pre-norm transformer the survivors are the feed-forward hidden layers and,
    once `algo.attention.convert_attention` has been applied, the value
    projections. The other Linears either add into the residual stream, end in
    a prediction, or feed a softmax the trace does not follow. Without the
    conversion, the head split reshapes the channel axis, the trace loses the
    value projection there, and it is refused as ``terminal``.

    Returns ``(candidates, rejected)``.
    """
    return _prefilter(model, input_size, nn.Linear, device=device, streams=streams)


def _producers_sharing_a_consumer(consumer_map, consumers) -> list[set]:
    """Sets of two or more producers that each fill the same consumer's whole input."""
    from suture.engine._wiring import consumer_geometry

    readers: dict[str, set] = {}
    for producer, links in consumer_map.items():
        for link in links:
            readers.setdefault(link["name"], set()).add(
                (producer, link["offset"], link["length"]))

    tied: list[set] = []
    for consumer_name, sources in readers.items():
        module = consumers.get(consumer_name)
        if len({p for p, _, _ in sources}) < 2 or module is None:
            continue
        width = consumer_geometry(module)["c_in"]
        if all(offset == 0 and length == width for _, offset, length in sources):
            tied.append({p for p, _, _ in sources})
    return tied


def _channel_groups(names, bonds) -> dict[str, tuple[str, ...]]:
    """Merge ``bonds`` (sets of layers that carry the same channels) into groups.

    Returns every layer's group, in the order of ``names``; a layer without a bond
    is alone in its group.
    """
    group = {name: {name} for name in names}
    for bond in bonds:
        merged = set().union(*(group.get(name, {name}) for name in bond))
        for name in merged:
            group[name] = merged
    order = {name: k for k, name in enumerate(names)}
    return {name: tuple(sorted(group[name], key=lambda n: order.get(n, len(order))))
            for name in names}


def _blockers(writers, links, consumers, *, summed: bool, tied: bool,
              lost: str | None = None) -> list[str]:
    """The rules broken by ``writers``, cut together, in a fixed order.

    ``summed`` and ``tied`` say whether a sum or a shared consumer binds them to a
    layer that would not be cut with them, and ``lost`` where the trace stopped.
    """
    found = []
    for writer in writers:
        if getattr(writer, "groups", 1) != 1:       # a Linear has no groups
            found.append("depthwise" if is_depthwise(writer) else "grouped")
            break
    if summed:
        found.append("sum_coupled")
    elif not links:
        found.append(f"untraced({lost})" if lost else "terminal")
    if any(link["kind"] == "conv_transpose" for link in links):
        found.append("deconv_consumer")
    if any(getattr(consumers[link["name"]], "groups", 1) != 1
           for link in links if link["name"] in consumers):
        found.append("grouped_consumer")
    names = [link["name"] for link in links]
    if len(set(names)) < len(names):
        found.append("multi_offset_consumer")
    if tied:
        found.append("shared_consumer")
    if any(has_own_forward(layer) for layer in
           (*writers, *(consumers[n] for n in names if n in consumers))):
        found.append("custom_forward")
    return found


def _width(layer: nn.Module) -> int:
    return int(getattr(layer, "out_channels", 0) or getattr(layer, "out_features", 0))


def _prefilter(model: nn.Module, input_size, producer_type, *,
               device: str = "cpu", fold_linear: bool = False,
               depthwise: bool = False, streams: bool = False):
    """Apply the rules to every producer of ``producer_type``, whatever its kind."""
    from suture.algo.attention import value_groups
    from suture.utils.topology import _find_sibling_bn, discover_consumers

    model.eval()
    head_count = value_groups(model)
    consumer_map, residual_groups, norm_after, norm_reads, lost = discover_consumers(
        model, input_size, device=device, with_norms=True, with_norm_reads=True,
        with_lost=True, fold_linear=fold_linear)
    producers = {n: m for n, m in model.named_modules() if isinstance(m, producer_type)}
    # Both kinds count as consumers for every producer type, or two Linear
    # producers feeding one Linear would escape the shared-consumer rule.
    consumers = {n: m for n, m in model.named_modules()
                 if isinstance(m, (nn.Conv2d, nn.Linear))}
    sharing = _producers_sharing_a_consumer(consumer_map, consumers)
    summed, tied = set().union(*residual_groups), set().union(*sharing)

    # Layers that carry the same channels: a depthwise convolution and the layer
    # before it, and the layers that meet in a sum or feed one consumer in turn.
    through = {n for n, m in consumers.items()
               if depthwise and is_depthwise(m) and not has_own_forward(m)}
    bonds = [{name, link["name"]} for name, links in consumer_map.items()
             for link in links if link["name"] in through
             and link["offset"] == 0 and link["length"] == consumers[link["name"]].in_channels]
    if streams:
        bonds += [*residual_groups, *sharing]
    group_of = _channel_groups(
        [n for n, m in model.named_modules()
         if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear))], bonds)

    candidates, rejected = [], []
    for name in sorted(producers):
        group = group_of[name]
        # A group of depthwise layers alone has no layer before it to be cut with.
        writers = [n for n in group if n not in through] or list(group)
        links = _merged_links(consumer_map, group, through)
        odd = len(writers) > 1 and (
            any(n not in producers or head_count.get(n, 1) > 1 for n in writers)
            or len({_width(producers[n]) for n in writers if n in producers}) > 1)
        found = _blockers([producers.get(n, producers[name]) for n in writers], links,
                          consumers, summed=odd or (not streams and not summed.isdisjoint(group)),
                          tied=not streams and not tied.isdisjoint(group),
                          lost=next((lost[n] for n in group if n in lost), None))
        if any(n in through and not consumer_map.get(n) and n not in summed for n in group):
            found.append("terminal")
        if found:
            reason = "|".join(dict.fromkeys(found)) if name in writers else "depthwise"
            rejected.append({"conv_name": name, "reason": reason})
            continue
        if name != writers[0]:
            rejected.append({"conv_name": name, "reason": f"cut_with: {writers[0]}"})
            continue
        # The norm to slice with the producer: the one the trace saw read its
        # output first, which also finds channel LayerNorms whatever their name.
        # A BatchNorm2d declared beside a convolution is the fallback when the
        # trace found none. Missing the norm breaks the forward further down.
        norm_path = norm_after.get(name)
        if norm_path is None and isinstance(producers[name], nn.Conv2d):
            parent = name.rsplit(".", 1)[0] if "." in name else ""
            norm_path = _find_sibling_bn(model, name, parent)[1]
            if (depthwise or streams) and norm_path in norm_reads:
                norm_path = None        # it reads another layer
        item = {
            "conv_name": name,
            "next_layer_names": [dict(link) for link in links],
            "post_bn_name": norm_path,
            "c_out": _width(producers[name]),
        }
        if head_count.get(name, 1) > 1:     # value projection: cut whole heads
            item["groups"] = head_count[name]
        if depthwise or streams:
            coupled = _coupled(name, group, norm_after, norm_reads, norm_path)
            if coupled:
                item["coupled"] = coupled
        candidates.append(item)
    return candidates, rejected


def _merged_links(consumer_map, group, through) -> list[dict]:
    """What reads the channels of ``group``, its own depthwise layers left out."""
    merged = {}
    for name in group:
        for link in consumer_map.get(name, []):
            if not (link["name"] in through and link["name"] in group):
                merged.setdefault((link["name"], link["offset"], link["length"]), link)
    return list(merged.values())


def _coupled(name, group, norm_after, norm_reads, norm_path) -> list[dict]:
    """Everything that loses the producer's channels with it, except its own norm."""
    layers = [{"name": n, "norm": norm_after.get(n)} for n in group if n != name]
    done = {norm_path, *(entry["norm"] for entry in layers)}
    norms = [{"name": n} for n, sources in norm_reads.items()
             if n not in done and sources and sources <= set(group)]
    return layers + norms


# Admission: cut each candidate for real and check what its consumers receive.

def _consumer_inputs(model: nn.Module, names, x: torch.Tensor) -> tuple[dict[str, list], list]:
    """What one forward of ``x`` feeds each named module, and the tensors it returns.

    The first is the module's first positional input, one entry per call.
    """
    from suture.algo.attention import _tensors
    from suture.utils.modules import get_layer

    received: dict[str, list] = {n: [] for n in names}

    def recorder(name):
        return lambda _m, args, _out: received[name].append(args[0].detach())

    handles = [get_layer(model, n).register_forward_hook(recorder(n)) for n in names]
    try:
        with torch.inference_mode():
            outputs = list(_tensors(run(model, x)))
    finally:
        for handle in handles:
            handle.remove()
    return received, outputs


def _survivor_change(consumer: nn.Module, dense: list, cut: list, keep_abs, patch) -> float:
    """Worst relative difference, over calls, between the cut inputs and the dense survivors."""
    from suture.engine._wiring import channel_patch_rows

    if isinstance(consumer, nn.Conv2d):
        axis, rows = 1, list(keep_abs)
    else:
        axis = -1
        rows = channel_patch_rows(list(keep_abs), *patch) if patch else list(keep_abs)
    worst = 0.0
    for full, reduced in zip(dense, cut, strict=True):
        kept = full.index_select(axis, torch.as_tensor(rows, device=full.device))
        worst = max(worst, float((reduced - kept).norm() / kept.norm().clamp_min(1e-30)))
    return worst


@contextlib.contextmanager
def _exact_fp32():
    """Disable TensorFloat-32 for the duration, then put the caller's flags back.

    TF32 convolutions on a GPU carry relative errors of the same order as
    `SURVIVOR_RTOL`, enough to refuse channel-wise producers that are in fact
    admissible. CPU arithmetic is unaffected.
    """
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved


def _shapes(tensors) -> list[tuple]:
    return [tuple(t.shape) for t in tensors]


@torch.no_grad()
def _unread(model, item, specs, keep):
    """A copy of ``model`` whose consumers ignore the channels outside ``keep``."""
    from suture.engine._wiring import channel_patch_rows, consumer_geometry
    from suture.utils.modules import get_layer

    whole = copy.deepcopy(model)
    gone = sorted(set(range(int(item["c_out"]))) - set(keep))
    for spec in specs:
        reader = get_layer(whole, spec["name"])
        geom = consumer_geometry(reader, spec.get("patch"))
        block = (geom["kh"], geom["kw"]) if geom["kind"] == "linear" else (1, 1)
        reader.weight[:, channel_patch_rows([spec["offset"] + c for c in gone], *block)] = 0
    return whole


def _relative_change(new: torch.Tensor, old: torch.Tensor) -> float:
    return float((new.double() - old.double()).norm() / old.double().norm().clamp_min(1e-30))


def _probe(model, item, x, specs, shapes, probe_ratio, device):
    """Cut ``item`` on a copy of ``model``; return why it fails, or None if it passes.

    The reference is the whole network in which no traced consumer reads the removed
    channels. If nothing else read them, the two agree on every output and on every
    surviving input. A layer the trace missed, such as a norm over all the channels,
    shows up as a difference.
    """
    from suture.algo.pruning import prune_producer_layer
    from suture.utils.modules import get_layer

    trial = copy.deepcopy(model)
    try:
        _, _, stats = prune_producer_layer(
            trial, item["conv_name"], item["next_layer_names"], probe_ratio,
            post_bn_name=item.get("post_bn_name"), selection="l2",
            device=device, groups=item.get("groups", 1),
            coupled=item.get("coupled", ()))
        trial.eval()
        readers = [s["name"] for s in specs]
        after, outputs_after = _consumer_inputs(trial, readers, x)
        if _shapes(outputs_after) != shapes:
            return "model_output: the network returns this layer's channels"
        whole = _unread(model, item, specs, stats["keep_indices"])
        before, outputs = _consumer_inputs(whole, readers, x)
        change = {spec["name"]: _survivor_change(
            get_layer(model, spec["name"]), before[spec["name"]], after[spec["name"]],
            stats["consumer_keep_abs"][spec["name"]], spec.get("patch")) for spec in specs}
        change["output"] = max((_relative_change(a, b) for a, b in zip(outputs_after, outputs)
                                if b.is_floating_point()), default=0.0)
        moved = {c: v for c, v in change.items() if not v <= SURVIVOR_RTOL}
        if not moved:
            return None
        return "survivors_change: " + ", ".join(f"{c} {v:.3g}" for c, v in moved.items())
    except Exception as exc:  # noqa: BLE001  (a failing cut or forward is the verdict)
        return f"{type(exc).__name__}: {exc}"[:200]
    finally:
        del trial


@_exact_fp32()
def admit_prunable(model: nn.Module, candidates: Sequence[dict], input_size, *,
                   probe_ratio: float = 0.5, device: str = "cpu",
                   verbose: bool = False):
    """Admit each candidate only if cutting it alone leaves its consumers' kept inputs unchanged.

    For every candidate, a deep copy of the network is cut at ``probe_ratio``
    (largest-L2 filters kept: only the wiring is under test, not the choice of
    channels) and run on one seeded random batch, or on ``input_size`` itself when it
    is a batch. A candidate is refused when the cut or the forward raises, when the
    network's outputs change shape, or when an output or a consumer's surviving
    input differs by more than `SURVIVOR_RTOL` from the whole network whose
    consumers leave the removed channels unread. The repair relies on it: it is
    exact only if everything between producer and consumer acts channel by channel,
    and if no other layer reads the channels.

    Returns:
        ``(admitted, rejected)``: the passing items as given, and a
        ``{'conv_name', 'reason'}`` record per refusal, the reason listing the
        consumers that moved or quoting the exception.
    """
    from suture.engine._wiring import normalise_consumer_spec

    model.eval()
    x = input_size
    if isinstance(x, (tuple, list, torch.Size)):
        x = torch.randn(tuple(x), generator=torch.Generator().manual_seed(0))
    x = cast(x, device, next(model.parameters()).dtype)
    specs = {}
    for item in candidates:
        specs[item["conv_name"]] = [normalise_consumer_spec(link, int(item["c_out"]))
                                    for link in item["next_layer_names"]]
    shapes = _shapes(_consumer_inputs(model, (), x)[1])

    admitted, rejected, precise = [], [], None
    for item in candidates:
        name = item["conv_name"]
        reason = _probe(model, item, x, specs[name], shapes, probe_ratio, device)
        if reason is not None and reason.startswith("survivors_change: output"):
            # Only the outputs moved. A network that sorts or selects, as a detector
            # does, can turn a rounding difference into a large one; in double
            # precision only a real change is left.
            precise = precise or copy.deepcopy(model).double()
            again = _probe(precise, item, x, specs[name], shapes, probe_ratio, device)
            reason = reason if again is not None else None
        if reason is None:
            admitted.append(item)
        else:
            rejected.append({"conv_name": name, "reason": reason})
        if verbose:
            verdict = "admit " if reason is None else "reject"
            detail = "" if reason is None else f": {reason[:90]}"
            print(f"    [{verdict}] {name}{detail}")
    return admitted, rejected


def _admit_all(candidates, refused_by_rules, model, input_size, probe_ratio,
               device, verbose, with_rejects):
    admitted, refused_by_probe = admit_prunable(
        model, candidates, input_size, probe_ratio=probe_ratio, device=device,
        verbose=verbose)
    if with_rejects:
        return admitted, refused_by_rules + refused_by_probe
    return admitted


def conv_prunable_set(model: nn.Module, input_size, *, probe_ratio: float = 0.5,
                      device: str = "cpu", verbose: bool = False,
                      with_rejects: bool = False, fold_linear: bool = False,
                      depthwise: bool = False, streams: bool = False):
    """The full admission for Conv2d producers: trace, prefilter, then cut and forward.

    Every network adapter goes through this function or `linear_prunable_set`,
    so "prunable" has one meaning across the package. Returns the admitted plan
    items, plus every refusal with its reason when ``with_rejects`` is set.
    ``depthwise`` and ``streams`` are those of `trace_candidates`.
    """
    candidates, refused = trace_candidates(model, input_size, device=device,
                                           fold_linear=fold_linear,
                                           depthwise=depthwise, streams=streams)
    return _admit_all(candidates, refused, model, input_size, probe_ratio,
                      device, verbose, with_rejects)


def linear_prunable_set(model: nn.Module, input_size, *, probe_ratio: float = 0.5,
                        device: str = "cpu", verbose: bool = False,
                        with_rejects: bool = False, streams: bool = False):
    """`conv_prunable_set` for ``nn.Linear`` producers, under the same admission test."""
    candidates, refused = linear_candidates(model, input_size, device=device, streams=streams)
    return _admit_all(candidates, refused, model, input_size, probe_ratio,
                      device, verbose, with_rejects)
