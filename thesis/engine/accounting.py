"""
===============================================================================
File:               accounting.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        A complete size and coverage report for one network. No
                    adapter, registry or dataset is imported.

                    Size figures tend to be wrong because they add up part of
                    the network and present the result as the whole: transposed
                    convolutions, normalisation layers, scalar gains and buffers
                    are the usual omissions. The report gives four things.

                    * Parameters, each attributed to the one module that owns
                      it. The attribution is exhaustive without any type test.
                    * Buffers, attributed the same way but kept separate. They
                      are saved with the model and resized by surgery (BatchNorm
                      running statistics, for example), yet a parameter count
                      does not include them.
                    * MACs from torch's operator-level counter (FLOPs / 2),
                      which also sees attention and the functional projections
                      of `nn.MultiheadAttention`. Operators the counter has no
                      formula for count as zero without warning.
                    * Coverage of a wiring document: the admitted and refused
                      producers, the reasons for refusal, and the parameter mass
                      surgery changes. The changed set includes the norm after
                      each cut producer, rebuilt at the narrower width, so it is
                      larger than producers plus consumers.

                    Modules that own weights but are run functionally by their
                    parent never trigger a forward hook. They are listed by
                    name, so a figure built from hooks can say what it leaves
                    out.
===============================================================================
"""
from __future__ import annotations

from collections import Counter

import torch
import torch.nn as nn

__all__ = ["census", "hook_visibility", "accounting", "verify", "reduction", "OPERATORS"]


# Layer types that combine channels through learned weights; one entry per
# point where the representation changes. ConvTranspose2d is listed on its own
# because it does not inherit from Conv2d.
OPERATORS = (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.MultiheadAttention)

_MACS_SOURCE = ("torch.utils.flop_counter.FlopCounterMode, "
                "math attention backend forced, FLOPs halved")
_DENOMINATOR = "whole model, every parameter and every buffer"


def _own_numel(tensors) -> int:
    return sum(int(t.numel()) for t in tensors)


def census(model: nn.Module) -> dict:
    """Element counts of the model's parameters and buffers, per owning module.

    Buffers are reported apart from parameters: they are not trained and are
    left out of parameter counts, but surgery resizes them and they are saved.

    Returns a dict with ``params`` and ``buffers`` (module name -> count),
    ``types`` (module name -> class name, for modules owning either kind) and
    the totals ``params_total`` and ``buffers_total``.
    """
    out = {"params": {}, "buffers": {}, "types": {}}
    for name, module in model.named_modules():
        n_par = _own_numel(module.parameters(recurse=False))
        n_buf = _own_numel(module.buffers(recurse=False))
        if not (n_par or n_buf):
            continue
        out["types"][name] = type(module).__name__
        if n_par:
            out["params"][name] = n_par
        if n_buf:
            out["buffers"][name] = n_buf
    out["params_total"] = int(sum(t.numel() for t in model.parameters()))
    out["buffers_total"] = int(sum(t.numel() for t in model.buffers()))
    return out


def hook_visibility(model: nn.Module, input_size, device=None) -> dict:
    """Split the weight-owning modules into those whose forward runs as a call
    of their own and those that never do.

    A forward hook only fires on `__call__`. A module whose weights its parent
    uses directly (the ``out_proj`` of every `nn.MultiheadAttention`) still costs
    compute but is never seen, so a per-layer profile from hooks misses exactly
    the modules listed as unobserved here.

    Returns module counts and names for both groups, the parameters each group
    holds, and the same split restricted to `OPERATORS`.
    """
    dev = device or next(model.parameters()).device
    weights = {name: _own_numel(module.parameters(recurse=False))
               for name, module in model.named_modules()
               if any(True for _ in module.parameters(recurse=False))}
    fired: set[str] = set()

    def flag(name):
        return lambda *_args, **_kwargs: fired.add(name)

    handles = [module.register_forward_hook(flag(name))
               for name, module in model.named_modules() if name in weights]
    restore_train = model.training
    model.eval()
    try:
        with torch.inference_mode():
            model(torch.zeros(input_size, device=dev))
    finally:
        for handle in handles:
            handle.remove()
        if restore_train:
            model.train()

    owners = set(weights)
    silent = sorted(owners - fired)
    operators = {name for name, module in model.named_modules()
                 if isinstance(module, OPERATORS)}
    operators_fired = operators & fired
    return {
        "modules_owning_parameters": len(owners),
        "modules_observed": len(fired),
        "modules_unobserved": silent,
        "parameters_observed": int(sum(weights[n] for n in fired)),
        "parameters_unobserved": int(sum(weights[n] for n in silent)),
        "operators": len(operators),
        "operators_observed": len(operators_fired),
        "operators_unobserved": sorted(operators - fired),
        "propagation_points": len(operators_fired),
    }


def _surgery_coverage(wiring: dict, owned: dict[str, int]) -> dict:
    """How much of the parameter mass the admitted producers reach.

    `wiring` holds ``admitted`` entries (``conv_name``, ``next_layer_names``,
    ``post_bn_name``) and ``rejected`` entries (``conv_name``, ``reason``).
    Three nested sets are measured: the producers; the producers with their
    consumers, whose weights the solve rewrites; and everything surgery
    changes, which adds the normalisation of each producer. The last one is the
    honest answer to what the method modifies.
    """
    admitted = wiring.get("admitted", [])
    rejected = wiring.get("rejected", [])
    present = set(owned)

    producers = present & {entry["conv_name"] for entry in admitted}
    consumers = present & {c["name"] for entry in admitted
                           for c in entry.get("next_layer_names", [])}
    norms = present & {entry["post_bn_name"] for entry in admitted
                       if entry.get("post_bn_name")}
    changed = producers | consumers | norms

    def weight(names) -> int:
        return int(sum(owned[n] for n in names))

    whole = sum(owned.values())

    def share(value) -> float:
        return round(100.0 * value / whole, 4) if whole else 0.0

    why = Counter(str(r.get("reason", "unspecified")) for r in rejected)
    report = {
        "producers_admitted": len(admitted),
        "producers_rejected": len(rejected),
        "rejection_reasons": dict(sorted(why.items(), key=lambda kv: -kv[1])),
        "parameters_in_producers": weight(producers),
        "parameters_in_consumers": weight(consumers),
        "parameters_in_sliced_norms": weight(norms),
        "parameters_modified_by_surgery": weight(changed),
        "parameters_never_modified": int(whole - weight(changed)),
    }
    for tag, key in (("producer", "parameters_in_producers"),
                     ("consumer", "parameters_in_consumers"),
                     ("modified", "parameters_modified_by_surgery"),
                     ("never_modified", "parameters_never_modified")):
        report[f"{tag}_share_pct"] = share(report[key])
    largest = sorted(present - changed, key=lambda n: -owned[n])[:20]
    report["never_modified_modules"] = [
        {"module": n, "parameters": int(owned[n])} for n in largest]
    return report


def accounting(model: nn.Module, input_size, device=None, *,
               wiring: dict | None = None) -> dict:
    """Build the full report for `model` at one input shape.

    Args:
        model:      the network; it is put in `eval()`, so running statistics
                    stay as they are.
        input_size: shape of a single sample, such as ``(1, 3, 640, 640)``.
        device:     the model's own device if omitted.
        wiring:     optional wiring document; when given, a ``coverage`` entry
                    is added (see `_surgery_coverage`).

    Returns a dict with ``input_size``, ``totals``, ``by_type``, ``hooks``,
    ``macs_by_module``, ``macs_partition`` and, with a wiring, ``coverage``.
    Run it through `verify` before relying on it.
    """
    from thesis.engine.module_costs import module_costs

    counts = census(model)
    costs = module_costs(model, input_size, device=device)
    seen = hook_visibility(model, input_size, device=device)

    per_type: dict[str, dict] = {}
    for name, cls in counts["types"].items():
        bucket = per_type.setdefault(cls, {"modules": 0, "parameters": 0, "buffers": 0})
        bucket["modules"] += 1
        bucket["parameters"] += counts["params"].get(name, 0)
        bucket["buffers"] += counts["buffers"].get(name, 0)

    n_par, n_buf = counts["params_total"], counts["buffers_total"]
    report = {
        "input_size": list(input_size),
        "totals": {"parameters": n_par, "buffers": n_buf, "tensor_values": n_par + n_buf,
                   "macs": int(costs["macs_total"]), "macs_source": _MACS_SOURCE},
        "by_type": dict(sorted(per_type.items(), key=lambda kv: -kv[1]["parameters"])),
        "hooks": seen,
        "macs_by_module": costs["macs"],
        "macs_partition": costs["coverage"],
    }
    if wiring is not None:
        report["coverage"] = _surgery_coverage(wiring, counts["params"])
    return report


def verify(model: nn.Module, input_size, device=None, *,
           wiring: dict | None = None) -> dict:
    """Return the `accounting` report only if its totals check out.

    Checks, in order: the MAC total equals `flops.aten_macs`; the per-module
    partition adds back up to that total; the per-type parameter counts add up
    to the model's parameter count. Any mismatch raises `AssertionError`.
    """
    from thesis.engine.flops import aten_macs

    report = accounting(model, input_size, device=device, wiring=wiring)
    totals = report["totals"]
    reference = int(aten_macs(model, input_size, device=device)["total"])
    if totals["macs"] != reference:
        raise AssertionError(
            f"report gives {totals['macs']} MACs, the aten_macs authority {reference}")
    summed = int(report["macs_partition"]["macs_partition_sum"])
    if summed != totals["macs"]:
        raise AssertionError(
            f"module buckets add to {summed}, not {totals['macs']}: scope tree wrong")
    by_type = sum(row["parameters"] for row in report["by_type"].values())
    if by_type != totals["parameters"]:
        raise AssertionError(
            f"per-type census adds to {by_type}, the model has {totals['parameters']}")
    return report


def _change(before: int, after: int) -> dict:
    return {"dense": before, "pruned": after, "removed": before - after,
            "reduction_pct": round(100.0 * (before - after) / before, 4) if before else 0.0}


def reduction(dense: dict, pruned: dict) -> dict:
    """Compare two reports of one network, always over the whole model.

    A percentage taken over a subset looks larger while describing less, since
    most of what a subset excludes is never pruned. The comparison is purely
    structural: biases the repair adds to consumers without one are not
    predicted, so a repaired model is slightly larger than this says; quote its
    measured size.
    """
    d, p = dense["totals"], pruned["totals"]
    out = {key: _change(d[key], p[key])
           for key in ("parameters", "buffers", "tensor_values", "macs")}
    out["denominator"] = _DENOMINATOR
    return out
