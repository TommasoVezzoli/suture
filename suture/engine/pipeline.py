"""
===============================================================================
File:               pipeline.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Four short entry points for scripts: `cost` prices a model,
                    `prune` cuts it without repair, `compensate` cuts it and
                    re-solves the consumers, and `free_memory` releases memory
                    between runs. Each one forwards to the routine that does
                    the work and adds no method of its own. Requests the
                    package does not support raise instead of being
                    approximated by something that behaves differently.

                    The MAC figures `cost` returns are per-module counts,
                    cheap enough for a sweep. The reference whole-model count
                    is `utils.flops.aten_macs`, run with one model per process.
===============================================================================
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn

__all__ = ["free_memory", "cost", "prune", "compensate"]


def free_memory() -> None:
    """Run the garbage collector, then release cached CUDA blocks.

    It deliberately takes no model: a function can only drop its own reference,
    never the caller's, so the caller deletes its handle first and then calls
    this, as in ``del model; free_memory()``.
    """
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_device(model: nn.Module, device):
    """The requested device, or the one the model's first parameter lives on."""
    return device or next(model.parameters()).device


def cost(
        model: nn.Module, input_size: tuple[int, int, int, int] | None = None,
        device: str | torch.device | None = None, *, authority: bool = False,
) -> dict:
    """Parameter and buffer counts, with MAC counts when `input_size` is set.

    Buffers are listed apart from parameters: BatchNorm running statistics are
    stored in the checkpoint and resized by the cut, yet are not parameters.
    ``authority=True`` adds ``macs_aten``, the reference count; it runs a
    forward with autograd on and should have a process to itself, so it is off
    by default.
    """
    counts = {"params": int(sum(p.numel() for p in model.parameters())),
              "buffers": int(sum(b.numel() for b in model.buffers()))}
    if input_size is None:
        return counts
    from suture.utils import flops

    where = _resolve_device(model, device)
    counts["conv_macs"] = int(flops.conv2d_macs(model, input_size, where))
    counts["macs_full"] = int(flops.model_macs(model, input_size, where))
    counts["linear_macs"] = int(flops.linear_macs(model, input_size, where))
    if authority:
        counts["macs_aten"] = int(flops.aten_macs(model, input_size, where)["total"])
    return counts


def prune(
        model: nn.Module, plan: Sequence[dict], *, selection: str,
        device: str | torch.device | None = None, input_size=None,
) -> tuple[nn.Module, dict]:
    """Cut `plan` out of `model` in place, with no repair, and return its cost.

    The work is `algo.pruning.apply_plan_surgery`. It carries each consumer's
    current shape from one plan item to the next, so a consumer that reads
    two cut producers through a concatenation is sliced for both.

    `selection` has no default and only matters for items that do not list
    their kept filters. The ``'obc_greedy'`` selector is rejected, since it
    ranks filters by calibration Gram matrices and this path captures none.
    """
    from suture.algo.pruning import apply_plan_surgery

    if selection == "obc_greedy":
        raise ValueError("prune() cannot use selection='obc_greedy': that selector "
                         "ranks filters by calibration Gram matrices, and a cut "
                         "without repair captures none. Use compensate(), or a "
                         "selector that reads only the weights, such as 'l2' or 'wvr'.")
    where = _resolve_device(model, device)
    apply_plan_surgery(model, plan, device=str(where), selection=selection)
    return model.eval(), cost(model, input_size, where)


def compensate(
        model: nn.Module, plan: Sequence[dict], calib: Iterable, *,
        selection: str, l2: float = 1e-3, ridge_form: str, fit_bias: bool = True,
        measure_error: bool = False, varcorr: bool = False,
        device: str | torch.device | None = None, forward_fn: Callable | None = None,
        input_size=None,
) -> tuple[nn.Module, list[dict], dict]:
    """Cut `plan` out of the dense `model` and re-solve each consumer, in place.

    The cut happens inside, one layer at a time in forward-execution order, so
    every layer is calibrated on the network as the earlier layers left it.
    The work is `engine.compensation.compensate_plan_sequential`. Neither
    `selection` nor `ridge_form` has a default; the ridge forms are listed in
    `engine.compensation.RIDGE_FORMS`.

    ``varcorr=True`` is refused. Variance correction is its own repair arm,
    ``full_var`` of `engine.decomposition.repair_plan_sequential`, which needs
    statistics this path never collects; accepting the flag here would label
    one arm's result with another's name.
    """
    from suture.engine.compensation import compensate_plan_sequential

    if varcorr:
        raise NotImplementedError("Variance correction is a separate repair arm, not "
                                  "an option of compensate(): use engine.decomposition."
                                  "repair_plan_sequential(arm='full_var'), which "
                                  "collects the moments it needs.")
    where = _resolve_device(model, device)
    reports = compensate_plan_sequential(model, plan, calib, selection=selection,
                                         l2=l2, ridge_form=ridge_form, fit_bias=fit_bias,
                                         device=where, measure_error=measure_error,
                                         forward_fn=forward_fn)
    return model.eval(), reports, cost(model, input_size, where)
