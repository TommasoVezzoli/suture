"""
===============================================================================
File:               importance.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Gradient statistics over a calibration set: running sums of
                    each tracked parameter's gradient and squared gradient.
                    Divided by the batch count they give E[g] and the diagonal
                    empirical Fisher E[g^2], which the gradient-based filter
                    scores in `algo.scoring` consume. The forward and the loss
                    come from the caller, so nothing here is model-specific.
===============================================================================
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping

import torch
import torch.nn as nn


def _first_field_length(batch) -> int:
    """Default sample count: the length of the batch's first element."""
    return len(batch[0])


def _forward_backward(model: nn.Module, loss_fn, batch) -> torch.Tensor:
    """Compute the loss, clear stale gradients, backpropagate; return the loss."""
    loss = loss_fn(model, batch)
    model.zero_grad(set_to_none=True)
    loss.backward()
    return loss


def accumulate_gradient_statistics(
        model: nn.Module, data: Iterable,
        loss_fn: Callable[[nn.Module, object], torch.Tensor], *,
        params: Mapping[str, torch.Tensor] | None = None, max_samples: int | None = None,
        count_fn: Callable[[object], int] | None = None, progress_every: int | None = None,
) -> dict:
    """Backpropagate a loss batch by batch and sum g and g*g per parameter.

    ``loss_fn(model, batch)`` does everything model-specific (unpacking the
    batch, moving it to the device, the forward) and returns a scalar loss.
    The caller also chooses the module mode beforehand: in train mode a
    BatchNorm forward would update its running estimates, so callers that
    must leave them untouched run in eval mode. Gradients are cleared before
    every backward, so on return the model holds the last batch's gradients.

    The caller turns the sums into statistics::

        E[g]   = sum_g  / n_batches
        E[g^2] = sum_g2 / n_batches    (diagonal empirical Fisher)

    Each square is taken on a whole minibatch gradient, so this is the
    minibatch form of the empirical Fisher; it tends to the per-sample form as
    the batch shrinks. Being built on the observed labels, it matches the true
    Fisher or the Hessian only near a well-fitted optimum (Kunstner et al.,
    2019), and a curvature reading of it inherits that limit.

    Args:
        model:          the network, already in the mode the caller wants.
        data:           iterable of batches, for instance a DataLoader.
        loss_fn:        ``(model, batch) -> scalar tensor`` with a live graph.
        params:         ``name -> parameter`` to track; by default every
                        parameter of ``model`` that requires a gradient.
        max_samples:    stop after at least this many samples; ``None`` reads
                        ``data`` once to the end.
        count_fn:       ``batch -> int``; by default ``len(batch[0])``.
        progress_every: print a line every so many batches; ``None`` is quiet.

    Returns:
        ``{"sum_g", "sum_g2", "n_batches", "n_samples"}``, the two sums keyed by
        parameter name and kept on each parameter's device.

    Raises:
        ValueError: when there is nothing to track.
    """
    tracked = params
    if tracked is None:
        tracked = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not tracked:
        raise ValueError("No parameters to track: `params` is empty and the "
                         "model has no parameter that requires a gradient.")
    count = count_fn if count_fn else _first_field_length

    grad_sum = {name: torch.zeros_like(p) for name, p in tracked.items()}
    sq_sum = {name: torch.zeros_like(p) for name, p in tracked.items()}
    seen_batches, seen_samples = 0, 0

    for batch in data:
        loss = _forward_backward(model, loss_fn, batch)
        for name, p in tracked.items():
            if p.grad is None:
                continue
            grad = p.grad.detach()
            grad_sum[name] += grad
            sq_sum[name] += grad * grad
        seen_batches += 1
        seen_samples += int(count(batch))
        if progress_every and seen_batches % progress_every == 0:
            print(f"  batch {seen_batches}: {seen_samples} samples, "
                  f"loss {float(loss):.3f}", flush=True)
        if max_samples is not None and seen_samples >= max_samples:
            break

    return {"sum_g": grad_sum, "sum_g2": sq_sum,
            "n_batches": seen_batches, "n_samples": seen_samples}
