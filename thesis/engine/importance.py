"""
===============================================================================
File:               importance.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Gradient statistics over a calibration set: running sums of
                    each tracked parameter's gradient and squared gradient.
                    Divided by the batch count they give E[g] and the diagonal
                    empirical Fisher E[g^2], from which the gradient-based
                    filter scores are computed. The forward and the loss come
                    from the caller, so nothing here is model-specific.
===============================================================================
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping

import torch
import torch.nn as nn

from suture.algo.scoring import get_l2_scores, get_wvr_scores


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


# ---------------------------------------------------------------------------
# Filter scores from those statistics
# ---------------------------------------------------------------------------
# Each statistic has the shape of the weight and is reduced to one value per output
# channel; larger is more important.
def _per_output(t: torch.Tensor) -> torch.Tensor:
    """Sum every axis of a [C_out, ...] tensor except the first."""
    return t.reshape(t.size(0), -1).sum(dim=1)


def _require_matching(weight: torch.Tensor, stat: torch.Tensor, caller: str) -> None:
    """Check that `weight` has an output axis and that `stat` has its shape."""
    if weight.dim() < 2:
        raise ValueError(f"{caller} expects a weight tensor with at least 2 dims, "
                         f"got shape {tuple(weight.shape)}")
    if stat.shape != weight.shape:
        raise ValueError(f"{caller}: the gradient statistic, shape {tuple(stat.shape)}, "
                         f"must match the weight, shape {tuple(weight.shape)}")


def get_taylor_scores(weight: torch.Tensor, mean_grad: torch.Tensor) -> torch.Tensor:
    """
    First-order Taylor importance of each filter (Molchanov et al., 2019).

    Zeroing filter i changes the loss by about -sum_{w in F_i} g w to first
    order; the square of that sum is the score:

        Taylor(F_i) = (sum_{w in F_i} E[g] w)^2

    Args:
        weight:    Conv2d or Linear weight.
        mean_grad: E[g] for that weight, same shape.

    Returns:
        A [C_out] tensor; larger is more important.
    """
    _require_matching(weight, mean_grad, "get_taylor_scores")
    return _per_output(mean_grad * weight) ** 2


def get_fisher_trace_scores(fisher_diag: torch.Tensor) -> torch.Tensor:
    """
    Trace of the diagonal empirical Fisher over each filter (Theis et al., 2018):

        FisherTrace(F_i) = sum_{w in F_i} E[g_w^2]

    It measures how much loss curvature sits on a filter, independently of the
    size of its weights.

    Args:
        fisher_diag: E[g^2] for the weight, shape [C_out, ...].

    Returns:
        A [C_out] tensor; larger is more important.
    """
    if fisher_diag.dim() < 2:
        raise ValueError(
            "get_fisher_trace_scores expects a [C_out, ...] tensor with at least "
            f"2 dims, got shape {tuple(fisher_diag.shape)}")
    return _per_output(fisher_diag)


def get_fisher_saliency_scores(weight: torch.Tensor, fisher_diag: torch.Tensor) -> torch.Tensor:
    """
    Optimal Brain Damage saliency (LeCun et al., 1990) summed over each filter,
    with the diagonal empirical Fisher standing in for the Hessian diagonal
    (as in Theis et al., 2018):

        OBD(F_i) = 1/2 sum_{w in F_i} E[g_w^2] w^2

    With an isotropic Fisher, c I, this reduces to c/2 times the squared filter
    norm, i.e. to magnitude ranking.

    Args:
        weight:      Conv2d or Linear weight.
        fisher_diag: E[g^2] for that weight, same shape.

    Returns:
        A [C_out] tensor; larger is more important.
    """
    _require_matching(weight, fisher_diag, "get_fisher_saliency_scores")
    return 0.5 * _per_output(fisher_diag * weight ** 2)


def get_snr_scores(weight: torch.Tensor, fisher_diag: torch.Tensor) -> torch.Tensor:
    """
    Signal-to-noise importance under a Laplace approximation, summed per filter.

    The Bayes-by-Backprop pruning rule ranks a weight by |mu| / sigma (Blundell
    et al., 2015). Taking sigma^2 = 1 / H_ww and H_ww ~ E[g_w^2] gives

        SNR(F_i) = sum_{w in F_i} |w| sqrt(E[g_w^2])

    which for a single weight equals sqrt(2 OBD).

    Args:
        weight:      Conv2d or Linear weight.
        fisher_diag: E[g^2] for that weight, same shape; negative entries are
                     clamped to zero.

    Returns:
        A [C_out] tensor; larger is more important.
    """
    _require_matching(weight, fisher_diag, "get_snr_scores")
    root_fisher = fisher_diag.clamp(min=0.0).sqrt()
    return _per_output(weight.abs() * root_fisher)


def compute_filter_importances(
    weight: torch.Tensor,
    mean_grad: torch.Tensor,
    fisher_diag: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Every per-filter score of one Conv2d at once.

    Keys: ``l2``, ``l2_energy`` (its square), ``wvr``, ``taylor``,
    ``fisher_trace``, ``fisher_saliency`` and ``snr``. Each value is a [C_out]
    tensor, larger meaning more important. The selection panel takes its
    gradient-based rankings from here.

    Args:
        weight:      Conv2d weight [C_out, C_in, K_h, K_w].
        mean_grad:   E[g] for that weight, same shape.
        fisher_diag: E[g^2] for that weight, same shape.

    Raises:
        ValueError: `weight` is not 4-D (WVR needs a Conv2d kernel).
    """
    if weight.dim() != 4:
        raise ValueError(
            "compute_filter_importances needs a 4-D Conv2d weight, since WVR "
            f"is defined on 4-D kernels only; got shape {tuple(weight.shape)}.")
    norms = get_l2_scores(weight)
    scores = {"l2": norms, "l2_energy": norms ** 2}
    scores["wvr"] = get_wvr_scores(weight)
    scores["taylor"] = get_taylor_scores(weight, mean_grad)
    scores["fisher_trace"] = get_fisher_trace_scores(fisher_diag)
    scores["fisher_saliency"] = get_fisher_saliency_scores(weight, fisher_diag)
    scores["snr"] = get_snr_scores(weight, fisher_diag)
    return scores
