"""
===============================================================================
File:               compensation.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The closed-form repair. Removing a producer's filters takes
                    the matching input channels away from each consumer (a
                    Conv2d or a Linear). The surviving weights of that consumer
                    are then re-fitted by ridge least squares, so that on a
                    small calibration set its output stays as close as possible
                    to what the uncut layer produced:

                        min_{W, b}  sum || y - W x_S - b ||^2 + lambda n ||W||^2

                    with x_S the kept im2col patch (a Linear has the identity
                    patch and a (batch x tokens) sample axis). Centring the
                    moments absorbs the intercept, which leaves the normal
                    equations W (Xc Xc^T + lambda n I) = Yc Xc^T.

                    The moments and their solve are in `suture.engine.ranking`.
                    This module holds the hook-based capture, the optional
                    variance correction, the write-back into a new layer, the
                    execution-order sort of a plan and the sequential
                    full-repair entry point.
===============================================================================
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn

from suture.engine._wiring import channel_patch_rows, input_patches, new_consumer_like
from suture.engine._wiring import consumer_geometry as _consumer_geometry
from suture.engine.ranking import SELECTIONS, ConsumerGramAccumulator
from suture.utils.batches import run


#: Ridge form assumed for any stamp, plan or panel that does not record one.
LEGACY_RIDGE_FORM = "absolute"


# ---------------------------------------------------------------------------
# Capturing a consumer's inputs and outputs
# ---------------------------------------------------------------------------
def _sq_and_sum(t: torch.Tensor, dims) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of squares and plain sum over axes ``dims``, both in float64."""
    t64 = t.to(torch.float64)
    return (t64 * t64).sum(dim=dims), t64.sum(dim=dims)


def consumer_batch_rows(consumer: nn.Conv2d | nn.Linear, geom: dict, x: torch.Tensor,
                        y: torch.Tensor, row_idx: torch.Tensor, partial: bool):
    """Lay one consumer call out as the accumulator expects it.

    ``x`` and ``y`` are the consumer's input and output on one call. Returns
    ``(X, Y, whole)`` with ``X`` the selected input rows ``[d, M]``, ``Y`` the
    output ``[c_out, M]`` and ``whole`` the full input's per-row sums of squares
    and sums when ``partial`` (else ``None``).
    """
    kh, kw = geom["kh"], geom["kw"]
    if geom["kind"] == "linear":
        # Features are already the last axis; every leading axis is a sample.
        # A Linear fed through a flatten gives each channel a kh*kw block of
        # features, otherwise kh = kw = 1.
        feats = x.reshape(-1, geom["c_in"] * kh * kw)
        rows_x = feats.index_select(1, row_idx).t()
        rows_y = y.reshape(-1, geom["c_out"]).t()
        return rows_x, rows_y, (_sq_and_sum(feats, 0) if partial else None)
    cols = input_patches(consumer, x)
    picked = cols.index_select(1, row_idx)                   # [N, d, L]
    n_rows = picked.shape[1]
    n_samples = picked.shape[0] * picked.shape[2]
    rows_x = picked.permute(1, 0, 2).reshape(n_rows, n_samples)
    rows_y = y.permute(1, 0, 2, 3).reshape(geom["c_out"], -1)
    return rows_x, rows_y, (_sq_and_sum(cols, (0, 2)) if partial else None)


@torch.no_grad()
def accumulate_consumer_grams(model: nn.Module, consumer: nn.Conv2d | nn.Linear,
                              input_iter: Iterable, keep_in: Sequence[int], *,
                              device: str | torch.device | None = None,
                              max_batches: int | None = None,
                              forward_fn: Callable[[nn.Module, object], None] | None = None,
                              patch: tuple[int, int] | None = None,
                              ) -> ConsumerGramAccumulator:
    """Run the calibration set through ``model`` and collect one consumer's moments.

    A forward hook on ``consumer`` records its input and output each time it is
    called (a module used twice in one forward contributes both calls). The
    input is unfolded with the consumer's own kernel, stride, padding and
    dilation, reduced to the rows of the channels in ``keep_in``, and added to a
    `ConsumerGramAccumulator` together with the output.

    Selecting rows of the uncut input equals the input of the cut network only
    if every operation between producer and consumer is channel-wise;
    `algo.discovery.admit_prunable` refuses producers where it is not. If
    ``keep_in`` drops any row, the full input's per-row moments are recorded too,
    for the relative ridge.

    Args:
        model:       Network to run, in eval mode and on ``device``.
        consumer:    The ``Conv2d`` or ``Linear`` submodule of ``model`` to fit.
        input_iter:  Calibration items. Each is passed to ``model`` directly
                     unless ``forward_fn`` is given.
        keep_in:     Surviving input channels of ``consumer``.
        device:      Where to compute; the model's device when omitted.
        max_batches: Stop after this many items.
        forward_fn:  ``(model, item) -> None`` for items that are not plain
                     input tensors; it only needs to trigger the forward.
        patch:       ``(kh, kw)`` for a Linear behind a channel-major flatten,
                     where each channel in ``keep_in`` owns ``kh*kw`` features.

    Returns:
        The filled `ConsumerGramAccumulator`.

    Raises:
        RuntimeError: if a forward pass does not call ``consumer``.
    """
    params = next(model.parameters())
    dev = params.device if device is None else torch.device(device)
    geom = _consumer_geometry(consumer, patch)
    kh, kw = geom["kh"], geom["kw"]
    rows = channel_patch_rows(keep_in, kh, kw)
    index = torch.tensor(rows, dtype=torch.long, device=dev)
    partial = rows != list(range(geom["c_in"] * kh * kw))

    acc = ConsumerGramAccumulator(d_in=len(rows), c_out=geom["c_out"], device=dev)
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    handle = consumer.register_forward_hook(
        lambda _m, args, out: seen.append((args[0], out)))
    model.eval()
    try:
        for i, item in enumerate(input_iter):
            if max_batches is not None and i >= max_batches:
                break
            seen.clear()
            if forward_fn is None:
                run(model, item)
            else:
                forward_fn(model, item)
            if not seen:
                raise RuntimeError("the consumer was not called during the forward "
                                   "pass, so it cannot be calibrated")
            for x, y in seen:
                rows_x, rows_y, whole = consumer_batch_rows(consumer, geom, x, y, index, partial)
                acc.update(rows_x, rows_y, whole=whole)
    finally:
        handle.remove()
    return acc


# ---------------------------------------------------------------------------
# Optional variance correction
# ---------------------------------------------------------------------------
@torch.no_grad()
def variance_correct(W: torch.Tensor, accumulator: ConsumerGramAccumulator, *,
                     dense_sigma2: torch.Tensor | None = None,
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale each output row of solved weights so its variance matches the target.

    A least-squares fit under-estimates the spread of its target: the residual
    is orthogonal to the fit, so ``var(y_i) = var(yhat_i) + var(r_i)``. The part
    of ``y`` outside the span of the kept inputs is lost rather than damped. One
    layer loses little, but along a sequential plan the losses add up, and each
    layer's own objective cannot see this because it is scored against its own
    target.

    With ``Sigma`` the covariance of the kept inputs and ``W`` the solved weights::

        sigma_hat_i^2 = (W Sigma W^T)_ii,   s_i = sigma_i / sigma_hat_i
        W' = diag(s) W,                     b' = mean(y) - W' mean(x_S)

    Both mean and variance of every output channel then match the target, using
    only the accumulated moments. The result is no longer the least-squares
    optimum, so its effect has to be measured. A frozen BatchNorm after the
    layer is a fixed affine map and leaves a proportional shrinkage as it is.
    The statistics-matching idea is from Frantar and Alistarh's OBC
    (Appendix A.4), where it is applied to the whole network; here it is applied
    to one consumer's solved weights.

    Args:
        W:            Solved weights ``[c_out, d_S]`` over the kept patch rows, as
                      `ConsumerGramAccumulator.solve` returns them.
        accumulator:  The restricted accumulator ``W`` came from
                      (``d_in == W.shape[1]``).
        dense_sigma2: Target variance ``[c_out]``. ``None`` takes the variance
                      of this capture's output, the target of the sequential
                      protocol; a following BatchNorm's ``running_var`` would
                      target the dense network instead
                      (`docs/METHOD.md` §6).

    Returns:
        ``(W', b', s)`` in float64. Output channels with no fitted variance get
        ``s_i = 1`` and keep the plain solution.
    """
    if W.shape[1] != accumulator.d_in:
        raise ValueError(
            f"variance_correct: the weights have {W.shape[1]} columns and the "
            f"accumulator has d_in={accumulator.d_in}; it must be the restricted "
            "accumulator the weights were solved from")
    if W.shape[0] != accumulator.c_out:
        raise ValueError(
            f"variance_correct: the weights have {W.shape[0]} rows and the "
            f"accumulator has c_out={accumulator.c_out}")
    count = float(accumulator.count)
    if count <= 0:
        raise RuntimeError("variance_correct needs at least one accumulated batch")

    on = accumulator.device
    weight = W.to(torch.float64).to(on)
    x_mean = accumulator.x_sum / count
    y_mean, y_var = accumulator.output_moments()
    if dense_sigma2 is None:
        goal = y_var
    else:
        goal = dense_sigma2.to(torch.float64).to(on)
    if goal.shape != (accumulator.c_out,):
        raise ValueError(f"dense_sigma2 must have shape [c_out={accumulator.c_out}], "
                         f"not {tuple(goal.shape)}")

    fitted = accumulator.fitted_variance(weight).clamp(min=0.0)
    # Channels whose fitted variance is (numerically) zero are left unscaled.
    tiny = 1e-30 * max(float(fitted.max()), 1.0)
    ratio = (goal.clamp(min=0.0) / fitted.clamp(min=tiny)).sqrt()
    scale = torch.where(fitted > tiny, ratio, torch.ones_like(fitted))
    scaled = scale.unsqueeze(1) * weight
    return scaled, y_mean - scaled @ x_mean, scale


# ---------------------------------------------------------------------------
# Writing the solution into a layer
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_compensated_consumer(pruned_consumer: nn.Conv2d | nn.Linear,
                               accumulator: ConsumerGramAccumulator, *,
                               l2: float = 1e-3, ridge_form: str, fit_bias: bool = True,
                               varcorr: bool = False,
                               dense_sigma2: torch.Tensor | None = None,
                               ) -> nn.Conv2d | nn.Linear:
    """A fresh consumer layer holding the closed-form weights.

    Only the shape of ``pruned_consumer`` is used (input and output widths,
    kernel, stride, padding, dilation, groups, device and dtype); its weights
    are discarded. With ``fit_bias`` the new layer has a bias even if the old
    one did not, since the intercept stores the mean contribution of the removed
    channels. Without it the layer has no bias: the fit targets the full
    original output, bias included, so adding the old bias would count it twice.

    Args:
        pruned_consumer: The consumer already cut to its kept inputs (for
                         instance by ``slice_conv_input``).
        accumulator:     Moments over the kept rows
                         (`accumulate_consumer_grams`).
        l2, ridge_form, fit_bias: Passed to `ConsumerGramAccumulator.solve`.
        varcorr:         Apply `variance_correct` to the solution. Off by
                         default, as it moves away from the least-squares
                         optimum; needs ``fit_bias``.
        dense_sigma2:    Target variance for `variance_correct`; only valid
                         with ``varcorr``.

    Returns:
        A new ``nn.Conv2d`` or ``nn.Linear``, matching the kind of
        ``pruned_consumer``.

    Raises:
        ValueError: ``varcorr`` with ``fit_bias`` off, ``dense_sigma2`` with
            ``varcorr`` off, or a solution whose shape does not fit the layer.
    """
    W, b = accumulator.solve(l2=l2, ridge_form=ridge_form, fit_bias=fit_bias)
    if varcorr and not fit_bias:
        raise ValueError(
            "varcorr needs fit_bias=True: rescaling the weights shifts the output "
            "mean, and only a refitted intercept can absorb that shift")
    if varcorr:
        W, b, _ = variance_correct(W, accumulator, dense_sigma2=dense_sigma2)
    elif dense_sigma2 is not None:
        raise ValueError("dense_sigma2 is only used with varcorr=True; here it would be ignored")

    geom = _consumer_geometry(pruned_consumer)
    c_in, c_out, kh, kw = geom["c_in"], geom["c_out"], geom["kh"], geom["kw"]
    width = c_in * kh * kw
    if tuple(W.shape) != (c_out, width):
        raise ValueError(
            f"the solution has shape {tuple(W.shape)} but the cut consumer needs "
            f"[c_out={c_out}, c_in*kh*kw={width}]; capture and cut must use the "
            "same kept channels")

    layer = new_consumer_like(pruned_consumer, bias=bool(fit_bias))
    layer.weight.copy_(W.reshape(layer.weight.shape).to(layer.weight.dtype))
    if layer.bias is not None:
        layer.bias.copy_(b.to(layer.bias.dtype))
    return layer


@torch.no_grad()
def consumer_reconstruction_error(
    accumulator: ConsumerGramAccumulator,
    consumer: nn.Conv2d | nn.Linear,
    *,
    keep_in: Sequence[int] | None = None,
    patch: tuple[int, int] | None = None,
) -> float:
    """``||Y - W X - b|| / ||Y||`` of a consumer, computed from the stored moments.

    No forward pass is needed. Passing the uncut consumer gives the error of
    simply dropping the channels; passing the repaired one gives the error left
    after the solve. ``||Y||`` is the uncentred output norm.

    ``keep_in`` selects the matching weight columns when the consumer still has
    its original input width; for a layer that already matches the accumulator
    (such as one from `build_compensated_consumer`) it is not used. ``patch`` is
    the ``(kh, kw)`` per channel of a Linear fed through a flatten.
    """
    geom = _consumer_geometry(consumer, patch)
    kh, kw, c_out = geom["kh"], geom["kw"], geom["c_out"]
    flat = consumer.weight.detach().reshape(c_out, -1).to(torch.float64)
    if geom["c_in"] * kh * kw != accumulator.d_in:
        if keep_in is None:
            raise ValueError(
                "the consumer is wider than the accumulator; pass keep_in to pick "
                "the weight columns of the kept channels")
        flat = flat[:, channel_patch_rows(keep_in, kh, kw)]
    if consumer.bias is None:
        bias = torch.zeros(c_out, dtype=torch.float64, device=accumulator.device)
    else:
        bias = consumer.bias.detach().to(torch.float64)

    n = float(accumulator.count)
    energy = accumulator.y_sq.sum()
    # The squared residual written in the sums:
    # ||Y||^2 - 2<Y, WX> + ||WX||^2 - 2<b, sum y> + 2<b, W sum x> + n ||b||^2
    quad = torch.einsum("od,de,oe->", flat, accumulator.XtX, flat)
    cross = torch.einsum("od,od->", accumulator.YtX, flat)
    bias_x = (bias * (flat @ accumulator.x_sum)).sum()
    bias_y = (bias * accumulator.y_sum).sum()
    sq_res = (energy - 2.0 * cross + quad - 2.0 * bias_y + 2.0 * bias_x
              + n * (bias * bias).sum())
    return float((sq_res.clamp(min=0.0) / energy).sqrt())


# ---------------------------------------------------------------------------
# The error of a given set of survivors
# ---------------------------------------------------------------------------
@torch.no_grad()
def recon_error_for_support(accumulator: ConsumerGramAccumulator, k_per_channel: int,
                            kept_channels: Sequence[int], *, l2: float = 1e-3,
                            ridge_form: str, fit_bias: bool = True) -> float:
    """Relative error of the best ridge fit restricted to ``kept_channels``.

    The moments are cut down to the rows of the kept channels and the ridge
    problem is solved directly; the result is ``sqrt(SSE / sum ||y_c||^2)``. It
    is the reference the greedy selector's incremental updates are tested
    against.

    Args:
        accumulator:   Moments over all the producer's channels.
        k_per_channel: Rows per channel, ``kh * kw`` of the consumer.
        kept_channels: The producer channels to keep.
        l2, ridge_form, fit_bias: As in the repair's solve.
    """
    M, P, Syy, n = accumulator.centered_moments(centered=fit_bias)
    total = Syy.sum()
    rows = channel_patch_rows(sorted(int(c) for c in kept_channels), k_per_channel, 1)
    if len(rows) == 0:
        return float(torch.sqrt(torch.clamp(total, min=0.0) / total.clamp(min=1e-30)))
    sel = torch.tensor(rows, dtype=torch.long, device=M.device)
    M_s = M.index_select(0, sel).index_select(1, sel)
    P_s = P.index_select(1, sel)
    damp = accumulator.ridge(l2, ridge_form) * n
    fit = torch.linalg.solve(
        M_s + damp * torch.eye(len(rows), dtype=M_s.dtype, device=M_s.device), P_s.t()).t()
    sse = total - 2.0 * (P_s * fit).sum() + ((fit @ M_s) * fit).sum()
    return float(torch.sqrt(torch.clamp(sse, min=0.0) / total.clamp(min=1e-30)))


# ---------------------------------------------------------------------------
# Filter selection names
# ---------------------------------------------------------------------------

#: Older names accepted for a selection.
_SELECTION_ALIASES = {"greedy": "obc_greedy"}


def _resolve_selection(selection: str) -> str:
    """Map ``selection`` (or an alias of it) to a name in `SELECTIONS`."""
    name = _SELECTION_ALIASES.get(selection, selection)
    if name in SELECTIONS:
        return name
    raise ValueError(
        f"Unknown selection {selection!r}; expected one of {list(SELECTIONS)}. "
        "Other scores (taylor, fisher_*, snr, act_var, random) belong to the "
        "selection panel: compute them with `thesis.engine.selection` and pass each "
        "layer's `keep` explicitly.")


# ---------------------------------------------------------------------------
# A whole plan, repaired layer after layer
# ---------------------------------------------------------------------------
@torch.no_grad()
def in_execution_order(model: nn.Module, plan: Sequence[dict], input_iter: Iterable, *,
                       device: str | torch.device | None = None,
                       forward_fn: Callable[[nn.Module, object], None] | None = None,
                       ) -> list[dict]:
    """Sort ``plan`` by the order in which a forward pass first runs each producer.

    In the sequential protocol every layer is calibrated with all earlier
    planned layers already cut and repaired, so "earlier" has to mean earlier in
    the network. A plan's list order means nothing (sorted by name, ``layer.10``
    comes before ``layer.2``), and on a branching network only execution order
    fixes the order of parallel branches.

    Runs one forward on the first calibration item with the model as it is, so
    call it before any cut. The sort is stable; a producer the forward never
    calls raises ``RuntimeError``.
    """
    from suture.utils.modules import get_layer

    rank: dict[str, int] = {}

    def make_hook(name):
        def hook(_mod, _inp, _out):
            rank.setdefault(name, len(rank))
            # returning None leaves the output unchanged
        return hook

    names = dict.fromkeys(step["conv_name"] for step in plan)
    hooks = [get_layer(model, nm).register_forward_hook(make_hook(nm)) for nm in names]
    # A converted attention may project its query, key and value in one product,
    # which never calls the value layer; its `context` runs right after.
    for nm in names:
        parent, _, leaf = nm.rpartition(".")
        owner = get_layer(model, parent) if parent else model
        if leaf == "value" and getattr(owner, "VALUE_CHANNELS_SURVIVE", False):
            hooks.append(owner.context.register_forward_hook(make_hook(nm)))
    training = model.training
    model.eval()
    try:
        item = next(iter(input_iter))
        if forward_fn is None:
            run(model, item)
        else:
            forward_fn(model, item)
    finally:
        for hk in hooks:
            hk.remove()
        model.train(training)
    unreached = [step["conv_name"] for step in plan if step["conv_name"] not in rank]
    if unreached:
        raise RuntimeError(f"planned producer(s) {unreached} were not called by the "
                           "forward pass and cannot be placed in execution order")
    return sorted(plan, key=lambda step: rank[step["conv_name"]])


@torch.no_grad()
def compensate_plan_sequential(model: nn.Module, plan: Sequence[dict], input_iter: Iterable,
                               *, selection: str, l2: float = 1e-3, ridge_form: str,
                               fit_bias: bool = True, max_batches: int | None = None,
                               device: str | torch.device | None = None,
                               forward_fn: Callable[[nn.Module, object], None] | None = None,
                               measure_error: bool = False) -> list[dict]:
    """Cut and repair every layer of ``plan`` in turn, modifying ``model`` in place.

    This is the sequential protocol (`docs/METHOD.md` §6) with the
    full least-squares repair. Layers are taken in forward order; each one is
    calibrated on the model with all earlier layers already cut and repaired,
    and fitted to what its original weights would output on that input, so
    errors are corrected locally instead of accumulating. It is a thin wrapper
    over `decomposition.repair_plan_sequential` with ``arm='full'``.

    Survivors are an item's explicit ``keep`` (chosen once on the dense network
    by a selection panel) or, if absent, the top filters by `selection` at the
    item's ``keep_count`` or ``ratio``. ``'obc_greedy'`` needs calibration data
    to score filters, so with it every item to be cut must carry ``keep``.

    Args:
        model:        Network to compress; changed in place.
        plan:         Items with ``conv_name``, ``next_layer_names``, optionally
                      ``post_bn_name``, and one of ``keep`` / ``keep_count`` /
                      ``ratio``. Items with none of these, or ``ratio <= 0``,
                      are left alone.
        input_iter:   Calibration inputs that can be iterated more than once
                      (a list, say); read once per layer and consumer.
        selection:    One of `SELECTIONS`; required.
        l2, ridge_form, fit_bias: For every consumer's solve.
        max_batches, device, forward_fn: For the capture.
        measure_error: Add ``err_pruned`` (cut, not repaired) and ``err_comp``
                      (repaired) to every consumer's record, as relative
                      residuals against the uncentred output energy
                      (`consumer_reconstruction_error`).

    Returns:
        One report per cut layer, as `repair_plan_sequential` builds it:
        ``{'conv_name', 'ratio', 'n_keep', 'keep', 'consumers': {name:
        {'keep_abs', 'residual', ...}}}``.

    Raises:
        ValueError: an unknown ``selection``, or ``'obc_greedy'`` with an item
            to cut that has no ``keep``.
    """
    from thesis.engine.decomposition import repair_plan_sequential

    selection = _resolve_selection(selection)
    if selection == "obc_greedy":
        missing = []
        for step in plan:
            if step.get("keep") is not None:
                continue
            if step.get("keep_count") is not None or float(step.get("ratio", 0.0)) > 0.0:
                missing.append(step["conv_name"])
        if missing:
            raise ValueError(
                f"selection='obc_greedy' cannot score filters from the weights "
                f"alone, and {missing} have no explicit `keep`. Compute the "
                "keep-sets once on the dense network with the selection panel "
                "(`thesis.engine.selection.apply_panel`) and pass them as `keep`, or use "
                "a weight-only selection ('l2', 'wvr').")
    reports = repair_plan_sequential(
        model, plan, input_iter, arm="full", selection=selection, l2=l2,
        ridge_form=ridge_form, fit_bias=fit_bias, max_batches=max_batches,
        device=device, forward_fn=forward_fn, decompose=measure_error,
        progress=False)
    if not measure_error:
        return reports
    # relative uncentred residuals of the cut and the repaired consumer
    for rep in reports:
        for rec in rep["consumers"].values():
            dec = rec["decomposition"]
            if dec is None:
                continue
            rec["err_pruned"] = dec.scalars["rel_none_unc"]
            rec["err_comp"] = dec.scalars["rel_full_unc"]
    return reports
