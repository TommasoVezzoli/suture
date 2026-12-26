"""
===============================================================================
File:               decomposition.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The repair arms and the mean/correlation decomposition of
                    closed-form compensation (`docs/METHOD.md` §4–§6),
                    and `repair_plan_sequential`, the sequential engine every
                    driver repairs a plan through.

                    One unrestricted consumer Gram, captured with every input
                    channel kept, answers every keep-set by submatrix selection
                    and gives, with no further forward pass:

                      (a) no repair          J_uncomp = tr(W_P Σ_PP W_Pᵀ) + ‖W_P μ_P‖²
                      (b) mean-shift only    J_mean   = tr(W_P Σ_PP W_Pᵀ)
                      (c) the full solve     J*_D     = tr(W_P Σ_{P|S} W_Pᵀ)

                    and hence the two terms the gain splits into (CORP, Eq. 12):
                    the correlation term tr(W_P Σ_PS Σ†_SS Σ_SP W_Pᵀ) and the mean
                    term ‖W_P μ_P‖². BatchNorm running statistics are marginal,
                    so a compensator built from them buys the mean term and none
                    of the correlation term (`docs/METHOD.md` §5).

                    Every quantity is computed twice, by different routes: once
                    from the moment algebra above and once by expanding the
                    achieved residual ‖y − Ŵx_S − b̂‖² in the stored moments at
                    the parameters actually written into the model. The two agree
                    only if the whole moment path is right, so their gap is
                    reported (`ROUTE_GAP_GATE`) rather than assumed away.

                    Two conventions hold throughout, and getting either wrong
                    breaks the decomposition: Σ are centred covariances, never
                    uncentred Grams, and J is a per-sample expectation, never a
                    sum over the calibration positions. μ_P is the mean of the
                    post-activation consumer input from the calibration capture,
                    not a BatchNorm buffer (`docs/METHOD.md` §5.1).
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn

from suture.engine._wiring import (
    channel_patch_rows,
    consumer_geometry,
    input_patches,
    new_consumer_like,
    normalise_consumer_spec as _normalise_consumer_spec,
    producer_out_width,
)
from suture.engine.compensation import (
    RIDGE_FORMS,
    ConsumerGramAccumulator,
    accumulate_consumer_grams,
    build_compensated_consumer,
    in_execution_order,
)

#: The repair arms, weakest first. ``'full_var'`` is ``'full'`` plus the variance
#: correction of `compensation.variance_correct` applied to the solved weights,
#: as ``'mean_var'`` is ``'mean_shift'`` plus the same correction applied to the
#: unchanged survivors.
REPAIR_ARMS = ("none", "mean_shift", "mean_var", "full", "full_var")

#: Which second moment ``'full_var'`` and ``'mean_var'`` rescale towards.
#: ``'captured'`` is this capture's own target variance, consistent with the
#: sequential protocol, and the default. ``'bn'`` substitutes the following
#: BatchNorm's ``running_var``, the fully dense model's spread, which restores
#: gain rather than information; it is an ablation, and falls back to
#: ``'captured'`` on a consumer with no following BatchNorm.
VARCORR_SIGMA = ("captured", "bn")

#: Which activation the sequential protocol fits against. ``'propagated'`` is the
#: protocol of `docs/METHOD.md` §6: the target is the original weights
#: applied to the already-compressed input, so upstream damage is carried
#: forward. ``'dense'`` targets the fully dense network's activation at the same
#: point, correcting accumulated drift instead, at the price of one extra dense
#: forward pass per batch (§6.1).
SEQUENTIAL_TARGETS = ("propagated", "dense")

#: The largest two-route disagreement a decomposition may report before the
#: moment path is suspect: the moment algebra and the achieved residual must
#: agree to better than this, relative (`route_gap_rel` of `decompose_consumer`).
ROUTE_GAP_GATE = 1e-3


# ---------------------------------------------------------------------------
# Capture: the unrestricted Gram, once per consumer
# ---------------------------------------------------------------------------
@torch.no_grad()
def accumulate_unrestricted_grams(
    model: nn.Module,
    consumer: nn.Conv2d,
    input_iter: Iterable,
    **kwargs,
) -> ConsumerGramAccumulator:
    """Capture one consumer's Gram over all its input channels.

    `compensation.accumulate_consumer_grams` with ``keep_in = range(in_channels)``.
    The result does not depend on the keep-set, so every keep-count and every
    repair arm is a submatrix selection of this one capture. The cost is memory
    rather than time: the Gram is ``d = c_in·kh·kw`` wide instead of
    ``|S|·kh·kw``.
    """
    return accumulate_consumer_grams(
        model, consumer, input_iter,
        list(range(consumer_geometry(consumer)["c_in"])), **kwargs)


@torch.no_grad()
def accumulate_paired_grams(
    source_model: nn.Module,
    source_consumer: nn.Conv2d,
    target_model: nn.Module,
    target_consumer: nn.Conv2d,
    input_iter: Iterable,
    *,
    device: str | torch.device | None = None,
    max_batches: int | None = None,
    forward_fn: Callable[[nn.Module, object], None] | None = None,
) -> ConsumerGramAccumulator:
    """Capture ``X`` from one model and ``Y`` from another, paired batch by batch.

    The ordinary capture takes both sides of the regression from the same network,
    which is what makes the sequential protocol propagating: at each layer the
    target is the original weights applied to the already-degraded input
    (`docs/METHOD.md` §6). This is what the non-propagating variant
    needs (§6.1): with the partly compressed model as ``source_model`` and a
    pristine copy as ``target_model``, the accumulator holds ``X`` from the
    compressed activations against ``Y`` from the fully dense network at the same
    point, so the solve corrects accumulated drift instead of freezing it in.

    Both models see the same item and the k-th call of one consumer is paired
    with the k-th call of the other. Pruning never changes spatial extent, so the
    position counts agree by construction; it is still checked, because a
    mismatch would otherwise be a silently wrong regression. The capture breaks
    the identity ``y = W_S x_S + W_P x_P + b`` that `decompose_consumer` rests on,
    so the driver disables the decomposition under it; residuals against the
    captured target remain meaningful.

    Args:
        source_model:    supplies ``X`` (the partly compressed network), eval mode.
        source_consumer: a live Conv2d of `source_model`; its input is captured.
        target_model:    supplies ``Y`` (the dense reference), eval mode.
        target_consumer: a live Conv2d of `target_model`; its output is captured.
        input_iter:      re-iterable calibration items.
        device, max_batches, forward_fn: as `compensation.accumulate_consumer_grams`.

    Returns:
        A :class:`~suture.engine.compensation.ConsumerGramAccumulator` over all of
        ``source_consumer``'s input channels, whose cross-moment is ``Y_dense X_srcᵀ``.
    """
    dev = (torch.device(device) if device is not None
           else next(source_model.parameters()).device)
    model_dtype = next(source_model.parameters()).dtype
    # Conv2d only: the dense-target protocol is not implemented for a Linear
    # consumer, and a guessed fold would be a silent mis-capture.
    if not (isinstance(source_consumer, nn.Conv2d)
            and isinstance(target_consumer, nn.Conv2d)):
        raise TypeError(
            "accumulate_paired_grams is Conv2d-only; target='dense' is not "
            "implemented for an nn.Linear consumer.")
    kh, kw = source_consumer.kernel_size
    c_out = target_consumer.out_channels
    if c_out != source_consumer.out_channels:
        raise ValueError(
            f"source consumer has {source_consumer.out_channels} output channels and "
            f"target consumer {c_out}; a pruned producer changes a consumer's *input* "
            "axis, never its output axis, so these must agree."
        )

    acc = ConsumerGramAccumulator(
        d_in=source_consumer.in_channels * kh * kw, c_out=c_out, device=dev)
    # Every call, the k-th of the source consumer paired with the k-th of the target.
    calls: dict[str, list[torch.Tensor]] = {"x": [], "y": []}
    handles = [
        source_consumer.register_forward_hook(
            lambda _m, inp, _out: calls["x"].append(inp[0])),
        target_consumer.register_forward_hook(
            lambda _m, _inp, out: calls["y"].append(out)),
    ]

    source_model.eval()
    target_model.eval()
    try:
        for bi, item in enumerate(input_iter):
            if max_batches is not None and bi >= max_batches:
                break
            calls["x"].clear()
            calls["y"].clear()
            if forward_fn is not None:
                forward_fn(source_model, item)
                forward_fn(target_model, item)
            else:
                tensor = item.to(dev, model_dtype) if torch.is_tensor(item) else item
                source_model(tensor)
                target_model(tensor)
            if not calls["x"] or len(calls["x"]) != len(calls["y"]):
                raise RuntimeError(
                    f"the source consumer ran {len(calls['x'])} times and the target "
                    f"{len(calls['y'])}; the calls cannot be paired")
            for x, y in zip(calls["x"], calls["y"]):
                patches = input_patches(source_consumer, x)      # [B, d, L]
                d, M = patches.shape[1], patches.shape[0] * patches.shape[2]
                Yk = y.permute(1, 0, 2, 3).reshape(c_out, -1)
                if Yk.shape[1] != M:
                    raise RuntimeError(
                        f"paired capture position mismatch: source gives {M} positions, "
                        f"target {Yk.shape[1]}. The two models must differ only in channel "
                        "counts; a stride, padding or resolution difference breaks the "
                        "pairing."
                    )
                acc.update(patches.permute(1, 0, 2).reshape(d, M), Yk)
                del patches, Yk
    finally:
        for h in handles:
            h.remove()
    return acc


# ---------------------------------------------------------------------------
# Moment bookkeeping
# ---------------------------------------------------------------------------
@torch.no_grad()
def restrict_accumulator(accumulator: ConsumerGramAccumulator,
                         rows: Sequence[int]) -> ConsumerGramAccumulator:
    """A new accumulator holding only patch `rows` of `accumulator`.

    The accumulator a restricted capture (``keep_in = S``) would have produced:
    the captured patches are the same numbers and restricting only selects rows
    (`docs/METHOD.md` §3), so the full solve is read off the
    unrestricted capture without a second pass. The whole input's per-row moments
    travel with the rows, so the restricted solve takes the same relative ridge
    as the capture it came from.
    """
    idx = torch.tensor([int(r) for r in rows], dtype=torch.long,
                       device=accumulator.XtX.device)
    out = ConsumerGramAccumulator(d_in=len(idx), c_out=accumulator.c_out,
                                  device=accumulator.XtX.device)
    out.XtX = accumulator.XtX.index_select(0, idx).index_select(1, idx).clone()
    out.YtX = accumulator.YtX.index_select(1, idx).clone()
    out.x_sum = accumulator.x_sum.index_select(0, idx).clone()
    out.y_sum = accumulator.y_sum.clone()
    out.y_sq = accumulator.y_sq.clone()
    out.count = accumulator.count
    whole = accumulator.whole_sq is not None
    out.whole_sq = (accumulator.whole_sq if whole else accumulator.XtX.diagonal()).clone()
    out.whole_sum = (accumulator.whole_sum if whole else accumulator.x_sum).clone()
    return out


@torch.no_grad()
def _centred_blocks(accumulator: ConsumerGramAccumulator,
                    rows_s: torch.Tensor, rows_p: torch.Tensor):
    """Per-sample centred moment blocks ``(Σ_SS, Σ_PS, Σ_PP, μ_S, μ_P)``.

    Sliced straight out of the summed moments with the rank-one centring applied
    on the slices, so the full ``d×d`` matrix, which is large for a wide 3×3
    consumer, is never cloned.
    """
    n = float(accumulator.count)
    if n <= 0:
        raise RuntimeError("decomposition on an accumulator with no data.")
    XtX, x_sum = accumulator.XtX, accumulator.x_sum
    mu_s = x_sum.index_select(0, rows_s) / n
    mu_p = x_sum.index_select(0, rows_p) / n
    sig_ss = XtX.index_select(0, rows_s).index_select(1, rows_s) / n - torch.outer(mu_s, mu_s)
    sig_ps = XtX.index_select(0, rows_p).index_select(1, rows_s) / n - torch.outer(mu_p, mu_s)
    sig_pp = XtX.index_select(0, rows_p).index_select(1, rows_p) / n - torch.outer(mu_p, mu_p)
    return sig_ss, sig_ps, sig_pp, mu_s, mu_p


@torch.no_grad()
def residual_energy_per_channel(accumulator: ConsumerGramAccumulator,
                                W: torch.Tensor, b: torch.Tensor | None,
                                rows: Sequence[int] | torch.Tensor) -> torch.Tensor:
    """``E[(y_i − W_i·x_rows − b_i)²]`` per output channel, from stored moments only.

    The per-sample expansion of the objective at arbitrary parameters, not only
    at the minimiser, which is what makes every repair arm measurable on one
    capture and gives the moment algebra an independent second route. Divided by
    ``n``, so it is directly comparable with ``tr(W_P Σ W_Pᵀ)``-style expressions
    rather than off by the number of calibration positions.

    Args:
        accumulator: the capture ``y`` and ``x`` were recorded in.
        W:           ``[c_out, len(rows)]``, float64.
        b:           ``[c_out]`` or None (treated as zero).
        rows:        patch rows of `accumulator` that ``W`` is indexed against.

    Returns:
        ``[c_out]`` float64, clamped at 0 (the expansion can go a few ulps
        negative when a channel is reconstructed exactly).
    """
    idx = (rows if torch.is_tensor(rows)
           else torch.tensor([int(r) for r in rows], dtype=torch.long,
                             device=accumulator.XtX.device))
    n = float(accumulator.count)
    XtX_r = accumulator.XtX.index_select(0, idx).index_select(1, idx)
    YtX_r = accumulator.YtX.index_select(1, idx)
    x_r = accumulator.x_sum.index_select(0, idx)
    W = W.to(torch.float64)
    per = (accumulator.y_sq
           - 2.0 * (W * YtX_r).sum(dim=1)
           + ((W @ XtX_r) * W).sum(dim=1))
    if b is not None:
        b = b.to(torch.float64)
        per = per - 2.0 * b * accumulator.y_sum + 2.0 * b * (W @ x_r) + n * b * b
    return (per / n).clamp(min=0.0)


# ---------------------------------------------------------------------------
# Arm (b): mean-shift compensation as a writable layer
# ---------------------------------------------------------------------------
@torch.no_grad()
def mean_shift_bias(accumulator: ConsumerGramAccumulator,
                    orig_consumer: nn.Conv2d,
                    keep_in: Sequence[int],
                    *,
                    patch: tuple[int, int] | None = None) -> torch.Tensor:
    """``b + W_P μ_P``, the optimal bias when the survivors are left untouched.

    `docs/METHOD.md` §4. ``μ_P`` is the calibration mean of the
    removed patch rows, i.e. of the post-activation consumer input; it is not read
    from a BatchNorm buffer, which stores a moment of a different signal (§5.1).

    Pass `patch` on a conv -> flatten -> Linear edge. Without it the folded
    Linear reads as one-feature channels, `keep_in` is mapped onto the wrong rows,
    and μ_P is averaged over surviving rows as if they had been removed. Nothing
    raises in that case: the bias has the right shape whatever rows it summed.
    """
    geom = consumer_geometry(orig_consumer, patch)
    kh, kw = geom["kh"], geom["kw"]
    c_out = geom["c_out"]
    W_full = orig_consumer.weight.detach().reshape(c_out, -1).to(torch.float64)
    if W_full.shape[1] != accumulator.d_in:
        raise ValueError(
            f"consumer patch dim {W_full.shape[1]} != accumulator d_in "
            f"{accumulator.d_in}; mean_shift_bias needs the UNRESTRICTED Gram of "
            "this very consumer (capture with keep_in = all input channels)."
        )
    rows_s = set(channel_patch_rows(keep_in, kh, kw))
    rows_p = [r for r in range(W_full.shape[1]) if r not in rows_s]
    idx_p = torch.tensor(rows_p, dtype=torch.long, device=W_full.device)
    mu_p = (accumulator.x_sum.index_select(0, idx_p) / float(accumulator.count)).to(W_full.device)
    b0 = (orig_consumer.bias.detach().to(torch.float64) if orig_consumer.bias is not None
          else torch.zeros(c_out, dtype=torch.float64, device=W_full.device))
    return b0 + W_full.index_select(1, idx_p) @ mu_p


@torch.no_grad()
def mean_var_parameters(accumulator: ConsumerGramAccumulator,
                       orig_consumer: nn.Conv2d,
                       keep_in: Sequence[int],
                       *,
                       dense_sigma2: torch.Tensor | None = None,
                       patch: tuple[int, int] | None = None,
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean-shift plus variance correction: ``(W̃, b̃, s)``.

    ``W̃ = diag(s)·W_S``, ``b̃ = ȳ − W̃ x̄_S``, with ``s_i = σ_i/σ*_i`` where
    ``σ*_i² = Var((W_S x_S)_i) = (W_S Σ_SS W_Sᵀ)_ii``. The repaired output then
    matches the target in both marginal moments: the bias re-anchoring makes the
    mean exact and the scaling makes the variance exact.

    This is the variance correction of `compensation.variance_correct` applied to
    the unchanged survivors rather than to the solved weights, which is what makes
    it the marginal-moment arm: no cross-channel information is used beyond what
    ``W_S`` already carries. At ``s = 1`` it reduces exactly to
    `build_mean_shift_consumer`, since ``ȳ − W_S x̄_S = b + W_P μ_P``.

    Unlike mean-shift, this minimises nothing: ``W_S`` with a refitted bias
    already minimises the objective over ``{W = W_S, any b}``, so the scaling
    leaves that set and ``J`` may move either way. The arm tests a mechanism,
    whether restoring the second moment cures the flat output mean-shift alone
    produces, not a lower layer-local objective. (The scale that would minimise
    the objective within the scaling family is the per-row regression coefficient
    of ``y_i`` on ``(W_S x_S)_i``, a different arm.)

    Args:
        accumulator:  the unrestricted Gram of `orig_consumer`.
        orig_consumer: the un-sliced consumer (supplies ``W_S``).
        keep_in:      surviving input channels.
        dense_sigma2: optional ``[c_out]`` target variance. ``None`` uses the
                      variance measured on this capture, the sequential protocol's
                      own target. A following BatchNorm's ``running_var`` instead
                      targets the fully dense model's spread, which partly undoes
                      accumulated upstream drift; that is a different experiment.
        patch:        the ``(kh, kw)`` of a Linear reached through a flatten.

    Returns:
        ``(W̃, b̃, s)`` in float64; ``s_i = 1`` on any output channel with no
        surviving variance to scale.
    """
    geom = consumer_geometry(orig_consumer, patch)
    kh, kw = geom["kh"], geom["kw"]
    c_out = geom["c_out"]
    dev = accumulator.XtX.device
    n = float(accumulator.count)
    W_full = orig_consumer.weight.detach().reshape(c_out, -1).to(torch.float64).to(dev)
    if W_full.shape[1] != accumulator.d_in:
        raise ValueError(
            f"consumer patch dim {W_full.shape[1]} != accumulator d_in "
            f"{accumulator.d_in}; mean_var_parameters needs the UNRESTRICTED Gram."
        )
    rows_s = channel_patch_rows(sorted(int(c) for c in keep_in), kh, kw)
    idx_s = torch.tensor(rows_s, dtype=torch.long, device=dev)
    x_bar_s = accumulator.x_sum.index_select(0, idx_s) / n
    sig_ss = (accumulator.XtX.index_select(0, idx_s).index_select(1, idx_s) / n
              - torch.outer(x_bar_s, x_bar_s))
    W_s = W_full.index_select(1, idx_s)
    y_bar, var_y = accumulator.output_moments()
    target2 = var_y if dense_sigma2 is None else dense_sigma2.to(torch.float64).to(dev)
    star2 = ((W_s @ sig_ss) * W_s).sum(dim=1).clamp(min=0.0)
    # A dead output channel (no surviving variance) has nothing to rescale; leaving
    # s = 1 there keeps the arm equal to mean-shift on it rather than dividing by ~0.
    floor = 1e-30 * max(float(star2.max()), 1.0)
    s = torch.where(star2 > floor, (target2 / star2.clamp(min=floor)).sqrt(),
                    torch.ones_like(star2))
    W_t = s.unsqueeze(1) * W_s
    return W_t, y_bar - W_t @ x_bar_s, s


@torch.no_grad()
def build_mean_var_consumer(pruned_consumer: nn.Conv2d,
                            accumulator: ConsumerGramAccumulator,
                            *,
                            orig_consumer: nn.Conv2d,
                            keep_in: Sequence[int],
                            dense_sigma2: torch.Tensor | None = None,
                            patch: tuple[int, int] | None = None) -> nn.Conv2d:
    """The `mean_var` arm as a layer: the parameters of `mean_var_parameters`."""
    W_t, b_t, _ = mean_var_parameters(accumulator, orig_consumer, keep_in,
                                      dense_sigma2=dense_sigma2, patch=patch)
    geom = consumer_geometry(pruned_consumer)
    expected = (geom["c_out"], geom["c_in"] * geom["kh"] * geom["kw"])
    if tuple(W_t.shape) != expected:
        raise ValueError(
            f"scaled weight shape {tuple(W_t.shape)} does not match the pruned "
            f"consumer geometry {expected}; keep_in must match the pruned consumer."
        )
    out = new_consumer_like(pruned_consumer, bias=True)
    dtype = out.weight.dtype
    out.weight.copy_(W_t.reshape(out.weight.shape).to(dtype))
    out.bias.copy_(b_t.to(dtype))
    return out


@torch.no_grad()
def build_mean_shift_consumer(pruned_consumer: nn.Conv2d,
                              accumulator: ConsumerGramAccumulator,
                              *,
                              orig_consumer: nn.Conv2d,
                              keep_in: Sequence[int],
                              patch: tuple[int, int] | None = None) -> nn.Conv2d:
    """The `mean_shift` arm as a layer: survivor weights unchanged, bias ``b + W_P μ_P``.

    The counterpart of `compensation.build_compensated_consumer` for the repair a
    purely marginal-statistics compensator can reach
    (`docs/METHOD.md` §5). `pruned_consumer` supplies the geometry and
    the already-sliced weights; only the bias is written, and the returned layer
    always carries one, since the original consumer is typically ``bias=False``
    followed by a frozen BatchNorm that propagates the correction unchanged.
    """
    b = mean_shift_bias(accumulator, orig_consumer, keep_in, patch=patch)
    out = new_consumer_like(pruned_consumer, bias=True)
    dtype = out.weight.dtype
    out.weight.copy_(pruned_consumer.weight.detach())
    out.bias.copy_(b.to(dtype))
    return out


# ---------------------------------------------------------------------------
# The decomposition itself
# ---------------------------------------------------------------------------
@dataclass
class ConsumerDecomposition:
    """The decomposition of one (consumer, keep-set) pair. Every J is per-sample."""
    scalars: dict = field(default_factory=dict)
    vectors: dict = field(default_factory=dict)

    def as_row(self, **extra) -> dict:
        """Flat CSV row: the scalars, plus whatever the caller wants stamped on."""
        row = dict(self.scalars)
        row.update(extra)
        return row

    def __getitem__(self, key):
        return self.scalars[key] if key in self.scalars else self.vectors[key]


@torch.no_grad()
def decompose_consumer(
    accumulator: ConsumerGramAccumulator,
    orig_consumer: nn.Conv2d,
    keep_in: Sequence[int],
    *,
    l2: float = 1e-3,
    ridge_form: str,
    out_scale: torch.Tensor | None = None,
    dense_sigma2: torch.Tensor | None = None,
    exact_pinv: bool = True,
    pinv_rcond: float = 1e-12,
    patch: tuple[int, int] | None = None,
) -> ConsumerDecomposition:
    """The repair arms, the gain's two terms and the σ-shrinkage, from one capture.

    Args:
        accumulator: the unrestricted Gram of `orig_consumer`
                     (:func:`accumulate_unrestricted_grams`). A restricted capture
                     cannot answer this: it has thrown the pruned rows away, and
                     ``Σ_PP``/``Σ_PS``/``μ_P`` are precisely what the decomposition
                     is about.
        orig_consumer: the consumer as captured, before any slicing, so its
                     weight still supplies both ``W_S`` and ``W_P``.
        keep_in:     surviving input channels (positions into that same input axis).
        l2, ridge_form: ridge, as the repair solves it (`RIDGE_FORMS`); the
                     ``λ`` it resolves to is recorded as ``ridge_lambda``. Reported
                     beside the ``λ=0`` algebra rather than instead of it, because
                     the decomposition's identities are exact only at ``λ=0`` and
                     pick up an ``O(λ)`` correction otherwise.
        out_scale:   optional ``[c_out]`` ``α = γ/√(v+ε)`` of the consumer's
                     following normalisation layer
                     (`utils.bn_stats.normalisation_scale`). Adds the α-weighted
                     residual beside the unweighted one: the same fit, a different
                     and arguably more task-relevant number
                     (`docs/METHOD.md` §8).
        dense_sigma2: optional ``[c_out]`` following-BatchNorm ``running_var``;
                     adds the ``sigma_bn_over_sigma_*`` diagnostic.
        exact_pinv:  also solve at ``λ=0`` via a pseudo-inverse, which makes the
                     ``λ=0`` identities checkable and prices the ridge.
        pinv_rcond:  cutoff for that pseudo-inverse.
        patch:       the ``(kh, kw)`` of a Linear reached through a flatten.

    Returns:
        :class:`ConsumerDecomposition`. Key scalars:

        ``J_uncomp``/``J_mean``/``J_star``   the three arms, moment-algebra route;
        ``mean_term``/``corr_term``          the gain's two terms (CORP Eq. 12);
        ``mean_share``                       the mean term's share of the gain;
        ``J_*_direct``                       the same arms via the achieved residual;
        ``route_gap_rel``                    the two-route disagreement, as the smaller
                                             of its two normalisations
                                             (``route_gap_vs_J``, ``route_gap_vs_energy``,
                                             both reported): a bug detector, not a
                                             result (see `ROUTE_GAP_GATE`);
        ``ridge_cost``                       ``J_star_direct − J_star_direct_exact``;
        ``var_identity_lhs``/``_rhs``/``_rel_gap``  Σ(σ²−σ*²) vs tr(W_P Σ_{P|S} W_Pᵀ);
        ``shrink_ratio_{min,median,mean,max}``      per-channel ``σ*_i/σ_i``;
        ``var_corr_cost``                    Σ(σ_i−σ*_i)², the price of correcting it;
        ``rel_{none,mean,mean_var,full}``    relative residuals (centred denominator),
                                             with ``_unc`` (uncentred) and ``_w``
                                             (α-weighted) variants.

        Vectors: ``sigma``, ``sigma_star``, ``shrink_ratio``, and the per-channel
        residual energies ``resid_{none,mean,full}``.
    """
    geom = consumer_geometry(orig_consumer, patch)
    kh, kw = geom["kh"], geom["kw"]
    c_out = geom["c_out"]
    dev = accumulator.XtX.device
    n = float(accumulator.count)

    W_full = orig_consumer.weight.detach().reshape(c_out, -1).to(torch.float64).to(dev)
    d_in = W_full.shape[1]
    if d_in != accumulator.d_in:
        raise ValueError(
            f"consumer patch dim {d_in} != accumulator d_in {accumulator.d_in}. "
            "decompose_consumer needs the UNRESTRICTED Gram of the un-sliced "
            "consumer; a restricted capture has already discarded the pruned rows."
        )
    keep_in = sorted(int(c) for c in keep_in)
    rows_s_list = channel_patch_rows(keep_in, kh, kw)
    s_set = set(rows_s_list)
    rows_p_list = [r for r in range(d_in) if r not in s_set]
    if not rows_p_list:
        raise ValueError("keep_in retains every input channel: nothing is pruned, "
                         "so there is no decomposition to compute.")
    rows_s = torch.tensor(rows_s_list, dtype=torch.long, device=dev)
    rows_p = torch.tensor(rows_p_list, dtype=torch.long, device=dev)

    W_s = W_full.index_select(1, rows_s)
    W_p = W_full.index_select(1, rows_p)
    b0 = (orig_consumer.bias.detach().to(torch.float64).to(dev)
          if orig_consumer.bias is not None
          else torch.zeros(c_out, dtype=torch.float64, device=dev))

    # --- moments -----------------------------------------------------------
    sig_ss, sig_ps, sig_pp, mu_s, mu_p = _centred_blocks(accumulator, rows_s, rows_p)
    y_bar, sigma2 = accumulator.output_moments()
    energy_centred = float(sigma2.sum())
    energy_uncentred = float(accumulator.y_sq.sum() / n)

    # --- the three arms, moment-algebra route ------------------------------
    WpSppWp = float(((W_p @ sig_pp) * W_p).sum())
    mean_term = float((W_p @ mu_p).pow(2).sum())
    J_mean = WpSppWp
    J_uncomp = WpSppWp + mean_term

    Wp_Sps = W_p @ sig_ps                       # [c_out, d_S]

    def _corr_term(inv_ss: torch.Tensor) -> float:
        # tr(W_P Σ_PS Σ†_SS Σ_SP W_Pᵀ) = tr(A Σ†_SS Aᵀ) with A = W_P Σ_PS: a PSD
        # quadratic form, hence ≥ 0, which is what Corollary 1 asserts of it.
        return float(((Wp_Sps @ inv_ss) * Wp_Sps).sum())

    lam = accumulator.ridge(l2, ridge_form)
    ridge = lam * torch.eye(sig_ss.shape[0], dtype=sig_ss.dtype, device=dev)
    inv_ridge = torch.linalg.inv(sig_ss + ridge)
    corr_term_ridge = _corr_term(inv_ridge)

    if exact_pinv:
        inv_exact = torch.linalg.pinv(sig_ss, rcond=pinv_rcond, hermitian=True)
        corr_term = _corr_term(inv_exact)
    else:
        inv_exact, corr_term = inv_ridge, corr_term_ridge
    J_star = max(J_mean - corr_term, 0.0)

    # --- the same arms, achieved-residual route ----------------------------
    # The full arm is solved through `restrict_accumulator`, so the parameters
    # measured here are exactly those `build_compensated_consumer` writes.
    acc_s = restrict_accumulator(accumulator, rows_s_list)
    W_star, b_star = acc_s.solve(l2=l2, ridge_form=ridge_form, fit_bias=True)
    resid_none = residual_energy_per_channel(accumulator, W_s, b0, rows_s)
    b_ms = b0 + W_p @ mu_p
    resid_mean = residual_energy_per_channel(accumulator, W_s, b_ms, rows_s)
    resid_full = residual_energy_per_channel(accumulator, W_star, b_star, rows_s)
    J_uncomp_direct = float(resid_none.sum())
    J_mean_direct = float(resid_mean.sum())
    J_star_direct = float(resid_full.sum())

    # The mean_var arm: mean-shift with the marginal variance restored as well.
    W_mv, b_mv, scale_s = mean_var_parameters(accumulator, orig_consumer, keep_in,
                                              patch=patch)
    resid_mean_var = residual_energy_per_channel(accumulator, W_mv, b_mv, rows_s)
    J_mean_var_direct = float(resid_mean_var.sum())

    if exact_pinv:
        # λ→0 solve, for the identities that hold only there: W*(0) = Σ_yS Σ†_SS.
        sig_ys = (accumulator.YtX.index_select(1, rows_s) / n
                  - torch.outer(y_bar, mu_s))
        W_star0 = sig_ys @ inv_exact
        b_star0 = y_bar - W_star0 @ mu_s
        resid_full0 = residual_energy_per_channel(accumulator, W_star0, b_star0, rows_s)
        J_star_direct_exact = float(resid_full0.sum())
        sigma_star2 = ((W_star0 @ sig_ss) * W_star0).sum(dim=1).clamp(min=0.0)
        del sig_ys
    else:
        W_star0, b_star0 = W_star, b_star
        resid_full0 = resid_full
        J_star_direct_exact = J_star_direct
        sigma_star2 = ((W_star @ sig_ss) * W_star).sum(dim=1).clamp(min=0.0)

    # --- σ-shrinkage, and what correcting it would cost --------------------
    sigma = sigma2.sqrt()
    sigma_star = sigma_star2.sqrt()
    # A dead output channel (σ_i = 0) has no shrinkage to report; including it as a
    # ratio of 1.0 would flatter the aggregate, so it is counted and excluded.
    live = sigma > 0
    ratio = torch.ones_like(sigma)
    ratio[live] = (sigma_star[live] / sigma[live]).clamp(max=1.0)
    ratio_live = ratio[live] if bool(live.any()) else ratio
    var_identity_lhs = float((sigma2 - sigma_star2).sum())
    var_corr_cost = float((sigma - sigma_star).pow(2).sum())

    denom = max(energy_centred, 1e-300)
    # Two normalisations of the same discrepancy, and neither alone is a valid
    # gate. Against the output energy, a high-mean layer is inflated by
    # energy_uncentred/energy_centred; against the arm's own J, a well
    # reconstructed layer is inflated as J → 0. The error floor is the float32
    # conv round-off in the captured Y, whose size is set by the energy, and a
    # genuine algebra fault is large on both scales, so the gate is the smaller.
    _pairs = ((J_uncomp, J_uncomp_direct), (J_mean, J_mean_direct),
              (J_star, J_star_direct_exact))
    # The J-relative form is undefined when all three objectives sit at the float
    # floor relative to the energy (a perfectly reconstructed consumer); the energy
    # form is always defined, so it is the answer there and nan is recorded for
    # the other rather than a number that would read as a measurement.
    _j_pairs = [(t, d) for t, d in _pairs if t > 1e-12 * denom]
    route_gap_vs_J = (max((abs(d - t) / t) for t, d in _j_pairs) if _j_pairs
                      else float("nan"))
    route_gap_vs_energy = max(abs(d - t) for t, d in _pairs) / denom
    route_gap_rel = (min(route_gap_vs_J, route_gap_vs_energy) if _j_pairs
                     else route_gap_vs_energy)

    def _rel(J: float, uncentred: bool = False) -> float:
        d = energy_uncentred if uncentred else energy_centred
        return float((max(J, 0.0) / max(d, 1e-300)) ** 0.5)

    # A cost as a fraction of the post-repair distortion is the meaningful form,
    # but a near-perfectly reconstructed consumer drives that denominator to ~0.
    # Report nan there rather than a huge ratio that reads as a finding.
    def _over_Jstar(x: float) -> float:
        floor = 1e-12 * denom
        return x / J_star_direct_exact if J_star_direct_exact > floor else float("nan")

    scalars = {
        "consumer_c_out": int(c_out), "consumer_k": int(kh * kw),
        "d_in": int(d_in), "d_S": int(len(rows_s_list)), "d_P": int(len(rows_p_list)),
        "n_keep_in": len(keep_in), "n_pruned_in": int(d_in // (kh * kw)) - len(keep_in),
        "n_positions": int(accumulator.count), "l2": float(l2), "ridge_lambda": lam,
        "energy_centred": energy_centred, "energy_uncentred": energy_uncentred,
        # the arms (moment algebra, λ=0)
        "J_uncomp": J_uncomp, "J_mean": J_mean, "J_star": J_star,
        # the gain's two terms (CORP Eq. 12)
        "mean_term": mean_term, "corr_term": corr_term,
        "gain_total": mean_term + corr_term,
        "mean_share": (mean_term / (mean_term + corr_term)
                       if (mean_term + corr_term) > 0 else float("nan")),
        "corr_term_ridge": corr_term_ridge,
        # the arms (achieved residual)
        "J_uncomp_direct": J_uncomp_direct, "J_mean_direct": J_mean_direct,
        "J_star_direct": J_star_direct, "J_star_direct_exact": J_star_direct_exact,
        "route_gap_rel": route_gap_rel,
        "route_gap_vs_J": route_gap_vs_J,
        "route_gap_vs_energy": route_gap_vs_energy,
        "ridge_cost": J_star_direct - J_star_direct_exact,
        "ridge_cost_rel": _over_Jstar(J_star_direct - J_star_direct_exact),
        # the same J*, read off the output variances
        "var_identity_lhs": var_identity_lhs, "var_identity_rhs": J_star,
        "var_identity_rel_gap": abs(var_identity_lhs - J_star) / denom,
        # σ-shrinkage (over the live output channels only)
        "n_dead_out": int((~live).sum()),
        "shrink_ratio_min": float(ratio_live.min()),
        "shrink_ratio_median": float(ratio_live.median()),
        "shrink_ratio_mean": float(ratio_live.mean()),
        "shrink_ratio_max": float(ratio_live.max()),
        "eta_mean": float(1.0 - ratio_live.mean()),
        "var_corr_cost": var_corr_cost,
        "var_corr_cost_rel": _over_Jstar(var_corr_cost),
        # relative residuals
        "rel_none": _rel(J_uncomp_direct), "rel_mean": _rel(J_mean_direct),
        "rel_mean_var": _rel(J_mean_var_direct), "rel_full": _rel(J_star_direct),
        "rel_none_unc": _rel(J_uncomp_direct, True), "rel_mean_unc": _rel(J_mean_direct, True),
        "rel_mean_var_unc": _rel(J_mean_var_direct, True),
        "rel_full_unc": _rel(J_star_direct, True),
        # The mean_var arm. Its J is not bounded by J_mean: W_S with a refitted
        # bias already minimises over {W = W_S, any b}, so the scaling leaves that
        # set and may cost objective while buying spread.
        "J_mean_var_direct": J_mean_var_direct,
        "mean_var_scale_min": float(scale_s.min()),
        "mean_var_scale_median": float(scale_s.median()),
        "mean_var_scale_max": float(scale_s.max()),
        "weighted": False,
    }

    if dense_sigma2 is not None:
        # Whether the following BatchNorm's `running_var` is a usable stand-in for
        # σ_i², as `varcorr_sigma='bn'` assumes: it is the variance of this
        # consumer's output on the dense model, so it should track the measured σ_i.
        bn_sigma = dense_sigma2.to(torch.float64).to(dev).clamp(min=0.0).sqrt()
        live_r = (bn_sigma[live] / sigma[live]) if bool(live.any()) else bn_sigma
        scalars.update({
            "sigma_bn_over_sigma_min": float(live_r.min()),
            "sigma_bn_over_sigma_median": float(live_r.median()),
            "sigma_bn_over_sigma_max": float(live_r.max()),
        })

    if out_scale is not None:
        a2 = out_scale.to(torch.float64).to(dev).pow(2)
        if a2.shape != (c_out,):
            raise ValueError(f"out_scale must be [c_out={c_out}], got {tuple(a2.shape)}.")
        w_energy = float((a2 * sigma2).sum())
        w_energy_unc = float((a2 * accumulator.y_sq / n).sum())

        def _relw(res: torch.Tensor, uncentred: bool = False) -> float:
            d = w_energy_unc if uncentred else w_energy
            return float((float((a2 * res).sum()) / max(d, 1e-300)) ** 0.5)

        scalars.update({
            "weighted": True,
            "rel_none_w": _relw(resid_none), "rel_mean_w": _relw(resid_mean),
            "rel_mean_var_w": _relw(resid_mean_var), "rel_full_w": _relw(resid_full),
            "rel_none_w_unc": _relw(resid_none, True),
            "rel_mean_w_unc": _relw(resid_mean, True),
            "rel_full_w_unc": _relw(resid_full, True),
            "alpha_min": float(out_scale.min()), "alpha_max": float(out_scale.max()),
            # A weighted-to-unweighted ratio far from 1 means the residual the task
            # feels is not the unweighted residual.
            "rel_full_w_over_unw": (_relw(resid_full) / scalars["rel_full"]
                                    if scalars["rel_full"] > 0 else float("nan")),
        })

    vectors = {
        "sigma": sigma.cpu(), "sigma_star": sigma_star.cpu(), "shrink_ratio": ratio.cpu(),
        "resid_none": resid_none.cpu(), "resid_mean": resid_mean.cpu(),
        "resid_mean_var": resid_mean_var.cpu(), "resid_full": resid_full.cpu(),
        "mean_var_scale": scale_s.cpu(),
    }
    del sig_ss, sig_ps, sig_pp, inv_ridge
    if exact_pinv:
        del inv_exact
    return ConsumerDecomposition(scalars=scalars, vectors=vectors)


# ---------------------------------------------------------------------------
# Plan-level driver: one capture, one arm written back, reports for all three
# ---------------------------------------------------------------------------
@torch.no_grad()
def repair_plan_sequential(
    model: nn.Module,
    plan: Sequence[dict],
    input_iter: Iterable,
    *,
    arm: str = "full",
    target: str = "propagated",
    selection: str,
    l2: float = 1e-3,
    ridge_form: str,
    fit_bias: bool = True,
    varcorr_sigma: str = "captured",
    max_batches: int | None = None,
    device: str | torch.device | None = None,
    forward_fn: Callable[[nn.Module, object], None] | None = None,
    decompose: bool = True,
    post_bn_fn: Callable[[nn.Module, str], nn.Module | None] | None = None,
    exact_pinv: bool = True,
    progress: bool = True,
    timings: dict | None = None,
) -> list[dict]:
    """Prune a plan and repair it under one of the repair arms, in place.

    The sequential protocol of `docs/METHOD.md` §6: layer by layer, in
    the order the forward pass executes them (`compensation.in_execution_order`,
    never the list's), each calibrated on the model with every earlier plan layer
    already cut and repaired, against what the original layer would produce from
    that already-compressed input. This is the one sequential engine: the
    registry's cell runner, the drivers and `compensation.compensate_plan_sequential`
    all repair through it.

    Each consumer's capture is unrestricted, so the same moments serve the repair
    and the decomposition (`decompose_consumer`). ``arm`` selects what is written
    back: ``'none'`` (zero-shot), ``'mean_shift'`` (survivors untouched, bias
    absorbs ``W_P μ_P``), ``'mean_var'`` (mean-shift plus the marginal variance
    restored, still with no cross-channel information), ``'full'`` (the
    closed-form solve) or ``'full_var'`` (the solve with the same variance
    correction applied to the solved weights, so the fit's shrinkage is undone
    before it can compound down the plan). The arms differ only in the write-back,
    so every arm and its residual decomposition come from the same code over the
    same keep-sets.

    ``target`` selects which activation the repair fits, a protocol choice rather
    than a repair choice. ``'propagated'`` (the default) targets what the original
    layer would produce from the already-compressed input, so upstream damage is
    carried forward and each step's perturbation stays local. ``'dense'`` targets
    the fully dense network's activation at the same point, correcting accumulated
    drift at the price of one extra dense forward pass per batch (§6.1). Under
    ``'dense'`` the decomposition is disabled, because it rests on
    ``y = W_S x_S + W_P x_P + b`` and the captured ``y`` is no longer this layer's
    weights on this layer's input; the residual against the captured target is
    still reported. Only ``'none'`` and ``'full'`` are accepted there:
    ``'mean_shift'``'s closed form is an identity of the propagating protocol, and
    ``'mean_var'`` inherits it.

    Args:
        model:       compressed in place.
        plan:        items with ``conv_name``, ``next_layer_names``, optional
                     ``post_bn_name``, ``groups`` and ``coupled``, and one of ``keep`` /
                     ``keep_count`` / ``ratio``; an item with none of them (or
                     ``ratio <= 0``) is skipped.
        input_iter:  re-iterable calibration inputs (a list of tensors).
        arm:         one of `REPAIR_ARMS`.
        target:      one of `SEQUENTIAL_TARGETS`, as above.
        selection:   which filters survive when an item carries no explicit
                     ``keep``. Required, with no default: a default would let a
                     plan allocated under one selector be cut under another.
        l2, ridge_form, fit_bias: forwarded to the solve; ``ridge_form`` has no
                     default, since which form a cell ran under is part of what it
                     measured.
        varcorr_sigma: the second moment the two variance-correcting arms rescale
                     towards (`VARCORR_SIGMA`); ignored by every other arm.
        max_batches, device, forward_fn: forwarded to the capture.
        decompose:   compute the per-consumer decomposition (only linear algebra;
                     the forward passes are already paid for). Forced off under
                     ``target='dense'``.
        post_bn_fn:  ``(model, consumer_name) -> nn.Module | None`` resolving the
                     consumer's following normalisation layer. Architecture
                     knowledge stays with the caller; the reads go through
                     `bn_stats`' guard, so a train-mode buffer raises. Supplies the
                     α-weighted residual and the ``running_var``-versus-measured-σ
                     diagnostic.
        exact_pinv:  forwarded to `decompose_consumer`.
        progress:    print one line per consumer.
        timings:     an optional dict this call adds wall-clock seconds into, by
                     phase: ``snapshot`` (the pre-cut deep copy), ``surgery`` (the
                     cut, the consumer re-slicing and the ordering forward),
                     ``capture`` (the Gram accumulation), ``solve`` (the
                     write-back alone) and ``diagnostic`` (the decomposition, the
                     residual, and the following-normalisation lookup whenever
                     only the diagnostic wants it). Summed over the plan. ``solve``
                     is not the cost of compensation; the capture is part of it.
                     Left ``None``, nothing is timed and the arithmetic is
                     unchanged.

    Returns:
        One dict per pruned layer: ``{'conv_name', 'n_keep', 'ratio', 'arm',
        'target', 'keep', 'consumers': {name: {'keep_abs', 'decomposition':
        ConsumerDecomposition | None, 'residual': dict | None}}}``. ``residual``
        holds ``rel`` / ``J`` / ``energy_centred`` measured at the parameters
        actually written back, against whichever target was captured.
    """
    import copy
    from suture.algo.pruning import (
        prune_producer_layer, slice_consumer_input, slice_output)
    from suture.utils.bn_stats import (
        assert_all_eval, normalisation_scale, running_moments)
    from suture.utils.modules import get_layer, replace_layer
    from suture.utils.phase_timer import accumulate_into as _phase

    if arm not in REPAIR_ARMS:
        raise ValueError(f"arm must be one of {REPAIR_ARMS}, got {arm!r}.")
    # Checked here rather than at the first solve: a `none` cell never solves,
    # and would otherwise carry an unchecked form into its stamp.
    if ridge_form not in RIDGE_FORMS:
        raise ValueError(f"ridge_form must be one of {RIDGE_FORMS}, got {ridge_form!r}.")
    if target not in SEQUENTIAL_TARGETS:
        raise ValueError(
            f"target must be one of {SEQUENTIAL_TARGETS}, got {target!r}.")
    if varcorr_sigma not in VARCORR_SIGMA:
        raise ValueError(
            f"varcorr_sigma must be one of {VARCORR_SIGMA}, got {varcorr_sigma!r}.")
    if varcorr_sigma == "bn" and post_bn_fn is None:
        raise ValueError(
            "varcorr_sigma='bn' needs post_bn_fn to locate each consumer's following "
            "BatchNorm; without it every consumer would silently fall back to "
            "'captured' and the ablation would measure nothing.")
    if target == "dense":
        if arm not in ("none", "full"):
            raise ValueError(
                f"target='dense' supports arms ('none', 'full'), got {arm!r}. The "
                "mean-shift closed form b + W_P μ_P is an identity of the propagating "
                "protocol; against a dense target the optimal unchanged-survivor bias "
                "is ȳ_dense − W_S x̄_S, which is a different arm and is not implemented."
            )
        if decompose:
            if progress:
                print("  [dense] decomposition disabled: the mean/correlation split "
                      "assumes y = W_S x_S + W_P x_P + b, which a dense target breaks. "
                      "Residuals are still reported.", flush=True)
            decompose = False
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    reports: list[dict] = []
    consumer_states: dict[str, list[int]] = {}
    # The network's order, never the list's.
    with _phase(timings, "surgery"):
        plan = in_execution_order(model, plan, input_iter, device=dev,
                                  forward_fn=forward_fn)
    # The dense reference is taken before anything is cut and never modified; it
    # is what makes the target the fully dense activation.
    dense_ref = copy.deepcopy(model) if target == "dense" else None
    if dense_ref is not None:
        assert_all_eval(dense_ref)

    for item in plan:
        conv_name = item["conv_name"]
        ratio = float(item.get("ratio", 0.0))
        keep_set, keep_count = item.get("keep"), item.get("keep_count")
        if keep_set is None and keep_count is None and ratio <= 0.0:
            continue
        consumer_specs = item.get("next_layer_names", [])

        # The capture needs the pre-cut model. A deep copy of a detector is large
        # enough to dominate a small plan's surgery time, so it is timed apart.
        with _phase(timings, "snapshot"):
            snapshot = copy.deepcopy(model)
        # The capture runs on the snapshot, so its modes decide whether the
        # recorded activations are the trained model's. `deepcopy` preserves the
        # flags and the surgery restores them, so this is asserted, not assumed.
        assert_all_eval(snapshot)
        # The width is read by kind: a Linear producer's consumer offsets are
        # expressed against `out_features`.
        orig_out = producer_out_width(get_layer(snapshot, conv_name))
        with _phase(timings, "surgery"):
            keep, _, stats = prune_producer_layer(
                model, conv_name, consumer_specs, ratio, keep=keep_set,
                keep_count=keep_count, post_bn_name=item.get("post_bn_name"),
                selection=selection, device=dev,
                consumer_states=consumer_states, groups=item.get("groups", 1),
                coupled=item.get("coupled", ()))
        keep_abs_map = stats.get("consumer_keep_abs") or {}
        coupled = {entry["name"] for entry in item.get("coupled", ())}

        consumer_report: dict[str, dict] = {}
        for entry in consumer_specs:
            spec = _normalise_consumer_spec(entry, orig_out)
            cname = spec["name"]
            orig_consumer = get_layer(snapshot, cname)
            # A Linear reached through a flatten has `in_features = C*kh*kw`; the
            # patch is what maps a channel keep-set onto its rows below.
            cgeom = consumer_geometry(orig_consumer, spec.get("patch"))
            keep_abs = keep_abs_map[cname]
            if arm == "none" and not decompose:
                # Zero-shot needs no statistics: the sliced consumer the surgery
                # wrote is the arm, so the capture is skipped. With no statistics
                # there is no target either, so 'none' is protocol-independent.
                consumer_report[cname] = {"keep_abs": keep_abs, "decomposition": None,
                                          "residual": None}
                continue
            if progress:
                print(f"  [{arm}/{target}] {conv_name} -> {cname} "
                      f"({cgeom['kind']}): "
                      f"{cgeom['c_in']} -> {len(keep_abs)} in-channels, "
                      f"d={cgeom['c_in'] * cgeom['kh'] * cgeom['kw']}",
                      flush=True)
            # One forward pass per calibration batch per consumer: the capture,
            # not the solve, is the cost a comparison with fine-tuning must carry.
            with _phase(timings, "capture"):
                if dense_ref is None:
                    acc = accumulate_unrestricted_grams(
                        snapshot, orig_consumer, input_iter,
                        device=dev, max_batches=max_batches, forward_fn=forward_fn)
                else:
                    acc = accumulate_paired_grams(
                        snapshot, orig_consumer, dense_ref, get_layer(dense_ref, cname),
                        input_iter, device=dev, max_batches=max_batches,
                        forward_fn=forward_fn)

            # The following BatchNorm's running_var is the fully dense model's
            # spread here. The decomposition always wants it; the variance arms
            # want it only under varcorr_sigma='bn', so it is read lazily.
            need_dec = decompose and len(keep_abs) < cgeom["c_in"]
            need_bn = need_dec or varcorr_sigma == "bn"
            # `post_bn_fn` is the adapter's code and may be expensive (a cold
            # import), so it is timed, and charged to whichever party asked for
            # it: the repair only under varcorr_sigma='bn', the diagnostic
            # otherwise.
            _norm_phase = "capture" if varcorr_sigma == "bn" else "diagnostic"
            with _phase(timings, _norm_phase):
                post_bn = (post_bn_fn(snapshot, cname)
                           if (post_bn_fn is not None and need_bn) else None)
                bn_sigma2 = (running_moments(post_bn, name=cname + " [post-BN]")[1]
                             if post_bn is not None else None)
            # None ⇒ each arm falls back to this capture's own target variance,
            # which is both the default and the no-BatchNorm fallback.
            arm_sigma2 = bn_sigma2 if varcorr_sigma == "bn" else None

            dec = None
            if need_dec:
                # The decomposition is never written back, so its linear algebra is
                # timed as the instrument's, not the method's.
                with _phase(timings, "diagnostic"):
                    out_scale = (normalisation_scale(post_bn, name=cname + " [post-BN]")
                                 if post_bn is not None else None)
                    dec = decompose_consumer(acc, orig_consumer, keep_abs, l2=l2,
                                             ridge_form=ridge_form,
                                             out_scale=out_scale, dense_sigma2=bn_sigma2,
                                             exact_pinv=exact_pinv,
                                             patch=spec.get("patch"))

            # A layer inside a residual block can read a stream and write to it. It
            # is repaired at its full output width, that of the captured target,
            # and loses its output channels afterwards.
            if cname in coupled:
                replace_layer(model, cname, slice_consumer_input(
                    orig_consumer, keep_abs, spec.get("patch")))
            pruned_consumer = get_layer(model, cname)
            # The write-back and nothing else; empty by construction on 'none'.
            with _phase(timings, "solve"):
                if arm == "mean_shift":
                    replace_layer(model, cname, build_mean_shift_consumer(
                        pruned_consumer, acc, orig_consumer=orig_consumer,
                        keep_in=keep_abs, patch=spec.get("patch")))
                elif arm == "mean_var":
                    replace_layer(model, cname, build_mean_var_consumer(
                        pruned_consumer, acc, orig_consumer=orig_consumer,
                        keep_in=keep_abs, dense_sigma2=arm_sigma2,
                        patch=spec.get("patch")))
                elif arm in ("full", "full_var"):
                    rows_s = channel_patch_rows(sorted(int(c) for c in keep_abs),
                                                cgeom["kh"], cgeom["kw"])
                    varcorr = arm == "full_var"
                    replace_layer(model, cname, build_compensated_consumer(
                        pruned_consumer, restrict_accumulator(acc, rows_s),
                        l2=l2, ridge_form=ridge_form, fit_bias=fit_bias, varcorr=varcorr,
                        dense_sigma2=arm_sigma2 if varcorr else None))
                # arm == 'none': the sliced consumer prune_producer_layer wrote is
                # the arm.

            # The residual at the parameters actually written back, against
            # whichever target was captured: moment algebra only, and the one
            # figure that means the same thing under both protocols.
            with _phase(timings, "diagnostic"):
                written = get_layer(model, cname)
                rows_s = channel_patch_rows(sorted(int(c) for c in keep_abs),
                                            cgeom["kh"], cgeom["kw"])
                W_w = written.weight.detach().reshape(cgeom["c_out"], -1).to(torch.float64)
                b_w = (None if written.bias is None
                       else written.bias.detach().to(torch.float64))
                per_ch = residual_energy_per_channel(
                    acc, W_w.to(acc.XtX.device),
                    None if b_w is None else b_w.to(acc.XtX.device), rows_s)
                _, sigma2 = acc.output_moments()
                energy = float(sigma2.sum())
                J = float(per_ch.sum())
                residual = {"J": J, "energy_centred": energy,
                            "rel": (J / energy) ** 0.5 if energy > 0 else float("nan")}
            if cname in coupled:
                replace_layer(model, cname, slice_output(get_layer(model, cname), keep))

            consumer_report[cname] = {"keep_abs": keep_abs, "decomposition": dec,
                                      "residual": residual}
            if progress:
                print(f"      rel residual vs {target} target: {residual['rel']:.4f}",
                      flush=True)
            del acc

        del snapshot
        reports.append({"conv_name": conv_name, "ratio": ratio, "arm": arm,
                        "target": target, "n_keep": len(keep),
                        # The producer's surviving output channels, which its
                        # following normalisation is resized to.
                        "keep": [int(k) for k in keep],
                        "consumers": consumer_report})
    del dense_ref
    return reports

