"""
===============================================================================
File:               compensation.py
Project:            suture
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

                    The module holds the moment accumulator and its solve, the
                    hook-based capture, the optional variance correction, the
                    write-back into a new layer, the greedy structured OBC
                    channel ordering, the execution-order sort of a plan and the
                    sequential full-repair entry point.
===============================================================================
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn

from suture.engine._wiring import channel_patch_rows, input_patches, new_consumer_like
from suture.engine._wiring import consumer_geometry as _consumer_geometry
from suture.utils.batches import run


#: Ways to turn the user's coefficient ``l2`` into the ridge ``lambda`` applied
#: to the per-sample (divided by ``n``) Gram matrix.
#:
#: * ``absolute``: ``lambda`` is ``l2`` as given.
#: * ``relative``: ``lambda`` is ``l2`` times the mean input variance of the
#:   consumer (`ConsumerGramAccumulator.input_scale`), which makes the damping
#:   independent of the input scale, as in GPTQ and SparseGPT.
#:
#: The variance is read over every input row of the consumer, cut or not. A
#: consumer therefore has a single ``lambda`` whatever support survives, which
#: keeps the greedy selector's downdated inverse equal to the matrix the repair
#: later inverts.
RIDGE_FORMS: tuple[str, ...] = ("absolute", "relative")

#: A consumer with more inputs than this keeps the calibration samples themselves
#: for as long as they are fewer than its inputs. A flattened convolution can have
#: tens of thousands of inputs and give one sample per image, and its Gram matrix
#: would take gigabytes to hold what a few hundred rows determine.
LARGE_INPUT = 4096

#: Ridge form assumed for any stamp, plan or panel that does not record one.
LEGACY_RIDGE_FORM = "absolute"


# ---------------------------------------------------------------------------
# Second moments of one consumer
# ---------------------------------------------------------------------------
class ConsumerGramAccumulator:
    """Running sums from which one consumer's ridge regression is solved.

    With ``X`` the consumer's kept patch matrix ``[d_in, M]`` and ``Y`` the
    uncut layer's output ``[c_out, M]`` on a batch, the accumulator adds up
    ``X X^T`` (``XtX``), ``Y X^T`` (``YtX``), the row sums of ``X`` and ``Y``,
    the per-channel sum of ``y^2`` and the sample count. All sums are float64,
    whatever the dtype of the incoming batches.

    With more than `LARGE_INPUT` inputs, ``XtX`` and ``YtX`` are not formed while
    the samples are fewer than the inputs: the batches are kept, and the solve and
    the greedy selector work on the ``M x M`` matrix of the samples, which gives
    the same solution. Reading either sum forms both from the kept batches, in the
    order they came.
    """

    def __init__(self, d_in: int, c_out: int, *, device: str | torch.device = "cpu") -> None:
        where = self._device = torch.device(device)
        self.d_in = int(d_in)
        self.c_out = int(c_out)
        as64 = {"dtype": torch.float64, "device": where}
        self.batches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._XtX = self._YtX = None
        if d_in > LARGE_INPUT:
            self.batches = []
        else:
            self._empty_sums()
        self.x_sum = torch.zeros(d_in, **as64)
        self.y_sum = torch.zeros(c_out, **as64)
        # Sum of y^2 kept per output channel: the variance of channel i is then
        # y_sq[i] / n - (y_sum[i] / n)^2, and the total energy is its sum.
        self.y_sq = torch.zeros(c_out, **as64)
        self.count = 0
        # When only some input rows are accumulated, the relative ridge still
        # needs the per-row sum of squares and sum over the whole input. They
        # stay None while the accumulator already covers every row.
        self.whole_sq: torch.Tensor | None = None
        self.whole_sum: torch.Tensor | None = None

    def _empty_sums(self) -> None:
        as64 = {"dtype": torch.float64, "device": self.device}
        self._XtX = torch.zeros(self.d_in, self.d_in, **as64)
        self._YtX = torch.zeros(self.c_out, self.d_in, **as64)

    @torch.no_grad()
    def _form_sums(self) -> None:
        """Replace the kept batches by the sums they give."""
        if self.batches is not None:
            kept, self.batches = self.batches, None
            self._empty_sums()
            for X, Y in kept:
                self._add(X.to(torch.float64), Y.to(torch.float64))

    def _add(self, xs: torch.Tensor, ys: torch.Tensor) -> None:
        self._XtX += xs @ xs.T
        self._YtX += ys @ xs.T

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def XtX(self) -> torch.Tensor:
        self._form_sums()
        return self._XtX

    @XtX.setter
    def XtX(self, value: torch.Tensor) -> None:
        self._form_sums()
        self._XtX = value

    @property
    def YtX(self) -> torch.Tensor:
        self._form_sums()
        return self._YtX

    @YtX.setter
    def YtX(self, value: torch.Tensor) -> None:
        self._form_sums()
        self._YtX = value

    def samples(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The kept batches side by side, ``([d_in, M], [c_out, M])`` in float64."""
        return tuple(torch.cat([pair[k] for pair in self.batches], dim=1).to(torch.float64)
                     for k in (0, 1))

    @torch.no_grad()
    def input_squares(self) -> torch.Tensor:
        """Sum of squares of each input row."""
        if self.batches is None:
            return self.XtX.diagonal()
        return self.samples()[0].square().sum(dim=1)

    @torch.no_grad()
    def restricted(self, rows: torch.Tensor) -> ConsumerGramAccumulator:
        """A new accumulator over the input rows ``rows`` only (an index tensor)."""
        out = ConsumerGramAccumulator(d_in=0, c_out=self.c_out, device=self.device)
        out.d_in = len(rows)
        if self.batches is None:
            out.XtX = self.XtX.index_select(0, rows).index_select(1, rows).clone()
            out.YtX = self.YtX.index_select(1, rows).clone()
        else:
            out.batches = [(X.index_select(0, rows), Y) for X, Y in self.batches]
        out.x_sum = self.x_sum.index_select(0, rows).clone()
        out.y_sum, out.y_sq = self.y_sum.clone(), self.y_sq.clone()
        out.count = self.count
        whole = self.whole_sq is not None
        out.whole_sq = (self.whole_sq if whole else self.input_squares()).clone()
        out.whole_sum = (self.whole_sum if whole else self.x_sum).clone()
        return out

    @torch.no_grad()
    def update(self, X: torch.Tensor, Y: torch.Tensor, *,
               whole: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        """Fold in one batch: ``X`` is ``[d_in, M]`` and ``Y`` is ``[c_out, M]``.

        ``whole``, given when ``X`` is a subset of the input rows, is the pair
        (per-row sum of squares, per-row sum) over the full input of this batch.
        """
        mixed = (whole is None) != (self.whole_sq is None)
        if self.count and mixed:
            raise ValueError("whole-input moments must come with every batch, or none")
        xs, ys = X.to(torch.float64), Y.to(torch.float64)
        if self.batches is not None and self.count + int(xs.shape[1]) > self.d_in:
            self._form_sums()
        if self.batches is not None:
            self.batches.append((X.detach(), Y.detach()))
        else:
            self._add(xs, ys)
        self.x_sum += xs.sum(1)
        self.y_sum += ys.sum(1)
        self.y_sq += (ys * ys).sum(1)
        self.count += int(xs.shape[1])
        if whole is None:
            return
        w_sq, w_sum = (t.to(torch.float64) for t in whole)
        if self.whole_sq is None:
            self.whole_sq = torch.zeros_like(w_sq)
            self.whole_sum = torch.zeros_like(w_sum)
        self.whole_sq += w_sq
        self.whole_sum += w_sum

    @torch.no_grad()
    def input_scale(self) -> float:
        """Average variance of the consumer's input rows (all of them, before the
        cut): the mean diagonal entry of the centred per-sample Gram."""
        if self.count == 0:
            raise RuntimeError("input_scale needs at least one accumulated batch")
        n = float(self.count)
        sq, s = self._whole_moments()
        return float((sq - s * s / n).sum() / (n * sq.numel()))

    def _whole_moments(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.whole_sq is None:
            return self.input_squares(), self.x_sum
        return self.whole_sq, self.whole_sum

    @torch.no_grad()
    def input_is_constant(self) -> bool:
        """Whether the input is the same at every sample, up to rounding.

        Nothing can be learnt from such an input: its effect is a constant, which
        the bias alone restores.
        """
        mean_square = float(self._whole_moments()[0].mean()) / float(self.count)
        return self.input_scale() <= 1e-12 * mean_square

    def ridge(self, l2: float, ridge_form: str) -> float:
        """``lambda`` for coefficient ``l2`` under ``ridge_form`` (see `RIDGE_FORMS`)."""
        if ridge_form not in RIDGE_FORMS:
            raise ValueError(f"ridge_form must be one of {RIDGE_FORMS}, got {ridge_form!r}")
        if ridge_form == "absolute":
            return float(l2)
        var = self.input_scale()
        if not var > 0.0:
            raise ValueError(f"the relative ridge needs input variance, but the input "
                             f"holding these {self.d_in} rows has mean variance {var:g}")
        return float(l2) * var

    @torch.no_grad()
    def solve(self, l2: float = 1e-3, *, ridge_form: str,
              fit_bias: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Ridge least-squares weights and intercept from the stored moments.

        Minimises ``||Y - W X - b||^2 + lambda n ||W||^2``. Multiplying by ``n``
        makes ``lambda`` a damping of the mean Gram ``X X^T / n``, so its effect
        does not grow with the calibration size.

        Args:
            l2:         The coefficient: ``lambda`` for the absolute form, the
                        multiplier of the input variance for the relative one.
            ridge_form: One of `RIDGE_FORMS`; no default, since it changes the
                        result.
            fit_bias:   Also fit ``b``. The intercept takes up the mean of what
                        the removed channels contributed.

        Returns:
            ``(W, b)``, float64, ``W`` of shape ``[c_out, d_in]`` and ``b`` of
            shape ``[c_out]``, or ``None`` when ``fit_bias`` is false.
        """
        if self.count == 0:
            raise RuntimeError("solve needs at least one accumulated batch")
        n = float(self.count)
        lam_n = self.ridge(l2, ridge_form) * n
        x_mean, y_mean = self.x_sum / n, self.y_sum / n
        if self.batches is not None:
            # W = Y (X^T X + lambda n I)^{-1} X^T, the same minimiser
            X, Y = self._centred_samples(fit_bias)
            system = X.T @ X
            system.diagonal().add_(lam_n)
            weight = torch.linalg.solve(system, Y.T).T @ X.T
        else:
            system, cross, _, _ = self.centered_moments(centered=fit_bias)
            system.diagonal().add_(lam_n)
            # system is symmetric, so W^T = system^{-1} cross^T
            weight = torch.linalg.solve(system, cross.T).T.contiguous()
        if not fit_bias:
            return weight, None
        return weight, y_mean - weight @ x_mean

    def _centred_samples(self, centered: bool) -> tuple[torch.Tensor, torch.Tensor]:
        X, Y = self.samples()
        if centered:
            n = float(self.count)
            X -= (self.x_sum / n).unsqueeze(1)
            Y -= (self.y_sum / n).unsqueeze(1)
        return X, Y

    @torch.no_grad()
    def fitted_variance(self, weight: torch.Tensor,
                        rows: torch.Tensor | None = None) -> torch.Tensor:
        """Variance of each row of ``weight @ x``, with ``x`` cut to ``rows`` if given."""
        n = float(self.count)
        if self.batches is not None:
            X, _ = self._centred_samples(True)
            fit = weight @ (X if rows is None else X.index_select(0, rows))
            return fit.square().sum(dim=1) / n
        gram, total = self.XtX, self.x_sum
        if rows is not None:
            gram = gram.index_select(0, rows).index_select(1, rows)
            total = total.index_select(0, rows)
        mean = total / n
        cov = gram / n - torch.outer(mean, mean)
        return ((weight @ cov) * weight).sum(dim=1)

    @torch.no_grad()
    def centered_moments(self, *, centered: bool = True):
        """``(M, P, Syy, n)``: input Gram, cross moment, per-channel output energy
        and sample count, all new tensors.

        Shapes are ``[d_in, d_in]``, ``[c_out, d_in]`` and ``[c_out]``. With
        ``centered`` the means are taken out (as `solve` does when it fits an
        intercept); otherwise the raw sums are returned. Any support's optimal
        reconstruction error is a closed-form function of these, which is what
        the greedy selector and `recon_error_for_support` use.
        """
        n = float(self.count)
        gram = self.XtX.clone()
        cross = self.YtX.clone()
        energy = self.y_sq.clone()
        if not (centered and n > 0):
            return gram, cross, energy, n
        x_mean = self.x_sum / n
        y_mean = self.y_sum / n
        # By blocks of rows, so that a large Gram is held twice and not four times.
        for lo in range(0, self.d_in, 4096):
            gram[lo:lo + 4096] -= n * torch.outer(x_mean[lo:lo + 4096], x_mean)
        cross -= n * torch.outer(y_mean, x_mean)
        energy = energy - n * (y_mean * y_mean)
        return gram, cross, energy, n

    def centred_energy(self) -> torch.Tensor:
        """Total output energy about the mean."""
        n = float(self.count)
        return (self.y_sq - n * (self.y_sum / n).square()).sum()

    @torch.no_grad()
    def output_moments(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and variance of each target output channel over the calibration set.

        Computed from the sums alone (variance ``y_sq / n - mean^2``, floored at
        zero); used by the variance correction and as the reference energy of a
        residual.
        """
        n = float(self.count)
        if n <= 0:
            raise RuntimeError("output_moments needs at least one accumulated batch")
        mean = self.y_sum / n
        var = (self.y_sq / n) - mean * mean
        return mean, var.clamp(min=0.0)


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
# Greedy structured OBC: choosing the surviving channels from the moments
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


def _greedy_state(spec: dict, n_producer: int | None, *, l2: float, ridge_form: str,
                  fit_bias: bool, saliency_weight: str) -> dict:
    """Initial bookkeeping of one consumer for the greedy elimination.

    ``n_producer`` is the producer channel count set by an earlier consumer,
    which this one must agree with (``None`` for the first).
    """
    acc = spec["accumulator"]
    K = int(spec["k_per_channel"])
    D = acc.d_in
    if D % K != 0:
        raise ValueError(f"d_in={D} is not a multiple of k_per_channel={K}")
    width = D // K
    first, span_len = (int(v) for v in spec.get("span", (0, width)))
    if first < 0 or span_len < 1 or first + span_len > width:
        raise ValueError(f"span ({first}, {span_len}) does not fit an input of "
                         f"{width} channels")
    if n_producer is not None and span_len != n_producer:
        raise ValueError("every consumer must see the same number of producer channels")
    lam = acc.ridge(l2, ridge_form) * float(acc.count)
    if acc.batches is not None:
        state, energy = _sample_state(acc, K, lam, fit_bias)
    else:
        M, P, Syy, _ = acc.centered_moments(centered=fit_bias)
        M.diagonal().add_(lam)
        inv = torch.linalg.inv(M)
        energy = float(Syy.sum())
        state = {"Hinv": inv, "W": P @ inv, "Pc": P}
    return {
        **state, "K": K, "lam": lam, "syy": energy, "n_axis": width, "len": span_len,
        "w": (1.0 / max(energy, 1e-30)) if saliency_weight == "relative" else 1.0,
        # position of each producer channel on this consumer's (shrinking) axis;
        # the channels outside the span are never candidates but stay in W
        "slot": list(range(first, first + span_len)),
    }


def _sample_state(acc: ConsumerGramAccumulator, K: int, lam: float, fit_bias: bool):
    """The greedy's bookkeeping when the samples are fewer than the inputs.

    With ``X`` the centred inputs, ``Q = (X^T X + lam I)^{-1}`` is ``M x M``, and the
    diagonal blocks of the inverse Gram are ``S_c / lam`` with
    ``S_c = I - X_c Q X_c^T``. Only these blocks, the weights and ``Q`` are kept.
    The criterion reads ``Y`` through ``Y^T Y``, so a wide output is replaced by its
    ``M x M`` triangular factor.
    """
    X, Y = acc._centred_samples(fit_bias)
    energy = float(acc.centred_energy() if fit_bias else acc.y_sq.sum())
    if Y.shape[0] > Y.shape[1]:
        Y = torch.linalg.qr(Y, mode="r").R
    inner = X.T @ X
    inner.diagonal().add_(lam)
    Q = torch.linalg.inv(inner)
    blocks = X.reshape(-1, K, X.shape[1])                       # [channels, K, M]
    S = torch.eye(K, dtype=X.dtype, device=X.device) - blocks @ Q @ blocks.mT
    return {"X": X, "Q": Q, "S": S, "W": Y @ Q @ X.T, "Pc": Y @ X.T}, energy


def _saliencies(st: dict, positions: Sequence[int]) -> list[float]:
    """Block OBS saliency ``tr(W_B (Hinv_BB)^{-1} W_B^T)`` of the channels at ``positions``."""
    K = st["K"]
    if "S" in st:
        at = torch.tensor([st["slot"][p] for p in positions], device=st["S"].device)
        W = st["W"].reshape(st["W"].shape[0], -1, K).index_select(1, at).permute(1, 2, 0)
        solved = torch.linalg.solve(st["S"].index_select(0, at), W)
        return (st["lam"] * (W * solved).sum(dim=(1, 2))).tolist()
    at = torch.tensor([st["slot"][p] for p in positions], device=st["W"].device)
    n = st["n_axis"]
    blocks = st["Hinv"].reshape(n, K, n, K).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    W = st["W"].reshape(-1, n, K).index_select(1, at).permute(1, 2, 0)      # [positions, K, out]
    return (W * torch.linalg.solve(blocks.index_select(0, at), W)).sum(dim=(1, 2)).tolist()


def _drop_sample_block(st: dict, pos: int) -> None:
    """`_drop_block` for a state of `_sample_state`; the removed rows become zero."""
    K, channel = st["K"], st["slot"].pop(pos)
    rows = slice(channel * K, (channel + 1) * K)
    V = st["Q"] @ st["X"][rows].T                               # [M, K]
    G = st["X"] @ V                                             # [inputs, K]
    V_S = torch.linalg.solve(st["S"][channel], V.T)             # S_B^{-1} V^T
    G_S = torch.linalg.solve(st["S"][channel], G.T)
    st["Q"] += V @ V_S
    st["W"] += st["W"][:, rows].clone() @ G_S
    st["S"] -= G.reshape(-1, K, K) @ G_S.T.reshape(-1, K, K).mT
    for held in (st["X"].T, st["W"], st["Pc"]):
        held[:, rows] = 0.0
    st["S"][channel] = torch.eye(K, dtype=V.dtype, device=V.device)


def _relative_error(st: dict) -> float:
    """The consumer's current relative error, from its maintained ``W``."""
    sse = (st["syy"] - float((st["W"] * st["Pc"]).sum())
           - st["lam"] * float((st["W"] * st["W"]).sum()))
    return (max(sse, 0.0) / max(st["syy"], 1e-30)) ** 0.5


def _drop_block(st: dict, pos: int) -> None:
    """Remove the channel at producer position ``pos`` from one consumer's state.

    Its ``K`` rows leave the inverse Gram by a block Schur complement and the
    weights are updated to the re-solved optimum on the remaining rows.
    """
    if "S" in st:
        _drop_sample_block(st, pos)
        return
    K = st["K"]
    dev = st["Hinv"].device
    start = st["slot"][pos] * K
    out_idx = torch.arange(start, start + K, dtype=torch.long, device=dev)
    mask = torch.ones(st["n_axis"] * K, dtype=torch.bool, device=dev)
    mask[out_idx] = False
    in_idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
    H = st["Hinv"]
    H_oo_inv = torch.linalg.inv(H.index_select(0, out_idx).index_select(1, out_idx))
    H_io = H.index_select(0, in_idx).index_select(1, out_idx)
    H_oi = H.index_select(0, out_idx).index_select(1, in_idx)
    H_ii = H.index_select(0, in_idx).index_select(1, in_idx)
    st["Hinv"] = H_ii - H_io @ H_oo_inv @ H_oi
    W = st["W"]
    st["W"] = W.index_select(1, in_idx) - W.index_select(1, out_idx) @ H_oo_inv @ H_oi
    st["Pc"] = st["Pc"].index_select(1, in_idx)
    # every channel sitting above the removed one moves down by one position
    gone = st["slot"][pos]
    st["slot"] = [s - (1 if gone < s else 0) for i, s in enumerate(st["slot"]) if i != pos]
    st["n_axis"] -= 1


@torch.no_grad()
def greedy_structured_obc_order_multi(consumers: Sequence[dict], *, l2: float = 1e-3,
                                      ridge_form: str, fit_bias: bool = True,
                                      target_keep_channels: int = 1,
                                      saliency_weight: str = "relative",
                                      groups: int = 1) -> dict:
    """Order a producer's channels for removal, jointly over all its consumers.

    Every entry of ``consumers`` is ``{'accumulator', 'k_per_channel'}`` plus an
    optional ``'span': (offset, length)``, the producer's channels on that
    consumer's input axis. Each step removes the producer channel whose loss
    adds least to the combined reconstruction error (its block OBS saliency),
    then downdates every consumer's inverse Gram, weights and cross moment by a
    rank-``K`` block Schur complement, so all consumers follow one ordering.

    With a ``span`` only the producer's channels are candidates; the other
    channels of a concatenated input remain in the fit and are re-solved at
    every step, as the repair re-solves them. Because ``lambda`` is set from the
    whole input (`RIDGE_FORMS`), the maintained inverse is exactly
    ``((M + lambda n I)[keep, keep])^{-1}``, the matrix
    `build_compensated_consumer` solves with. Without ``span`` the producer
    covers the whole input.

    Args:
        consumers:        The consumer dicts; each accumulator covers its whole
                          input.
        l2, ridge_form, fit_bias: As in the repair's solve.
        target_keep_channels: Stop when this many producer channels are left.
        saliency_weight:  ``'relative'`` (default) divides each consumer's
                          saliency by its output energy so that no consumer
                          dominates by scale; ``'energy'`` adds them unscaled.
        groups:           Number of equal contiguous channel groups (for
                          instance attention heads) to be cut evenly: a step
                          only considers channels in the groups that currently
                          have the most channels, so every ``groups`` steps all
                          groups are the same size.

    Returns:
        ``{'removal_order', 'saliencies', 'recon_curve'}``: the channels in the
        order removed, the saliency paid for each, and ``(n_keep, mean relative
        error over consumers)`` before the first and after every step.
    """
    if not consumers:
        raise ValueError("consumers must not be empty")
    if saliency_weight not in ("relative", "energy"):
        raise ValueError("saliency_weight must be 'relative' or 'energy'")

    states: list[dict] = []
    for spec in consumers:
        states.append(_greedy_state(
            spec, states[0]["len"] if states else None, l2=l2, ridge_form=ridge_form,
            fit_bias=fit_bias, saliency_weight=saliency_weight))
    C = states[0]["len"]

    stop_at = max(int(target_keep_channels), 1)
    if stop_at < 1 or stop_at > C:
        raise ValueError("target_keep_channels must lie in [1, C]")
    if C % groups != 0:
        raise ValueError(f"{C} channels cannot form {groups} equal groups")
    group_size = C // groups

    def mean_error() -> float:
        return sum(_relative_error(st) for st in states) / len(states)

    alive = list(range(C))          # producer channels still present
    removal_order: list[int] = []
    saliencies: list[float] = []
    recon_curve = [(C, mean_error())]

    while len(alive) > stop_at:
        sizes = [0] * groups
        for ch in alive:
            sizes[ch // group_size] += 1
        largest = max(sizes)
        open_to_cut = [p for p, ch in enumerate(alive) if sizes[ch // group_size] == largest]
        scores = [float("inf")] * len(alive)
        for p in open_to_cut:
            scores[p] = 0.0
        for st in states:           # the block saliencies, summed over consumers
            for p, saliency in zip(open_to_cut, _saliencies(st, open_to_cut)):
                scores[p] += st["w"] * saliency

        # lowest score; ties go to the earliest position (stable sort)
        pos = sorted(range(len(alive)), key=lambda q: scores[q])[0]
        for st in states:
            _drop_block(st, pos)
        removal_order.append(alive[pos])
        saliencies.append(scores[pos])
        del alive[pos]
        recon_curve.append((len(alive), mean_error()))

    return {"removal_order": removal_order, "saliencies": saliencies,
            "recon_curve": recon_curve}


# ---------------------------------------------------------------------------
# Filter selection names
# ---------------------------------------------------------------------------
# `selection` is the single argument that says which filters survive, spelled
# as the selection panel and the drivers spell it. It is deliberately not
# called `metric`, which means the task metric (accuracy or AP) everywhere else.
SELECTIONS: tuple[str, ...] = ("l2", "wvr", "obc_greedy")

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
        "selection panel: compute them with `engine.selection` and pass each "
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
    over `engine.decomposition.repair_plan_sequential` with ``arm='full'``.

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
    from suture.engine.decomposition import repair_plan_sequential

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
                "(`engine.selection.apply_panel`) and pass them as `keep`, or use "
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
