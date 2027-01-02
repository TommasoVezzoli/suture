"""
===============================================================================
File:               ranking.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Which filters to remove. Filters are ranked by their weights,
                    or by greedy structured OBC: they are removed one at a time,
                    each time the one whose loss the layers that read it can best
                    make up for once they are fitted again.

                    `ConsumerGramAccumulator` holds the second moments of one
                    reader, collected on the images, and the ridge regression
                    they determine. `sampled_consumer_grams` fills one for every
                    reader in a single pass over the images.
===============================================================================
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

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

# `selection` is the single argument that says which filters survive. It is
# deliberately not called `metric`, which means the task metric (accuracy or AP) everywhere else.
SELECTIONS: tuple[str, ...] = ("l2", "wvr", "obc_greedy")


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


@torch.no_grad()
def sampled_consumer_grams(model: nn.Module, items: Sequence[dict], images, positions: int):
    """`_consumer_grams` of every item, from one pass and ``positions`` outputs per image.

    Returns one list per item. The positions are drawn at random with a fixed seed, for
    each layer by itself, so they do not depend on the other items.
    """
    from suture.engine._wiring import consumer_geometry, normalise_consumer_spec
    from suture.engine.dense_target import _inputs, _outputs, _positions
    from suture.utils.batches import run
    from suture.utils.modules import get_layer

    grams, found = {}, []
    for item in items:
        found.append([])
        for entry in item["next_layer_names"]:
            spec = normalise_consumer_spec(entry, int(item["c_out"]))
            layer = get_layer(model, spec["name"])
            whole, fold = consumer_geometry(layer), consumer_geometry(layer, spec.get("patch"))
            if spec["name"] not in grams:
                grams[spec["name"]] = ConsumerGramAccumulator(
                    d_in=whole["c_in"] * whole["kh"] * whole["kw"], c_out=whole["c_out"],
                    device=layer.weight.device)
            found[-1].append({"accumulator": grams[spec["name"]],
                              "k_per_channel": int(fold["kh"] * fold["kw"]),
                              "span": (int(spec["offset"]), int(spec["length"]))})

    def recorder(gram):
        draw = torch.Generator().manual_seed(0)

        def hook(layer, args, out):
            at = torch.randperm(_positions(layer, out), generator=draw)[:positions].to(out.device)
            gram.update(_inputs(layer, args[0], at), _outputs(layer, out, at))
        return hook

    handles = [get_layer(model, name).register_forward_hook(recorder(gram))
               for name, gram in grams.items()]
    try:
        for x in images:
            run(model, x)
    finally:
        for handle in handles:
            handle.remove()
    return found


# ---------------------------------------------------------------------------
# Greedy structured OBC: the removal order from the moments
# ---------------------------------------------------------------------------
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


def _rank_scores(order_first_removed_first: Sequence[int], c_out: int) -> torch.Tensor:
    """A removal order as a score vector: last removed = most important.

    Integer ranks, so the induced keep-sets are exactly nested down the ratio
    grid and `select_indices_to_prune`'s argsort has no ties to break.
    """
    score = torch.zeros(c_out, dtype=torch.float64)
    removed = list(order_first_removed_first)
    for pos, ch in enumerate(removed):
        score[int(ch)] = float(pos)
    # Channels the elimination never reached (it stops at the floor) survive
    # everything that was removed, so they rank above the whole order.
    survivors = sorted(set(range(c_out)) - {int(c) for c in removed})
    for i, ch in enumerate(survivors):
        score[ch] = float(len(removed) + i)
    return score


# ---------------------------------------------------------------------------
# Scores from the weights
# ---------------------------------------------------------------------------
def _weight_scores(model: nn.Module, item: dict) -> dict[str, torch.Tensor]:
    """`l2` and `wvr` on the producer's effective inference weight.

    Reproduces the surgery's own scoring (`algo.pruning.prune_producer_layer`):
    when the plan item names an `nn.BatchNorm2d`, the scores come off a folded
    copy and neither the conv nor the norm is touched. Layers whose outputs are
    added to the producer's are cut with it, so their scores are summed.
    """
    from suture.algo.pruning import inference_weight
    from suture.algo.scoring import get_l2_scores, get_wvr_scores
    from suture.utils.modules import get_layer

    weights = [inference_weight(model, get_layer(model, name), norm)
               for name, norm in _writers(model, item)]
    out = {"l2": sum(get_l2_scores(W) for W in weights)}
    # WVR is 4-D only; an `nn.Linear` producer has none, which is a refusal at
    # plan time rather than a silent substitution.
    if all(W.dim() == 4 for W in weights):
        out["wvr"] = sum(get_wvr_scores(W) for W in weights)
    return out


def _writers(model: nn.Module, item: dict) -> list[tuple[str, str | None]]:
    """``(layer, norm)`` for each layer whose filters produce the item's channels.

    The producer, then the coupled layers added to it. A depthwise layer follows
    the producer and writes no channel of its own.
    """
    from suture.algo.surgery import is_depthwise
    from suture.utils.modules import get_layer

    found = [(item["conv_name"], item.get("post_bn_name"))]
    for entry in item.get("coupled", ()):
        layer = get_layer(model, entry["name"])
        if isinstance(layer, (nn.Conv2d, nn.Linear)) and not is_depthwise(layer):
            found.append((entry["name"], entry.get("norm")))
    return found
