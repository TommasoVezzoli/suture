"""
===============================================================================
File:               scoring.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Importance scores for the output channels of a layer, and
                    the rules that size a cut and turn scores into a kept set.
                    Tensor arithmetic only: no module is built or modified.

Conventions:
    Conv2d weights are [C_out, C_in, K_h, K_w] and Linear weights
    [out_features, in_features]. Every scorer returns one value per output
    channel; a larger value means a more important channel, and the smallest
    values are removed first.
===============================================================================
"""

from __future__ import annotations

import torch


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


# -----------------------------------------------------------------------------
# Scores from the weight alone
# -----------------------------------------------------------------------------

def get_l2_scores(weight: torch.Tensor) -> torch.Tensor:
    """
    Euclidean norm of each output channel's weights (a filter for a Conv2d, a
    row for a Linear).

    Args:
        weight: a Conv2d or Linear weight, at least 2-D.

    Returns:
        A [C_out] tensor; larger is more important.
    """
    if weight.dim() < 2:
        raise ValueError("L2 scoring needs a weight tensor with at least 2 dims; "
                         f"got shape {tuple(weight.shape)}")
    rows = weight.view(weight.size(0), -1)
    return torch.linalg.norm(rows, dim=1)


def get_wvr_scores(weight: torch.Tensor) -> torch.Tensor:
    """
    Weighted variance rank of each Conv2d filter (Kwon et al., 2026, Eq. 6).

    Each [K_h, K_w] kernel slice is compared with its own mean, and the
    resulting population variances are averaged over the input channels:

        WVR(F_i) = 1 / (C_in K_h K_w) * sum_j sum_k (F_ijk - mean_k F_ijk)^2

    A 1x1 kernel has zero variance by construction, so for K_h = K_w = 1 the
    score is instead the variance of the filter's C_in values about their
    common mean (the paper's fallback for pointwise layers, Sec. IV.B).

    Args:
        weight: a Conv2d weight [C_out, C_in, K_h, K_w].

    Returns:
        A [C_out] tensor; larger is more important.

    Raises:
        ValueError: `weight` is not four-dimensional.
    """
    if weight.dim() != 4:
        raise ValueError(
            f"WVR is defined for Conv2d weights (4-D) only, not shape "
            f"{tuple(weight.shape)}; score a Linear with get_l2_scores.")
    n_out, _, k_h, k_w = weight.shape
    if k_h * k_w == 1:
        return weight.view(n_out, -1).var(dim=1, unbiased=False)
    per_kernel = weight.var(dim=(2, 3), unbiased=False)     # [C_out, C_in]
    return per_kernel.mean(dim=1)


# -----------------------------------------------------------------------------
# Scores from gradient statistics
# -----------------------------------------------------------------------------
# These need, besides the weight, statistics of the loss gradient g taken over
# a labelled calibration set: the mean gradient E[g] and the diagonal of the
# empirical Fisher, E[g^2], both shaped like the weight. Each is reduced to
# one value per output channel; larger is more important.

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


# Ranking rules that need nothing but the weight, by selection name. The
# gradient-based scores need calibration statistics as well; they are computed
# by `compute_filter_importances` and reach the cut as explicit keep-sets.
SCORERS: dict[str, callable] = {'l2': get_l2_scores, 'wvr': get_wvr_scores}


def score_filters(weight: torch.Tensor, selection: str) -> torch.Tensor:
    """
    Score `weight` with the weight-only rule named `selection`.

    There is deliberately no default: a plan chosen under one rule must not be
    cut under another without an error. (The name `selection` is used because
    `metric` means the task metric throughout the package.)

    Args:
        weight:    Conv2d or Linear weight.
        selection: a key of `SCORERS`.

    Returns:
        A [C_out] tensor; larger is more important.

    Raises:
        ValueError: `selection` is not in `SCORERS`. Gradient-based scores are
            not available here; see `compute_filter_importances`.
    """
    if selection not in SCORERS:
        raise ValueError(
            f"Unknown selection {selection!r}; the weight-only scorers are "
            f"{sorted(SCORERS)}. Gradient-based scores (taylor, fisher, snr) need "
            "calibration statistics: use compute_filter_importances.")
    return SCORERS[selection](weight)


# -----------------------------------------------------------------------------
# Sizing a cut and choosing the kept set
# -----------------------------------------------------------------------------

def resolve_keep_count(out_channels: int, *, keep=None, keep_count: int | None = None,
                       ratio: float | None = None, groups: int = 1) -> int:
    """
    Number of output channels a plan item keeps.

    The cut, the sequential repair and the cost model all ask this function,
    so they cannot size a layer differently (for instance by rounding a ratio
    in one place and truncating it in another).

    The most specific argument wins: ``keep`` (its length), then
    ``keep_count``, then ``ratio``. A ratio removes
    ``int(out_channels * ratio)`` channels, rounding down, and with groups it
    does so within each group.

    Args:
        out_channels: current number of output channels.
        keep:         an explicit kept set.
        keep_count:   an explicit number of channels to keep.
        ratio:        fraction of channels to remove, in [0, 1).
        groups:       number of equal channel groups that must shrink by the
                      same amount (e.g. attention heads); the count must then
                      be a multiple of `groups`.

    Returns:
        The kept count, between 1 and `out_channels`.
    """
    if out_channels < 1:
        raise ValueError(f"out_channels must be >= 1, got {out_channels}.")
    if groups < 1 or out_channels % groups:
        raise ValueError(f"{out_channels} channels cannot be split into {groups} "
                         "equal groups.")

    if keep is not None:
        n_keep = len(keep)              # an explicit set wins
    elif keep_count is not None:
        n_keep = int(keep_count)        # then an explicit count
    elif ratio is None:
        raise ValueError("resolve_keep_count was given none of `keep`, "
                         "`keep_count` or `ratio`.")
    else:
        r = float(ratio)
        if r < 0.0 or r >= 1.0:
            raise ValueError(f"ratio must lie in [0, 1), got {ratio!r}.")
        group_size = out_channels // groups
        n_keep = groups * (group_size - int(group_size * r))

    if n_keep < 1 or n_keep > out_channels:
        given = None if keep is None else len(keep)
        raise ValueError(
            f"the kept count {n_keep} falls outside [1, {out_channels}] "
            f"(keep={given}, keep_count={keep_count}, ratio={ratio}); a layer "
            "must keep at least one channel and cannot keep more than it has.")
    if n_keep % groups:
        raise ValueError(f"a kept count of {n_keep} is not a multiple of the "
                         f"{groups} groups.")
    return n_keep


def check_group_balance(keep, out_channels: int, groups: int) -> None:
    """Raise unless `keep` takes equally many channels from every group.

    An attention value projection is divided into heads by position. A kept
    set whose size divides evenly but whose members do not runs without error
    and silently moves channels between heads, so it is refused here.
    """
    if groups == 1:
        return
    group_size = out_channels // groups
    per_group = [0] * groups
    for idx in keep:
        per_group[int(idx) // group_size] += 1
    if min(per_group) != max(per_group):
        raise ValueError(f"the keep-set draws {per_group} channels from its "
                         f"{groups} groups; every group must keep the same number.")


def select_indices_to_prune(scores: torch.Tensor, target_ratio: float | None = None, *,
                            keep_count: int | None = None,
                            groups: int = 1) -> tuple[list[int], list[int]]:
    """
    Split channel indices into a kept and a removed list by their scores.

    The lowest scores are removed. The number kept comes from
    `resolve_keep_count`, the same rule the cut and the cost model use. Give
    either `target_ratio` or `keep_count`, not both.

    Args:
        scores:       1-D importance scores, larger meaning more important.
        target_ratio: fraction to remove, in [0, 1); 0 keeps everything.
        keep_count:   exact number to keep (exact where a ratio would round).
        groups:       number of equal contiguous groups; each loses the same
                      number of its own lowest-scoring entries.

    Returns:
        ``(keep, prune)``: two ascending lists of Python ints that together
        cover ``range(scores.numel())``.
    """
    if scores.dim() != 1:
        raise ValueError(f"scores must be 1-D, got shape {tuple(scores.shape)}")
    if (target_ratio is None) == (keep_count is None):
        raise ValueError(
            "give exactly one of target_ratio or keep_count (got "
            f"target_ratio={target_ratio!r}, keep_count={keep_count!r}).")
    # Checked here so the message names this function's own argument.
    if target_ratio is not None and not 0.0 <= float(target_ratio) < 1.0:
        raise ValueError(f"target_ratio must lie in [0, 1), got {target_ratio}")

    total = scores.numel()
    n_drop = total - resolve_keep_count(total, keep_count=keep_count,
                                        ratio=target_ratio, groups=groups)
    if n_drop == 0:
        return list(range(total)), []

    if groups > 1:
        size, drop_each = total // groups, n_drop // groups
        dropped = []
        for g in range(groups):
            start = g * size
            order = torch.argsort(scores[start:start + size])
            dropped.extend(start + int(i) for i in order[:drop_each])
        dropped = sorted(dropped)
        return sorted(set(range(total)) - set(dropped)), dropped

    ascending = torch.argsort(scores, descending=False).tolist()
    return sorted(ascending[n_drop:]), sorted(ascending[:n_drop])
