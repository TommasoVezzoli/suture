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


# Ranking rules that need nothing but the weight, by selection name. A score that
# needs more reaches the cut as explicit keep-sets.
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
        ValueError: `selection` is not in `SCORERS`.
    """
    if selection not in SCORERS:
        raise ValueError(
            f"Unknown selection {selection!r}; the weight-only scorers are "
            f"{sorted(SCORERS)}. Give any other ranking as explicit keep-sets.")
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


def _layer_cuts(c_out: int, *, ratios, keep_points, groups: int = 1
                ) -> list[tuple[float, int]]:
    """The `(ratio, keep_count)` probes for one producer, shared or per width.

    Returns the keep count, not just the ratio: a ratio is a lossy encoding of a
    cut, since `keep -> ratio -> keep` round-trips exactly only when `c_out`
    divides evenly, so the keep count is carried explicitly from here to the plan
    item and the CSV, and `ratio` is kept as a readable label.

    The two grids are different experiments. `ratios` (with `keep_points=None`)
    is a shared grid: every layer is probed at the same fractions, so the table's
    columns line up across layers, but `resolve_keep_count` quantises each
    fraction to the layer's width. `keep_points=K` is a per-layer grid of K evenly
    spaced keep counts in `[1, c_out-1]` (per group when the producer is cut in
    `groups` equal groups), which gives the allocator options that exist on the
    layer and spends the same number of cells per layer whatever its width. The
    grid is the allocator's resolution (`docs/PROTOCOL.md` §2.7), and the
    table records which one it was.
    """
    from suture.algo.scoring import resolve_keep_count

    if c_out < 2:
        return []
    if keep_points is None:
        # The shared grid resolves its keep count here too, so the table records
        # the cut that was made rather than one re-derived from a rounded label.
        out, seen = [], set()
        for r in ratios:
            kp = resolve_keep_count(c_out, ratio=float(r), groups=groups)
            if 1 <= kp < c_out and kp not in seen:
                seen.add(kp)
                out.append((float(r), int(kp)))
        return out
    k = int(keep_points)
    # Evenly spaced keep counts, endpoints excluded (keeping 0 or all is not a
    # cut), per group when the producer is cut in equal groups.
    per = c_out // groups
    if per < 2:
        return []
    keeps = sorted({groups * max(1, min(per - 1, round(per * (i + 1) / (k + 1))))
                    for i in range(k)})
    return [(round(1.0 - kp / c_out, 6), int(kp)) for kp in keeps]
