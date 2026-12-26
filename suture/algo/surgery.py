"""
===============================================================================
File:               surgery.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Layer-level building blocks of a structured cut: fold a
                    BatchNorm into the convolution before it, and rebuild a
                    Conv2d, Linear or per-channel norm with a subset of its
                    channels. Every function builds a new module and leaves its
                    arguments untouched. Nothing here scores channels or walks
                    a model; `algo.pruning` does that.
===============================================================================
"""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

# Normalisations that keep running statistics. `algo.pruning._slice_bn` rebuilds
# these (it has to carry the buffers and the train/eval flag); any other
# per-channel norm is handled by `slice_channel_affine_norm` below.
BATCHNORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


# -----------------------------------------------------------------------------
# Construction helpers
# -----------------------------------------------------------------------------

def _conv_like(conv: nn.Conv2d, c_in: int, c_out: int, groups: int | None = None) -> nn.Conv2d:
    """Fresh Conv2d with `conv`'s kernel, stride, padding and its mode, dilation,
    bias flag, device, dtype and (unless given) groups, but `c_in` inputs and
    `c_out` outputs."""
    has_bias = conv.bias is not None
    fresh = nn.Conv2d(in_channels=c_in, out_channels=c_out,
                      kernel_size=conv.kernel_size, stride=conv.stride,
                      padding=conv.padding, dilation=conv.dilation,
                      groups=groups or conv.groups, bias=has_bias,
                      padding_mode=conv.padding_mode)
    return fresh.to(device=conv.weight.device, dtype=conv.weight.dtype)


def _linear_like(fc: nn.Linear, f_in: int, f_out: int) -> nn.Linear:
    """Fresh Linear with `fc`'s bias flag, device and dtype, resized."""
    fresh = nn.Linear(in_features=f_in, out_features=f_out,
                      bias=fc.bias is not None)
    return fresh.to(device=fc.weight.device, dtype=fc.weight.dtype)


def _carry_over(fresh: nn.Module, source: nn.Module, *, rows=None, cols=None) -> nn.Module:
    """Copy `source`'s weight (and bias, if any) into `fresh`.

    `rows` restricts the output axis, which also selects bias entries; `cols`
    restricts the input axis, which leaves the bias whole.
    """
    with torch.no_grad():
        weight, bias = source.weight, source.bias
        if rows is not None:
            weight = weight[rows]
            if bias is not None:
                bias = bias[rows]
        if cols is not None:
            weight = weight[:, cols]
        fresh.weight.copy_(weight)
        if bias is not None:
            fresh.bias.copy_(bias)
    return fresh


# -----------------------------------------------------------------------------
# Convolutions
# -----------------------------------------------------------------------------

def fold_bn_into_conv(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """
    Absorb an inference-mode BatchNorm into the Conv2d that feeds it.

    With s = gamma / sqrt(running_var + eps), the folded layer has

        weight = W * s   (scaled per output channel)
        bias   = (b - running_mean) * s + beta

    where b is the convolution's bias, or zero when it has none.

    Args:
        conv: the convolution in front of `bn`; `bias=False` is allowed.
        bn:   the BatchNorm2d after it. Only its affine parameters and running
              statistics are read, so its train/eval flag is irrelevant.

    Returns:
        A new Conv2d, always with a bias, carrying the folded parameters.
    """
    w = conv.weight.data
    if conv.bias is None:
        b = torch.zeros(w.size(0), device=w.device)
    else:
        b = conv.bias.data

    scale = bn.weight.data / torch.sqrt(bn.running_var + bn.eps)
    new_weight = w * scale.view(-1, 1, 1, 1)
    new_bias = (b - bn.running_mean) * scale + bn.bias.data

    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                      conv.stride, conv.padding, conv.dilation, conv.groups,
                      bias=True, padding_mode=conv.padding_mode)
    fused = fused.to(device=w.device, dtype=w.dtype)
    fused.weight.data = new_weight
    fused.bias.data = new_bias
    return fused


def slice_conv_output(conv: nn.Conv2d, keep_indices: list[int]) -> nn.Conv2d:
    """
    Copy of `conv` restricted to the output channels in `keep_indices`.

    Args:
        conv:         the convolution to cut.
        keep_indices: ascending output-channel indices to keep.

    Returns:
        A new Conv2d with `len(keep_indices)` output channels and the same
        spatial settings; weight rows and bias entries are the kept ones.
    """
    fresh = _conv_like(conv, conv.in_channels, len(keep_indices))
    return _carry_over(fresh, conv, rows=keep_indices)


def is_depthwise(layer: nn.Module) -> bool:
    """Whether ``layer`` is a Conv2d with one filter per channel, reading only it."""
    return (isinstance(layer, nn.Conv2d) and layer.groups > 1
            and layer.groups == layer.in_channels == layer.out_channels)


def slice_depthwise(conv: nn.Conv2d, keep_indices: list[int]) -> nn.Conv2d:
    """
    Copy of a depthwise `conv` restricted to the channels in `keep_indices`.

    Filter ``c`` reads channel ``c`` and nothing else, so the kept channels come
    out exactly as before and there is nothing to repair.

    Args:
        conv:         a convolution for which `is_depthwise` holds.
        keep_indices: ascending channel indices to keep.

    Returns:
        A new depthwise Conv2d with `len(keep_indices)` channels.
    """
    width = len(keep_indices)
    fresh = _conv_like(conv, width, width, groups=width)
    return _carry_over(fresh, conv, rows=keep_indices)


def slice_conv_input(conv: nn.Conv2d, keep_indices: list[int]) -> nn.Conv2d:
    """
    Copy of `conv` restricted to the input channels in `keep_indices`.

    Valid for `groups=1` only: a grouped convolution ties each input channel
    to a group, and an arbitrary subset breaks that assignment.

    Args:
        conv:         the convolution whose input axis shrinks.
        keep_indices: ascending input-channel indices to keep.

    Returns:
        A new Conv2d with `len(keep_indices)` input channels. The bias, which
        does not depend on the inputs, is copied as it is.
    """
    fresh = _conv_like(conv, len(keep_indices), conv.out_channels)
    return _carry_over(fresh, conv, cols=keep_indices)


# -----------------------------------------------------------------------------
# Per-channel normalisations other than BatchNorm
# -----------------------------------------------------------------------------

def slice_channel_affine_norm(norm: nn.Module, keep_indices: list[int]) -> nn.Module | None:
    """Copy of a per-channel affine norm restricted to `keep_indices`.

    Handles the norms without running statistics: `LayerNorm` (including a
    LayerNorm applied over the channels of an NCHW map), `GroupNorm` and
    `RMSNorm`. If such a norm is not resized with its producer, the model
    still builds and only fails, on a shape error, at a later layer.

    The decision rests on the parameters, not on the attribute name: any
    module whose `weight` is one-dimensional is treated as a per-channel affine
    map, whatever it is called (models do name a LayerNorm `bn`).

    A GroupNorm with as many groups as channels is per-channel, and its group
    count follows the kept channels. A GroupNorm with fewer groups keeps its
    group count, which must then divide the number of kept channels.

    Args:
        norm:         the normalisation next to the producer. A BatchNorm is
                      not handled here (see `algo.pruning._slice_bn`), and
                      neither is any module with running statistics.
        keep_indices: channel indices to keep.

    Returns:
        A new module of the same class with `weight`, `bias` and whichever of
        `normalized_shape`, `num_channels`, `num_groups`, `num_features` it has
        resized; or ``None`` when `norm` is not something this function slices.

    Raises:
        ValueError: the group count of a coarser GroupNorm does not divide the
            number of kept channels.
    """
    if isinstance(norm, BATCHNORM_TYPES):
        return None
    gamma = getattr(norm, 'weight', None)
    if gamma is None or gamma.dim() != 1:
        return None
    carries_stats = (getattr(norm, 'running_mean', None) is not None
                     or getattr(norm, 'running_var', None) is not None)
    if carries_stats:
        return None

    n_groups = getattr(norm, 'num_groups', None)
    one_per_group = n_groups is not None and int(n_groups) == int(norm.num_channels)
    if n_groups is not None and not one_per_group:
        if len(keep_indices) % int(n_groups) != 0:
            # Picking a group-compatible keep-set is up to the caller.
            raise ValueError(
                f"slice_channel_affine_norm: {len(keep_indices)} kept channels are "
                f"not a multiple of num_groups={int(n_groups)}; choose a keep-count "
                "the GroupNorm's groups divide.")

    sliced = deepcopy(norm)
    index = torch.as_tensor(list(keep_indices), dtype=torch.long, device=gamma.device)
    width = len(index)
    with torch.no_grad():
        sliced.weight = nn.Parameter(gamma.detach()[index].clone(),
                                     requires_grad=gamma.requires_grad)
        beta = getattr(norm, 'bias', None)
        if beta is not None:
            sliced.bias = nn.Parameter(beta.detach()[index].clone(),
                                       requires_grad=beta.requires_grad)
    # `F.layer_norm` checks the input against `normalized_shape`, so the
    # recorded sizes must follow the parameters.
    if hasattr(sliced, 'normalized_shape'):
        sliced.normalized_shape = (width,)
    if hasattr(sliced, 'num_channels'):
        sliced.num_channels = width
    if one_per_group:
        sliced.num_groups = width
    if hasattr(sliced, 'num_features'):
        sliced.num_features = width
    return sliced


# -----------------------------------------------------------------------------
# Linear layers
# -----------------------------------------------------------------------------

def slice_linear_output(fc: nn.Linear, keep_indices: list[int]) -> nn.Linear:
    """
    Copy of `fc` restricted to the output features in `keep_indices`.

    Args:
        fc:           the layer to cut.
        keep_indices: ascending output-feature indices to keep.

    Returns:
        A new Linear with `len(keep_indices)` outputs.
    """
    fresh = _linear_like(fc, fc.in_features, len(keep_indices))
    return _carry_over(fresh, fc, rows=keep_indices)


def slice_linear_input(fc: nn.Linear, keep_indices: list[int]) -> nn.Linear:
    """
    Copy of `fc` restricted to the input features in `keep_indices`.

    Args:
        fc:           the layer whose input axis shrinks.
        keep_indices: ascending input-feature indices to keep.

    Returns:
        A new Linear with `len(keep_indices)` inputs and the bias unchanged.
    """
    fresh = _linear_like(fc, len(keep_indices), fc.out_features)
    return _carry_over(fresh, fc, cols=keep_indices)
