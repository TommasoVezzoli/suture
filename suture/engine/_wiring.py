"""
===============================================================================
File:               _wiring.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        How a producer's kept channels translate into each
                    consumer's kept inputs. Used by the cut (`algo.pruning`)
                    and by the repair (`engine.compensation`): given a
                    `next_layer_names` entry and the producer's keep-set, these
                    helpers return the consumer's surviving input positions and
                    the matching rows of its im2col patch matrix.

                    A Linear consumer needs no special treatment: its channels
                    are its last axis and its footprint is 1x1, so the patch
                    rows are the channels themselves. `consumer_geometry` is
                    the only function that inspects a module's type.
===============================================================================
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def normalise_consumer_spec(entry, default_length: int) -> dict:
    """Turn a ``next_layer_names`` entry into ``{'name', 'offset', 'length'[, 'patch']}``.

    A plain string names a consumer that reads the whole producer output
    (offset 0, length `default_length`). A dict describes a consumer whose
    input concatenates several producers, through its ``offset`` and
    ``length``. It may also carry ``patch``: the producer's (H, W) where a
    channel-major flatten feeds a Linear, which maps the Linear's ``C*H*W``
    inputs back to ``C`` channels.
    """
    if not isinstance(entry, dict):
        return {"name": entry, "offset": 0, "length": default_length}
    spec = {"name": entry["name"]}
    spec["offset"] = int(entry.get("offset", 0))
    spec["length"] = int(entry.get("length", default_length))
    patch = entry.get("patch")
    if patch is not None:
        spec["patch"] = (int(patch[0]), int(patch[1]))
    return spec


def consumer_keep_abs(spec: dict, keep: Sequence[int], consumer_in_channels: int) -> list[int]:
    """Input channels a consumer keeps once its producer has been cut.

    When the producer is the consumer's entire input this is `keep` itself.
    When the producer fills ``[offset, offset + length)`` of a concatenated
    input, its kept channels become ``offset + keep`` and every channel outside
    that span survives.

    The offsets are read on the consumer's original input axis, so the result
    is only right while no other producer of the same consumer has been cut.
    For a sequence of cuts use `consumer_input_survivors`, which follows the
    axis as it shrinks.
    """
    start, span = spec["offset"], spec["length"]
    if start == 0 and span == consumer_in_channels:
        return list(keep)
    before = list(range(0, start))
    after = list(range(start + span, consumer_in_channels))
    return before + [start + k for k in keep] + after


def consumer_input_survivors(
    present: Sequence[int], offset: int, length: int, keep: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Kept positions on a consumer's current input axis, and the axis after the cut.

    ``present`` lists, in order, the original input-channel indices the
    consumer still has (``range(in_channels)`` if nothing has been cut). The
    producer being cut owns the original channels ``[offset, offset + length)``
    and keeps its filters ``keep``, numbered from 0 within that span.

    Returns ``(keep_abs, new_present)``: the positions on the current axis to
    retain (the argument `slice_conv_input` expects) and the updated
    ``present`` for the next cut. Channels owned by other producers are always
    retained. Following the current axis is what makes several cuts into one
    concatenated input compose; fixed original offsets would point past the
    shortened axis or at the wrong channels.
    """
    kept_filters = {int(k) for k in keep}
    end = offset + length
    keep_abs: list[int] = []
    new_present: list[int] = []
    for position, original in enumerate(present):
        owned = offset <= original < end
        if owned and (original - offset) not in kept_filters:
            continue
        keep_abs.append(position)
        new_present.append(original)
    return keep_abs, new_present


def channel_patch_rows(channels: Sequence[int], kh: int, kw: int) -> list[int]:
    """Rows of an im2col patch matrix that belong to the given input channels.

    `torch.nn.functional.unfold` returns ``[N, C_in*kh*kw, L]`` with the
    channel as the slow index, so channel ``c`` owns rows
    ``c*kh*kw`` to ``(c+1)*kh*kw - 1``. The blocks are returned in the order of
    `channels`, which keeps them aligned with the input axis of
    ``slice_conv_input(consumer, channels)``.

    Args:
        channels: input channels to keep, in any order.
        kh, kw:   the consumer's kernel size; each channel owns ``kh*kw`` rows.
    """
    block = kh * kw
    rows: list[int] = []
    for ch in channels:
        first = int(ch) * block
        rows += range(first, first + block)
    return rows


# -----------------------------------------------------------------------------
# Layer shapes
# -----------------------------------------------------------------------------
# The cut, the Gram accumulation and the write-back all read a layer's shape
# through the two functions below, so the type checks live in one place. A
# Linear is the 1x1 special case of the convolutional layout:
# `channel_patch_rows` with kh = kw = 1 returns its input unchanged.

def consumer_geometry(consumer, patch=None) -> dict:
    """Shape of a consumer as ``{kind, c_in, c_out, kh, kw}``.

    ``kind`` is ``'conv'`` for an ``nn.Conv2d`` and ``'linear'`` for an
    ``nn.Linear``. A Linear treats batch and tokens as samples and extracts no
    patches, so its footprint is 1x1 and its row count equals ``c_in``
    (`docs/METHOD.md` §3).

    ``patch`` is the ``(kh, kw)`` recorded on a flattened edge: a Linear that
    reads a convolution's output through a channel-major flatten sees ``kh*kw``
    features per channel, so it has ``in_features // (kh*kw)`` channels and a
    ``kh x kw`` footprint, and ``channel_patch_rows(keep, kh, kw)`` selects
    exactly the features of each kept channel. Without ``patch`` a Linear is
    1x1.

    Raises:
        TypeError:  any other module type (a transposed or grouped convolution
                    is refused before this point; guessing would mis-slice).
        ValueError: ``patch`` differs from a convolution's kernel, or does not
                    divide a Linear's input width.
    """
    if isinstance(consumer, nn.Linear):
        kh, kw = (1, 1) if patch is None else (int(patch[0]), int(patch[1]))
        n_in = int(consumer.in_features)
        if n_in % (kh * kw):
            raise ValueError(
                f"consumer_geometry: a Linear with {consumer.in_features} inputs "
                f"cannot be read as {kh}x{kw} patches; the flatten is not "
                "channel-major.")
        return {"kind": "linear", "c_in": n_in // (kh * kw),
                "c_out": int(consumer.out_features), "kh": kh, "kw": kw}
    if isinstance(consumer, nn.Conv2d):
        kernel = (int(consumer.kernel_size[0]), int(consumer.kernel_size[1]))
        if patch is not None and tuple(patch) != kernel:
            raise ValueError(
                f"consumer_geometry: patch {tuple(patch)} given for a convolution "
                f"with kernel {kernel}; a convolution is never folded.")
        return {"kind": "conv", "c_in": int(consumer.in_channels),
                "c_out": int(consumer.out_channels), "kh": kernel[0], "kw": kernel[1]}
    raise TypeError(
        f"consumer_geometry: cannot re-slice a {type(consumer).__name__}; only "
        "nn.Conv2d and nn.Linear consumers are supported.")


def new_consumer_like(consumer, *, c_in: int | None = None,
                      c_out: int | None = None, bias: bool = True):
    """New layer of `consumer`'s type and shape, to receive solved parameters.

    The write-back fills in the weights; nothing is copied here. A Conv2d keeps the
    kernel, stride, padding and its mode, dilation and groups of `consumer`;
    device and dtype follow its weight.

    Args:
        consumer:    the already cut consumer to imitate.
        c_in, c_out: input and output widths, defaulting to `consumer`'s.
        bias:        whether the layer has a bias. The repair always fits an
                     intercept, also where the original consumer had none.
    """
    shape = consumer_geometry(consumer)
    n_in = shape["c_in"] if c_in is None else int(c_in)
    n_out = shape["c_out"] if c_out is None else int(c_out)
    placement = {"device": consumer.weight.device, "dtype": consumer.weight.dtype}
    if shape["kind"] == "linear":
        return nn.Linear(n_in, n_out, bias=bias).to(**placement)
    layer = nn.Conv2d(in_channels=n_in, out_channels=n_out,
                      kernel_size=(shape["kh"], shape["kw"]),
                      stride=consumer.stride, padding=consumer.padding,
                      dilation=consumer.dilation, groups=consumer.groups,
                      bias=bias, padding_mode=consumer.padding_mode)
    return layer.to(**placement)


def input_patches(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """The patches ``conv`` reads from ``x``, as ``[N, c_in*kh*kw, positions]``.

    `torch.nn.functional.unfold` pads with zeros by a number, so any other padding
    (``'same'``, ``'valid'``, or a ``padding_mode`` such as ``'reflect'``) is applied
    first, by the amounts the layer itself uses.
    """
    padding = conv.padding
    if conv.padding_mode != "zeros" or isinstance(padding, str):
        mode = "constant" if conv.padding_mode == "zeros" else conv.padding_mode
        x = F.pad(x, conv._reversed_padding_repeated_twice, mode=mode)
        padding = 0
    return F.unfold(x, kernel_size=conv.kernel_size, stride=conv.stride,
                    padding=padding, dilation=conv.dilation)


def patches_at(conv: nn.Conv2d, x: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """`input_patches` at the output positions ``at`` only, without unfolding the rest."""
    x = F.pad(x, conv._reversed_padding_repeated_twice,
              mode="constant" if conv.padding_mode == "zeros" else conv.padding_mode)
    (kh, kw), (sh, sw), (dh, dw) = conv.kernel_size, conv.stride, conv.dilation
    across = (x.shape[-1] - dw * (kw - 1) - 1) // sw + 1
    rows = (at // across * sh)[:, None, None] + dh * torch.arange(kh, device=at.device)[:, None]
    cols = (at % across * sw)[:, None, None] + dw * torch.arange(kw, device=at.device)
    return x[:, :, rows, cols].permute(0, 1, 3, 4, 2).flatten(1, 3)


def producer_out_width(producer) -> int:
    """Number of output channels of a Conv2d or Linear producer.

    Consumer offsets in a plan are measured against this number, so it must be
    ``out_channels`` for a convolution and ``out_features`` for a Linear.

    Raises:
        TypeError: the producer is neither.
    """
    if isinstance(producer, nn.Linear):
        return int(producer.out_features)
    if isinstance(producer, nn.Conv2d):
        return int(producer.out_channels)
    raise TypeError(
        f"producer_out_width: cannot cut a {type(producer).__name__}; only "
        "nn.Conv2d and nn.Linear producers are supported.")
