"""
===============================================================================
File:               plain.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Layers that compute their weight at every call, rewritten as
                    ordinary ones. Weight normalisation, spectral normalisation
                    and weight standardisation derive the weight that runs from
                    the one that is stored. Once training is over that weight is
                    fixed, so the layer is an ordinary convolution or linear map
                    holding it, and can be cut and repaired like any other.

                    `make_plain` reads the weight a layer really applies and
                    replaces the layer only if the ordinary one gives the same
                    output. A layer that does anything else is left as it is,
                    and `algo.discovery` refuses to cut it or a layer it reads.
===============================================================================
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.overrides import TorchFunctionMode

from suture.utils.batches import run
from suture.utils.modules import replace_layer

#: Largest relative difference between a layer and its ordinary form.
_RTOL = 1e-5


def has_own_forward(layer: nn.Module) -> bool:
    """Whether a Conv2d or Linear subclass replaces the computation of its base class."""
    if isinstance(layer, nn.Conv2d):
        return (type(layer).forward is not nn.Conv2d.forward
                or type(layer)._conv_forward is not nn.Conv2d._conv_forward)
    return isinstance(layer, nn.Linear) and type(layer).forward is not nn.Linear.forward


class _AppliedWeights(TorchFunctionMode):
    """Records the weight and bias of the convolutions and linear maps that run under it."""

    def __init__(self):
        super().__init__()
        self.applied: list[tuple] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (F.conv2d, F.linear):
            given = dict(zip(("input", "weight", "bias"), args), **kwargs)
            self.applied.append((given["weight"], given.get("bias")))
        return func(*args, **kwargs)


def _ordinary(layer: nn.Module, weight: torch.Tensor, bias) -> nn.Module | None:
    """A Conv2d or Linear with ``layer``'s geometry that holds ``weight`` and ``bias``."""
    from suture.engine._wiring import new_consumer_like

    fresh = new_consumer_like(layer, bias=bias is not None)
    if fresh.weight.shape != weight.shape:
        return None
    fresh.weight.copy_(weight)
    if bias is not None:
        fresh.bias.copy_(bias)
    return fresh.train(layer.training)


def _same_output(layer: nn.Module, x: torch.Tensor, y) -> bool:
    try:
        got = layer(x)
    except RuntimeError:
        return False
    return (torch.is_tensor(y) and got.shape == y.shape
            and float((got - y).abs().max()) <= _RTOL * max(float(y.abs().max()), 1e-30))


@torch.no_grad()
def make_plain(model: nn.Module, probe: torch.Tensor) -> list[str]:
    """Replace, in place, every layer whose weight is computed at each call.

    ``model`` is in eval mode and runs once on ``probe``. The replacement holds the
    weight that ran, so a training that relied on the reparameterisation cannot be
    resumed from it.

    Returns:
        The paths of the replaced layers.
    """
    # `parametrize.remove_parametrizations` is not used: it edits a class that a deep
    # copy shares with the network it was copied from.
    special = {name: layer for name, layer in model.named_modules()
               if name and isinstance(layer, (nn.Conv2d, nn.Linear))
               and (has_own_forward(layer) or parametrize.is_parametrized(layer))}
    if not special:
        return []
    calls: dict[str, list] = {name: [] for name in special}
    handles = [layer.register_forward_hook(
        lambda _m, args, out, name=name: calls[name].append((args[0], out)))
        for name, layer in special.items()]
    try:
        run(model, probe)
    finally:
        for handle in handles:
            handle.remove()
    done = []
    for name, layer in special.items():
        if not calls[name]:
            continue
        with _AppliedWeights() as seen:
            layer(calls[name][0][0])
        if len(seen.applied) != 1:
            continue
        fresh = _ordinary(layer, *seen.applied[0])
        if fresh is not None and all(_same_output(fresh, x, y) for x, y in calls[name]):
            replace_layer(model, name, fresh)
            done.append(name)
    return done
