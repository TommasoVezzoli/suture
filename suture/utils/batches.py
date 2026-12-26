"""
===============================================================================
File:               batches.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        One batch of network inputs: a tensor, or a mapping of
                    keyword arguments such as a Hugging Face processor returns.
===============================================================================
"""
from __future__ import annotations

from collections.abc import Mapping

import torch

#: Kinds that index or select, and must not be turned into the network's dtype.
_DISCRETE = (torch.int32, torch.int64, torch.bool)


def _map(batch, fn):
    """``batch`` with ``fn`` applied to every tensor it holds."""
    if torch.is_tensor(batch):
        return fn(batch)
    if isinstance(batch, Mapping):
        return {k: fn(v) if torch.is_tensor(v) else v for k, v in batch.items()}
    return batch


def tensors(batch) -> list[torch.Tensor]:
    """The tensors of ``batch``."""
    values = batch.values() if isinstance(batch, Mapping) else [batch]
    return [v for v in values if torch.is_tensor(v)]


def cast(batch, device, dtype):
    """``batch`` on ``device``, in ``dtype`` except for token ids and masks of integers."""
    return _map(batch, lambda t: t.to(device) if t.dtype in _DISCRETE else t.to(device, dtype))


def first(batch, n: int):
    """The first ``n`` samples of ``batch``."""
    return _map(batch, lambda t: t[:n] if t.ndim else t)


def like_noise(batch, seed: int = 0):
    """``batch`` with random values in place of its real ones; token ids stay as they are."""
    generator = torch.Generator().manual_seed(seed)
    return _map(batch, lambda t: torch.randn(t.shape, generator=generator).to(t.device, t.dtype)
                if t.is_floating_point() else t)


def run(model, batch):
    """``model`` on ``batch``, which is moved to the device and dtype of its parameters."""
    weight = next(model.parameters())
    batch = cast(batch, weight.device, weight.dtype)
    return model(**batch) if isinstance(batch, Mapping) else model(batch)
