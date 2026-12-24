"""
===============================================================================
File:               modules.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Address a submodule by its dotted name: read it with
                    `get_layer`, swap it with `replace_layer`.
===============================================================================
"""
from __future__ import annotations

import torch.nn as nn


def get_layer(model: nn.Module, name: str) -> nn.Module:
    """The submodule of `model` called `name` (a dotted path, as `named_modules` gives)."""
    return model.get_submodule(name)


def replace_layer(model: nn.Module, name: str, layer: nn.Module) -> None:
    """Install `layer` at the dotted path `name` inside `model`, in place."""
    owner_name, _, attr = name.rpartition(".")
    owner = model.get_submodule(owner_name) if owner_name else model
    setattr(owner, attr, layer)
