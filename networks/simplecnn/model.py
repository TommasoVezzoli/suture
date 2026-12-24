"""
===============================================================================
File:               model.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        SimpleCNN, the plain-chain CIFAR-10 classifier: two
                    convolutions, each followed by ReLU and a 2x2 max pool,
                    then three linear layers. 552,714 parameters with ten
                    classes. Every layer feeds exactly one successor, and the
                    flatten before `fc1` is channel-major, so all of its hidden
                    layers can be pruned.

                    The checkpoint is a plain state dict loaded strictly:
                    renaming a layer breaks it.
===============================================================================
"""
from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn


class SimpleCNN(nn.Module):
    """32 and 64 filters of size 3x3, then linear layers of width 128, 64 and `num_classes`."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        layers = OrderedDict(
            conv1=nn.Conv2d(3, 32, 3, padding=1),
            conv2=nn.Conv2d(32, 64, 3, padding=1),
            fc1=nn.Linear(64 * 8 * 8, 128),
            fc2=nn.Linear(128, 64),
            fc3=nn.Linear(64, num_classes),
        )
        for name, layer in layers.items():
            self.add_module(name, layer)
        self.pool = nn.MaxPool2d(2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        maps = images
        for conv in (self.conv1, self.conv2):       # 32x32 -> 16x16 -> 8x8
            maps = self.pool(conv(maps).relu())
        hidden = maps.flatten(start_dim=1)          # 64 channels of 64 positions each
        for dense in (self.fc1, self.fc2):
            hidden = dense(hidden).relu()
        return self.fc3(hidden)
