"""
===============================================================================
File:               resnet_cifar.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The CIFAR ResNet-20 of He et al. (2015, section 4.2), as
                    used for the CIFAR-10 experiments.

                    Layout, for a 32x32 input:
                      stem      3x3 conv, 3 -> 16 channels, then BN and ReLU
                      layer1    three blocks at 16 channels, 32x32
                      layer2    three blocks at 32 channels, 32x32 -> 16x16
                      layer3    three blocks at 64 channels, 16x16 -> 8x8
                      head      global average pool, then a 64 -> classes linear

                    With 10 classes this is 272,474 parameters. Where a block
                    changes width or resolution, its shortcut is a strided
                    1x1 conv followed by BN (the paper's option B; the paper's
                    own CIFAR models use the parameter-free option A). Every
                    conv is bias-free, since the BN after it supplies the
                    shift.

                    The checkpoints are pickled whole models saved under the
                    module path `models.resnet_cifar`. Unpickling takes the
                    stored attributes and only the methods from here, so the
                    class names, the submodule attribute names and the order
                    of operations in each `forward` must not change.
===============================================================================
"""

from __future__ import annotations

import torch
from torch import nn


def _conv3x3(c_in: int, c_out: int, stride: int) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    """Residual unit: conv-BN-ReLU, conv-BN, add the shortcut, ReLU.

    The shortcut is the identity unless `stride` differs from 1 or the width
    changes, in which case it is a 1x1 conv with the same stride plus a BN.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1) -> None:
        super().__init__()
        width = out_channels
        self.conv1 = _conv3x3(in_channels, width, stride)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = _conv3x3(width, width, 1)
        self.bn2 = nn.BatchNorm2d(width)
        needs_projection = stride != 1 or in_channels != out_channels
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride,
                          bias=False),
                nn.BatchNorm2d(width),
            )
            if needs_projection else nn.Identity()
        )

    def forward(self, x):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h)) + self.shortcut(x)
        return torch.relu(h)


def _stage(c_in: int, c_out: int, depth: int, stride: int) -> nn.Sequential:
    """`depth` blocks; only the first may change width or stride."""
    units = []
    for i in range(depth):
        first = i == 0
        units.append(BasicBlock(c_in if first else c_out, c_out,
                                stride=stride if first else 1))
    return nn.Sequential(*units)


class ResNet20(nn.Module):
    """ResNet-20: stem, three stages of widths 16, 32 and 64, pool, linear."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = _conv3x3(3, 16, 1)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = _stage(16, 16, 3, stride=1)
        self.layer2 = _stage(16, 32, 3, stride=2)
        self.layer3 = _stage(32, 64, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.fc = nn.Linear(in_features=64, out_features=num_classes)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """He-normal convs (fan-out), unit-scale BN, small-normal classifier."""
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(mod, nn.BatchNorm2d):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.01)
                nn.init.zeros_(mod.bias)

    def forward(self, x):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = self.layer3(self.layer2(self.layer1(h)))
        h = torch.flatten(self.avgpool(h), 1)
        return self.fc(h)
