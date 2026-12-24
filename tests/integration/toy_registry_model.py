"""
===============================================================================
File:               toy_registry_model.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        A tiny registered network, so that the registry's checks
                    can run without a checkpoint, a dataset or a GPU. It holds
                    one of each structure the admission test must tell apart:

                      conv1  one clean consumer and its own BatchNorm: the only
                             prunable layer
                      conv2  read by conv3 and by the residual sum
                      conv3  added into the same sum
                      fc     a prediction layer that nothing reads

                    It lives under `tests/`, outside the package, because it
                    also checks that a spec registered elsewhere reaches a
                    spawned child when the cell names its `adapter_module`.

                    Its "accuracy" is agreement with the dense network's own
                    predictions on a synthetic batch: something for a repair to
                    move, never a result.
===============================================================================
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from suture.adapters.registry import ModelSpec, register
from suture.algo.discovery import conv_prunable_set

INPUT_SIZE = (2, 3, 16, 16)
_N_EVAL = 16


class ToyNet(nn.Module):
    def __init__(self, width: int = 8, num_classes: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        a = F.relu(self.bn1(self.conv1(x)))
        b = F.relu(self.bn2(self.conv2(a)))
        c = self.bn3(self.conv3(b))
        d = F.relu(c + b)                       # conv2 and conv3 are sum-coupled
        return self.fc(d.mean((2, 3)))


def _fixed_batch(n: int, seed: int, device: str = "cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, *INPUT_SIZE[1:], generator=g).to(device)


def build(*, seed: int | None = None, device: str = "cpu") -> nn.Module:
    """The dense network, with BatchNorm statistics away from their initial values.

    Initial statistics (mean 0, variance 1) would hide both a buffer that moved
    during calibration and a score that ignored the normalisation.
    """
    torch.manual_seed(seed or 0)
    model = ToyNet().eval()
    for norm in (model.bn1, model.bn2, model.bn3):
        norm.running_mean.normal_(0.0, 0.2)
        norm.running_var.uniform_(0.5, 1.5)
        norm.num_batches_tracked.fill_(64)
    return model.to(device)


def calibrate(*, n_batches: int, batch_size: int, seed: int = 0,
              device: str = "cpu") -> list[torch.Tensor]:
    return [_fixed_batch(batch_size, 1000 + seed + i, device) for i in range(n_batches)]


@torch.no_grad()
def evaluate(model: nn.Module, *, device: str = "cpu",
             max_samples: int | None = None, split: str = "evaluation") -> dict:
    """Agreement with the dense network's argmax on a fixed synthetic batch.

    The planning role is refused: this network declares no data roles, and
    falling back to the batch it reports on would choose a plan on the reported
    metric. The refusal itself is under test.
    """
    if split != "evaluation":
        raise SystemExit(
            f"_toy declares no {split!r} slice; refusing to fall back to the "
            f"evaluation batch.")
    n = min(_N_EVAL, max_samples) if max_samples else _N_EVAL
    x = _fixed_batch(n, 7, device)
    target = build(device=device)(x).argmax(1)     # the dense model's own labels
    agree = int((model(x).argmax(1) == target).sum())
    return {"metric": agree / n, "n_images": n, "split": split,
            "split_name": "_toy-fixed-batch", "split_sha256": ""}


def prunable_set(model: nn.Module, *, device: str = "cpu",
                 probe_ratio: float = 0.5) -> list[dict]:
    return conv_prunable_set(model, INPUT_SIZE, probe_ratio=probe_ratio, device=device)


def post_bn_fn(model: nn.Module, consumer_name: str):
    from suture.utils.topology import _find_sibling_bn
    parent = consumer_name.rsplit(".", 1)[0] if "." in consumer_name else ""
    bn, _ = _find_sibling_bn(model, consumer_name, parent)
    return bn


SPEC = register(ModelSpec(
    name="_toy",
    task="classification",
    metric_name="accuracy",
    input_size=INPUT_SIZE,
    build=build,
    calibrate=calibrate,
    evaluate=evaluate,
    prunable_set=prunable_set,
    post_bn_fn=post_bn_fn,
    seeds=(None,),
    default_calib_batches=2,
    default_calib_batch=8,
    default_timeout=300.0,
    notes="Test fixture. Its metric is a harness quantity, never a result.",
))

