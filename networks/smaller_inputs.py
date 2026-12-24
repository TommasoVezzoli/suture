"""
===============================================================================
File:               smaller_inputs.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The two detectors' dense checkpoints at a smaller input, for
                    the examination's comparison of the pruned operating points
                    with the training-free alternative of feeding the same
                    network fewer pixels (`scripts/smaller_inputs.py`).

                    Deliberately absent from the registry's `_LAZY` table, so
                    nothing that lists the networks sees these specs; a driver
                    names this module as `adapter_module`, which is how a fresh
                    cell finds them. Each spec is its base network's with the
                    input side changed for evaluation and for the cost probe.
                    Every role that would calibrate, choose or repair a plan is
                    refused: plans belong to the checkpoint's own size.

                    The build is the base network's. RF-DETR-Large keeps its
                    704 px build, and its backbone resamples the positional grid
                    to the smaller input (the package's own mechanism), so the
                    network scored is not the one the checkpoint was trained
                    at. YOLO-NAS-Pose-N's anchors follow its feature maps.
===============================================================================
"""
from __future__ import annotations

import dataclasses
import functools

from suture.adapters.registry import ModelSpec, get, register

#: The smaller sides measured, per base network (native: 704 and 640).
SIDES: dict[str, tuple[int, ...]] = {
    "rfdetr_large": (576, 512),
    "yolo_nas_pose_n": (576, 512),
}


def name_of(key: str, px: int) -> str:
    """The registry name of `key` evaluated at a `px`-pixel side."""
    return f"{key}@{px}"


def _refuse(*_args, **_kwargs):
    raise SystemExit("a smaller-input spec evaluates the dense network only; "
                     "calibration, admission and plans belong to the native size.")


def _at(key: str, px: int) -> ModelSpec:
    base = get(key)
    return dataclasses.replace(
        base, name=name_of(key, px), input_size=(1, 3, px, px),
        evaluate=functools.partial(base.evaluate, input_px=px),
        calibrate=_refuse, calibration_stream=None, prunable_set=_refuse,
        calibrate_labelled=None, loss_fn=None, deploy=None, postprocess=None,
        notes=f"{base.name} at {px} px: dense evaluation and cost only")


for _key, _sides in SIDES.items():
    for _px in _sides:
        register(_at(_key, _px))
