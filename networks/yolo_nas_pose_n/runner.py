"""
===============================================================================
File:               runner.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The SuperGradients side of YOLO-NAS-Pose-N: building the
                    network from its checkpoint, the COCO keypoint data
                    loaders, the OKS metric with its decoding callback, and
                    the rule that finds the BatchNorm after a consumer.

                    `super_gradients` is imported at the top of this module,
                    so `networks/yolo_nas_pose_n/adapter.py` imports it only
                    inside the functions that need it. Evaluation goes through
                    the registry's one-evaluation-per-process runner, as for
                    every other network.
===============================================================================
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

# The four SuperGradients imports keep this order.
from super_gradients.training import models as sg_models
from super_gradients.common.data_types.enum import StrictLoad
from super_gradients.training.metrics import PoseEstimationMetrics
from super_gradients.training.datasets.pose_estimation_datasets import (
    COCOPoseEstimationDataset, YoloNASPoseCollateFN)
# Decoding: confidence filter, then NMS, then the per-image cap.
from super_gradients.training.models.pose_estimation_models.yolo_nas_pose import \
    YoloNASPosePostPredictionCallback


# Protocol values (docs/PROTOCOL.md, section 2.4); each is a default
# that a caller may override.
DEFAULT_WEIGHTS_PATH = os.path.expanduser(
    "~/.cache/torch/hub/checkpoints/yolo_nas_pose_n_coco_pose.pth")
DEFAULT_DATA_DIR = os.path.expanduser("~/data/coco")
DEFAULT_INPUT_SIZE = 640          # square letterbox side, in pixels
DEFAULT_BATCH_SIZE = 16
DEFAULT_PRE_NMS_CAP = 300         # candidates kept before NMS
DEFAULT_POST_NMS_CAP = 30         # poses kept per image after NMS
DEFAULT_CONF_THRESH = 0.01
DEFAULT_NMS_IOU = 0.7

# Per-keypoint OKS constants of the 17 COCO keypoints, nose first.
COCO_OKS_SIGMAS = np.array([0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079,
                            0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087,
                            0.087, 0.089, 0.089])

# The COCO skeleton as keypoint-index pairs; the dataset class requires it.
COCO_EDGE_LINKS = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6],
                   [5, 6], [5, 7], [5, 11], [6, 8], [6, 12], [7, 9], [8, 10],
                   [11, 12], [11, 13], [12, 14], [13, 15], [14, 16]]


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
def load_yolo_pose_n(weights_path: str | None = None, device: str | None = None,
                     input_size: int = DEFAULT_INPUT_SIZE, verbose: bool = True,
                     num_classes: int = 17) -> nn.Module:
    """Build the dense YOLO-NAS-Pose-N from its checkpoint, in eval mode.

    Loading goes through SuperGradients' `models.get` with
    `strict_load=StrictLoad.ON`: the library remaps the checkpoint's keys,
    takes its EMA weights (which this checkpoint holds), and raises on any
    key or shape mismatch. A bare
    `load_state_dict(strict=False)` would instead skip mismatches silently and
    take the non-EMA weights. The network is then prepared for conversion at
    `input_size` (fusing its reparameterisable blocks) and placed on `device`,
    which defaults to CUDA when present and the CPU otherwise.

    Raises:
        FileNotFoundError: no checkpoint at the path; a randomly initialised
            network is never returned.
        RuntimeError: strict loading failed.
    """
    ckpt = weights_path or DEFAULT_WEIGHTS_PATH
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(
            f"no YOLO-NAS-Pose-N checkpoint at {ckpt!r}; pass weights_path= or "
            f"put the file at DEFAULT_WEIGHTS_PATH. A network with random "
            f"weights is never built in its place.")
    if verbose:
        print(f"building yolo_nas_pose_n from {ckpt} with strict loading",
              flush=True)
    try:
        net = sg_models.get("yolo_nas_pose_n", num_classes=num_classes,
                            checkpoint_path=ckpt, strict_load=StrictLoad.ON)
    except RuntimeError as err:
        raise RuntimeError(
            f"strict loading of {ckpt!r} into yolo_nas_pose_n failed, so the "
            f"network would be partly untrained; stopping here.\n"
            f"SuperGradients reported:\n{err}") from err
    net.prep_model_for_conversion(input_size=[1, 3, input_size, input_size])
    net.eval().to(target)
    return net


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# Datasets already parsed in this process, by (absolute data dir, split, input
# size). The one-evaluation-per-process rule is about evaluations; within one,
# the same annotation file need not be parsed twice.
_DATASETS: dict = {}


def _eval_transforms(side: int) -> list:
    """Letterbox to `side` x `side`, padding bottom-right with grey, then scale to [0, 1]."""
    longest = {"max_height": side, "max_width": side}
    padding = {"min_height": side, "min_width": side,
               "padding_mode": "bottom_right",
               "image_pad_value": [127, 127, 127],
               "mask_pad_value": 1}
    return [{"KeypointsLongestMaxSize": longest},
            {"KeypointsPadIfNeeded": padding},
            {"KeypointsImageStandardize": {"max_value": 255}}]


def build_pose_loader(split: str = "val2017", data_dir: str | None = None,
                      input_size: int = DEFAULT_INPUT_SIZE,
                      batch_size: int = DEFAULT_BATCH_SIZE, num_workers: int = 0,
                      max_samples: int | None = None,
                      indices: Sequence[int] | None = None) -> DataLoader:
    """An unshuffled COCO keypoint loader over `split`, evaluation preprocessing.

    Evaluation on `val2017` and calibration or planning on `train2017` share
    this one builder, so their images are prepared identically: letterbox,
    pad, standardise, nothing random, empty images included. A second
    pipeline could let the calibration data drift away from what the metric
    scores without any error. With no shuffling, a given index always names
    the same image, in every process.

    Select images with either `indices` (an ordered list, as the frozen
    slices in `networks.splits` give) or `max_samples` (the first N), never
    both. `num_workers` is 0 by default: the pass is bound by NMS and the
    metric, and each worker process would import `super_gradients` again.

    Raises:
        ValueError: `indices` and `max_samples` were both given.
        FileNotFoundError: the split's keypoint annotations are absent; no
            other split is ever substituted.
    """
    if indices is not None and max_samples is not None:
        raise ValueError("pass `indices` or `max_samples`, not both: the "
                         "selection must have a single definition.")
    root = data_dir or DEFAULT_DATA_DIR
    ann_rel = f"annotations/person_keypoints_{split}.json"
    ann_path = os.path.join(root, ann_rel)
    if not os.path.isfile(ann_path):
        # Without this check a missing train2017 could end in calibrating on
        # val2017, the split the results are scored on.
        raise FileNotFoundError(
            f"{split!r} keypoint annotations missing at {ann_path}. The "
            f"calibration split is fixed (docs/PROTOCOL.md, section "
            f"2.4) and no other split replaces it; "
            f"thesis/scripts/download_coco_pose.sh fetches it.")

    # The annotation parse dominates a cold start on train2017, and each cell
    # starts cold. `pose_ann_cache` stores the parse across processes, keyed
    # on the file's md5; it holds neither splits nor tensors.
    from networks.yolo_nas_pose_n.pose_ann_cache import install as use_ann_cache
    use_ann_cache()

    # A cell asks for the same dataset more than once (pool-size check,
    # calibration, planning). Reusing the object is safe: the transforms are
    # stateless, the order is fixed, and each caller takes its own `Subset`.
    key = (os.path.abspath(root), split, int(input_size))
    ds = _DATASETS.get(key)
    if ds is None:
        ds = COCOPoseEstimationDataset(
            data_dir=root, images_dir=split, json_file=ann_rel,
            include_empty_samples=True,
            transforms=_eval_transforms(input_size),
            edge_links=COCO_EDGE_LINKS, edge_colors=None, keypoint_colors=None)
        _DATASETS[key] = ds

    if indices is not None:
        ds = Subset(ds, [int(i) for i in indices])
    elif max_samples is not None and max_samples < len(ds):
        ds = Subset(ds, range(int(max_samples)))
    return DataLoader(ds, batch_size=batch_size,
                      collate_fn=YoloNASPoseCollateFN(), num_workers=num_workers)


def build_val_loader(data_dir: str | None = None,
                     input_size: int = DEFAULT_INPUT_SIZE,
                     batch_size: int = DEFAULT_BATCH_SIZE, num_workers: int = 0,
                     max_samples: int | None = None) -> DataLoader:
    """`build_pose_loader` fixed to `val2017`, the evaluation split.

    `max_samples` keeps the first N images; every reported number uses the
    full split (`None`). No plan is ever chosen by its score on this loader,
    at any size, as that would select on the reported metric
    (docs/PROTOCOL.md, section 2.6); sensitivity and planning read
    `train2017` through `build_pose_loader`.
    """
    return build_pose_loader("val2017", data_dir=data_dir, input_size=input_size,
                             batch_size=batch_size, num_workers=num_workers,
                             max_samples=max_samples)


def pose_split_size(split: str, data_dir: str | None = None,
                    input_size: int = DEFAULT_INPUT_SIZE) -> int:
    """Number of images in `split`'s dataset, counted from its annotations.

    `networks.splits.assert_valid` checks a draw against this count rather
    than a hard-coded one, so an incomplete download is caught instead of
    quietly shortening a frozen draw.
    """
    loader = build_pose_loader(split, data_dir=data_dir, input_size=input_size,
                               batch_size=1)
    return len(loader.dataset)


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------
def build_pose_metric(conf_threshold: float = DEFAULT_CONF_THRESH,
                      nms_iou_threshold: float = DEFAULT_NMS_IOU,
                      pre_nms_cap: int = DEFAULT_PRE_NMS_CAP,
                      post_nms_cap: int = DEFAULT_POST_NMS_CAP,
                      num_joints: int = 17, oks_sigmas=None) -> tuple:
    """The decoding callback and a one-element metric list, as a pair.

    The metric decodes with the same callback, so both apply one NMS setting,
    as SuperGradients' own evaluation does. `oks_sigmas` falls back to the
    COCO constants; another skeleton needs its own `num_joints` values.
    """
    decode = YoloNASPosePostPredictionCallback(
        pose_confidence_threshold=conf_threshold, nms_iou_threshold=nms_iou_threshold,
        pre_nms_max_predictions=pre_nms_cap, post_nms_max_predictions=post_nms_cap)
    sigmas = COCO_OKS_SIGMAS if oks_sigmas is None else oks_sigmas
    oks_ap = PoseEstimationMetrics(num_joints=num_joints, oks_sigmas=sigmas,
                                   max_objects_per_image=post_nms_cap,
                                   post_prediction_callback=decode)
    return decode, [oks_ap]


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
# (consumer suffix, BatchNorm suffix): a conv-BN block, and a fused QARepVGG
# block whose re-parameterised conv feeds `post_bn`.
_NORM_AFTER = ((".conv", ".bn"), (".rbr_reparam", ".post_bn"))


def _yolo_consumer_post_bn(model, consumer_name: str):
    """The BatchNorm2d fed by consumer `consumer_name`, or None if there is none.

    Two naming patterns cover the network (`_NORM_AFTER`). The heads' last
    1x1 predictors (`cls_pred`, `reg_pred`, `pose_pred`) have no
    normalisation, so None is the right answer for them and their residual
    is left unweighted. Kept here so that `suture.engine` holds no
    YOLO-NAS naming.
    """
    from suture.utils.modules import get_layer
    for tail, bn_tail in _NORM_AFTER:
        if not consumer_name.endswith(tail):
            continue
        name = consumer_name[: -len(tail)] + bn_tail
        try:
            found = get_layer(model, name)
        except Exception:  # noqa: BLE001  (a missing module just means no BN)
            return None
        return found if isinstance(found, nn.BatchNorm2d) else None
    return None
