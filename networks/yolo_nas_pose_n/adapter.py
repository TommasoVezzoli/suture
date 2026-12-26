"""
===============================================================================
File:               yolo_nas.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        YOLO-NAS-Pose-N on COCO-pose, behind the registry's
                    adapter functions.

                    Nothing new is built here. Each adapter is a thin call into
                    `adapters.yolo_runner`, which carries the SuperGradients
                    loading rule, the COCO-pose loaders with their letterbox
                    convention, and the OKS metric with its NMS configuration.
                    Re-implementing any of them would produce a number that is
                    not this model's AP.

                    This model's AP is never differenced against another
                    network's: the task, the package and the letterbox
                    convention all differ. The registry hands the drivers a
                    `metric_name`, never a shared scale.

                    `super_gradients` is imported lazily, on the first adapter
                    call, so importing the registry stays cheap for the CIFAR
                    classifiers.
===============================================================================
"""

from __future__ import annotations


import torch
import torch.nn as nn

from networks import splits as _splits_module
from suture.adapters.registry import ModelSpec, register
from suture.algo.discovery import conv_prunable_set

INPUT_PX = 640
INPUT_SIZE = (1, 3, INPUT_PX, INPUT_PX)

#: The calibration source (`docs/PROTOCOL.md` §2.4): `train2017`, not `val2017`.
#: The planning slice comes from the same pool, which is what lets sensitivity
#: read labels legitimately. The evaluation split is reached only through
#: `evaluate(split='evaluation')`, via `networks.splits.eval_role_split`.
CALIB_SPLIT = "train2017"


def build(*, seed: int | None = None, device: str = "cpu",
          weights_path: str | None = None) -> nn.Module:
    """The unpruned reference model, via `yolo_runner.load_yolo_pose_n`; `seed` is unused."""
    from networks.yolo_nas_pose_n.runner import load_yolo_pose_n
    return load_yolo_pose_n(weights_path=weights_path, device=device,
                            input_size=INPUT_PX, verbose=False).eval()


def calibrate(*, n_batches: int, batch_size: int, seed: int = 0,
              device: str = "cpu", data_dir: str | None = None,
              draw: int = 0) -> list[torch.Tensor]:
    """The first `n_batches` batches of `calibration_stream`."""
    return list(calibration_stream(n_batches=n_batches, batch_size=batch_size,
                                   seed=seed, device=device, data_dir=data_dir, draw=draw))


def calibration_stream(*, first_batch: int = 0, n_batches: int, batch_size: int,
                       seed: int = 0, device: str = "cpu", data_dir: str | None = None,
                       draw: int = 0):
    """The images of `train2017` in the frozen calibration order, one batch at a
    time from batch `first_batch`.

    The repair reads no annotation: this yields `batch[0]`, the pixels, and
    nothing downstream sees a keypoint. `COCOPoseEstimationDataset` does parse
    `person_keypoints_train2017.json`, because that file enumerates and orders
    the split, so annotations decide which images are drawn and never fit
    anything. Drawing from the training split is what makes the planning slice
    possible; it changes nothing about the repair.

    The draw is fixed, not sampled at call time: `seed` is accepted for the
    adapter contract and unused. `draw` selects a replicate
    (`splits.calibration_order`); 0 is the protocol's. Which images each draw
    holds (the `listed` kind: blocks chosen for representative content), and
    their disjointness from the planning slice, are frozen in `networks.splits`.
    Asking for more images than the pool holds raises `SystemExit`.
    """
    from networks.splits import assert_valid, calibration_order
    from networks.yolo_nas_pose_n.runner import build_pose_loader, pose_split_size

    first = int(first_batch) * int(batch_size)
    n_images = first + int(n_batches) * int(batch_size)
    n_pool = pose_split_size(CALIB_SPLIT, data_dir=data_dir, input_size=INPUT_PX)
    # Asserted rather than assumed (`docs/PROTOCOL.md` §5.2): the pool is not
    # the evaluation split, and the calibration prefix cannot overlap the
    # planning slice.
    assert_valid("yolo_nas_pose_n", n_pool)
    # `frozen_order`, not `calibration_indices`: held-out images past the draw
    # are read by the calibration check and the propagation probes. The repair
    # drivers assert the frozen size themselves (`sensitivity._assert_frozen_calib`).
    order = calibration_order("yolo_nas_pose_n", n_pool, draw=draw)
    if n_images > len(order):
        raise SystemExit(
            f"asked for {n_images} images and the pool {CALIB_SPLIT!r} holds "
            f"{len(order)}.")
    loader = build_pose_loader(CALIB_SPLIT, data_dir=data_dir, input_size=INPUT_PX,
                              batch_size=batch_size, indices=order[first:n_images])
    for bi, batch in enumerate(loader):
        if bi >= n_batches:
            break
        yield batch[0].clone().to(device)


def evaluate(model: nn.Module, *, device: str = "cpu", max_samples: int | None = None,
             data_dir: str | None = None, batch_size: int = 16,
             split: str = "evaluation", input_px: int = INPUT_PX) -> dict:
    """One `Trainer.test`: OKS AP in the network input frame.

    `input_px` is the side of the letterboxed input. Anything but 640 serves
    only the smaller-input comparison (`adapters.smaller_inputs`) and is refused
    on the planning role. OKS is unchanged by the uniform rescaling, since the
    ground-truth joints and areas are rescaled with the image.

    `split` names the data role, and the corpus follows from it:

      ``evaluation``  `val2017`, on which the reported metric is read.
                      `max_samples` bounds it to a deterministic prefix, which is
                      never a reported figure.
      ``planning``    the frozen 1,024-image held-out slice of `train2017`
                      (`networks.splits`), disjoint from the calibration
                      prefix by construction, on which single-layer sensitivity
                      and the operating-point choice are measured.

    The planning role exists to keep plan selection off the reported measure:
    ranking layers on a subset of the evaluation split and then reporting on the
    whole of it selects against that measure (`docs/PROTOCOL.md` §2.6). Labels
    are read on the planning slice, since the OKS metric needs them, and that is
    permitted there. `max_samples` is refused (`SystemExit`) on the planning
    role: its size is frozen protocol, and a truncated slice is a different
    slice.

    Both roles use one loader builder (`build_pose_loader`), because a planning
    measurement taken through a second preprocessing path would differ from the
    metric it predicts for reasons that are not the model.
    """
    from networks.yolo_nas_pose_n.evaluation import create_sg_eval_func
    from networks.splits import (assert_valid, eval_role_split,
                                     planning_indices)
    from networks.yolo_nas_pose_n.runner import (build_pose_loader, build_pose_metric,
                                             build_val_loader, pose_split_size)
    from super_gradients import Trainer

    role_split = eval_role_split("yolo_nas_pose_n", split)
    if input_px != INPUT_PX and split != "evaluation":
        raise SystemExit(f"yolo_nas_pose_n: input_px={input_px} is refused on the "
                         f"{split!r} role; a plan is chosen at 640 px only.")
    prov = None
    if split == "planning":
        if max_samples is not None:
            raise SystemExit(
                "yolo_nas_pose_n: --max-samples is refused on the planning slice. "
                "Its size is frozen protocol (splits.py: n_plan=1024) and a "
                "truncated slice is a different slice — the plan would then be "
                "selected on images the provenance record does not name.")
        n_pool = pose_split_size(CALIB_SPLIT, data_dir=data_dir, input_size=INPUT_PX)
        prov = assert_valid("yolo_nas_pose_n", n_pool)
        loader = build_pose_loader(
            CALIB_SPLIT, data_dir=data_dir, input_size=INPUT_PX,
            batch_size=batch_size,
            indices=planning_indices("yolo_nas_pose_n", n_pool))
    else:
        loader = build_val_loader(data_dir=data_dir, input_size=input_px,
                                  batch_size=batch_size, max_samples=max_samples)
    _, val_metrics = build_pose_metric()
    trainer = Trainer(experiment_name="yolo_nas_pose_registry",
                      ckpt_root_dir="checkpoints")
    res = create_sg_eval_func(trainer, loader, val_metrics)(model)
    return {"metric": float(res["ap"]), "ap": float(res["ap"]),
            "ar": float(res["ar"]), "n_images": len(loader.dataset),
            "split": split, "split_name": role_split,
            "split_sha256": (prov or {}).get("planning_sha256", ""),
            "trainer_test_s": res.get("time"), "input_px": int(input_px)}


def prunable_set(model: nn.Module, *, device: str = "cpu",
                 probe_ratio: float = 0.5, with_rejects: bool = False,
                 depthwise: bool = False, streams: bool = False):
    """Trace, prefilter, then prune-then-forward over the convolutions.

    The same admission test as every other network. It is expensive here: one
    deep copy, one surgery and one 640 px forward per candidate.
    `scripts/sensitivity.py` writes the result out; re-derive it only after a
    wiring change.
    """
    return conv_prunable_set(model, INPUT_SIZE, probe_ratio=probe_ratio,
                             device=device, with_rejects=with_rejects,
                             depthwise=depthwise, streams=streams)


def post_bn_fn(model: nn.Module, consumer_name: str):
    """The consumer's following BatchNorm, by `yolo_runner`'s naming rule."""
    from networks.yolo_nas_pose_n.runner import _yolo_consumer_post_bn
    return _yolo_consumer_post_bn(model, consumer_name)


_POST_CB = None


def postprocess(outputs):
    """The evaluation's own decoding: `build_pose_metric`'s callback, NMS included."""
    global _POST_CB
    if _POST_CB is None:
        from networks.yolo_nas_pose_n.runner import build_pose_metric
        _POST_CB, _ = build_pose_metric()
    return _POST_CB(outputs)


register(ModelSpec(
    name="yolo_nas_pose_n",
    task="pose",
    metric_name="AP",
    input_size=INPUT_SIZE,
    build=build,
    calibrate=calibrate,
    calibration_stream=calibration_stream,
    evaluate=evaluate,
    prunable_set=prunable_set,
    post_bn_fn=post_bn_fn,
    postprocess=postprocess,
    seeds=(None,),
    default_calib_batches=16,      # 16 x 16 = 256 images (docs/PROTOCOL.md §3.1)
    default_calib_batch=16,
    default_timeout=5400.0,
    splits=_splits_module,
    notes="YOLO-NAS-Pose-N, convolutional pose estimator, COCO OKS AP at "
          "640 px.",
))
