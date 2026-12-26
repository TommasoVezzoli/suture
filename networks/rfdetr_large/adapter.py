"""
===============================================================================
File:               adapter.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        RF-DETR-Large (the 2026 checkpoint, 704 px) on COCO box AP,
                    behind the registry's adapter functions.

                    Two published checkpoints are called "RF-DETR-Large", and
                    they have different convolution graphs. A file name does
                    not say which; `thesis/scripts/identify_rfdetr_checkpoint.py` reads the
                    tensors. `num_queries` is never passed: `build_rfdetr`
                    reads it off the checkpoint and refuses any load that
                    reshaped a tensor.

                    AP depends on the machine (near-tied scores at
                    `conf=0.0`), so the baseline and every repair variant come
                    from the same machine.

                    No module carries BatchNorm running statistics, and
                    `assert_no_batchnorm` checks that rather than assuming it.
                    So `post_bn_fn` is None, `--varcorr-sigma bn` is refused,
                    and nothing derives a compensator from stored
                    normalisation statistics. Every repair variant is still
                    defined, each reading its moments from the calibration
                    capture (`docs/METHOD.md` §5.1).

                    Nothing is built here. Each adapter calls
                    `adapters.rfdetr_boxes` (build, preprocess, decode) and
                    `networks.coco_boxes` (COCO scoring). No baseline is stored.
===============================================================================
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from networks import splits as _splits_module
from suture.adapters.registry import ModelSpec, register
from suture.algo.discovery import conv_prunable_set, linear_prunable_set

_REPO = Path(__file__).resolve().parents[2]

#: Where COCO lives, and the calibration source (`docs/PROTOCOL.md` §2.5):
#: `train2017`, not `val2017`. The evaluation split is named inside
#: `coco_boxes`, and nothing on the calibration path may point at it.
DEFAULT_COCO_DIR = os.path.expanduser("~/data/coco")
CALIB_SPLIT = "train2017"

#: Every checkpoint this project reads lives in torch's hub cache.
CHECKPOINT_DIR = os.path.expanduser("~/.cache/torch/hub/checkpoints")

#: The registered name, and the key `splits.py` declares.
NAME = "rfdetr_large"


#: `RFDETRLargeConfig`, the 2026 checkpoint: ViT-S/384 encoder, 256-wide decoder,
#: single P4 projector. `rf-detr-large.pth` is also published as "large" but is
#: `RFDETRLargeDeprecatedConfig` (ViT-B/768, P3+P5), a different convolution
#: graph; `thesis/scripts/identify_rfdetr_checkpoint.py` tells them apart from the tensors.
CONFIG = "RFDETRLargeConfig"
#: The checkpoint's own positional grid: 704 // 16 = 44 (1937 = 44^2 + 1 tokens).
#: Any other size makes the backbone resample it, and the numbers are of another model.
INPUT_PX = 704
INPUT_SIZE = (1, 3, INPUT_PX, INPUT_PX)
WEIGHTS = os.path.join(CHECKPOINT_DIR, "rf-detr-large-2026.pth")
CHECKPOINT_URL = "https://storage.googleapis.com/rfdetr/rf-detr-large-2026.pth"
#: The publisher's digest, from `rfdetr/assets/model_weights.py`.
CHECKPOINT_MD5 = "5cb72153541cbcb9aa6efa26222acc75"

#: The decode protocol, and the only one a figure for this network is produced
#: at: `conf = 0.0` with 300 stored detections. COCOeval's own caps stay pinned
#: to `[1, 10, 100]` inside `coco_boxes`, and a cap sweep runs through `max_det`,
#: never through `maxDets`.
EVAL_CONF = 0.0
EVAL_MAX_DET = 300
#: Protocol, not a speed setting: on a GPU the batch shape selects the GEMM or
#: cuDNN kernel, so two batchings of one model differ in the last bits. The
#: baseline, the repair variants and the parity gate share this value, so it
#: changes here or not at all.
EVAL_BATCH = 4


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build(*, seed: int | None = None, device: str = "cpu",
          weights_path: str | None = None) -> nn.Module:
    """The dense reference model in eval mode, with its attention made cuttable
    at the value channels.

    `num_queries` is not passed: `build_rfdetr` derives it from the checkpoint
    and refuses any load that had to reshape a tensor, whereas the config's
    default of 200 queries against this 300-query checkpoint would build a
    different model.

    The 12 encoder self-attentions and the 4 decoder `nn.MultiheadAttention`
    are replaced by `algo.attention`'s modules (`convert_attention`, checked on
    a fixed probe); the deformable cross-attention is left as it is. A missing
    checkpoint raises `FileNotFoundError`; nothing here trains.
    """
    from networks.rfdetr_large.boxes import build_rfdetr
    from suture.algo.attention import convert_attention

    path = weights_path or WEIGHTS
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} is missing. The checkpoint lives in torch's hub cache; "
            f"fetch it from {CHECKPOINT_URL} "
            f"(md5 {CHECKPOINT_MD5}). Nothing here trains.")
    model = build_rfdetr(CONFIG, weights=path, device=device).eval()
    probe = torch.randn(1, 3, INPUT_PX, INPUT_PX,
                        generator=torch.Generator().manual_seed(0)).to(device)
    convert_attention(model, probe)
    return model


def assert_no_batchnorm(model: nn.Module) -> int:
    """Count modules carrying `running_mean`, and refuse to find any.

    That this network has no BatchNorm statistics is checked here rather than
    taken from a document. The projector's `ConvX` blocks can set a `layer_norm`
    flag, so an attribute named `bn` may hold a channel LayerNorm; normalisation
    is classified by what a module carries, never by its attribute name.

    Returns:
        The count, which is 0.

    Raises:
        AssertionError: some module carries `running_mean`, so the architecture
            changed and `post_bn_fn=None` is no longer right.
    """
    n = sum(1 for m in model.modules()
            if getattr(m, "running_mean", None) is not None)
    if n:
        raise AssertionError(
            f"{n} module(s) on rfdetr_large carry `running_mean`. This model is "
            f"registered with post_bn_fn=None on the measured fact that none do; "
            f"the BatchNorm-derived arms would now be defined "
            f"and the spec must be revisited rather than the check relaxed.")
    return n


# ---------------------------------------------------------------------------
# Calibration: label-free, fixed order, from `train2017`
# ---------------------------------------------------------------------------
def calibrate(*, n_batches: int, batch_size: int, seed: int = 0,
              device: str = "cpu", coco_dir: str | None = None,
              ann_file: str | None = None,
              images_dir: str | None = None, draw: int = 0) -> list[torch.Tensor]:
    """The first `n_batches` batches of `calibration_stream`."""
    return list(calibration_stream(n_batches=n_batches, batch_size=batch_size, seed=seed,
                                   device=device, coco_dir=coco_dir, ann_file=ann_file,
                                   images_dir=images_dir, draw=draw))


def calibration_stream(*, first_batch: int = 0, n_batches: int, batch_size: int,
                       seed: int = 0, device: str = "cpu", coco_dir: str | None = None,
                       ann_file: str | None = None, images_dir: str | None = None,
                       draw: int = 0):
    """`train2017` images in the frozen calibration order, preprocessed, one
    batch at a time from batch `first_batch`.

    The repair reads no annotation. `coco_image_list` does parse
    `instances_train2017.json` to enumerate and order the split, so annotations
    decide which images are drawn and never fit anything. The draw is the
    prefix of the sorted COCO image ids that `coco_boxes.coco_image_list`
    defines, in a fixed order and without augmentation, taken through the same
    `rfdetr_boxes.preprocess_image` the evaluation uses: two definitions of "the
    first N images" would let a calibration set drift off the evaluated
    distribution without anything failing.

    `seed` is accepted for the adapter contract and unused: the draw is a
    deterministic prefix, not a sample. `draw` selects a replicate
    (`splits.calibration_order`): 0 is the protocol's, and a replicate is a
    disjoint block of the same frozen order, never a shuffle, so no existing
    number for this network changes.

    `ann_file` and `images_dir` override the pool for a smoke test on a machine
    holding only `val2017`; a run that uses them deviates from the protocol and
    must say so. A missing `train2017` raises `FileNotFoundError`, and asking
    for more images than the pool holds raises `SystemExit`.
    """
    from networks.coco_boxes import coco_image_list
    from networks.rfdetr_large.boxes import preprocess_image
    from networks.splits import assert_valid, calibration_order

    root = coco_dir or DEFAULT_COCO_DIR
    ann = ann_file or os.path.join(root, f"annotations/instances_{CALIB_SPLIT}.json")
    imdir = images_dir or os.path.join(root, CALIB_SPLIT)
    if not os.path.isfile(ann):
        # Fail early: a missing `train2017` must never become a silent fallback
        # to `val2017`, which would calibrate on the evaluation split.
        raise FileNotFoundError(
            f"COCO {CALIB_SPLIT!r} detection annotations not found at {ann}. The "
            f"calibration images are part of the protocol (docs/PROTOCOL.md §2.5) "
            f"and there is no fall-back split.")

    first = int(first_batch) * int(batch_size)
    n_images = first + int(n_batches) * int(batch_size)
    # The whole pool first, so the split assertion sees the measured size rather
    # than a constant, then the frozen prefix (`docs/PROTOCOL.md` §5.2).
    _, _, pool_files, _ = coco_image_list(coco_dir=root, ann_file=ann,
                                          images_dir=imdir, limit=None)
    assert_valid(NAME, len(pool_files))
    # `frozen_order`, not `calibration_indices`: held-out images past the draw
    # are read by the calibration check and the propagation probes. The repair
    # drivers assert the frozen size themselves (`sensitivity._assert_frozen_calib`).
    order = calibration_order(NAME, len(pool_files), draw=draw)
    if n_images > len(order):
        raise SystemExit(
            f"asked for {n_images} images and the calibration pool holds "
            f"{len(order)}.")
    files = [pool_files[i] for i in order[first:n_images]]
    for start in range(0, len(files), batch_size):
        chunk = files[start:start + batch_size]
        yield torch.stack([preprocess_image(f, INPUT_PX)[0] for f in chunk]).to(device)


# ---------------------------------------------------------------------------
# Evaluation: one live COCO box pass per process
# ---------------------------------------------------------------------------
def evaluate(model: nn.Module, *, device: str = "cpu",
             max_samples: int | None = None, coco_dir: str | None = None,
             ann_file: str | None = None, images_dir: str | None = None,
             batch_size: int = EVAL_BATCH, split: str = "evaluation",
             input_px: int = INPUT_PX) -> dict:
    """One `score_boxes_live` pass: box AP in original image pixels.

    `input_px` is the square side the images are resized to. Anything but the
    checkpoint's 704 makes the backbone resample its positional grid, so the
    network scored is another one; it serves only the smaller-input comparison
    (`adapters.smaller_inputs`) and is refused on the planning role.

    `split` names the data role, and the corpus follows from it:

      ``evaluation``  `val2017`, on which the reported metric is read.
      ``planning``    the frozen 1,024-image held-out slice of `train2017`
                      (`networks.splits`), disjoint from the calibration
                      prefix by construction, on which single-layer sensitivity
                      and the operating-point choice are measured
                      (`docs/PROTOCOL.md` §2.6). Labels are read there, which
                      is permitted; reading the evaluation split to choose a
                      plan is not. `max_samples`, `ann_file` and `images_dir`
                      are refused (`SystemExit`) on this role: the slice is
                      frozen protocol.

    The scoring path is `coco_boxes.score_boxes_live` with
    `rfdetr_boxes.adapters()`, the one route to this network's AP.
    `score_boxes_live` shares `iter_predictions` and `_coco_records` with the
    dump path, which is what the parity gate tests.

    `max_samples` bounds evaluation to a prefix of the sorted image ids, which is
    never a reported figure; the baseline is the full 5,000-image pass.

    No detection store is written: the dump path exists for re-scoring one
    forward pass many ways (a cap or confidence sweep), and a cell evaluates
    once and exits.
    """
    from networks.coco_boxes import coco_image_list, score_boxes_live
    from networks.rfdetr_large.boxes import adapters
    from networks.splits import (assert_valid, eval_role_split,
                                     planning_indices)

    role_split = eval_role_split(NAME, split)
    if input_px != INPUT_PX and split != "evaluation":
        raise SystemExit(f"rfdetr: input_px={input_px} is refused on the {split!r} role; "
                         "a plan is chosen at the checkpoint's own size only.")
    prov, indices = None, None
    if split == "planning":
        if max_samples is not None:
            raise SystemExit(
                "rfdetr: --max-samples is refused on the planning slice. Its size "
                "is frozen protocol (splits.py: n_plan=1024) and a truncated slice "
                "is a different slice — the plan would then be selected on images "
                "the provenance record does not name.")
        root = coco_dir or DEFAULT_COCO_DIR
        # The planning slice lives in `train2017`, so that split's own annotation
        # file and image directory are used. A caller's override would point this
        # role at another corpus, so it is refused rather than honoured.
        if ann_file or images_dir:
            raise SystemExit(
                "rfdetr: --ann-file / --images-dir may not be combined with the "
                "planning role. The planning slice is defined as positions into "
                "the sorted ids of "
                f"instances_{CALIB_SPLIT}.json (docs/PROTOCOL.md §5.2); pointing "
                "it at another annotation file would silently rename the slice.")
        ann_file = os.path.join(root, f"annotations/instances_{CALIB_SPLIT}.json")
        images_dir = os.path.join(root, CALIB_SPLIT)
        if not os.path.isfile(ann_file):
            raise FileNotFoundError(
                f"COCO {CALIB_SPLIT!r} detection annotations not found at "
                f"{ann_file}. The planning split is part of the protocol "
                f"(docs/PROTOCOL.md §5.2) and there is no fall-back split.")
        _, _, pool_files, _ = coco_image_list(coco_dir=root, ann_file=ann_file,
                                              images_dir=images_dir, limit=None)
        prov = assert_valid(NAME, len(pool_files))
        indices = planning_indices(NAME, len(pool_files))

    res = score_boxes_live(
        model, coco_dir=coco_dir, ann_file=ann_file, images_dir=images_dir,
        conf=EVAL_CONF, max_det=EVAL_MAX_DET, batch_size=batch_size,
        device=device, limit=max_samples, indices=indices, progress_every=0,
        **adapters(input_px))
    return {"metric": float(res["ap"]), "ap": float(res["ap"]),
            "ap50": float(res["ap50"]), "ap75": float(res["ap75"]),
            "ar": float(res["ar"]), "n_images": int(res["n_images"]),
            "n_results": int(res["n_results"]),
            "split": split, "split_name": role_split,
            "split_sha256": (prov or {}).get("planning_sha256", ""),
            "conf": EVAL_CONF, "max_det": EVAL_MAX_DET,
            "eval_batch_size": int(batch_size), "input_px": int(input_px)}


# ---------------------------------------------------------------------------
# The prunable set: convolutions and `nn.Linear`, both prune-then-forward
# ---------------------------------------------------------------------------
def prunable_set(model: nn.Module, *, device: str = "cpu",
                 probe_ratio: float = 0.5, with_rejects: bool = False,
                 depthwise: bool = False, streams: bool = False):
    """Trace, prefilter, then physically cut and forward, over convolutions and `nn.Linear`.

    Most of this model's parameters sit in `nn.Linear`, so `linear_prunable_set`
    is most of the reach rather than an addition to it. Both call the same
    `admit_prunable`, so "prunable" means the same thing here as on the other
    networks.

    It is expensive: one deep copy, one surgery and one full-size forward per
    candidate. `scripts/sensitivity.py` writes the admitted set out; re-derive it
    only after a wiring change.
    """
    convs = conv_prunable_set(model, INPUT_SIZE, probe_ratio=probe_ratio,
                              device=device, with_rejects=with_rejects,
                              depthwise=depthwise, streams=streams)
    lins = linear_prunable_set(model, INPUT_SIZE, probe_ratio=probe_ratio,
                               device=device, with_rejects=with_rejects,
                               streams=streams)
    if with_rejects:
        return convs[0] + lins[0], convs[1] + lins[1]
    return convs + lins


# ---------------------------------------------------------------------------
# Deployment form and decoding, for the latency readout
# ---------------------------------------------------------------------------
def deploy(model: nn.Module) -> nn.Module:
    """The package's own export mode, in place: the backbone's positional
    embeddings fixed to the input size (DINOv2's antialiased bicubic resize has
    no ONNX operator) and a forward returning `(boxes, logits)` only.

    The outputs are the evaluated forward's `pred_boxes` and `pred_logits`;
    `scripts/latency.py` measures the difference on real images and records it.
    """
    from networks.rfdetr_large.boxes import ensure_rfdetr
    ensure_rfdetr()
    from rfdetr.models.backbone.dinov2 import DinoV2

    for mod in model.modules():
        if isinstance(mod, DinoV2):
            mod.shape = (INPUT_PX, INPUT_PX)
            mod.export()
    model.export()
    return model


def postprocess(outputs) -> list:
    """The evaluation's decoding (`decode_boxes`, the package's `PostProcess`)."""
    from networks.rfdetr_large.boxes import decode_boxes
    n = int(outputs[0].shape[0] if isinstance(outputs, (tuple, list))
            else outputs["pred_boxes"].shape[0])
    return decode_boxes(outputs, (INPUT_PX, INPUT_PX), [(INPUT_PX, INPUT_PX)] * n,
                        conf=EVAL_CONF, max_det=EVAL_MAX_DET)


register(ModelSpec(
    name=NAME,
    task="detection",
    metric_name="AP",
    input_size=INPUT_SIZE,
    build=build,
    calibrate=calibrate,
    calibration_stream=calibration_stream,
    evaluate=evaluate,
    prunable_set=prunable_set,
    selection_boundary="transformer.decoder.ref_point_head.layers.0",
    deploy=deploy,
    postprocess=postprocess,
    # None because no module carries `running_mean` (`assert_no_batchnorm`),
    # which makes `--varcorr-sigma bn` raise here instead of silently degrading.
    post_bn_fn=None,
    seeds=(None,),
    default_calib_batches=128,     # 128 x 4 = 512 images (docs/PROTOCOL.md §3.1)
    default_calib_batch=EVAL_BATCH,
    default_timeout=14400.0,
    splits=_splits_module,
    notes="The transformer detector: plain RF-DETR-Large (2026 checkpoint) at "
          "704 px, COCO box AP. Its dense reference is in "
          "results_final/RESULTS.md under its own row and is never differenced "
          "against another network. AP depends slightly on the "
          "device and the batch size. LayerNorm "
          "throughout, post_bn_fn=None.",
))
