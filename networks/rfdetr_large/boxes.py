"""
===============================================================================
File:               boxes.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The transformer detector's model-specific half of the COCO
                    box path: build, preprocess, decode. The COCO-generic half
                    is `networks/coco_boxes.py`.

                    Nothing is reimplemented. Preprocessing is `RFDETR.predict`'s
                    (RGB, scaled to [0, 1], a square resize at the config's
                    resolution, ImageNet normalisation) and decoding is the
                    package's own `PostProcess` given the original image sizes,
                    so boxes come back in source pixels.

                    The resize is square, not a letterbox, so the scale that
                    undoes it is per axis. `antialias=False` matches training,
                    and changing it moves AP. The query count comes from the
                    checkpoint, never from the config, and a load that had to
                    reshape a tensor is refused. Predicted labels are already
                    COCO category ids, so no 80/91 remap belongs on this path.
===============================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DEFAULT_NUM_CLASSES = 90
DEFAULT_MAX_DET = 300

# `RFDETR.means` / `RFDETR.stds` (rfdetr/detr.py) — ImageNet, applied after the
# resize and after scaling to [0, 1].
MEANS = [0.485, 0.456, 0.406]
STDS = [0.229, 0.224, 0.225]

_REPO = Path(__file__).resolve().parents[2]


def ensure_rfdetr() -> str:
    """Put the vendored `rfdetr` on `sys.path` and neutralise its import guard.

    `rfdetr/__init__.py` imports a `deprecate` module whose published API does
    not match the one this venv provides, which leaves the whole package
    unreachable. Everything used here is reached through
    `rfdetr.models.lwdetr.build_model_from_config`, bypassing that entry point,
    so the two decorators are shimmed away.

    The package is installed with `pip --no-deps --target` outside the venv so
    it cannot change the venv's own packages, and `utils.vendored` appends it
    to `sys.path` rather than inserting it, for the same reason. Returns the
    package's `__version__`, or 'unknown'.
    """
    import types

    # Raises on a missing directory rather than skipping it: a skip would surface
    # later as a `ModuleNotFoundError` that names the wrong problem.
    from networks.vendored import add_extras_to_path
    add_extras_to_path()
    if 'deprecate' not in sys.modules or not hasattr(
            sys.modules['deprecate'], 'deprecated_class'):
        shim = types.ModuleType('deprecate')
        _noop = lambda *a, **k: (lambda c: c)  # noqa: E731
        shim.deprecated_class = _noop
        shim.deprecated = _noop
        shim.void = lambda *a, **k: None
        sys.modules['deprecate'] = shim
    import rfdetr  # noqa: F401
    return getattr(sys.modules['rfdetr'], '__version__', 'unknown')


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def checkpoint_num_queries(state_dict: dict, group_detr: int) -> int | None:
    """The `num_queries` a checkpoint was trained with, or None if unreadable.

    `LWDETR` packs query embeddings as `nn.Embedding(num_queries * group_detr)`,
    so the count is `query_feat.weight`'s row count divided by `group_detr`.
    Returns None rather than guessing when the tensor is absent or the division
    is not exact; the caller then falls back to the config's value.
    """
    w = state_dict.get('query_feat.weight')
    if w is None or group_detr <= 0:
        return None
    rows = int(w.shape[0])
    return rows // group_detr if rows % group_detr == 0 else None


def build_rfdetr(config: str, *, weights: str | None = None,
                 num_classes: int = DEFAULT_NUM_CLASSES,
                 num_queries: int | None = None, device: str = 'cpu'):
    """The RF-DETR `nn.Module` named by `config`, in eval mode on `device`.

    `weights=None` builds the architecture with random weights, which is enough
    for a question about the graph; any AP needs the public checkpoint, passed
    as `weights`. `build_model_from_config` does not load `pretrain_weights`: it
    reads the field for the head geometry and returns a randomly initialised
    network. The loading is `load_pretrain_weights`, which `RFDETR.__init__`
    calls separately and which is called here too. It needs `trust=True`,
    because the official checkpoint does not load under torch's `weights_only`
    guard.

    `num_queries` defaults to the checkpoint's own, not the config's; with no
    `weights` the config default stands. A value that disagrees with the
    checkpoint is refused, not honoured. Each config fixes its own resolution,
    which is the checkpoint's positional-embedding grid (`RFDETRLargeConfig`:
    704, with 704 // 16 = 44); any other input size resamples that grid and
    changes both the graph and the numbers.

    `config` cannot be derived from a file name. Two published checkpoints are
    called "large": `rf-detr-large-2026.pth` is `RFDETRLargeConfig` (ViT-S/384
    encoder, 256-wide decoder, single P4 projector) and `rf-detr-large.pth` is
    `RFDETRLargeDeprecatedConfig` (ViT-B/768, 384-wide decoder, P3+P5, a
    different convolution graph). Identify a checkpoint from its tensors with
    `thesis/scripts/identify_rfdetr_checkpoint.py` before passing either.

    Raises:
        RuntimeError: a checkpoint tensor had to be reshaped to fit the model.
            A partial load looks like a merely weak detector, so it is refused
            rather than warned about.
    """
    ensure_rfdetr()
    import torch
    import rfdetr.config as C
    from rfdetr.models.lwdetr import build_model_from_config

    state = None
    if weights is not None and num_queries is None:
        state = torch.load(weights, map_location='cpu', weights_only=False)
        state = state.get('model', state) if isinstance(state, dict) else state
        group_detr = int(getattr(getattr(C, config)(), 'group_detr', 1))
        num_queries = checkpoint_num_queries(state, group_detr)

    kw = {} if num_queries is None else {'num_queries': int(num_queries)}
    cfg = getattr(C, config)(pretrain_weights=weights, num_classes=num_classes, **kw)
    m = build_model_from_config(cfg)
    model = m[0] if isinstance(m, tuple) else m

    if weights is not None:
        from rfdetr.models.weights import load_pretrain_weights
        load_pretrain_weights(model, cfg, trust=True)
        # Every checkpoint tensor must have landed at its own shape:
        # `load_pretrain_weights` slices a mismatch and only warns, so a build
        # with too few queries would silently run on a subset of the trained ones.
        if state is None:
            state = torch.load(weights, map_location='cpu', weights_only=False)
            state = state.get('model', state) if isinstance(state, dict) else state
        msd = model.state_dict()
        reshaped = [(k, tuple(v.shape), tuple(msd[k].shape))
                    for k, v in state.items()
                    if k in msd and tuple(msd[k].shape) != tuple(v.shape)]
        if reshaped:
            raise RuntimeError(
                f"{len(reshaped)} checkpoint tensor(s) had to be reshaped to fit "
                f"the model, so this is a partial load: {reshaped[:4]}. Build with "
                f"the checkpoint's own geometry (leave `num_queries=None`) or pass "
                f"the value the checkpoint was trained with.")
    return model.eval().to(device)


# ---------------------------------------------------------------------------
# Preprocessing — `RFDETR.predict`'s own, pinned to a fixed square
# ---------------------------------------------------------------------------
def preprocess_image(path: str, resolution: int):
    """One image -> (CHW float tensor, original (h, w)).

    Identical to `RFDETR.predict`: PIL RGB read, `to_tensor` (which divides by
    255), square resize with `antialias=False`, ImageNet normalisation.
    """
    import torch  # noqa: F401
    from PIL import Image
    from torchvision.transforms import functional as F

    with Image.open(path) as im:
        img = F.to_tensor(im.convert('RGB'))
    orig_h, orig_w = int(img.shape[1]), int(img.shape[2])
    img = F.resize(img, [resolution, resolution], antialias=False)
    img = F.normalize(img, MEANS, STDS)
    return img, (orig_h, orig_w)


# ---------------------------------------------------------------------------
# Decode — the package's own PostProcess, nothing reimplemented
# ---------------------------------------------------------------------------
def _as_outputs(preds) -> dict:
    """Normalise a forward result to `{'pred_logits', 'pred_boxes'}`.

    `build_model_from_config`'s module returns a dict; the export/compiled shims
    return a tuple `(boxes, logits, ...)`. Both are accepted, and only the two
    keys `PostProcess` needs are kept.
    """
    if isinstance(preds, dict):
        out = {'pred_logits': preds['pred_logits'], 'pred_boxes': preds['pred_boxes']}
    elif isinstance(preds, (list, tuple)):
        out = {'pred_logits': preds[1], 'pred_boxes': preds[0]}
    else:
        raise TypeError(f"unexpected forward output {type(preds).__name__}; "
                        f"expected a dict or a (boxes, logits, ...) tuple")
    return out


def decode_boxes(preds, input_hw, orig_shapes, *, conf: float = 0.0,
                 max_det: int = DEFAULT_MAX_DET):
    """Raw model output -> per-image `(boxes_xyxy, scores, labels)` in original image coordinates.

    `input_hw` is accepted for the `coco_boxes` decode contract and unused:
    `PostProcess` maps normalised `cxcywh` straight onto `target_sizes`, so the
    network's input size never enters the box scaling. The resolution is fixed
    at build time, not at decode time, so there is nothing to check it against.

    Detections come back in score order (`topk`), so the store's "top `k` in
    score order" contract holds without a re-sort. Scores below `conf` are
    dropped and at most `max_det` detections are kept per image.
    """
    import torch

    ensure_rfdetr()
    from rfdetr.models.postprocess import PostProcess

    outputs = _as_outputs(preds)
    logits = outputs['pred_logits']
    sizes = torch.as_tensor([[int(h), int(w)] for h, w in orig_shapes],
                            dtype=torch.float32, device=logits.device)
    post = PostProcess(num_select=max_det)
    results = post(outputs, sizes)

    out = []
    for r in results:
        scores = r['scores'].detach().cpu().numpy().astype(np.float32)
        labels = r['labels'].detach().cpu().numpy().astype(np.int64)
        boxes = r['boxes'].detach().cpu().numpy().astype(np.float32)
        keep = np.flatnonzero(scores >= conf)[:max_det]
        out.append((boxes[keep], scores[keep], labels[keep]))
    return out


# ---------------------------------------------------------------------------
# The two callables as one pair
# ---------------------------------------------------------------------------
def adapters(resolution: int) -> dict:
    """`{'preprocess': ..., 'decode': ...}`, ready to splat into `coco_boxes`.

        dump_boxes_from_coco(model, path, **adapters(704))
    """
    return {'preprocess': lambda p: preprocess_image(p, resolution),
            'decode': decode_boxes}
