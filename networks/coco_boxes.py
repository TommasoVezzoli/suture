"""
===============================================================================
File:               coco_boxes.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        COCO box scoring: pycocotools `COCOeval` on boxes, plus a
                    dump-once-score-many store, so a threshold or cap sweep
                    re-scores stored predictions rather than re-running the
                    network. Architecture-independent: the per-model half is
                    two callables, `preprocess` and `decode`, supplied by the
                    caller (`networks/rfdetr_large/boxes.py`).

                    Boxes are stored in original image pixels, the frame of
                    `instances_val2017.json`, so the decode undoes the resize
                    before anything is stored.

                    COCOeval's detection caps are pinned to `[1, 10, 100]`.
                    Its `summarize()` reads the `maxDets=100` rows, so any
                    other cap reports AP = -1, a sentinel rather than an
                    error. Sweep the cap through `max_det` instead, which
                    truncates the score-ordered records exactly as COCOeval
                    itself would.

                    A dump re-scores at a confidence at or above its own and
                    at a `max_det` up to its stored `k`. Anything else names
                    detections that were never stored, and raises.

Usage:
    dump_boxes_from_coco(model, path, preprocess=pre, decode=dec)  # fresh process
    score_bbox_dump(load_bbox_dump(path), conf=0.05)               # any number of times
===============================================================================
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from typing import Sequence

import numpy as np

# Schema version, bumped whenever the stored field set changes meaning, so a dump
# written under another schema is refused rather than misread. The stored
# `batch_size` is protocol, not a performance setting: see
# `validate_bbox_dump_against_live`.
BBOX_DUMP_VERSION = 2

_REQUIRED = ('pred_boxes', 'pred_scores', 'pred_labels', 'n_pred', 'image_ids',
             'k', 'conf', 'batch_size', 'ann_file')

DEFAULT_COCO_DIR = os.path.expanduser('~/data/coco')
DEFAULT_ANN = 'annotations/instances_val2017.json'
DEFAULT_IMAGES = 'val2017'

# COCOeval's own per-image caps, pinned to the COCO standard. AP is quoted at
# the last of the three, the only cap `summarize()` reports it at (see the
# header); sweep the cap through `max_det` instead.
COCO_MAX_DETS = (1, 10, 100)


# ---------------------------------------------------------------------------
# The image list, defined once so the store and the live pass agree
# ---------------------------------------------------------------------------
#: Parsed annotation files, within one process, keyed on the absolute path.
_COCO_CACHE: dict = {}

#: Environment variable that bypasses the memo, for the control run that checks
#: the memo changes no metric.
_NO_MEMO_ENV = "suture_NO_ANN_MEMO"


def _parsed_coco(ann: str):
    """`COCO(ann)`, parsed at most once per process.

    One cell enumerates a split up to three times (the calibration draw, the
    planning pool, the scoring pass), and each would otherwise re-parse the whole
    annotation file.

    Sharing one parsed object is safe because of the isolation rule, not because
    of pycocotools: `COCOeval._prepare` writes an `ignore` flag onto the
    ground-truth dicts, so a shared `COCO` is safe only while at most one
    evaluation touches it, and there is exactly one evaluation per fresh process
    (`docs/PROTOCOL.md` §2.1, `run_cell_in_fresh_process`). Nothing is
    written to disk and nothing outlives the cell.

    Setting `suture_NO_ANN_MEMO=1` forces a re-parse on every call. That is the
    control: a cell run with and without it must produce the identical metric.
    """
    from pycocotools.coco import COCO

    if os.environ.get(_NO_MEMO_ENV):
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            return COCO(ann)
    hit = _COCO_CACHE.get(ann)
    if hit is None:
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            hit = _COCO_CACHE[ann] = COCO(ann)
    return hit


def coco_image_list(*, coco_dir: str | None = None, ann_file: str | None = None,
                    images_dir: str | None = None, limit: int | None = None,
                    indices: Sequence[int] | None = None):
    """`(coco, image_ids, files, ann_path)` for a COCO detection split.

    Image order and identity come from the annotation file, sorted by id, so the
    store indexes the same `image_id`s pycocotools scores against and nothing
    has to be matched by filename later. `limit` takes a prefix of the sorted
    ids, which makes a truncated run reproducible rather than dependent on
    directory order.

    `indices` takes an explicit, ordered set of positions into that same sorted
    list; this is how a frozen calibration or planning slice from
    `networks.splits` is realised. It is mutually exclusive with `limit`,
    because two definitions of which images are meant is the ambiguity the split
    module removes.

    The parse is memoised per process (`_parsed_coco`), so the calls one cell
    makes read the annotation file once, and the returned `coco` is an object
    shared within the cell; `_parsed_coco` says why that is safe and describes
    the `suture_NO_ANN_MEMO=1` control.

    Raises:
        ValueError: if both `indices` and `limit` are given.
    """
    if indices is not None and limit is not None:
        raise ValueError("give `indices` or `limit`, not both.")
    root = coco_dir or DEFAULT_COCO_DIR
    ann = os.path.abspath(ann_file or os.path.join(root, DEFAULT_ANN))
    imdir = images_dir or os.path.join(root, DEFAULT_IMAGES)

    coco = _parsed_coco(ann)
    img_ids = sorted(coco.getImgIds())
    if indices is not None:
        img_ids = [img_ids[int(i)] for i in indices]
    elif limit:
        img_ids = img_ids[:int(limit)]
    files = [os.path.join(imdir, coco.loadImgs(i)[0]['file_name']) for i in img_ids]
    return coco, img_ids, files, ann


# ---------------------------------------------------------------------------
# The forward pass, shared by the store and the live score
# ---------------------------------------------------------------------------
def iter_predictions(model, files, *, preprocess, decode, conf: float = 0.0,
                     max_det: int = 300, batch_size: int = 8,
                     device: str | None = None, progress_every: int = 50,
                     n_total: int | None = None):
    """Yield `(boxes_xyxy, scores, labels)` per image, in `files` order.

    Both the dump and the live evaluation ride this generator, so "the store is
    faithful" is a claim about the store alone and not about two independently
    written loops that might decode differently.

    Args:
        preprocess: `path -> (CHW float tensor, (orig_h, orig_w))`.
        decode:     `(preds, input_hw, orig_shapes, conf, max_det) -> list of
                    (boxes_xyxy [n,4] float32, scores [n] float32,
                    labels [n] int64)`, in original image coordinates.

    The per-model contract is exactly those two callables; `rfdetr_boxes.py` is
    the reference implementation.
    """
    import torch

    dev = device or str(next(model.parameters()).device)
    model.eval()
    total = len(files) if n_total is None else n_total
    done = 0
    with torch.no_grad():
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            pairs = [preprocess(f) for f in chunk]
            x = torch.stack([p[0] for p in pairs]).to(dev)
            shapes = [p[1] for p in pairs]
            preds = model(x)
            for boxes, scores, labels in decode(
                    preds, tuple(x.shape[2:]), shapes, conf=conf, max_det=max_det):
                yield (np.asarray(boxes, np.float32),
                       np.asarray(scores, np.float32),
                       np.asarray(labels, np.int64))
                done += 1
            if progress_every and (start // batch_size) % progress_every == 0:
                print(f'  bbox pass: {done}/{total} images', flush=True)


# ---------------------------------------------------------------------------
# Production
# ---------------------------------------------------------------------------
def dump_boxes_from_coco(model, path: str, *, preprocess, decode,
                         coco_dir: str | None = None, ann_file: str | None = None,
                         images_dir: str | None = None, conf: float = 0.0,
                         max_det: int = 300, batch_size: int = 8,
                         device: str | None = None, limit: int | None = None,
                         imgsz: int | None = None, progress_every: int = 50,
                         extra: dict | None = None) -> dict:
    """One forward pass over a COCO split, stored as a compressed `.npz`.

    Call this inside a fresh process, for one model: the one-evaluation-per-
    process rule applies to the dump as to any other evaluation.

    Detections are stored in original image coordinates as `xyxy`, in score
    order, padded to `max_det` with NaN (boxes and scores) and -1 (labels) so
    the store is one rectangular array rather than a ragged object array. Each
    `extra` entry is stored under the key `x_<name>`.

    Returns:
        A summary dict: `path`, `n_images`, `n_pred_total`, `k`, `conf` and
        `params` (the model's parameter count).
    """
    _, img_ids, files, ann = coco_image_list(
        coco_dir=coco_dir, ann_file=ann_file, images_dir=images_dir, limit=limit)

    boxes_l, scores_l, labels_l, npred_l = [], [], [], []
    for boxes, scores, labels in iter_predictions(
            model, files, preprocess=preprocess, decode=decode, conf=conf,
            max_det=max_det, batch_size=batch_size, device=device,
            progress_every=progress_every):
        n = min(int(scores.shape[0]), max_det)
        pad_b = np.full((max_det, 4), np.nan, np.float32)
        pad_s = np.full((max_det,), np.nan, np.float32)
        pad_l = np.full((max_det,), -1, np.int64)
        if n:
            pad_b[:n], pad_s[:n], pad_l[:n] = boxes[:n], scores[:n], labels[:n]
        boxes_l.append(pad_b); scores_l.append(pad_s); labels_l.append(pad_l)
        npred_l.append(n)

    payload = {
        'dump_version': np.int64(BBOX_DUMP_VERSION),
        'pred_boxes':   np.stack(boxes_l).astype(np.float32),
        'pred_scores':  np.stack(scores_l).astype(np.float32),
        'pred_labels':  np.stack(labels_l).astype(np.int64),
        'n_pred':       np.asarray(npred_l, np.int64),
        'image_ids':    np.asarray(img_ids, np.int64),
        # The protocol this store was decoded at, read by the guard in
        # `dump_to_coco_results`.
        'k':            np.int64(max_det),
        'conf':         np.float64(conf),
        # Protocol, not bookkeeping: on a GPU the batch shape selects the
        # GEMM/cuDNN kernel, so two batchings of the same model differ in the
        # last bits. Stored so the live check can reproduce the pass exactly.
        'batch_size':   np.int64(batch_size),
        'imgsz':        np.int64(-1 if imgsz is None else imgsz),
        'ann_file':     np.asarray(ann),
    }
    for key, value in (extra or {}).items():
        payload[f'x_{key}'] = np.asarray(value)

    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    np.savez_compressed(path, **payload)
    summary = {'path': path, 'n_images': len(npred_l),
               'n_pred_total': int(np.sum(npred_l)), 'k': int(max_det),
               'conf': float(conf),
               'params': int(sum(p.numel() for p in model.parameters()))}
    print(f"  bbox dump written: {path} ({summary['n_images']} images, "
          f"{summary['n_pred_total']} detections)", flush=True)
    return summary


def load_bbox_dump(path: str) -> dict:
    """Load a dump written by `dump_boxes_from_coco`, validating its schema.

    Raises:
        ValueError: if the dump's `dump_version` is not `BBOX_DUMP_VERSION`, or
            a field the scorer needs is missing.
    """
    with np.load(path, allow_pickle=False) as z:
        d = {key: z[key] for key in z.files}
    version = int(d.get('dump_version', -1))
    if version != BBOX_DUMP_VERSION:
        raise ValueError(
            f"{path} has dump_version {version}, this code writes/reads "
            f"{BBOX_DUMP_VERSION}. Regenerate it rather than scoring it.")
    missing = [f for f in _REQUIRED if f not in d]
    if missing:
        raise ValueError(f"{path} is missing bbox dump fields {missing}.")
    return d


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _coco_records(image_id: int, boxes, scores, labels, *, thr: float, cap: int,
                  cat_ids=None) -> list[dict]:
    """COCO detection records for one image, `xyxy` pixels -> COCO `xywh`.

    Shared by the store and the live pass, deliberately: the parity gate is a
    claim about the *store*, so the record construction on either side of it has
    to be the same code, not two readings of the same convention.

    `cat_ids`, when given, drops labels the ground truth does not define.
    RF-DETR's own `CocoEvaluator._resolve_category_id` does the same, and a
    record with an unknown `category_id` makes `loadRes` raise rather than score.
    """
    out = []
    n = min(int(np.asarray(scores).shape[0]), cap)
    for j in range(n):
        s = float(scores[j])
        if not np.isfinite(s) or s < thr:
            continue
        cat = int(labels[j])
        if cat_ids is not None and cat not in cat_ids:
            continue
        x1, y1, x2, y2 = (float(v) for v in boxes[j])
        out.append({'image_id': int(image_id), 'category_id': cat,
                    'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': s})
    return out


def dump_to_coco_results(dump: dict, *, conf: float | None = None,
                         max_det: int | None = None, cat_ids=None) -> list[dict]:
    """The stored predictions as COCO box detection records.

    A threshold below the dump's, or a cap above its `k`, names detections the
    store does not contain, so both raise `ValueError` instead of quietly
    scoring a smaller set than the caller asked for. `None` means the dump's
    own value.
    """
    k_stored = int(dump['k'])
    conf_stored = float(dump['conf'])
    cap = k_stored if max_det is None else int(max_det)
    thr = conf_stored if conf is None else float(conf)
    if cap > k_stored:
        raise ValueError(
            f"dump stores only the top {k_stored} detections per image; cannot "
            f"score at max_det={cap}. Re-dump with a larger max_det.")
    if thr < conf_stored - 1e-12:
        raise ValueError(
            f"dump was decoded at conf={conf_stored}; cannot score at {thr}. "
            f"Re-dump with a lower conf.")

    boxes, scores, labels = dump['pred_boxes'], dump['pred_scores'], dump['pred_labels']
    n_pred, image_ids = dump['n_pred'], dump['image_ids']
    out = []
    for i, img_id in enumerate(image_ids):
        n = int(n_pred[i])
        out.extend(_coco_records(int(img_id), boxes[i][:n], scores[i][:n],
                                 labels[i][:n], thr=thr, cap=cap, cat_ids=cat_ids))
    return out


def _summarize(coco, results, img_ids, *, verbose: bool) -> dict:
    """Run COCOeval on boxes at the standard caps and unpack its 12 stats."""
    from pycocotools.cocoeval import COCOeval

    sink = io.StringIO()
    with contextlib.redirect_stdout(sys.stdout if verbose else sink):
        if not results:
            stats = np.zeros(12)
        else:
            dt = coco.loadRes(list(results))
            ev = COCOeval(coco, dt, 'bbox')
            ev.params.imgIds = [int(i) for i in img_ids]
            ev.params.maxDets = list(COCO_MAX_DETS)
            ev.evaluate(); ev.accumulate(); ev.summarize()
            stats = ev.stats
    return {'ap': float(stats[0]), 'ap50': float(stats[1]), 'ap75': float(stats[2]),
            'ap_small': float(stats[3]), 'ap_medium': float(stats[4]),
            'ap_large': float(stats[5]),
            'ar1': float(stats[6]), 'ar10': float(stats[7]), 'ar': float(stats[8]),
            'ar_small': float(stats[9]), 'ar_medium': float(stats[10]),
            'ar_large': float(stats[11])}


def score_bbox_dump(dump: dict, *, ann_file: str | None = None,
                    conf: float | None = None, max_det: int | None = None,
                    img_ids=None, restrict_to_gt_categories: bool = True,
                    verbose: bool = False) -> dict:
    """Box AP/AR of a stored dump, computed by pycocotools' own COCOeval.

    Pure NumPy over the stored arrays: it needs no GPU and no images. The
    annotation file defaults to the one the dump records, and `img_ids`
    restricts the evaluation to those images (default: every stored image).

    `max_det` truncates the store before scoring and must not exceed its `k`.
    It is also how a detection-cap sweep is run, since COCOeval's own caps are
    pinned to the COCO standard for the reason in the header.
    """
    from pycocotools.coco import COCO

    ann = ann_file or str(dump['ann_file'])
    sink = io.StringIO()
    with contextlib.redirect_stdout(sys.stdout if verbose else sink):
        coco = COCO(ann)
    cat_ids = set(coco.getCatIds()) if restrict_to_gt_categories else None
    results = dump_to_coco_results(dump, conf=conf, max_det=max_det, cat_ids=cat_ids)
    ids = [int(i) for i in (img_ids if img_ids is not None else dump['image_ids'])]

    out = _summarize(coco, results, ids, verbose=verbose)
    out.update({'n_images': len(ids), 'n_results': len(results),
                'conf': float(dump['conf']) if conf is None else float(conf),
                'max_det': int(dump['k']) if max_det is None else int(max_det)})
    return out


def score_boxes_live(model, *, preprocess, decode, coco_dir: str | None = None,
                     ann_file: str | None = None, images_dir: str | None = None,
                     conf: float = 0.0, max_det: int = 300, batch_size: int = 8,
                     device: str | None = None, limit: int | None = None,
                     indices: Sequence[int] | None = None,
                     restrict_to_gt_categories: bool = True,
                     progress_every: int = 50, verbose: bool = False) -> dict:
    """Box AP/AR of a fresh forward pass, scored without writing a store.

    This is the reference the dump is gated against. It shares the decode
    (`iter_predictions`) and the record builder (`_coco_records`) with the dump
    path and differs from it in one respect only: nothing is written to disk and
    re-read, which is exactly what `validate_bbox_dump_against_live` tests.
    """
    coco, img_ids, files, _ = coco_image_list(
        coco_dir=coco_dir, ann_file=ann_file, images_dir=images_dir, limit=limit,
        indices=indices)
    cat_ids = set(coco.getCatIds()) if restrict_to_gt_categories else None

    results, n_pred_total = [], 0
    for img_id, (boxes, scores, labels) in zip(img_ids, iter_predictions(
            model, files, preprocess=preprocess, decode=decode, conf=conf,
            max_det=max_det, batch_size=batch_size, device=device,
            progress_every=progress_every)):
        n = min(int(scores.shape[0]), max_det)
        n_pred_total += n
        results.extend(_coco_records(img_id, boxes[:n], scores[:n], labels[:n],
                                     thr=conf, cap=max_det, cat_ids=cat_ids))

    out = _summarize(coco, results, img_ids, verbose=verbose)
    out.update({'n_images': len(img_ids), 'n_results': len(results),
                'n_pred_total': n_pred_total, 'conf': float(conf),
                'max_det': int(max_det)})
    return out


# ---------------------------------------------------------------------------
# The parity gate
# ---------------------------------------------------------------------------
def validate_bbox_dump_against_live(dump_path: str, model, *, preprocess, decode,
                                    limit: int = 200, conf: float | None = None,
                                    max_det: int | None = None,
                                    coco_dir: str | None = None,
                                    images_dir: str | None = None,
                                    verbose: bool = False) -> dict:
    """Score a stored dump and a freshly decoded live pass over the same images.

    The parity gate of the dump path: `d_ap` and `d_ar` must be exactly 0.0
    before any number from this path is believed.

    Every setting of the live pass is taken from the dump, `batch_size`
    included. On a GPU the batch shape selects the GEMM/cuDNN kernel, so two
    batchings of one model differ in the last bits; with `conf=0.0` and 300
    detections an image, a few near-tied scores reorder and AP moves. On a CPU
    two batchings can agree bit for bit, so a CPU run of this gate does not
    exercise that failure. Batch size is protocol on this path, not a speed
    setting.

    The live pass re-runs the forward, so a non-zero delta is one of three
    distinguishable things: a store bug (the padding, the `n_pred` bookkeeping,
    the float32 round-trip), a non-deterministic forward (the same model scoring
    differently twice), or a protocol mismatch, which taking `conf`, `k` and
    `batch_size` from the dump rules out.

    `limit` is a prefix of the sorted image ids, so the live pass covers exactly
    the images the stored comparison is restricted to. `conf` and `max_det`
    apply to the stored side only; the live pass always runs at the dump's own.

    Returns:
        A dict with `ok`, the stored and live AP and AR with their deltas
        `d_ap` and `d_ar`, the image and result counts, and the dump's `conf`,
        `max_det` and `batch_size`.
    """
    dump = load_bbox_dump(dump_path)
    ids = [int(i) for i in dump['image_ids'][:limit]]
    ann = str(dump['ann_file'])
    dump_conf, dump_k = float(dump['conf']), int(dump['k'])
    dump_bs = int(dump['batch_size'])

    stored = score_bbox_dump(dump, conf=conf, max_det=max_det, img_ids=ids,
                             verbose=verbose)
    live = score_boxes_live(model, preprocess=preprocess, decode=decode,
                            ann_file=ann, coco_dir=coco_dir, images_dir=images_dir,
                            conf=dump_conf, max_det=dump_k,
                            batch_size=int(dump['batch_size']), limit=len(ids),
                            progress_every=0, verbose=verbose)

    d_ap = stored['ap'] - live['ap']
    d_ar = stored['ar'] - live['ar']
    ok = (d_ap == 0.0) and (d_ar == 0.0)
    print(f"  dump  AP {stored['ap']:.6f}  AR {stored['ar']:.6f}  "
          f"({stored['n_results']} results)\n"
          f"  live  AP {live['ap']:.6f}  AR {live['ar']:.6f}  "
          f"({live['n_results']} results)\n"
          f"  delta AP {d_ap:+.2e}  AR {d_ar:+.2e}  ->  "
          f"{'OK' if ok else 'MISMATCH'}", flush=True)
    return {'ok': ok, 'ap_dump': stored['ap'], 'ap_live': live['ap'], 'd_ap': d_ap,
            'ar_dump': stored['ar'], 'ar_live': live['ar'], 'd_ar': d_ar,
            'n_images': len(ids), 'n_results_dump': stored['n_results'],
            'n_results_live': live['n_results'],
            'conf': dump_conf, 'max_det': dump_k, 'batch_size': dump_bs}
