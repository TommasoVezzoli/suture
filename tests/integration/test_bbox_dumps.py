"""
Tests for networks.coco_boxes — the COCO bbox scoring path (B1).

The load-bearing claim is the same one `test_dumps.py` makes for the pose
store, restated for boxes: scoring a dump is not an approximation of the
evaluation, it is the same computation with the forward pass cached. Here that
is testable without COCO, because both paths reduce to pycocotools' COCOeval
over records built by the same function — so a synthetic three-image annotation
file exercises the whole claim, parity gate included.

Also covered: the store's padding and `n_pred` bookkeeping, the xyxy -> xywh
convention change at the COCO boundary, the category filter that keeps
`loadRes` from raising on a label the ground truth does not define, the two
different caps (`max_det` on the store, `maxDets` on the metric), and the
protocol guards that make an unanswerable re-score raise instead of lying.

Run with: python -m pytest tests/integration/test_bbox_dumps.py -v
"""

import json
import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from networks.coco_boxes import (
    BBOX_DUMP_VERSION, _coco_records, coco_image_list, dump_boxes_from_coco,
    dump_to_coco_results, load_bbox_dump, score_bbox_dump, score_boxes_live,
    validate_bbox_dump_against_live,
)

# --- synthetic COCO ---------------------------------------------------------

IMG_H, IMG_W = 100, 120
N_IMAGES = 3

# Per-image detections, `(x1, y1, x2, y2, score, label)`, in score order.
# Image 0: one exact hit on its GT plus a false positive of another category.
# Image 1: one loose hit (IoU ~0.5) on its GT.
# Image 2: nothing to find and nothing predicted, so the store's empty-image
#          path is on the tested route rather than assumed to work.
DETS = {
    0: [(10.0, 10.0, 30.0, 30.0, 0.90, 1), (50.0, 50.0, 60.0, 60.0, 0.40, 2)],
    1: [(10.0, 10.0, 30.0, 24.0, 0.80, 1)],
    2: [],
}


def _write_coco(tmpdir) -> str:
    """A three-image `instances`-style annotation file."""
    images = [{'id': 100 + i, 'file_name': f'{i:012d}.jpg',
               'height': IMG_H, 'width': IMG_W} for i in range(N_IMAGES)]
    # GT boxes are COCO xywh; images 0 and 1 hold one object each, image 2 none.
    anns = [
        {'id': 1, 'image_id': 100, 'category_id': 1,
         'bbox': [10.0, 10.0, 20.0, 20.0], 'area': 400.0, 'iscrowd': 0},
        {'id': 2, 'image_id': 101, 'category_id': 1,
         'bbox': [10.0, 10.0, 20.0, 20.0], 'area': 400.0, 'iscrowd': 0},
    ]
    cats = [{'id': 1, 'name': 'a', 'supercategory': 'x'},
            {'id': 2, 'name': 'b', 'supercategory': 'x'}]
    path = os.path.join(tmpdir, 'instances_synth.json')
    with open(path, 'w') as fh:
        json.dump({'images': images, 'annotations': anns, 'categories': cats}, fh)
    return path


class _IdentityModel(nn.Module):
    """Hands the batch straight to the decode, so the index the preprocess
    stamped into each image survives the forward and the stub decode is
    deterministic per image without needing real pixels."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))    # so `.parameters()` is non-empty

    def forward(self, x):
        return x


def _preprocess(path: str):
    """Stamp the image's index into a 1x1x1 tensor; report the original size."""
    idx = int(os.path.basename(path).split('.')[0])
    return torch.full((1, 1, 1), float(idx)), (IMG_H, IMG_W)


def _decode(preds, input_hw, orig_shapes, *, conf=0.0, max_det=300):
    out = []
    for i in range(preds.shape[0]):
        rows = DETS[int(preds[i, 0, 0, 0].item())]
        rows = [r for r in rows if r[4] >= conf][:max_det]
        boxes = np.asarray([r[:4] for r in rows], np.float32).reshape(-1, 4)
        scores = np.asarray([r[4] for r in rows], np.float32)
        labels = np.asarray([r[5] for r in rows], np.int64)
        out.append((boxes, scores, labels))
    return out


ADAPTERS = {'preprocess': _preprocess, 'decode': _decode}


@pytest.fixture()
def coco_ann(tmp_path):
    return _write_coco(str(tmp_path))


@pytest.fixture()
def dumped(tmp_path, coco_ann):
    model = _IdentityModel()
    path = str(tmp_path / 'synth.npz')
    dump_boxes_from_coco(model, path, ann_file=coco_ann, images_dir=str(tmp_path),
                         max_det=10, conf=0.0, batch_size=2, progress_every=0,
                         **ADAPTERS)
    return path


# --- the image list ---------------------------------------------------------

def test_image_list_is_sorted_ids_and_limit_is_a_prefix(coco_ann, tmp_path):
    _, ids, files, ann = coco_image_list(ann_file=coco_ann, images_dir=str(tmp_path))
    assert ids == [100, 101, 102]
    assert [os.path.basename(f) for f in files] == [f'{i:012d}.jpg' for i in range(3)]
    assert os.path.isabs(ann)
    _, ids2, _, _ = coco_image_list(ann_file=coco_ann, images_dir=str(tmp_path), limit=2)
    assert ids2 == [100, 101]


# --- the store --------------------------------------------------------------

def test_dump_roundtrip_stores_counts_padding_and_protocol(dumped):
    d = load_bbox_dump(dumped)
    assert int(d['dump_version']) == BBOX_DUMP_VERSION
    assert int(d['batch_size']) == 2
    assert list(d['image_ids']) == [100, 101, 102]
    assert list(d['n_pred']) == [2, 1, 0]
    assert d['pred_boxes'].shape == (3, 10, 4)
    assert int(d['k']) == 10 and float(d['conf']) == 0.0
    # Real detections land in score order; the tail is NaN / -1, never zero —
    # a zero-padded box is a valid box at the origin and would be scored.
    assert d['pred_scores'][0, 0] == pytest.approx(0.90)
    assert d['pred_scores'][0, 1] == pytest.approx(0.40)
    assert np.isnan(d['pred_scores'][0, 2:]).all()
    assert np.isnan(d['pred_boxes'][2]).all()
    assert (d['pred_labels'][1, 1:] == -1).all()


def test_load_refuses_a_stale_schema(tmp_path, dumped):
    d = load_bbox_dump(dumped)
    d['dump_version'] = np.int64(BBOX_DUMP_VERSION + 1)
    bad = str(tmp_path / 'stale.npz')
    np.savez_compressed(bad, **d)
    with pytest.raises(ValueError, match='dump_version'):
        load_bbox_dump(bad)


def test_load_refuses_a_missing_field(tmp_path, dumped):
    d = load_bbox_dump(dumped)
    d.pop('pred_labels')
    bad = str(tmp_path / 'short.npz')
    np.savez_compressed(bad, **d)
    with pytest.raises(ValueError, match='pred_labels'):
        load_bbox_dump(bad)


# --- the COCO boundary ------------------------------------------------------

def test_records_convert_xyxy_to_xywh():
    rec = _coco_records(7, np.asarray([[10.0, 20.0, 30.0, 50.0]], np.float32),
                        np.asarray([0.5], np.float32), np.asarray([1]),
                        thr=0.0, cap=10)
    assert rec == [{'image_id': 7, 'category_id': 1,
                    'bbox': [10.0, 20.0, 20.0, 30.0], 'score': 0.5}]


def test_records_drop_labels_the_ground_truth_does_not_define():
    boxes = np.asarray([[0.0, 0.0, 1.0, 1.0]] * 2, np.float32)
    scores = np.asarray([0.9, 0.8], np.float32)
    labels = np.asarray([1, 99])
    assert len(_coco_records(7, boxes, scores, labels, thr=0.0, cap=10)) == 2
    kept = _coco_records(7, boxes, scores, labels, thr=0.0, cap=10, cat_ids={1, 2})
    assert [r['category_id'] for r in kept] == [1]


def test_records_skip_the_nan_padding():
    boxes = np.asarray([[0.0, 0.0, 1.0, 1.0], [np.nan] * 4], np.float32)
    scores = np.asarray([0.9, np.nan], np.float32)
    assert len(_coco_records(7, boxes, scores, np.asarray([1, -1]),
                             thr=0.0, cap=10)) == 1


# --- the protocol guards ----------------------------------------------------

def test_scoring_below_the_dumps_confidence_raises(tmp_path, coco_ann):
    model = _IdentityModel()
    path = str(tmp_path / 'conf.npz')
    dump_boxes_from_coco(model, path, ann_file=coco_ann, images_dir=str(tmp_path),
                         max_det=10, conf=0.5, progress_every=0, **ADAPTERS)
    d = load_bbox_dump(path)
    with pytest.raises(ValueError, match='cannot score at'):
        dump_to_coco_results(d, conf=0.1)
    dump_to_coco_results(d, conf=0.7)          # raising the threshold is free


def test_scoring_above_the_stored_cap_raises(dumped):
    d = load_bbox_dump(dumped)
    with pytest.raises(ValueError, match='top 10 detections'):
        dump_to_coco_results(d, max_det=11)
    dump_to_coco_results(d, max_det=10)


# --- the claim --------------------------------------------------------------

def test_dump_and_live_agree_exactly(dumped, coco_ann, tmp_path):
    """The parity gate, on synthetic data: `d_ap = d_ar = 0.0` exactly."""
    res = validate_bbox_dump_against_live(
        dumped, _IdentityModel(), images_dir=str(tmp_path), **ADAPTERS)
    assert res['d_ap'] == 0.0 and res['d_ar'] == 0.0
    assert res['ok'] is True
    assert res['n_results_dump'] == res['n_results_live'] == 3
    # A gate that passes because both sides are empty proves nothing.
    assert res['ap_dump'] > 0.0


def test_live_and_stored_scores_match_field_for_field(dumped, coco_ann, tmp_path):
    stored = score_bbox_dump(load_bbox_dump(dumped))
    live = score_boxes_live(_IdentityModel(), ann_file=coco_ann,
                            images_dir=str(tmp_path), max_det=10, conf=0.0,
                            progress_every=0, **ADAPTERS)
    for key in ('ap', 'ap50', 'ap75', 'ar', 'ar_medium', 'n_results'):
        assert stored[key] == live[key], key


def test_a_confidence_filter_changes_the_score_the_way_a_redump_would(dumped,
                                                                     coco_ann,
                                                                     tmp_path):
    """Re-scoring at a higher threshold must equal decoding at it in the first
    place — that equality is the whole reason the store is allowed to be
    re-scored rather than re-run."""
    filtered = score_bbox_dump(load_bbox_dump(dumped), conf=0.5)
    live = score_boxes_live(_IdentityModel(), ann_file=coco_ann,
                            images_dir=str(tmp_path), max_det=10, conf=0.5,
                            progress_every=0, **ADAPTERS)
    assert filtered['ap'] == live['ap']
    assert filtered['n_results'] == live['n_results'] == 2


def test_the_cap_sweep_runs_through_the_store_not_the_metric(dumped, coco_ann,
                                                             tmp_path):
    """A detection cap is applied by truncating the score-ordered records, which
    is what COCOeval's own `maxDets` does — so capping the store at 1 must equal
    decoding at `max_det=1` in the first place."""
    capped = score_bbox_dump(load_bbox_dump(dumped), max_det=1)
    live = score_boxes_live(_IdentityModel(), ann_file=coco_ann,
                            images_dir=str(tmp_path), max_det=1, conf=0.0,
                            progress_every=0, **ADAPTERS)
    assert capped['ap'] == live['ap']
    assert capped['n_results'] == live['n_results'] == 2   # image 0's FP is cut


def test_the_metric_caps_are_pinned_to_the_coco_standard(dumped):
    """pycocotools' `summarize()` reads the AP rows at a hard-coded
    `maxDets=100` and returns the sentinel -1 when `params.maxDets` does not
    contain it. Pinning the caps is what keeps that sentinel off this path, so
    the pin is asserted rather than trusted."""
    from networks.coco_boxes import COCO_MAX_DETS
    assert COCO_MAX_DETS == (1, 10, 100)
    scored = score_bbox_dump(load_bbox_dump(dumped))
    assert scored['ap'] > 0.0
    assert all(scored[k] != -1.0 for k in ('ap', 'ap50', 'ap75', 'ar'))


def test_scoring_a_subset_of_images(dumped):
    d = load_bbox_dump(dumped)
    sub = score_bbox_dump(d, img_ids=[100])
    assert sub['n_images'] == 1
    assert score_bbox_dump(d)['n_images'] == 3


def test_the_gate_reruns_the_live_pass_at_the_dumps_batch_size(tmp_path, coco_ann):
    """The live side must reproduce the dump's batching, not fall back to its own
    default.

    On a GPU the batch shape can select another kernel and move the score in the
    fourth decimal, so a dump and its check must use the same one. A CPU gives
    identical results for both, which is why the batch size itself is asserted
    and not the score.
    """
    seen: list[int] = []

    def _recording_decode(preds, input_hw, orig_shapes, *, conf=0.0, max_det=300):
        seen.append(int(preds.shape[0]))
        return _decode(preds, input_hw, orig_shapes, conf=conf, max_det=max_det)

    path = str(tmp_path / 'bs.npz')
    dump_boxes_from_coco(_IdentityModel(), path, ann_file=coco_ann,
                         images_dir=str(tmp_path), max_det=10, conf=0.0,
                         batch_size=1, progress_every=0,
                         preprocess=_preprocess, decode=_recording_decode)
    assert seen == [1, 1, 1]          # three images, one at a time
    assert int(load_bbox_dump(path)['batch_size']) == 1

    seen.clear()
    res = validate_bbox_dump_against_live(
        path, _IdentityModel(), images_dir=str(tmp_path),
        preprocess=_preprocess, decode=_recording_decode)
    # Without the fix these are [3] — score_boxes_live's own default of 8,
    # truncated to the three available images.
    assert seen == [1, 1, 1]
    assert res['batch_size'] == 1
    assert res['d_ap'] == 0.0 and res['d_ar'] == 0.0


def test_checkpoint_num_queries_reads_the_packing():
    """`LWDETR` packs queries as `nn.Embedding(num_queries * group_detr)`, so the
    trained count is recoverable from the tensor alone.

    A `[3900, 256]` tensor with `group_detr` 13 is 300 queries, and a
    config's default may disagree with the checkpoint it loads. No checkpoint is
    needed to test the arithmetic that prevents building at the wrong count.
    """
    import torch
    from networks.rfdetr_large.boxes import checkpoint_num_queries

    sd = {'query_feat.weight': torch.zeros(3900, 256)}
    assert checkpoint_num_queries(sd, 13) == 300
    assert checkpoint_num_queries({'query_feat.weight': torch.zeros(2600, 256)}, 13) == 200
    # Refuse to guess rather than return a wrong count.
    assert checkpoint_num_queries({'query_feat.weight': torch.zeros(3901, 256)}, 13) is None
    assert checkpoint_num_queries({}, 13) is None
    assert checkpoint_num_queries(sd, 0) is None
