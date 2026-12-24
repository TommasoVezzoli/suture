"""
===============================================================================
File:               test_pose_ann_cache.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The gate on the cross-process COCO-pose annotation cache.

                    The cache changes WHICH IMAGES are learned quickly, and
                    must change nothing about which they are. These tests assert
                    exact equality of every annotation field against a live
                    parse, and that an edited annotation file MISSES the cache.
===============================================================================
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

ANN = Path.home() / "data" / "coco" / "annotations" / "person_keypoints_val2017.json"
pytestmark = pytest.mark.skipif(
    not ANN.is_file(),
    reason=f"COCO-pose annotations not present at {ANN}; this gate needs real data")

FIELDS = ("image_id", "image_path", "image_width", "image_height",
          "ann_boxes_xyxy", "ann_is_crowd", "ann_areas", "ann_keypoints",
          "ann_segmentations")


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype == object or b.dtype == object:
            return all(x == y for x, y in zip(a.ravel(), b.ravel()))
        return np.array_equal(a, b)
    return a == b


@pytest.fixture()
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "annc"
    monkeypatch.setattr("networks.yolo_nas_pose_n.pose_ann_cache.CACHE_ROOT", d)
    return d


def _live_parse():
    from super_gradients.training.datasets.pose_estimation_datasets import (
        coco_pose_estimation_dataset as mod)
    from networks.yolo_nas_pose_n import pose_ann_cache as C
    C.install()
    return C._real_parse, mod


def test_cached_parse_reproduces_every_field_exactly(cache_dir):
    """The whole gate: warm cache == live parse, field by field, all images."""
    real, _ = _live_parse()
    from networks.yolo_nas_pose_n import pose_ann_cache as C

    cat_r, joints_r, anns_r = real(str(ANN), image_path_prefix="/img")
    assert not list(cache_dir.glob("*.npz")), "cache should start cold"

    # cold: populates
    cat_c, joints_c, anns_c = C.cached_parse(str(ANN), image_path_prefix="/img")
    assert len(list(cache_dir.glob("*.npz"))) == 1, "cold call must write one entry"
    # warm: served from disk
    cat_w, joints_w, anns_w = C.cached_parse(str(ANN), image_path_prefix="/img")

    for tag, cat, joints, anns in (("cold", cat_c, joints_c, anns_c),
                                   ("warm", cat_w, joints_w, anns_w)):
        assert cat == cat_r, tag
        assert list(joints) == list(joints_r), tag
        assert len(anns) == len(anns_r), tag

    for i in range(len(anns_r)):
        for f in FIELDS:
            assert _same(getattr(anns_w[i], f), getattr(anns_r[i], f)), \
                f"field {f} differs at annotation {i}"


def test_edited_annotation_file_misses_the_cache(cache_dir, tmp_path):
    """md5 keying: a changed file must never be served from a stale entry."""
    from networks.yolo_nas_pose_n import pose_ann_cache as C
    _live_parse()

    copy = tmp_path / "ann.json"
    shutil.copy(ANN, copy)
    C.cached_parse(str(copy), image_path_prefix="/img")
    keys_before = {p.name for p in cache_dir.glob("*.npz")}
    assert len(keys_before) == 1

    with open(copy, "r+b") as fh:            # perturb without changing length
        fh.seek(0)
        head = fh.read(64)
        fh.seek(0)
        fh.write(head.replace(b"info", b"INFO", 1) if b"info" in head else head[::-1])
    C.cached_parse(str(copy), image_path_prefix="/img")
    assert {p.name for p in cache_dir.glob("*.npz")} != keys_before or \
        len(list(cache_dir.glob("*.npz"))) == 2, \
        "an edited annotation file must key to a different cache entry"


def test_prefix_is_part_of_the_key(cache_dir):
    """`image_path_prefix` is stored on every annotation, so it must key."""
    from networks.yolo_nas_pose_n import pose_ann_cache as C
    _live_parse()
    a = C.cached_parse(str(ANN), image_path_prefix="/one")[2]
    b = C.cached_parse(str(ANN), image_path_prefix="/two")[2]
    assert len(list(cache_dir.glob("*.npz"))) == 2, "two prefixes are two parses"
    assert a[0].image_path != b[0].image_path


def test_lazy_list_semantics(cache_dir):
    """Length, negative indexing, slicing and bounds match a real list."""
    from networks.yolo_nas_pose_n import pose_ann_cache as C
    real, _ = _live_parse()
    _, _, ref = real(str(ANN), image_path_prefix="/img")
    _, _, got = C.cached_parse(str(ANN), image_path_prefix="/img")
    assert len(got) == len(ref)
    assert got[-1].image_id == ref[-1].image_id
    assert [a.image_id for a in got[3:7]] == [a.image_id for a in ref[3:7]]
    assert [a.image_id for a in got][:50] == [a.image_id for a in ref][:50]
    with pytest.raises(IndexError):
        got[len(got)]


def test_install_refuses_a_changed_contract(monkeypatch, cache_dir):
    """A moved upstream signature must RAISE, never silently fall back."""
    from networks.yolo_nas_pose_n import pose_ann_cache as C
    from super_gradients.training.datasets.pose_estimation_datasets import (
        coco_pose_estimation_dataset as mod)
    C.install()
    monkeypatch.setattr(C, "_installed", False)
    monkeypatch.setattr(mod, "parse_coco_into_keypoints_annotations",
                        lambda ann, wrong_arg=None: None)
    with pytest.raises(RuntimeError, match="signature changed"):
        C.install()


def test_non_empty_index_pass_matches(cache_dir):
    """The dataset constructor's own pass over the annotations must agree."""
    from networks.yolo_nas_pose_n import pose_ann_cache as C
    real, _ = _live_parse()
    _, _, ref = real(str(ANN), image_path_prefix="/img")
    _, _, got = C.cached_parse(str(ANN), image_path_prefix="/img")
    a = np.argwhere([len(x.ann_keypoints) > 0 for x in ref]).flatten()
    b = np.argwhere([len(x.ann_keypoints) > 0 for x in got]).flatten()
    assert np.array_equal(a, b)
