"""
===============================================================================
File:               pose_ann_cache.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        A cross-process cache for the COCO-pose annotation parse,
                    keyed on the annotation file's md5.

                    The pose detector's sensitivity sweep runs one fresh
                    process per cell, and each child rebuilds
                    `COCOPoseEstimationDataset`, which re-parses
                    `person_keypoints_train2017.json`; that parse is most of a
                    pose cell's cost.

                    The cache stores which images and annotations the parse
                    produces, never the split and never a tensor. The images,
                    their order and every annotation field are reproduced
                    exactly; only the cost of obtaining them changes. An entry
                    is keyed on the annotation file's md5, so a re-downloaded
                    or edited file is never served from a stale entry.

                    Most of the parse is not JSON decoding but constructing one
                    `KeypointsAnnotation` per image, so a pickle of the parsed
                    objects would save little: unpickling rebuilds them. This
                    module stores columnar arrays instead and hands back a lazy
                    sequence that slices them on access.

                    This is sensitivity-harness overhead, not a cost of the
                    compensation method: a final allocated-plan repair parses
                    once for the whole plan, not once per pruned layer.
===============================================================================
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

#: Bump when the packed layout changes; a stale layout must miss, not misread.
FORMAT_VERSION = 1

#: Outside the repository, because the packed `train2017` cache is large and
#: large artefacts must not enter git. `~/.cache` is also per machine, so two
#: machines never share a file whose provenance they cannot both check.
#: Overridden by the `SUTURE_POSE_ANN_CACHE` environment variable.
CACHE_ROOT = Path(os.environ.get("SUTURE_POSE_ANN_CACHE",
                                 Path.home() / ".cache" / "suture" / "pose_ann"))

#: The exact fields of `super_gradients ... coco_utils.KeypointsAnnotation`.
#: If the upstream class gains or loses one, `install()` refuses rather than
#: silently serving an annotation that is missing a field.
_ANN_FIELDS = ("image_id", "image_path", "image_width", "image_height",
               "ann_boxes_xyxy", "ann_is_crowd", "ann_areas", "ann_keypoints",
               "ann_segmentations")

_installed = False
_real_parse = None


def _file_md5(path: str | os.PathLike, _chunk: int = 1 << 20) -> str:
    """The file's md5 hex digest, read in chunks."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_chunk), b""):
            h.update(block)
    return h.hexdigest()


def _cache_key(ann: str, image_path_prefix: Any, crowd_action: Any,
               remove_dup: bool, sg_version: str) -> str:
    """The cache key: every argument that can change the result is in it.

    `image_path_prefix` is included because it is stored into `image_path` on
    every annotation, so two prefixes are two different parses of one file.
    """
    stamp = json.dumps({
        "md5": _file_md5(ann),
        "prefix": str(image_path_prefix),
        "crowd": str(getattr(crowd_action, "value", crowd_action)),
        "remove_dup": bool(remove_dup),
        "format": FORMAT_VERSION,
        "sg": sg_version,
    }, sort_keys=True)
    return hashlib.md5(stamp.encode()).hexdigest()


class _LazyAnnotation:
    """One annotation, materialised by slicing the packed columns.

    Reproduces `KeypointsAnnotation`'s attribute surface exactly. It is not a
    subclass because the upstream class takes all nine fields in `__init__`,
    which is the object construction this module exists to avoid.
    """

    __slots__ = ("_c", "_i")

    def __init__(self, columns: dict, index: int) -> None:
        self._c = columns
        self._i = int(index)

    def _span(self) -> tuple[int, int]:
        off = self._c["off"]
        return int(off[self._i]), int(off[self._i + 1])

    @property
    def image_id(self) -> int:
        return int(self._c["image_id"][self._i])

    @property
    def image_path(self) -> str:
        return str(self._c["image_path"][self._i])

    @property
    def image_width(self) -> int:
        return int(self._c["image_width"][self._i])

    @property
    def image_height(self) -> int:
        return int(self._c["image_height"][self._i])

    @property
    def ann_boxes_xyxy(self) -> np.ndarray:
        a, b = self._span()
        return self._c["ann_boxes_xyxy"][a:b]

    @property
    def ann_is_crowd(self) -> np.ndarray:
        a, b = self._span()
        return self._c["ann_is_crowd"][a:b]

    @property
    def ann_areas(self) -> np.ndarray:
        a, b = self._span()
        return self._c["ann_areas"][a:b]

    @property
    def ann_keypoints(self) -> np.ndarray:
        a, b = self._span()
        return self._c["ann_keypoints"][a:b]

    @property
    def ann_segmentations(self) -> np.ndarray:
        a, b = self._span()
        return self._c["ann_segmentations"][a:b]

    def __repr__(self) -> str:          # pragma: no cover - debugging aid
        return f"<LazyKeypointsAnnotation image_id={self.image_id}>"


class _LazyAnnotationList(Sequence):
    """The parsed split as a read-only sequence of :class:`_LazyAnnotation`.

    `len()` and iteration order are exactly the upstream parse's. The dataset
    indexes this by position and `include_empty_samples=True` keeps the mapping an
    identity, so nothing downstream can tell it from the real list.
    """

    __slots__ = ("_c", "_n")

    def __init__(self, columns: dict) -> None:
        self._c = columns
        self._n = int(len(columns["image_id"]))

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [_LazyAnnotation(self._c, i)
                    for i in range(*index.indices(self._n))]
        if index < 0:
            index += self._n
        if not 0 <= index < self._n:
            raise IndexError(index)
        return _LazyAnnotation(self._c, index)


def _pack(category: str, joints: list, annotations: Sequence) -> dict:
    """Nine per-annotation fields → flat columns plus a row-offset index."""
    counts = np.fromiter((len(a.ann_keypoints) for a in annotations),
                         dtype=np.int64, count=len(annotations))
    off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    def _cat(name: str, empty_dtype, empty_shape):
        parts = [getattr(a, name) for a in annotations if len(a.ann_keypoints)]
        if not parts:
            return np.zeros(empty_shape, dtype=empty_dtype)
        return np.concatenate(parts)

    return {
        "off": off,
        "image_id": np.fromiter((a.image_id for a in annotations),
                                dtype=np.int64, count=len(annotations)),
        "image_path": np.array([a.image_path for a in annotations]),
        "image_width": np.fromiter((a.image_width for a in annotations),
                                   dtype=np.int64, count=len(annotations)),
        "image_height": np.fromiter((a.image_height for a in annotations),
                                    dtype=np.int64, count=len(annotations)),
        "ann_boxes_xyxy": _cat("ann_boxes_xyxy", np.float32, (0, 4)),
        "ann_is_crowd": _cat("ann_is_crowd", bool, (0,)),
        "ann_areas": _cat("ann_areas", np.float32, (0,)),
        "ann_keypoints": _cat("ann_keypoints", np.float32, (0, len(joints), 3)),
        # An object column, deliberately left whole. The dataset reads it only
        # for crowd rows, but storing just those would rest on a reading of a
        # third-party method; the whole column costs little and assumes nothing.
        "ann_segmentations": np.array(
            [s for a in annotations for s in a.ann_segmentations], dtype=object),
        "_category": np.array(category),
        "_joints": np.array(joints, dtype=object),
    }


def _write(path: Path, columns: dict) -> None:
    """Write the columns atomically, so a half-written cache is never readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.savez(fh, **columns)
    os.replace(tmp, path)


def cached_parse(ann: str, image_path_prefix=None, crowd_annotations_action=None,
                 remove_duplicate_annotations: bool = False):
    """`parse_coco_into_keypoints_annotations` with a cross-process cache.

    Returns the upstream triple ``(category_name, joints, annotations)``. On a
    cache hit `annotations` is a :class:`_LazyAnnotationList`; on a miss it is the
    upstream list, and the parse is packed and written for the next process.
    """
    import super_gradients

    key = _cache_key(ann, image_path_prefix, crowd_annotations_action,
                     remove_duplicate_annotations, super_gradients.__version__)
    path = CACHE_ROOT / f"{key}.npz"
    if path.is_file():
        try:
            with np.load(path, allow_pickle=True) as z:
                cols = {k: z[k] for k in z.files}
            return (str(cols.pop("_category")), list(cols.pop("_joints")),
                    _LazyAnnotationList(cols))
        except Exception:
            # A corrupt entry is a cost problem, never a correctness one: drop
            # it and re-parse rather than serving something half-read.
            try:
                path.unlink()
            except OSError:
                pass

    kwargs = {"image_path_prefix": image_path_prefix,
              "remove_duplicate_annotations": remove_duplicate_annotations}
    if crowd_annotations_action is not None:
        kwargs["crowd_annotations_action"] = crowd_annotations_action
    category, joints, annotations = _real_parse(ann, **kwargs)
    try:
        _write(path, _pack(category, joints, annotations))
    except Exception:
        pass                      # a cache that cannot be written is not an error
    return category, joints, annotations


def install() -> bool:
    """Patch the parse at its lookup site. Idempotent; returns True if active.

    Refuses rather than falling back: if the parse function is missing, or its
    signature or the annotation field set has changed, this raises
    `RuntimeError` instead of quietly serving a cache built for a different
    contract.
    """
    global _installed, _real_parse
    if _installed:
        return True
    import inspect

    from super_gradients.training.datasets.pose_estimation_datasets import (
        coco_pose_estimation_dataset as _mod)
    from super_gradients.training.datasets.pose_estimation_datasets.coco_utils \
        import KeypointsAnnotation

    fn = getattr(_mod, "parse_coco_into_keypoints_annotations", None)
    if fn is None:
        raise RuntimeError(
            "super_gradients no longer exposes "
            "`parse_coco_into_keypoints_annotations` at the dataset module's "
            "lookup site; networks/yolo_nas_pose_n/pose_ann_cache.py must be re-pointed "
            "rather than skipped.")
    expected = {"ann", "image_path_prefix", "crowd_annotations_action",
                "remove_duplicate_annotations"}
    got = set(inspect.signature(fn).parameters)
    if got != expected:
        raise RuntimeError(
            f"parse_coco_into_keypoints_annotations signature changed: expected "
            f"{sorted(expected)}, found {sorted(got)}. Refusing to cache a call "
            f"whose contract moved.")
    fields = set(inspect.signature(KeypointsAnnotation.__init__).parameters) - {"self"}
    if fields != set(_ANN_FIELDS):
        raise RuntimeError(
            f"KeypointsAnnotation fields changed: expected {sorted(_ANN_FIELDS)}, "
            f"found {sorted(fields)}. The packed layout would drop or invent a "
            f"field; bump FORMAT_VERSION and update _pack/_LazyAnnotation.")

    _real_parse = fn
    _mod.parse_coco_into_keypoints_annotations = cached_parse
    _installed = True
    return True
