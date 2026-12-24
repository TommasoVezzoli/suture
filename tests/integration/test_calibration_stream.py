"""
===============================================================================
File:               test_calibration_stream.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Every adapter's `calibration_stream` is its calibration draw,
                    one batch at a time: from batch 0 it is `calibrate`, and from
                    batch f it is `calibrate`'s batches from f on. The detector
                    adapters read COCO `train2017`, so their readers are replaced by stand-ins that keep the
                    order and the batching under test.
===============================================================================
"""
from __future__ import annotations

import pytest
import torch

from suture.adapters import registry as R


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _check(spec, **kw):
    full = spec.calibrate(n_batches=4, batch_size=3, **kw)
    assert _same(list(spec.calibration_stream(n_batches=4, batch_size=3, **kw)), full)
    tail = list(spec.calibration_stream(first_batch=2, n_batches=2, batch_size=3, **kw))
    assert _same(tail, full[2:4])
    # INJECTION: a stream that ignored the offset would hand back the first batches.
    assert not _same(tail, full[:2])


@pytest.mark.needs("cifar10")
def test_the_cifar_stream_is_the_draw():
    _check(R.get("resnet20"))


def test_the_rfdetr_stream_is_the_draw(monkeypatch, tmp_path):
    import networks.rfdetr_large.adapter as A
    import networks.rfdetr_large.boxes as B
    import networks.coco_boxes as D
    import networks.splits as S

    pool = [f"img{i}" for i in range(40)]
    monkeypatch.setattr(D, "coco_image_list", lambda **kw: (None, None, list(pool), None))
    monkeypatch.setattr(B, "preprocess_image",
                        lambda f, px: (torch.full((3, 2, 2), float(f[3:])),))
    monkeypatch.setattr(S, "assert_valid", lambda name, n: None)
    monkeypatch.setattr(S, "frozen_order", lambda name, n: list(range(n))[::-1])
    ann = tmp_path / "ann.json"
    ann.write_text("{}")
    _check(R.get(A.NAME), ann_file=str(ann), images_dir=str(tmp_path))


def test_the_yolo_stream_is_the_draw(monkeypatch):
    import networks.yolo_nas_pose_n.runner as Y
    import networks.splits as S

    def loader(split, *, data_dir=None, input_size=None, batch_size, indices):
        idx = list(indices)
        return [(torch.tensor(idx[i:i + batch_size], dtype=torch.float32).view(-1, 1),)
                for i in range(0, len(idx), batch_size)]

    monkeypatch.setattr(Y, "build_pose_loader", loader)
    monkeypatch.setattr(Y, "pose_split_size", lambda *a, **kw: 40)
    monkeypatch.setattr(S, "assert_valid", lambda name, n: None)
    monkeypatch.setattr(S, "frozen_order", lambda name, n: list(range(n))[::-1])
    _check(R.get("yolo_nas_pose_n"))
