"""
Tests for networks.yolo_nas_pose_n.evaluation.create_sg_eval_func: a metric the SuperGradients
result does not carry is an error, never a zero, and the progress bar is off.
"""

import pytest

from networks.yolo_nas_pose_n.evaluation import create_sg_eval_func


class _Trainer:
    def __init__(self, result):
        self.result, self.kwargs = result, None

    def test(self, **kwargs):
        self.kwargs = kwargs
        return self.result


def test_the_closure_returns_ap_and_ar_and_silences_the_bar():
    trainer = _Trainer({"AP": 0.5, "AR": 0.6})
    out = create_sg_eval_func(trainer, "loader", ["metric"])("model")
    assert (out["ap"], out["ar"]) == (0.5, 0.6)
    assert trainer.kwargs["silent_mode"] is True
    assert trainer.kwargs["use_ema_net"] is False


def test_a_missing_metric_raises_instead_of_scoring_zero():
    with pytest.raises(KeyError, match="AR"):
        create_sg_eval_func(_Trainer({"AP": 0.5}), "loader", [])("model")
    with pytest.raises(KeyError, match="AP"):
        create_sg_eval_func(_Trainer({"ar": 0.5}), "loader", [])("model")
