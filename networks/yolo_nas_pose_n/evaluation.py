"""
===============================================================================
File:               evaluation.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        YOLO-NAS-Pose-N's OKS evaluation through SuperGradients'
                    own `Trainer.test`, so the metric is the library's and not
                    a reimplementation. The trainer comes from the caller;
                    nothing here imports `super_gradients`.
===============================================================================
"""
from __future__ import annotations

import time
from typing import Callable


def _read_metric(result: dict, key: str) -> float:
    """`result[key]`, accepting the lower-case spelling; a missing key raises.

    A missing metric must never read as zero: a renamed key would score every
    network 0.0 and nothing downstream would notice.
    """
    for k in (key, key.lower()):
        if k in result:
            return float(result[k])
    raise KeyError(f"Trainer.test returned {sorted(result)} with no {key!r}")


def create_sg_eval_func(trainer, test_loader, metrics_list, *,
                        silent: bool = True) -> Callable:
    """`model -> {'ap', 'ar', 'time'}`, scoring `model` on `test_loader`.

    `time` is the wall clock of the `Trainer.test` call. `silent` turns off the
    per-batch progress bar, which a sweep would otherwise redraw thousands of times.
    """
    def evaluate(model) -> dict:
        t0 = time.time()
        result = trainer.test(model=model, test_loader=test_loader,
                              test_metrics_list=metrics_list,
                              use_ema_net=False, silent_mode=silent)
        seconds = time.time() - t0
        return {"ap": _read_metric(result, "AP"), "ar": _read_metric(result, "AR"),
                "time": seconds}
    return evaluate
