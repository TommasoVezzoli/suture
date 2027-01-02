"""
===============================================================================
File:               registry.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The model registry: four networks behind one interface.
                    A registered model is four functions:

                      build(seed, device)          -> an eval-mode dense model
                      calibrate(n_batches, ...)    -> label-free input batches
                      evaluate(model, device, ...) -> {'metric': float, ...}
                      prunable_set(model, device)  -> plan items, over the
                                                      producer kinds it admits

                    Everything above them is written once against this
                    interface. This is the only place a model has a name
                    (SimpleCNN, ResNet-20, YOLO-NAS-Pose-N, RF-DETR-Large).
                    No baseline is stored here: every driver measures the
                    dense point itself, in the same harness, first.

                    `run_cell_in_fresh_process` evaluates once per fresh
                    interpreter, checks that no BatchNorm buffer moved during
                    the calibration passes, and returns the two-route
                    disagreement of every repaired consumer. Each of these
                    fails silently when left to the callers. The plan items an
                    adapter returns have already passed the prune-then-forward
                    admission of `algo.discovery`; the tracer only proposes.
===============================================================================
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

# No statement uses `torch`, but `ModelSpec.loss_fn` is annotated with the
# string `"torch.Tensor"`, which `typing.get_type_hints` resolves in this
# module's namespace.
import torch  # noqa: F401
import torch.nn as nn

from thesis.engine.decomposition import ROUTE_GAP_GATE


# ---------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """One network behind the registry's adapter functions, with its defaults.

    Args:
        name:          registry key, and the `--model` argument of every driver.
        task:          'classification', 'pose' or 'detection'; selects the
                       metric's name, never a number.
        metric_name:   'accuracy' or 'AP'. Two specs' metrics are never
                       differenced.
        input_size:    (N, C, H, W) for the trace, the MAC probe and the smoke
                       forward.
        build:         ``(*, seed, device) -> nn.Module`` in eval mode.
        calibrate:     ``(*, n_batches, batch_size, seed, device) -> list[Tensor]``,
                       label-free, in a fixed order, without augmentation.
        calibration_stream: ``(*, first_batch, n_batches, batch_size, seed, device)
                       -> Iterator[Tensor]``, the same draw one batch at a time,
                       starting ``first_batch`` batches into the fixed order.
                       ``calibrate`` is ``list`` of it from batch 0, so the two
                       cannot disagree. ``None`` means the model cannot stream.
        evaluate:      ``(model, *, device, max_samples, split) -> dict`` with at
                       least ``metric`` and ``n_images``, called once per
                       process. ``split`` is the data role, not a dataset name:
                       ``'evaluation'`` (the split the reported metric is read
                       on) or ``'planning'`` (the frozen held-out slice of the
                       training pool on which sensitivity is measured and the
                       operating point chosen; `networks.splits`,
                       `docs/PROTOCOL.md` §2.6). An adapter refuses a role it
                       cannot serve rather than fall back, because the only
                       fallback is the evaluation split, on which a plan must
                       never be chosen. It reports ``split``, ``split_name`` and
                       ``split_sha256`` back, so the provenance a plan file
                       records is measured rather than declared.
        prunable_set:  ``(model, *, device, probe_ratio, with_rejects=False) ->
                       list[dict]`` of plan items (``conv_name``,
                       ``next_layer_names``, ``post_bn_name``), each already
                       admitted by prune-then-forward. An adapter that takes
                       ``depthwise`` and ``streams`` (`algo.discovery`) can also
                       cut layers together; the drivers pass them only when
                       their flags are given. With
                       ``with_rejects=True`` it returns ``(admitted, rejected)``
                       so a driver can write the blockers out beside the set.
                       The adapter decides which producer kinds are traced:
                       ResNet-20 and YOLO-NAS-Pose-N use `conv_prunable_set`,
                       SimpleCNN and RF-DETR-Large add `linear_prunable_set`.
                       A driver that called `conv_prunable_set` itself would
                       miss every Linear producer of the transformer detector.
        post_bn_fn:    ``(model, consumer_name) -> nn.Module | None``, the
                       consumer's following normalisation. Architecture
                       knowledge stays in the adapter; the read goes through
                       `bn_stats`' guard.
        seeds:         trained checkpoints available; ``(None,)`` means a
                       single one.
        params_only:   report parameters but skip the MAC probe (a model whose
                       forward is too expensive to run twice per cell).
        calibrate_labelled: ``(*, n_batches, batch_size, seed, device) ->
                       list[(x, y)]``, the labelled twin of ``calibrate`` and
                       the only adapter function that consumes labels. It
                       serves only the gradient-based selection metrics
                       (`taylor`, `fisher_*`, `snr`) of the selection panel
                       (`thesis.engine.selection`). The repair never reads it,
                       and a run that selected with it is not label-free, the
                       same qualification the sensitivity table carries.
                       ``None`` (the default) makes those four streams
                       unavailable on this network, a refusal rather than a
                       silent fallback.
        loss_fn:       ``(model, batch) -> scalar`` for the same four streams.
                       Paired with ``calibrate_labelled``; both or neither.
        selection_boundary: the first module whose input depends on a selection
                       made from the data inside the forward pass (a two-stage
                       detector's top-k queries). Past it, a compressed network's
                       activations index different objects from the dense one's,
                       so layer-by-layer comparisons stop there. ``None`` when the
                       forward has no such selection.
        deploy:        ``(model) -> nn.Module``, the network in the form that is
                       exported to ONNX and timed, computing the same outputs as
                       the evaluated forward (`scripts/latency.py` checks it).
                       ``None`` means the network is exported as it is.
        splits:        the module that declares this network's frozen data roles
                       (calibration, planning and evaluation slices), exposing
                       ``SPLITS``, ``eval_role_split(name, role)`` and
                       ``describe(name)`` and ``SPLIT_SEED``, as `networks/splits.py`
                       does. ``None`` declares none: the sensitivity driver then
                       applies no calibration cap and refuses a planning-split
                       table.
        postprocess:   ``(outputs) -> object``, the evaluation's own decoding of
                       one forward result (non-maximum suppression, box
                       conversion), so a latency readout can time it apart from
                       the network. ``None`` when there is none.
    """

    name: str
    task: str
    metric_name: str
    input_size: tuple[int, int, int, int]
    build: Callable[..., nn.Module]
    calibrate: Callable[..., list]
    evaluate: Callable[..., dict]
    prunable_set: Callable[..., list]
    post_bn_fn: Callable[[nn.Module, str], nn.Module | None] | None = None
    calibrate_labelled: Callable[..., list] | None = None
    calibration_stream: Callable[..., Iterator] | None = None
    loss_fn: Callable[..., "torch.Tensor"] | None = None
    seeds: tuple = (None,)
    default_probe_ratio: float = 0.5
    default_calib_batches: int = 4
    default_calib_batch: int = 32
    default_timeout: float = 3600.0
    params_only: bool = False
    selection_boundary: str | None = None
    deploy: Callable[[nn.Module], nn.Module] | None = None
    postprocess: Callable[..., object] | None = None
    notes: str = ""
    splits: object | None = None


_REGISTRY: dict[str, ModelSpec] = {}

# Lazy, so a driver that names one model never imports the others'
# dependencies: `networks.yolo_nas_pose_n.adapter` pulls in `super_gradients`, which
# takes seconds, while the CIFAR classifiers need only torch.
_LAZY: dict[str, str] = {
    "simplecnn":         "networks.cifar",
    "resnet20":          "networks.cifar",
    "yolo_nas_pose_n":   "networks.yolo_nas_pose_n.adapter",
    "rfdetr_large":      "networks.rfdetr_large.adapter",
}


def register(spec: ModelSpec) -> ModelSpec:
    """Add `spec` to the registry (idempotent re-registration is allowed)."""
    _REGISTRY[spec.name] = spec
    return spec


def get(name: str) -> ModelSpec:
    """The spec for `name`, importing its adapter module on first use.

    Raises:
        KeyError: `name` is unknown, or its declared module did not register it.
    """
    if name not in _REGISTRY:
        module = _LAZY.get(name)
        if module is None:
            raise KeyError(f"unknown model {name!r}; known: {', '.join(available())}")
        importlib.import_module(module)
    if name not in _REGISTRY:
        raise KeyError(f"{name!r} is declared in the registry but "
                       f"{_LAZY[name]} did not register it.")
    return _REGISTRY[name]


def available() -> list[str]:
    """Every registered or registrable model name."""
    return sorted(set(_REGISTRY) | set(_LAZY))


# ---------------------------------------------------------------------------
# One cell = one process = one evaluation
# ---------------------------------------------------------------------------
def _bootstrap() -> None:
    """Inside a spawned worker: make suture importable from any cwd."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _worker_main(job: dict, queue) -> None:
    """Build, cut and repair the plan, then evaluate once, in a fresh interpreter.

    The result, or the traceback on failure, is put on `queue`; nothing is raised.
    """
    import traceback
    _bootstrap()
    try:
        import torch as _torch
        from thesis.engine.decomposition import repair_plan_sequential
        from thesis.engine.registry import get as _get
        from suture.utils import bn_stats
        from thesis.engine.flops import conv2d_macs, linear_macs, model_macs
        from thesis.engine.phase_timer import PhaseTimer
        import time

        # The phase timing is taken here because it cannot be recovered from a
        # total afterwards. The parent's `seconds` covers the spawn, the imports
        # and all of this; the buckets say which part was the method.
        pt = PhaseTimer()

        # The per-phase buckets are host wall clock and only approximate on a
        # GPU, where work launched in `capture` or `solve` can finish inside a
        # later phase. Synchronising inside the repair would change what is
        # measured, so the whole intervention is bracketed instead, and that
        # exact figure is `t_intervention`.
        def _sync():
            if str(device).startswith("cuda") and _torch.cuda.is_available():
                _torch.cuda.synchronize()
                return True
            return False

        if job.get("adapter_module"):
            # The child is a fresh interpreter and sees only what `_LAZY`
            # declares, so a spec registered by a module outside
            # `thesis.engine.registry` is found only through the module named here.
            import importlib as _il
            _il.import_module(job["adapter_module"])
        spec = _get(job["model"])
        device = job["device"]
        with pt("build"):
            model = spec.build(seed=job["seed"], device=device)
            model.eval()
        bn_stats.assert_all_eval(model)

        plan = job.get("plan") or []
        rows: list[dict] = []
        n_calib_images = 0
        t_intervention = None
        synced = False
        if plan:
            # The synchronised outer bracket, calibrate through repair. A GPU
            # queue drain lands in `t_intervention` and in no bucket, so its
            # difference from the summed buckets is the queue itself.
            synced = _sync()
            _t_iv0 = time.perf_counter()
            # The calibration draw alone: decoding and preprocessing the images.
            # The forward passes over them are `capture`, inside the repair.
            with pt("calibrate"):
                calib = spec.calibrate(n_batches=job["calib_batches"],
                                       batch_size=job["calib_batch"],
                                       seed=job["calib_seed"], device=device,
                                       **({"draw": job["calib_draw"]}
                                          if job.get("calib_draw") else {}))
            n_calib_images = sum(int(b.shape[0]) for b in calib)
            bn_before = bn_stats.snapshot_bn_state(model)
            reports = repair_plan_sequential(
                model, plan, calib, arm=job["arm"], target=job["target"],
                selection=job["metric"], l2=job["l2"], ridge_form=job["ridge_form"],
                fit_bias=job["fit_bias"],
                varcorr_sigma=job["varcorr_sigma"], device=device,
                decompose=job["decompose"], post_bn_fn=spec.post_bn_fn,
                progress=job.get("progress", False),
                timings=pt.as_bucket())
            _sync()
            t_intervention = time.perf_counter() - _t_iv0
            # A train-mode norm anywhere would corrupt the captured activations
            # and its own statistics, and nothing downstream would show it.
            bn_stats.assert_bn_state_unchanged(
                model, bn_before, what=f"the {job['model']} calibration passes")
            for rep in reports:
                for cname, rec in rep["consumers"].items():
                    dec, resid = rec["decomposition"], rec.get("residual")
                    if dec is None and resid is None:
                        continue
                    common = dict(producer=rep["conv_name"], consumer=cname,
                                  n_keep_out=rep["n_keep"], ratio=rep["ratio"],
                                  arm=job["arm"], target=job["target"])
                    if resid is not None:
                        common.update({f"resid_{k}": v for k, v in resid.items()})
                    rows.append(dec.as_row(**common) if dec is not None else common)
            del calib

        params = int(sum(p.numel() for p in model.parameters()))
        macs_conv = macs_full = macs_linear = macs_total = None
        # The MAC probes and the smoke forward are bookkeeping, and on a detector
        # large enough to swamp the repair, hence a bucket of their own.
        with pt("cost"):
            if not spec.params_only and job.get("cost", True):
                macs_conv = int(conv2d_macs(model, tuple(spec.input_size),
                                            device=device))
                macs_full = int(model_macs(model, tuple(spec.input_size),
                                           device=device))
                # `macs_conv` and `macs_full` count convolutions only, which
                # misses most of a transformer; `macs_linear` is reported beside
                # them rather than folded in. The operation count the study
                # reports comes from `flops.aten_macs`, not from these probes.
                macs_linear = int(linear_macs(model, tuple(spec.input_size),
                                              device=device))
                macs_total = macs_full + macs_linear
            # The authority's count, opt-in: it needs autograd and runs once per
            # process, which a fresh-process cell gives it. Read only where a
            # multiply-accumulate figure decides something (the second objective's
            # candidate ranking); every reported count still comes from mac_table.
            macs_aten = None
            if job.get("cost_authority"):
                from thesis.engine.flops import aten_macs
                macs_aten = int(aten_macs(model, tuple(spec.input_size), device)["total"])

            with _torch.inference_mode():
                model(_torch.zeros(tuple(spec.input_size), device=device))

        # The one evaluation of this process. A method-cost figure excludes it,
        # which is why it has a bucket of its own.
        with pt("evaluate"):
            res = spec.evaluate(model, device=device,
                                max_samples=job.get("max_samples"),
                                split=job.get("eval_split", "evaluation"))

        gaps = [r["route_gap_rel"] for r in rows if "route_gap_rel" in r]
        queue.put({
            "ok": True,
            "model": job["model"], "seed": job["seed"], "arm": job["arm"],
            "target": job["target"],
            "metric_name": spec.metric_name,
            "metric": float(res["metric"]),
            "n_images": int(res.get("n_images", 0)),
            # The split the metric was read on, taken from the adapter's own
            # report rather than from the request, so an adapter that ignored
            # the requested split cannot pass unnoticed.
            "eval_split": res.get("split", "evaluation"),
            "eval_split_name": res.get("split_name"),
            "eval_split_sha256": res.get("split_sha256") or None,
            "params": params, "macs_conv": macs_conv, "macs_full": macs_full,
            "macs_linear": macs_linear, "macs_total": macs_total,
            "macs_aten": macs_aten,
            "n_layers": len(plan), "n_consumers": len(rows),
            "n_calib_images": n_calib_images,
            "route_gap_max": max(gaps) if gaps else None,
            "route_gap_ok": (max(gaps) < ROUTE_GAP_GATE) if gaps else None,
            "consumers": rows,
            # Phase timing. Keys: build / calibrate / snapshot / surgery / capture /
            # solve / diagnostic / cost / evaluate, plus `total` and `unaccounted`.
            "timings": pt.as_dict(),
            # The exact figure, and the only one a runtime comparison may carry
            # on a GPU: synchronised wall clock over calibrate through repair. It
            # includes the residual diagnostic, so it slightly over-estimates the
            # repair whenever `decompose` is on.
            "t_intervention": (None if t_intervention is None
                               else round(t_intervention, 3)),
            "sync_device": ("cuda" if synced else "none"),
            "extra": {k: v for k, v in res.items()
                      if k not in ("metric", "n_images", "split", "split_name",
                                   "split_sha256")},
        })
    except Exception:  # noqa: BLE001 — reported through the queue, not raised here
        queue.put({"ok": False, "tb": traceback.format_exc()})


def run_cell_in_fresh_process(
    model: str, *, plan: Sequence[dict] | None = None, arm: str = "none",
    seed: int | None = None, target: str = "propagated", metric: str,
    l2: float = 1e-3, ridge_form: str, fit_bias: bool = True,
    varcorr_sigma: str = "captured",
    calib_batches: int | None = None, calib_batch: int | None = None,
    calib_seed: int = 0, decompose: bool = True, device: str = "cpu",
    max_samples: int | None = None, cost: bool = True, progress: bool = False,
    adapter_module: str | None = None, timeout: float | None = None,
    eval_split: str = "evaluation", calib_draw: int = 0,
    cost_authority: bool = False,
) -> dict:
    """Run one cell, one (model, plan, arm), in a clean interpreter.

    A cell builds the dense model, applies `plan`, repairs it under `arm`,
    evaluates exactly once and reports the metric with its cost and its two-route
    gap. `plan=None` (or empty) is the dense-baseline cell, which is how every
    driver re-derives the baseline in its own harness rather than quoting one.
    Nothing in this module evaluates twice in one interpreter.

    `adapter_module` names a module the child must import before it can resolve
    `model`. The child is a fresh interpreter and sees only what `_LAZY`
    declares, so a spec registered at runtime outside `thesis.engine.registry` must name
    its module here.

    On a GPU the phase buckets are approximate, because nothing synchronises
    inside the repair (doing so would change what is measured).
    ``t_intervention`` is synchronised on both sides, spans calibrate through
    repair, and is the figure a runtime comparison carries; it includes the
    residual diagnostic, so a timing cell passes ``decompose=False``.

    Returns:
        The worker's dict: ``metric``, ``metric_name``, ``n_images``, the
        evaluated split (``eval_split``, ``eval_split_name``,
        ``eval_split_sha256``), ``params``, ``macs_conv`` / ``macs_full`` /
        ``macs_linear`` / ``macs_total``, ``route_gap_max`` / ``route_gap_ok``,
        ``consumers`` (the per-consumer decomposition rows), ``timings``,
        ``t_intervention``, ``sync_device`` and ``extra``.

        ``macs_conv`` and ``macs_full`` count convolutions only; on a network
        whose producers are mostly `nn.Linear`, ``macs_total`` (``macs_full`` +
        ``macs_linear``) is the operations axis.

        ``timings`` is the in-process phase split: ``build``, ``calibrate``,
        ``snapshot``, ``surgery``, ``capture``, ``solve``, ``diagnostic``,
        ``cost``, ``evaluate``, plus ``total`` and ``unaccounted``. The caller's
        own wall clock exceeds ``total`` by the spawn and the child's imports,
        so report the two side by side. The repair's cost is ``calibrate +
        surgery + capture + solve``: ``solve`` alone is not the cost of
        compensation, and ``evaluate`` is not part of the method.

    Raises:
        ValueError: `ridge_form` is not one of `RIDGE_FORMS`.
        RuntimeError: the worker raised, or died without returning a result.
        TimeoutError: the worker outlived `timeout`.
    """
    from suture.engine.ranking import RIDGE_FORMS
    from thesis.engine.isolated_runner import _run_in_fresh_process

    if ridge_form not in RIDGE_FORMS:
        raise ValueError(f"ridge_form must be one of {RIDGE_FORMS}, got {ridge_form!r}")
    if adapter_module:
        importlib.import_module(adapter_module)
    spec = get(model)
    job = {
        "model": model, "seed": seed, "device": device,
        "plan": [dict(it) for it in (plan or [])],
        "arm": arm, "target": target, "metric": metric, "l2": l2,
        "ridge_form": ridge_form, "fit_bias": fit_bias, "varcorr_sigma": varcorr_sigma,
        "decompose": decompose and arm != "none",
        "calib_batches": calib_batches if calib_batches is not None
        else spec.default_calib_batches,
        "calib_batch": calib_batch if calib_batch is not None
        else spec.default_calib_batch,
        "calib_seed": calib_seed, "max_samples": max_samples, "cost": cost,
        # A replicate calibration draw (`splits.calibration_order`); 0 is the
        # protocol's and is never passed to the adapter, so no existing call changes.
        "calib_draw": int(calib_draw),
        "cost_authority": bool(cost_authority),
        # The data role this cell's one evaluation reads. `planning` is the
        # training pool's held-out slice, not a cheaper evaluation, and a metric
        # read on it is never reported (`docs/PROTOCOL.md` §2.6).
        "eval_split": eval_split,
        "progress": progress, "adapter_module": adapter_module,
    }
    return _run_in_fresh_process(
        _worker_main, (job,), timeout if timeout is not None else spec.default_timeout,
        f"{model} cell (arm={arm}, {len(job['plan'])} plan layers) failed")
