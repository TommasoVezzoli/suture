"""
===============================================================================
File:               latency.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The timing loop and its summary, and the comparison of two
                    runtimes' outputs, shared by the PyTorch half of the latency
                    readout (`thesis.engine.latency`) and its ONNX Runtime half
                    (`scripts/ort_latency.py`); and the summary of the paired
                    GPU readout (`paired_summary`).

                    Torch-free on purpose: the ONNX Runtime process must not
                    load torch, whose CUDA libraries would otherwise meet the
                    runtime's own in one process. Only `time` and `numpy`.

                    A sample is one call, bracketed by `sync` on both sides, so
                    it is the latency of that call with nothing queued before or
                    after it. Warm-up calls are run and discarded first.
===============================================================================
"""
from __future__ import annotations

import statistics
import time
from typing import Callable


def summarise(samples_s: list[float]) -> dict:
    """Milliseconds: the median (the figure reported), mean, 10th and 90th
    percentiles (nearest rank) and minimum, with the sample count."""
    ms = sorted(1000.0 * s for s in samples_s)
    n = len(ms)
    if n == 0:
        raise ValueError("no timing samples")

    def rank(p: float) -> float:
        return ms[min(n - 1, max(0, round(p * (n - 1))))]

    return {"n": n, "median_ms": statistics.median(ms), "mean_ms": statistics.fmean(ms),
            "p10_ms": rank(0.10), "p90_ms": rank(0.90), "min_ms": ms[0]}


def time_calls(fn: Callable[[], object], *, n_warmup: int, n_timed: int,
               sync: Callable[[], object] | None = None) -> dict:
    """Run `fn` `n_warmup` times untimed, then `n_timed` times, each timed alone."""
    for _ in range(n_warmup):
        fn()
    samples = []
    for _ in range(n_timed):
        if sync is not None:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        samples.append(time.perf_counter() - t0)
    return summarise(samples)


def paired_summary(dense_s: list[float], net_s: list[float], batch: int) -> dict:
    """The paired readout of `thesis.engine.latency.time_paired`: per round, the
    seconds per call of the dense network and of the compressed one, timed
    back to back in alternating order. The speed-up is the median over rounds of
    their ratio, so a drift of the device moves both sides of every ratio; the
    dense network's drift is reported (last third of the rounds against the
    first) to show what the pairing absorbed."""
    if not dense_s or len(dense_s) != len(net_s):
        raise ValueError(f"{len(dense_s)} dense rounds against {len(net_s)}")
    ratios = sorted(d / n for d, n in zip(dense_s, net_s))
    n, third = len(ratios), max(1, len(dense_s) // 3)

    def rank(p: float) -> float:
        return ratios[min(n - 1, max(0, round(p * (n - 1))))]

    d_med, n_med = statistics.median(dense_s), statistics.median(net_s)
    first, last = statistics.median(dense_s[:third]), statistics.median(dense_s[-third:])
    return {"batch": batch, "rounds": n,
            "dense_ms_per_image": 1000.0 * d_med / batch,
            "net_ms_per_image": 1000.0 * n_med / batch,
            "dense_images_per_s": batch / d_med, "net_images_per_s": batch / n_med,
            "speedup": statistics.median(ratios),
            "speedup_p10": rank(0.10), "speedup_p90": rank(0.90),
            "dense_drift_pct": 100.0 * (last - first) / first,
            "dense_ms_per_call_rounds": [1000.0 * s for s in dense_s],
            "net_ms_per_call_rounds": [1000.0 * s for s in net_s]}


def compare(ref: list, got: list) -> dict:
    """Largest absolute difference per output, and the same divided by the
    reference output's largest magnitude; outputs matched by position."""
    import numpy as np

    if len(ref) != len(got):
        raise ValueError(f"{len(ref)} reference outputs against {len(got)}")
    absd, reld = [], []
    for a, b in zip(ref, got):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(f"output shape {b.shape} against reference {a.shape}")
        d = float(np.max(np.abs(a - b))) if a.size else 0.0
        absd.append(d)
        reld.append(d / max(float(np.max(np.abs(a))) if a.size else 0.0, 1e-12))
    return {"max_abs_diff": max(absd), "max_rel_diff": max(reld),
            "per_output_rel_diff": reld}


def compare_matched(ref: list, got: list, max_rows: int = 1000) -> dict | None:
    """`compare` after pairing the rows of a query axis one to one.

    A detector that selects its queries by a top-k over scores lists two queries
    in either order when their scores differ by less than two runtimes' rounding;
    the outputs are then the same rows in another order, and a positional
    comparison reads a large difference where there is none. Applies when every
    output has shape (1, Q, ...) with one Q (at most `max_rows`): each row of
    `got` is paired with the reference row nearest to it over all outputs at
    once, and the pairing must be one to one. Returns None where it does not
    apply, or a `compare` result with `rows_moved` and `one_to_one`.
    """
    import numpy as np

    shapes = [np.shape(a) for a in ref]
    if (not shapes or any(len(s) < 2 or s[0] != 1 or s[1] != shapes[0][1] for s in shapes)
            or shapes[0][1] > max_rows or [np.shape(b) for b in got] != shapes):
        return None
    q = shapes[0][1]
    r = np.concatenate([np.asarray(a, np.float64).reshape(q, -1) for a in ref], axis=1)
    g = np.concatenate([np.asarray(b, np.float64).reshape(q, -1) for b in got], axis=1)
    nearest = np.abs(g[:, None, :] - r[None, :, :]).max(-1).argmin(1)
    if len(set(nearest.tolist())) != q:
        return {"one_to_one": False}
    order = np.empty(q, dtype=int)
    order[nearest] = np.arange(q)            # reference row k <- runtime row order[k]
    aligned = [np.asarray(b)[:, order] for b in got]
    out = compare(ref, aligned)
    out.update(one_to_one=True, rows_moved=int(np.sum(nearest != np.arange(q))))
    return out


def validate(ref: list, got: list, tolerance: float) -> dict:
    """Positional comparison, then the matched one if the first fails; `matches`
    says whether either is within `tolerance` (relative)."""
    pos = compare(ref, got)
    out = {"max_rel_diff": pos["max_rel_diff"], "max_abs_diff": pos["max_abs_diff"],
           "how": "positional", "rows_moved": 0,
           "matches": pos["max_rel_diff"] <= tolerance}
    if not out["matches"]:
        m = compare_matched(ref, got)
        if m is not None and m.get("one_to_one"):
            out.update(how="rows matched", rows_moved=m["rows_moved"],
                       max_rel_diff_matched=m["max_rel_diff"],
                       matches=m["max_rel_diff"] <= tolerance)
        else:
            out["how"] = "positional; no one-to-one row matching"
    return out


def aggregate(checks: list[dict], tolerance: float, selection: bool) -> dict:
    """One verdict over the reference images' `validate` results.

    Without a data-dependent selection every image must agree. With one (a
    two-stage detector's top-k over its proposals, `ModelSpec.selection_boundary`)
    a rounding-level difference at a near-tied cut-off changes which proposals
    are kept, and through the decoder's attention most rows move: that image
    then disagrees by construction, on about a third of real images. A wrong
    graph disagrees on every image, and a trace that froze something of the
    image it was traced on (the first) agrees on that image alone. So at least
    a quarter of the OTHER images, and at least two, must agree; the rest are
    counted as selection changes, never dropped.
    """
    agree = [c["matches"] for c in checks]
    if selection:
        need = max(2, -(-(len(checks) - 1) // 4))
        passed = sum(agree[1:]) >= need
    else:
        need = len(checks)
        passed = all(agree)
    return {"matches": passed, "tolerance_rel": tolerance,
            "images": len(checks), "images_agreeing": sum(agree),
            "required": (f"{need} of the {len(checks) - 1} images after the traced one"
                         if selection else f"all {need}"),
            "per_image_max_rel": [c.get("max_rel_diff_matched", c["max_rel_diff"])
                                  for c in checks],
            "selection_changes": len(checks) - sum(agree) if selection else 0,
            "max_rel_diff_agreeing": max((c.get("max_rel_diff_matched", c["max_rel_diff"])
                                          for c in checks if c["matches"]), default=None),
            "rows_moved": [c["rows_moved"] for c in checks],
            "how": sorted({c["how"] for c in checks})}
