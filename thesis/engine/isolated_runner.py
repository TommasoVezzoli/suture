"""
===============================================================================
File:               isolated_runner.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Run one job in a fresh interpreter, and report a killed
                    child as a death rather than waiting out its timeout.

                    Every evaluation runs in a process of its own, so no
                    wall-clock figure or metric depends on what ran before it in
                    the same interpreter;
                    `thesis.engine.registry.run_cell_in_fresh_process` is the caller.
                    Model-agnostic: nothing here imports `super_gradients` or
                    `thesis.engine.registry`, because the registry imports this module
                    and must not pay for a detector stack to do so.
===============================================================================
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time


# How often the parent looks up from the queue to ask whether the child is still
# alive. Short enough that a death is noticed promptly, long enough to cost nothing.
_LIVENESS_POLL_S = 2.0


def _run_in_fresh_process(target, args: tuple, timeout: float, fail_label: str) -> dict:
    """Spawn `target(*args, queue)` in a fresh interpreter, return its result dict.

    `target` must `queue.put({...})` exactly once with an 'ok' key; a non-ok
    result raises RuntimeError tagged with `fail_label`, carrying the child's
    traceback.

    The wait polls the child's liveness rather than blocking on the queue. A
    worker that is killed rather than raising (the out-of-memory killer during a
    calibration pass is the realistic case) puts nothing on the queue, so a plain
    `q.get(timeout=...)` would wait out the whole timeout, which is hours. A death
    is reported as a death, with the exit code (negative is the signal that
    killed it; -9 is SIGKILL). A child still running at `timeout` seconds raises
    TimeoutError.
    """
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    p = ctx.Process(target=target, args=args + (q,))
    p.start()
    deadline = time.monotonic() + timeout
    result = None
    try:
        while True:
            try:
                result = q.get(timeout=min(_LIVENESS_POLL_S, max(0.1, deadline - time.monotonic())))
                break
            except queue.Empty:
                if not p.is_alive():
                    # The child may have put its result and exited between the failed
                    # get and this check, so drain once more before calling it a death.
                    try:
                        result = q.get_nowait()
                        break
                    except queue.Empty:
                        pass
                    raise RuntimeError(
                        f"{fail_label}: the worker died without returning a result "
                        f"(exit code {p.exitcode}). A negative code is the signal that "
                        f"killed it — -9 is SIGKILL, which on a calibration pass almost "
                        f"always means the OOM killer. Lower --calib-batches or "
                        f"--batch-size, or use a machine with more memory.")
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"{fail_label}: the worker was still running after {timeout:.0f}s.")
    except Exception:
        p.terminate(); p.join()
        raise
    finally:
        p.join(timeout=10.0)
        if p.is_alive():
            p.terminate()
            p.join()
    if not result.get('ok', False):
        raise RuntimeError(f"{fail_label}:\n" + result.get('tb', '<no traceback>'))
    return result
