"""
===============================================================================
File:               phase_timer.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Wall-clock time by phase, behind the ladder's `t_*` columns.
                    A cell's total is dominated by the evaluation, which is not
                    part of the method, so comparing the repair's cost with
                    fine-tuning needs the repair's own share, and that can only
                    be taken while the cell runs.

                    Phases are additive, never nested: the caller brackets
                    sibling regions, and whatever is not bracketed shows up as
                    the gap between `total` and the sum. A phase is charged to
                    the party that asked for the work, not to whichever code it
                    sits next to.

                    This is host wall-clock time with no synchronisation, so on
                    CUDA a cell's per-phase split is indicative and only its
                    `total` is exact. A `cuda.synchronize()` inside the repair
                    would change what is measured, so none is added here; the
                    exact figure is `registry._worker_main`'s `t_intervention`,
                    synchronised on each side of the whole intervention.
===============================================================================
"""

from __future__ import annotations

import time
from contextlib import contextmanager


@contextmanager
def accumulate_into(bucket: dict | None, phase: str):
    """Add the block's elapsed seconds to ``bucket[phase]``.

    The dict-shaped half of :class:`PhaseTimer`, for a callee that is handed a
    bucket by its caller rather than owning one. A ``None`` bucket times nothing
    and costs one branch, which is what lets an instrumented function stay the
    single code path instead of growing an uninstrumented twin.
    """
    if bucket is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        bucket[phase] = bucket.get(phase, 0.0) + (time.perf_counter() - t0)


class PhaseTimer:
    """Named wall-clock buckets, accumulated across repeated entries.

    ``with pt("solve"): ...`` adds the elapsed seconds to ``solve``. A phase
    entered once per plan layer therefore ends up holding the whole plan's cost
    of that phase, which is what a per-cell column wants.

    Example:
        >>> pt = PhaseTimer()
        >>> with pt("surgery"):
        ...     pass
        >>> "surgery" in pt.as_dict()
        True
    """

    __slots__ = ("_t", "_t0")

    def __init__(self) -> None:
        self._t: dict[str, float] = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def __call__(self, phase: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._t[phase] = self._t.get(phase, 0.0) + (time.perf_counter() - t0)

    def as_bucket(self) -> dict:
        """The live bucket dict, for a callee that accumulates with
        :func:`accumulate_into`.

        Handing out the dict rather than merging afterwards keeps a callee's phases
        siblings of the caller's: `capture` and `solve` land in the same namespace as
        `build` and `evaluate`, so one `as_dict()` is the whole cell's split and
        `unaccounted` stays meaningful.
        """
        return self._t

    def add(self, phase: str, seconds: float) -> None:
        """Fold in a duration measured elsewhere (a subprocess, a returned dict)."""
        self._t[phase] = self._t.get(phase, 0.0) + float(seconds)

    def merge(self, other: dict | None, *, prefix: str = "") -> None:
        """Fold in another timer's buckets; this is how a child's split reaches a parent."""
        for k, v in (other or {}).items():
            self.add(f"{prefix}{k}", v)

    @property
    def total(self) -> float:
        """Wall clock since construction. The exact figure; the buckets are the split."""
        return time.perf_counter() - self._t0

    @property
    def accounted(self) -> float:
        """Sum of the buckets; never more than :attr:`total` if phases are siblings."""
        return sum(self._t.values())

    def as_dict(self, *, ndigits: int = 3) -> dict[str, float]:
        """The buckets, rounded, plus `total` and the `unaccounted` remainder.

        `unaccounted` is reported rather than hidden: it is the part of the cell no
        phase claimed (imports, process teardown, code added outside any bracket),
        and a growing column is how a missing bracket shows itself. It is clipped at
        zero.
        """
        out = {k: round(v, ndigits) for k, v in sorted(self._t.items())}
        total = self.total
        out["total"] = round(total, ndigits)
        out["unaccounted"] = round(max(total - self.accounted, 0.0), ndigits)
        return out
