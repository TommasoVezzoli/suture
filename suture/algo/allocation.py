"""
===============================================================================
File:               allocation.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Global budget allocation in the manner of SPDY (Frantar and
                    Alistarh, ICML 2022). Every layer offers a short menu of
                    cut depths, each scored by what it saves and by the damage
                    it does on its own; the allocator takes at most one entry
                    per layer so that the saving is largest while the summed
                    damage stays inside a budget. The problem is a
                    multiple-choice knapsack, solved exactly by dynamic
                    programming on a quantised damage axis.

                    The menus come from the caller (`engine.sensitivity` in
                    this package), and the allocator neither knows nor cares
                    what a layer or a saving is.

                    The method presumes that per-layer damage adds up. Nothing
                    guarantees it: cutting several layers together can hurt
                    more than the sum of the parts, at small budgets as well
                    as large ones, and residual networks often do. Measure the
                    plan that comes out rather than trusting its predicted
                    total.
===============================================================================
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

_UNREACHABLE = float("-inf")
_SKIP = -1


def _quantise(key, menu: Sequence[Mapping], step: float, capacity: int) -> list[tuple[int, int, float]]:
    """``(index, width, gain)`` for each menu entry that fits the budget on its own.

    The width is the damage in units of ``step``, rounded up, after clipping a
    negative damage to zero. Every entry's gain is validated, including those
    that are then dropped for being too wide.
    """
    usable = []
    for index, entry in enumerate(menu):
        gain = float(entry["cost"])
        if gain < 0:
            raise ValueError(f"negative cost in an option of layer {key!r}.")
        damage = max(0.0, float(entry["penalty"]))
        width = int(math.ceil(damage / step - 1e-12))
        if width <= capacity:
            usable.append((index, width, gain))
    return usable


def _advance(table: list[float], usable) -> tuple[list[float], list[int]]:
    """One layer of the recursion: the new best-gain table and which entry set each slot.

    A slot keeps its previous value (the layer is skipped) unless an entry
    strictly improves on it; on a tie the earlier entry, or the skip, stays.
    """
    best = list(table)
    owner = [_SKIP] * len(table)
    for index, width, gain in usable:
        for slot in range(width, len(table)):
            below = table[slot - width]
            if below != _UNREACHABLE and below + gain > best[slot]:
                best[slot] = below + gain
                owner[slot] = index
    return best, owner


def spdy_allocate(layer_options: Sequence[tuple[object, Sequence[Mapping]]],
                  penalty_budget: float, *, penalty_step: float = 0.01) -> dict:
    """Pick at most one option per layer, maximising total cost under a penalty budget.

    Penalties are quantised to multiples of ``penalty_step`` and rounded up, so
    quantisation can only tighten the plan, never break the budget; an option
    too expensive on its own is never taken. Skipping a layer is free. When two
    plans reach the same total cost, the one occupying fewer penalty steps wins.

    Args:
        layer_options:  ``(layer_key, options)`` pairs. An option is a mapping
                        with ``cost`` (non-negative, maximised) and ``penalty``
                        (summed against the budget; a negative value counts as
                        zero, since it is noise rather than a gain). Any other
                        keys are carried into the result unchanged.
        penalty_budget: Upper bound on the summed penalty.
        penalty_step:   Resolution of the penalty axis; keep it no coarser than
                        the noise on the penalties.

    Returns:
        ``{"chosen": {layer_key: option}, "total_cost": float,
        "total_penalty": float}``. Skipped layers do not appear in ``chosen``;
        ``total_penalty`` sums the clipped, unquantised penalties.

    Raises:
        ValueError: on a negative budget, a non-positive step or a negative cost.
    """
    for label, value, ok in (("penalty_budget", penalty_budget, penalty_budget >= 0),
                             ("penalty_step", penalty_step, penalty_step > 0)):
        if not ok:
            raise ValueError(f"{label} out of range: {value!r}.")
    capacity = int(math.floor(penalty_budget / penalty_step + 1e-12))

    layers = [(key, menu, _quantise(key, menu, penalty_step, capacity))
              for key, menu in layer_options]

    # table[s]: the largest total gain whose quantised penalty is exactly s
    # steps. Zero is a genuine gain, so unreachable slots hold -inf.
    table = [0.0] + [_UNREACHABLE] * capacity
    owners: list[list[int]] = []
    for _key, _menu, usable in layers:
        table, owner = _advance(table, usable)
        owners.append(owner)

    # Highest gain wins; among equal gains, the lowest slot. Slot 0 is always
    # reachable, so the search starts there.
    slot = 0
    for s in range(1, capacity + 1):
        if table[s] > table[slot]:
            slot = s

    # Walk back from the last layer to recover which option each layer took.
    result = {"chosen": {}, "total_cost": 0.0, "total_penalty": 0.0}
    for (key, menu, usable), owner in zip(reversed(layers), reversed(owners)):
        index = owner[slot]
        if index == _SKIP:
            continue
        option = result["chosen"][key] = menu[index]
        result["total_cost"] += float(option["cost"])
        result["total_penalty"] += max(0.0, float(option["penalty"]))
        slot -= dict((i, w) for i, w, _g in usable)[index]
    return result
