"""
Checks on `suture.algo.allocation.spdy_allocate`. The dynamic programme is
compared with an exhaustive search over every combination, which is cheap at
these sizes and needs no trust in the recursion.
"""

import itertools
import math
import random

import pytest

from suture.algo.allocation import spdy_allocate


def _exhaustive_best(layer_options, budget, step):
    """Best total cost by trying every per-layer choice, skip included, with the
    penalties quantised (rounded up) exactly as the allocator quantises them."""
    capacity = int(math.floor(budget / step + 1e-12))
    menus = []
    for _key, options in layer_options:
        menu = [(0, 0.0)]
        menu += [(int(math.ceil(max(0.0, float(o["penalty"])) / step - 1e-12)),
                  float(o["cost"])) for o in options]
        menus.append(menu)
    feasible = (combo for combo in itertools.product(*menus)
                if sum(w for w, _ in combo) <= capacity)
    return max((sum(g for _, g in combo) for combo in feasible), default=0.0)


def _opt(cost, penalty, **extra):
    return {"cost": cost, "penalty": penalty, **extra}


def _random_instance(rng):
    """2 to 5 layers of 1 to 4 options each, and a budget, all drawn from ``rng``."""
    layers = []
    for layer in range(rng.randint(2, 5)):
        menu = []
        for index in range(rng.randint(1, 4)):
            cost = rng.uniform(0, 10)
            menu.append(_opt(cost, rng.uniform(0, 2), tag=f"L{layer}o{index}"))
        layers.append((f"L{layer}", menu))
    return layers, rng.uniform(0, 4)


def test_agrees_with_exhaustive_search():
    rng = random.Random(0)
    for trial in range(20):
        layers, budget = _random_instance(rng)
        result = spdy_allocate(layers, budget, penalty_step=0.05)
        expected = _exhaustive_best(layers, budget, 0.05)
        assert result["total_cost"] == pytest.approx(expected), f"trial {trial}"
        assert result["total_penalty"] <= budget + 1e-9


def test_a_zero_budget_takes_only_free_options():
    result = spdy_allocate([("a", [_opt(5.0, 1.0)]), ("b", [_opt(3.0, 0.0)])], 0.0)
    assert list(result["chosen"]) == ["b"]
    assert result["total_cost"] == 3.0


def test_a_negative_penalty_buys_no_headroom():
    # Layer a's penalty is clipped to zero; b alone is over the budget.
    result = spdy_allocate([("a", [_opt(1.0, -5.0)]), ("b", [_opt(1.0, 0.6)])], 0.5)
    assert set(result["chosen"]) == {"a"}
    assert result["total_penalty"] == 0.0


def test_the_most_valuable_affordable_option_is_taken():
    menu = [_opt(2.0, 0.4, keep=64), _opt(6.0, 0.9, keep=32), _opt(9.0, 2.5, keep=16)]
    result = spdy_allocate([("a", menu)], 1.0)
    assert result["chosen"]["a"]["keep"] == 32


def test_extra_option_keys_survive():
    option = _opt(1.0, 0.1, keep=128, note="x")
    result = spdy_allocate([("layerX", [option])], 1.0)
    assert result["chosen"]["layerX"]["note"] == "x"


def test_bad_arguments_are_refused():
    bad_calls = {
        "negative budget": lambda: spdy_allocate([], -1.0),
        "zero step": lambda: spdy_allocate([], 1.0, penalty_step=0.0),
        "negative cost": lambda: spdy_allocate([("a", [_opt(-1.0, 0.0)])], 1.0),
    }
    for label, call in bad_calls.items():
        with pytest.raises(ValueError):
            call()
