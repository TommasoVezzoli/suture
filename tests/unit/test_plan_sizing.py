"""
===============================================================================
File:               test_plan_sizing.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Tests for how many filters a plan item keeps.

                    The surgery, the sequential repair and the closed-form cost
                    model (`flops.realized_plan_cost`) all take the kept count
                    from `scoring.resolve_keep_count`. These tests pin the
                    resolver's rules (precedence of ``keep`` over
                    ``keep_count`` over ``ratio``; ratios truncate, never
                    round) and check that the network the surgery builds and
                    the one the cost model prices have the same width, for
                    every way a plan can state it. They also check that
                    surgery leaves the train/eval mode of the model alone.
===============================================================================
"""

import pytest
import torch
import torch.nn as nn

from suture.algo.pruning import prune_conv_layer
from suture.algo.scoring import resolve_keep_count, select_indices_to_prune
from thesis.engine.flops import realized_plan_cost


# --- the resolver --------------------------------------------------------------

def test_most_specific_spelling_wins():
    # an explicit list (3) over keep_count (7) over ratio (0.9 of 10 -> keep 1)
    cases = [
        ({'keep': [0, 1, 2], 'keep_count': 7, 'ratio': 0.9}, 3),
        ({'keep_count': 7, 'ratio': 0.9}, 7),
        ({'ratio': 0.9}, 1),
    ]
    for spec, kept in cases:
        assert resolve_keep_count(10, **spec) == kept


def test_ratio_is_truncated():
    # 48 * 0.24 = 11.52 and 168 * 0.255 = 42.84: rounding would prune 12 and 43
    for width, ratio, pruned in ((48, 0.24, 11), (168, 0.255, 42)):
        assert resolve_keep_count(width, ratio=ratio) == width - pruned


WIDTH = 64


def test_zero_ratio_keeps_every_filter():
    assert resolve_keep_count(WIDTH, ratio=0.0) == WIDTH


def test_missing_spec_is_refused():
    with pytest.raises(ValueError, match='none'):
        resolve_keep_count(WIDTH)


def test_ratio_outside_unit_interval_is_refused():
    for bad in (1.0, -0.1):
        with pytest.raises(ValueError, match='ratio'):
            resolve_keep_count(WIDTH, ratio=bad)


def test_keep_count_beyond_the_layer_is_refused():
    for bad in (0, WIDTH + 1):
        with pytest.raises(ValueError, match='outside'):
            resolve_keep_count(WIDTH, keep_count=bad)


# --- choosing the indices ------------------------------------------------------

def test_ratio_and_matching_keep_count_select_the_same_filters():
    scores = torch.arange(0.0, 10.0)
    from_ratio, _ = select_indices_to_prune(scores, 0.35)       # floor(3.5) = 3 pruned
    from_count, _ = select_indices_to_prune(scores, keep_count=7)
    assert from_ratio == from_count == [3, 4, 5, 6, 7, 8, 9]


def test_exactly_one_spelling_is_required():
    scores = torch.randn(8)
    with pytest.raises(ValueError, match="exactly one"):
        select_indices_to_prune(scores, 0.5, keep_count=4)
    with pytest.raises(ValueError, match="exactly one"):
        select_indices_to_prune(scores)


# --- built width equals priced width ---------------------------------------------

class _Chain(nn.Module):
    """A 3x3 producer without bias, its BatchNorm and a 1x1 consumer."""

    def __init__(self, width=48):
        super().__init__()
        self.prod = nn.Conv2d(3, width, kernel_size=3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.cons = nn.Conv2d(width, 16, kernel_size=1, bias=False)

    def forward(self, x):
        return self.cons(self.norm(self.prod(x)))


def _item(**spec):
    return {'conv_name': 'prod', 'next_layer_names': ['cons'], 'post_bn_name': 'norm',
            **spec}


def _cut(model, ratio, **spec):
    """Prune `prod` of a `_Chain` in place with the L2 selector, on CPU."""
    prune_conv_layer(model, 'prod', ['cons'], ratio, post_bn_name='norm',
                     selection='l2', device='cpu', **spec)


def _width_after_surgery(item, c_out):
    model = _Chain(c_out).eval()
    _cut(model, item.get('ratio'), keep=item.get('keep'), keep_count=item.get('keep_count'))
    return model.prod.out_channels


def _width_from_cost_model(item, c_out):
    model = _Chain(c_out).eval()
    n_params = sum(p.numel() for p in model.parameters())
    cost = realized_plan_cost(model, [item], input_size=(1, 3, 8, 8),
                              device='cpu', add_compensation_bias=False)
    assert cost['params0'] == n_params
    # one filter = 27 producer weights + 2 norm parameters + 16 consumer weights
    return c_out - cost['params_removed'] // (27 + 2 + 16)


@pytest.mark.parametrize('c_out, ratio', [
    (48, 0.24), (168, 0.255), (168, 0.15),    # fractional products: 11.52, 42.84, 25.2
    (256, 0.5), (128, 0.75), (48, 0.333333333333333),
])
def test_ratio_plan_builds_and_prices_the_same_width(c_out, ratio):
    item = _item(ratio=ratio)
    assert _width_after_surgery(item, c_out) == _width_from_cost_model(item, c_out)


@pytest.mark.parametrize('c_out, keep_count, ratio', [
    (48, 32, 0.3333333333333334), (168, 96, 0.4285714285714286),   # consistent
    (48, 30, 0.24), (168, 100, 0.255),                             # inconsistent
])
def test_keep_count_overrides_ratio_on_both_sides(c_out, keep_count, ratio):
    item = _item(keep_count=keep_count, ratio=ratio)
    assert _width_after_surgery(item, c_out) == keep_count
    assert _width_from_cost_model(item, c_out) == keep_count


def test_keep_list_overrides_keep_count_and_ratio():
    keep = list(range(5))
    item = _item(keep=keep, keep_count=30, ratio=0.24)
    assert _width_after_surgery(item, 48) == len(keep)
    assert _width_from_cost_model(item, 48) == len(keep)


# --- surgery keeps the module mode ------------------------------------------------

def _chain_with_statistics():
    """A `_Chain` whose BatchNorm has seen ten random batches in train mode."""
    model = _Chain().train()
    with torch.no_grad():
        for _step in range(10):
            model(torch.randn(4, 3, 8, 8))
    return model


@pytest.mark.parametrize('mode', [False, True], ids=['eval', 'train'])
def test_surgery_keeps_train_or_eval_mode(mode):
    """The rebuilt BatchNorm is a new module, which defaults to train mode; the
    surgery must give it the mode of the model it came from."""
    model = _chain_with_statistics().train(mode)
    _cut(model, 0.5)
    assert model.norm.training is mode
    assert model.cons.training is mode


def test_pruned_eval_model_is_deterministic():
    """After pruning in eval mode, two forwards agree and running stats stay put."""
    model = _chain_with_statistics().eval()
    _cut(model, 0.5)
    batch = torch.randn(2, 3, 8, 8)
    mean_before = model.norm.running_mean.clone()
    with torch.no_grad():
        a, b = model(batch), model(batch)
    assert torch.equal(a, b)
    assert torch.equal(model.norm.running_mean, mean_before)
