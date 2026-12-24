"""
Layer surgery (`suture.algo.surgery`): the four channel slicers, BatchNorm
folding and per-channel norm slicing; plus the model-level cut in
`suture.algo.pruning` where it refuses a producer or resizes its norm.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from suture.algo import surgery
from suture.algo.pruning import prune_conv_layer, prune_linear_layer

# Each slicer, how it indexes the weight, and what it does to the bias:
# an output slice selects bias entries, an input slice keeps the bias whole.
OUT, IN = "out", "in"
SLICERS = {
    "conv_out": (surgery.slice_conv_output, OUT),
    "conv_in": (surgery.slice_conv_input, IN),
    "linear_out": (surgery.slice_linear_output, OUT),
    "linear_in": (surgery.slice_linear_input, IN),
}


def _expected_weight(layer, axis, keep):
    w = layer.weight.data
    return w[keep] if axis == OUT else w[:, keep]


def _expected_bias(layer, axis, keep):
    b = layer.bias.data
    return b[keep] if axis == OUT else b


# -----------------------------------------------------------------------------
# The slicers
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("kind, make, seed, keep, shape", [
    ("conv_out", lambda: nn.Conv2d(4, 6, 3, bias=True), 0, [0, 2, 5], (3, 4, 3, 3)),
    ("conv_in", lambda: nn.Conv2d(6, 4, 3, bias=True), 10, [0, 2, 5], (4, 3, 3, 3)),
    ("linear_out", lambda: nn.Linear(8, 10, bias=True), 20, [0, 3, 7, 9], (4, 8)),
    ("linear_in", lambda: nn.Linear(10, 4, bias=True), 30, [0, 3, 7], (4, 3)),
])
def test_sliced_weight_has_the_kept_rows_or_columns(kind, make, seed, keep, shape):
    slicer, axis = SLICERS[kind]
    torch.manual_seed(seed)
    src = make()
    got = slicer(src, keep)
    assert got.weight.shape == shape
    torch.testing.assert_close(got.weight.data, _expected_weight(src, axis, keep))


@pytest.mark.parametrize("kind, make, seed, keep", [
    ("conv_out", lambda: nn.Conv2d(4, 6, 3, bias=True), 1, [1, 3]),
    ("conv_in", lambda: nn.Conv2d(6, 4, 3, bias=True), 11, [1, 3, 5]),
    ("linear_out", lambda: nn.Linear(8, 10, bias=True), 21, [1, 5, 8]),
    ("linear_in", lambda: nn.Linear(10, 4, bias=True), 31, [1, 4, 7]),
])
def test_bias_follows_an_output_slice_and_survives_an_input_slice(kind, make, seed, keep):
    slicer, axis = SLICERS[kind]
    torch.manual_seed(seed)
    src = make()
    torch.testing.assert_close(slicer(src, keep).bias.data, _expected_bias(src, axis, keep))


@pytest.mark.parametrize("kind, make, keep", [
    ("conv_out", lambda: nn.Conv2d(4, 6, 3, bias=False), [0, 1, 2]),
    ("conv_in", lambda: nn.Conv2d(6, 4, 3, bias=False), [0, 2]),
    ("linear_out", lambda: nn.Linear(8, 10, bias=False), [0, 2, 4]),
    ("linear_in", lambda: nn.Linear(10, 4, bias=False), [0, 2, 4]),
])
def test_a_layer_without_bias_stays_without_bias(kind, make, keep):
    slicer, _ = SLICERS[kind]
    assert slicer(make(), keep).bias is None


@pytest.mark.parametrize("kind, make, seed, keep", [
    ("conv_out", lambda: nn.Conv2d(4, 6, 3, bias=True), 2, [0, 2]),
    ("conv_in", lambda: nn.Conv2d(6, 4, 3, bias=True), 12, [0, 2, 4]),
    ("linear_out", lambda: nn.Linear(8, 10, bias=True), 22, [0, 3]),
    ("linear_in", lambda: nn.Linear(10, 4, bias=True), 32, [0, 2, 4]),
])
def test_the_source_layer_is_left_untouched(kind, make, seed, keep):
    slicer, _ = SLICERS[kind]
    torch.manual_seed(seed)
    src = make()
    snapshot = src.weight.data.clone()
    slicer(src, keep)
    torch.testing.assert_close(src.weight.data, snapshot)


def test_an_output_slice_keeps_the_spatial_settings():
    src = nn.Conv2d(4, 8, kernel_size=5, stride=2, padding=2, bias=False)
    got = surgery.slice_conv_output(src, [0, 3, 5])
    assert (got.in_channels, got.out_channels) == (4, 3)
    assert (got.kernel_size, got.stride, got.padding) == ((5, 5), (2, 2), (2, 2))


def test_an_input_slice_changes_only_the_input_width():
    src = nn.Conv2d(8, 4, kernel_size=3, stride=1, padding=1, bias=True)
    got = surgery.slice_conv_input(src, [0, 2, 5])
    assert (got.in_channels, got.out_channels) == (3, 4)
    assert got.kernel_size == (3, 3)


# -----------------------------------------------------------------------------
# A producer slice followed by the matching consumer slice is exact
# -----------------------------------------------------------------------------
# Zeroing the removed producer channels makes their contribution to the
# consumer vanish, so the zeroed dense pair and the sliced pair must agree.

def _zeroed(layer, removed):
    out = deepcopy(layer)
    out.weight.data[removed] = 0.0
    out.bias.data[removed] = 0.0
    return out


def test_sliced_conv_pair_equals_the_zeroed_dense_pair():
    torch.manual_seed(40)
    first = nn.Conv2d(3, 8, 3, padding=1, bias=True)
    second = nn.Conv2d(8, 4, 3, padding=1, bias=True)
    kept, removed = [0, 2, 3, 5], [1, 4, 6, 7]
    reference_first = _zeroed(first, removed)
    cut_first = surgery.slice_conv_output(first, kept)
    cut_second = surgery.slice_conv_input(second, kept)
    x = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        expected = second(reference_first(x))
        actual = cut_second(cut_first(x))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_sliced_linear_pair_equals_the_zeroed_dense_pair():
    torch.manual_seed(41)
    first = nn.Linear(8, 10, bias=True)
    second = nn.Linear(10, 4, bias=True)
    kept, removed = [0, 2, 4, 6, 8], [1, 3, 5, 7, 9]
    reference_first = _zeroed(first, removed)
    cut_first = surgery.slice_linear_output(first, kept)
    cut_second = surgery.slice_linear_input(second, kept)
    x = torch.randn(4, 8)
    with torch.no_grad():
        expected = second(reference_first(x))
        actual = cut_second(cut_first(x))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


# -----------------------------------------------------------------------------
# BatchNorm folding
# -----------------------------------------------------------------------------

def _conv_and_eval_bn(seed, *, bias):
    torch.manual_seed(seed)
    conv = nn.Conv2d(4, 8, 3, padding=1, bias=bias)
    bn = nn.BatchNorm2d(8)
    bn.running_mean = torch.randn(8)
    bn.running_var = torch.rand(8) + 0.1
    return conv, bn.eval()


@pytest.mark.parametrize("seed, bias", [(50, True), (51, False)])
def test_the_folded_conv_reproduces_conv_then_bn(seed, bias):
    conv, bn = _conv_and_eval_bn(seed, bias=bias)
    fused = surgery.fold_bn_into_conv(conv, bn)
    assert fused.bias is not None              # a bias appears even when conv had none
    x = torch.randn(2, 4, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(fused(x), bn(conv(x)), atol=1e-5, rtol=1e-5)


def test_folding_leaves_the_conv_and_the_bn_as_they_were():
    conv, bn = _conv_and_eval_bn(52, bias=True)
    conv_weight, bn_weight = conv.weight.data.clone(), bn.weight.data.clone()
    surgery.fold_bn_into_conv(conv, bn)
    torch.testing.assert_close(conv.weight.data, conv_weight)
    torch.testing.assert_close(bn.weight.data, bn_weight)


# -----------------------------------------------------------------------------
# Model-level cut: refusals and the neighbouring norm
# -----------------------------------------------------------------------------

class _CatOfItself(nn.Module):
    """A producer whose output enters one consumer twice, through a cat."""

    def __init__(self):
        super().__init__()
        self.p = nn.Conv2d(3, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.c = nn.Conv2d(8, 5, 1)

    def forward(self, x):
        h = torch.relu(self.bn(self.p(x)))
        return self.c(torch.cat([h, h], dim=1))


def test_a_consumer_reached_at_two_offsets_is_refused_and_nothing_changes():
    net = _CatOfItself().eval()
    saved = {k: t.clone() for k, t in net.state_dict().items()}
    entries = [{"name": "c", "offset": 0, "length": 4},
               {"name": "c", "offset": 4, "length": 4}]
    with pytest.raises(ValueError, match="more than one offset"):
        prune_conv_layer(net, "p", entries, keep=[0, 2], post_bn_name="bn")
    assert (net.p.out_channels, net.bn.num_features, net.c.in_channels) == (4, 4, 8)
    for key, tensor in net.state_dict().items():
        assert torch.equal(tensor, saved[key]), key


def test_a_batchnorm1d_after_a_linear_is_resized_with_its_statistics():
    # Every BatchNorm (1d, 2d, 3d) is rebuilt with its running buffers and its
    # eval flag; an unresized BatchNorm1d would break the next forward.
    torch.manual_seed(0)
    net = nn.Sequential()
    net.add_module("fc1", nn.Linear(8, 6))
    net.add_module("bn", nn.BatchNorm1d(6))
    net.add_module("fc2", nn.Linear(6, 3))
    net.bn.running_mean.copy_(torch.randn(6))
    net.bn.running_var.copy_(torch.rand(6) + 0.5)
    net.eval()
    kept = [0, 2, 4]
    mu, sigma2 = net.bn.running_mean[kept].clone(), net.bn.running_var[kept].clone()
    _, _, info = prune_linear_layer(net, "fc1", ["fc2"], keep=kept, post_norm_name="bn")
    assert info["sibling_norm"] == "batchnorm"
    assert isinstance(net.bn, nn.BatchNorm1d)
    assert net.bn.num_features == 3 and not net.bn.training
    assert torch.equal(net.bn.running_mean, mu)
    assert torch.equal(net.bn.running_var, sigma2)
    with torch.inference_mode():
        assert net(torch.randn(4, 8)).shape == (4, 3)


def test_groupnorm_slicing_per_channel_and_coarse():
    # One channel per group: any keep-set works and the group count shrinks.
    sliced = surgery.slice_channel_affine_norm(nn.GroupNorm(6, 6), [0, 2, 3])
    assert (sliced.num_groups, sliced.num_channels) == (3, 3)
    assert sliced(torch.randn(2, 3, 4, 4)).shape == (2, 3, 4, 4)
    # Coarser groups stay fixed, so 3 survivors cannot fill 2 groups.
    with pytest.raises(ValueError):
        surgery.slice_channel_affine_norm(nn.GroupNorm(2, 6), [0, 2, 3])
