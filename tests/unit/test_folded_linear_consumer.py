"""The flattened conv -> flatten -> Linear edge. SimpleCNN is the only network of
the four that has one.

The danger is specific: `keep_abs` is in CHANNEL space, but `slice_linear_input`
indexes FEATURES. Passing channels straight through keeps features 0..C-1 of
C*kh*kw -- a wrong layer that still forwards and still trains.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from suture.engine._wiring import channel_patch_rows, consumer_geometry  # noqa: E402
from suture.algo.pruning import _slice_consumer_input  # noqa: E402
from suture.utils.topology import discover_consumers  # noqa: E402


class _Folded(nn.Module):
    """conv -> pool -> flatten -> fc, the classic classifier head."""

    def __init__(self, c_out=4, hw=3, n_out=5):
        super().__init__()
        self.conv = nn.Conv2d(3, c_out, 3, padding=1)
        self.fc = nn.Linear(c_out * hw * hw, n_out)
        self.hw = hw

    def forward(self, x):
        x = torch.nn.functional.adaptive_avg_pool2d(
            torch.relu(self.conv(x)), (self.hw, self.hw))
        return self.fc(x.view(x.size(0), -1))


# --- geometry --------------------------------------------------------------

def test_patch_divides_the_fold_out_of_a_linear():
    fc = nn.Linear(4 * 3 * 3, 5)
    assert consumer_geometry(fc)["c_in"] == 36           # no patch: raw features
    g = consumer_geometry(fc, (3, 3))
    assert (g["c_in"], g["kh"], g["kw"]) == (4, 3, 3)    # with patch: channels


def test_a_patch_that_does_not_divide_is_REFUSED():
    fc = nn.Linear(35, 5)
    with pytest.raises(ValueError, match="not channel-major"):
        consumer_geometry(fc, (3, 3))


def test_a_conv_consumer_never_takes_a_foreign_patch():
    conv = nn.Conv2d(4, 8, 3)
    assert consumer_geometry(conv, (3, 3))["kh"] == 3     # agrees with kernel
    with pytest.raises(ValueError, match="never folded"):
        consumer_geometry(conv, (5, 5))


# --- tracing ---------------------------------------------------------------

def test_the_fold_is_traced_ONLY_when_the_flag_is_on():
    m = _Folded().eval()
    off, _, _ = discover_consumers(m, (1, 3, 8, 8), device="cpu", with_norms=True)
    on, _, _ = discover_consumers(m, (1, 3, 8, 8), device="cpu", with_norms=True,
                                  fold_linear=True)
    assert off.get("conv") == []                     # rejected: 4 != 36
    assert [e["name"] for e in on["conv"]] == ["fc"]
    assert tuple(on["conv"][0]["patch"]) == (3, 3)


# --- the surgery, which is where a silent error would live -----------------

def test_folded_slice_keeps_the_KEPT_CHANNELS_BLOCKS_not_the_first_features():
    """THE test. Channel c owns features [c*9, (c+1)*9)."""
    fc = nn.Linear(4 * 9, 5)
    with torch.no_grad():
        fc.weight.copy_(torch.arange(5 * 36, dtype=torch.float32).reshape(5, 36))
    keep = [0, 2]
    sliced = _slice_consumer_input(fc, keep, patch=(3, 3))

    assert sliced.in_features == len(keep) * 9           # 18, not 2
    expected_cols = channel_patch_rows(keep, 3, 3)
    assert expected_cols == list(range(0, 9)) + list(range(18, 27))
    assert torch.equal(sliced.weight, fc.weight[:, expected_cols])

    # the bug this guards: without the patch it would keep features [0, 2]
    wrong = _slice_consumer_input(fc, keep, patch=None)
    assert wrong.in_features == 2
    assert not torch.equal(wrong.weight, sliced.weight)


def test_unfolded_linear_slicing_is_unchanged_by_the_new_argument():
    fc = nn.Linear(6, 3)
    a = _slice_consumer_input(fc, [1, 4])
    b = _slice_consumer_input(fc, [1, 4], patch=None)
    assert torch.equal(a.weight, b.weight) and a.in_features == 2


def test_a_conv_consumer_is_untouched_by_the_patch_argument():
    conv = nn.Conv2d(6, 3, 3)
    a = _slice_consumer_input(conv, [0, 5])
    assert a.in_channels == 2
    assert torch.equal(a.weight, conv.weight[:, [0, 5]])


# --- end to end ------------------------------------------------------------

def test_pruning_the_conv_leaves_a_model_that_still_forwards():
    from suture.algo.pruning import prune_conv_layer
    m = _Folded().eval()
    keep = [0, 2]
    prune_conv_layer(m, "conv", [{"name": "fc", "offset": 0, "length": 4,
                                  "patch": (3, 3)}], keep=keep, selection="l2")
    assert m.conv.out_channels == 2
    assert m.fc.in_features == 2 * 9
    m(torch.randn(2, 3, 8, 8))          # must not raise


# --- the boundary of the admission check -------------------------------------
#
# The check is arithmetic, not layout: `_channel_consumer_entries` accepts a
# fold when `length * fold[0] * fold[1] == width`. These two tests pin both
# sides of that -- what it correctly refuses, and the case it cannot refuse.

class _Permuted(nn.Module):
    """conv -> permute to NHWC -> flatten -> Linear. NOT channel-major."""

    def __init__(self, c_out=4, hw=8):
        super().__init__()
        self.conv = nn.Conv2d(3, c_out, 3, padding=1)
        self.fc = nn.Linear(hw * hw * c_out, 5)

    def forward(self, x):
        h = self.conv(x).permute(0, 2, 3, 1)
        return self.fc(h.reshape(x.shape[0], -1))


def test_a_reordered_flatten_is_REFUSED_when_the_arithmetic_can_see_it():
    """C != H: the permuted extents stop multiplying out, so the fold is refused."""
    m = _Permuted(c_out=4, hw=8).eval()
    on, _, _ = discover_consumers(m, (1, 3, 8, 8), device="cpu",
                                  with_norms=True, fold_linear=True)
    assert on.get("conv") == []


def test_a_reordered_flatten_is_refused_even_when_C_equals_H_equals_W():
    """With C == H == W the arithmetic cannot tell a spatial-major flatten from a
    channel-major one, so the tracer refuses any fold of a tensor that went
    through an axis reorder; the record itself still reaches the consumer."""
    m = _Permuted(c_out=8, hw=8).eval()
    on, _, _ = discover_consumers(m, (1, 3, 8, 8), device="cpu",
                                  with_norms=True, fold_linear=True)
    assert on.get("conv") == []


class _FlattenModule(nn.Module):
    """conv -> pool -> nn.Flatten() -> fc: the fold happens inside a leaf module."""

    def __init__(self, c_out=4, hw=3):
        super().__init__()
        self.conv = nn.Conv2d(3, c_out, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(hw)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(c_out * hw * hw, 5)

    def forward(self, x):
        return self.fc(self.flat(self.pool(torch.relu(self.conv(x)))))


def test_a_flatten_module_keeps_the_fold_its_own_ops_recorded():
    """A passthrough module's output keeps the record its internal ops stamped,
    so an `nn.Flatten` fold is traced like a functional one."""
    m = _FlattenModule().eval()
    on, _, _ = discover_consumers(m, (1, 3, 6, 6), device="cpu",
                                  with_norms=True, fold_linear=True)
    assert [e["name"] for e in on["conv"]] == ["fc"]
    assert tuple(on["conv"][0]["patch"]) == (3, 3)


class _FoldedCat(nn.Module):
    """Two conv -> flatten branches concatenated into one Linear."""

    def __init__(self, c_out=4, hw=3):
        super().__init__()
        self.a = nn.Conv2d(3, c_out, 3, padding=1)
        self.b = nn.Conv2d(3, c_out, 3, padding=1)
        self.hw = hw
        self.fc = nn.Linear(2 * c_out * hw * hw, 5)

    def forward(self, x):
        fa = torch.nn.functional.adaptive_avg_pool2d(self.a(x), self.hw).flatten(1)
        fb = torch.nn.functional.adaptive_avg_pool2d(self.b(x), self.hw).flatten(1)
        return self.fc(torch.cat([fa, fb], dim=1))


def test_a_folded_producer_inside_a_cat_is_not_given_a_channel_offset():
    """Cat offsets on a flattened axis count features, not channels, so a folded
    contribution is dropped rather than wired at a meaningless offset."""
    m = _FoldedCat().eval()
    on, _, _ = discover_consumers(m, (1, 3, 6, 6), device="cpu",
                                  with_norms=True, fold_linear=True)
    assert on.get("a") == [] and on.get("b") == []
