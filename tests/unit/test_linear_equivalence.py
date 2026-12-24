"""
===============================================================================
File:               test_linear_equivalence.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The Linear path checked against the convolutional one.

                    A 1x1 convolution over an image and a Linear layer over the
                    same numbers arranged as tokens compute the same map. So
                    the same producer/consumer pair is built both ways, the
                    same channels are removed, Grams are collected from the
                    same data and the repair is solved; the two results must
                    agree to round-off. Where they differ, the convolutional
                    path is taken as correct.

                    Everything runs in float64, so the only difference between
                    the routes (`F.conv2d`/`F.unfold` against `F.linear` and a
                    reshape) stays at round-off level and the tolerances can
                    be tight.

                    Also covered: resizing a per-channel norm that is not a
                    BatchNorm, consumer discovery refusing a producer that
                    reaches a Linear only through a reshape, and the fact that
                    `nn.MultiheadAttention` is outside what the tracer sees.
===============================================================================
"""
from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn

from suture.algo import pruning, surgery
from suture.engine import compensation as comp
from suture.engine._wiring import channel_patch_rows, consumer_geometry
from suture.utils.topology import discover_consumers

# Sizes shared by every model below, and one keep-set used on both routes.
C_IN, P, C_OUT = 5, 12, 7          # producer input, producer output, consumer output
N, H, W = 3, 4, 6                  # batch and spatial grid (H*W tokens on the Linear side)
KEEP = [0, 2, 3, 5, 8, 9, 11]
REPAIR_ARMS = ("none", "mean_shift", "mean_var", "full", "full_var")
SOLVING_ARMS = REPAIR_ARMS[1:]


class ConvPair(nn.Module):
    """1x1 conv, ReLU, 1x1 conv: a feed-forward block written as convolutions."""

    def __init__(self):
        super().__init__()
        self.prod = nn.Conv2d(C_IN, P, 1, bias=True)
        self.act = nn.ReLU()
        self.cons = nn.Conv2d(P, C_OUT, 1, bias=True)

    def forward(self, x):
        return self.cons(self.act(self.prod(x)))


class LinearPair(nn.Module):
    """Linear, ReLU, Linear: the same block over a [B, T, C] token tensor."""

    def __init__(self):
        super().__init__()
        self.prod = nn.Linear(C_IN, P, bias=True)
        self.act = nn.ReLU()
        self.cons = nn.Linear(P, C_OUT, bias=True)

    def forward(self, x):
        return self.cons(self.act(self.prod(x)))


def _matched_pair(seed: int = 0):
    """Return (conv model, linear model, image input, token input) holding the
    same weights and the same data."""
    torch.manual_seed(seed)
    conv = ConvPair().double().eval()
    lin = LinearPair().double().eval()
    with torch.no_grad():
        # A [O, I, 1, 1] kernel is a [O, I] matrix with two singleton axes.
        for name in ("prod", "cons"):
            src, dst = getattr(conv, name), getattr(lin, name)
            dst.weight.copy_(src.weight[:, :, 0, 0])
            dst.bias.copy_(src.bias)
    x_img = torch.randn(N, C_IN, H, W, dtype=torch.float64)
    # [N, C, H, W] -> [N, H*W, C]: each pixel becomes a token. Both captures
    # then see the same samples, only in another order, which no Gram notices.
    x_tok = x_img.flatten(2).transpose(1, 2).contiguous()
    return conv, lin, x_img, x_tok


def _as_tokens(y_img):
    return y_img.flatten(2).transpose(1, 2)


def _whole(name="cons"):
    return [{"name": name, "offset": 0, "length": P}]


def _grams(conv, lin, x_img, x_tok, keep=KEEP):
    g_conv = comp.accumulate_consumer_grams(conv, conv.cons, [x_img], keep, device="cpu")
    g_lin = comp.accumulate_consumer_grams(lin, lin.cons, [x_tok], keep, device="cpu")
    return g_conv, g_lin


# -----------------------------------------------------------------------------
# Same pair, two spellings
# -----------------------------------------------------------------------------

def test_the_two_models_compute_the_same_function():
    """Precondition for everything else in this file."""
    conv, lin, x_img, x_tok = _matched_pair()
    with torch.no_grad():
        a, b = _as_tokens(conv(x_img)), lin(x_tok)
    assert torch.allclose(a, b, atol=1e-12), f"max|d| {(a - b).abs().max().item():.3e}"


def test_a_linear_consumer_has_a_1x1_footprint():
    assert channel_patch_rows(KEEP, 1, 1) == KEEP
    assert consumer_geometry(nn.Linear(P, C_OUT)) == {
        "kind": "linear", "c_in": P, "c_out": C_OUT, "kh": 1, "kw": 1}


def test_both_routes_collect_the_same_moments():
    conv, lin, x_img, x_tok = _matched_pair()
    g_conv, g_lin = _grams(conv, lin, x_img, x_tok)
    assert g_conv.count == g_lin.count == N * H * W
    assert g_conv.d_in == g_lin.d_in == len(KEEP)
    for field in ("XtX", "YtX", "x_sum", "y_sum", "y_sq"):
        a, b = getattr(g_conv, field), getattr(g_lin, field)
        gap = (a - b).abs().max().item()
        scale = max(a.abs().max().item(), 1.0)
        assert gap / scale < 1e-12, f"{field}: max|d| {gap:.3e} (scale {scale:.3e})"


@pytest.mark.parametrize("varcorr", [False, True])
@pytest.mark.parametrize("l2", [0.0, 1e-3])
def test_the_repaired_consumer_is_the_same_on_both_routes(l2, varcorr):
    """Discovery, cut, capture and solve, end to end on both spellings.

    Comparing only the algebra would miss a wrong offset or a write-back in
    the wrong layout, which are the realistic failures.
    """
    conv, lin, x_img, x_tok = _matched_pair()

    wiring_c, _ = discover_consumers(copy.deepcopy(conv), (N, C_IN, H, W))
    wiring_l, _ = discover_consumers(copy.deepcopy(lin), (N, H * W, C_IN))
    assert wiring_c["prod"] == [{"name": "cons", "offset": 0, "length": P, "kind": "conv"}]
    assert wiring_l["prod"] == [{"name": "cons", "offset": 0, "length": P, "kind": "linear"}]

    cut_c, cut_l = copy.deepcopy(conv), copy.deepcopy(lin)
    kept_c, _, _ = pruning.prune_conv_layer(cut_c, "prod", wiring_c["prod"], keep=KEEP)
    kept_l, _, _ = pruning.prune_linear_layer(cut_l, "prod", wiring_l["prod"], keep=KEEP)
    assert kept_c == kept_l == KEEP
    assert cut_c.cons.in_channels == cut_l.cons.in_features == len(KEEP)

    g_conv, g_lin = _grams(conv, lin, x_img, x_tok)
    opts = dict(l2=l2, varcorr=varcorr, ridge_form="absolute")
    rep_c = comp.build_compensated_consumer(cut_c.cons, g_conv, **opts)
    rep_l = comp.build_compensated_consumer(cut_l.cons, g_lin, **opts)

    assert isinstance(rep_c, nn.Conv2d) and isinstance(rep_l, nn.Linear)
    dw = (rep_c.weight.detach()[:, :, 0, 0] - rep_l.weight.detach()).abs().max().item()
    db = (rep_c.bias.detach() - rep_l.bias.detach()).abs().max().item()
    assert dw < 1e-9, f"weights differ: max|dW| {dw:.3e} (l2={l2}, varcorr={varcorr})"
    assert db < 1e-9, f"biases differ: max|db| {db:.3e} (l2={l2}, varcorr={varcorr})"


def test_both_routes_report_the_same_residual_and_the_solve_lowers_it():
    conv, lin, x_img, x_tok = _matched_pair()
    cut_c, cut_l = copy.deepcopy(conv), copy.deepcopy(lin)
    pruning.prune_conv_layer(cut_c, "prod", _whole(), keep=KEEP)
    pruning.prune_linear_layer(cut_l, "prod", _whole(), keep=KEEP)
    g_conv, g_lin = _grams(conv, lin, x_img, x_tok)

    def residual(grams, layer):
        return comp.consumer_reconstruction_error(grams, layer)

    def solved(grams, layer):
        return residual(grams, comp.build_compensated_consumer(layer, grams,
                                                               ridge_form="absolute"))

    before_c, before_l = residual(g_conv, cut_c.cons), residual(g_lin, cut_l.cons)
    after_c, after_l = solved(g_conv, cut_c.cons), solved(g_lin, cut_l.cons)
    assert abs(before_c - before_l) < 1e-9
    assert abs(after_c - after_l) < 1e-9
    assert after_l < before_l, "the solve must improve on the survivors alone"


def test_keeping_every_channel_returns_the_dense_consumer():
    _, lin, _, x_tok = _matched_pair()
    everything = list(range(P))
    grams = comp.accumulate_consumer_grams(lin, lin.cons, [x_tok], everything, device="cpu")
    solved = comp.build_compensated_consumer(copy.deepcopy(lin.cons), grams, l2=0.0,
                                             ridge_form="absolute")
    dw = (solved.weight.detach() - lin.cons.weight.detach()).abs().max().item()
    db = (solved.bias.detach() - lin.cons.bias.detach()).abs().max().item()
    assert dw < 1e-8 and db < 1e-8, f"max|dW| {dw:.3e}, max|db| {db:.3e}"


def test_the_generic_entry_point_accepts_either_producer_type():
    conv, lin, _, _ = _matched_pair()
    pruning.prune_producer_layer(conv, "prod", _whole(), keep=KEEP, selection="l2")
    pruning.prune_producer_layer(lin, "prod", _whole(), keep=KEEP)
    assert conv.prod.out_channels == lin.prod.out_features == len(KEEP)
    assert conv.cons.in_channels == lin.cons.in_features == len(KEEP)


# -----------------------------------------------------------------------------
# A neighbouring norm that is not a BatchNorm
# -----------------------------------------------------------------------------

class _ChannelLayerNorm(nn.Module):
    """LayerNorm over the channels of an NCHW map, as in ConvNeXt-style blocks.

    Such modules are sometimes registered under the name `bn`, which is why the
    package decides by type and parameter shape rather than by name.
    """

    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class NormPair(nn.Module):
    def __init__(self):
        super().__init__()
        self.prod = nn.Conv2d(C_IN, P, 1, bias=False)
        self.bn = nn.LayerNorm(P)          # a LayerNorm under a BatchNorm-like name
        self.cons = nn.Conv2d(P, C_OUT, 1)

    def forward(self, x):
        h = self.bn(self.prod(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.cons(torch.relu(h))


def test_a_layernorm_beside_the_producer_is_resized_and_the_model_still_runs():
    torch.manual_seed(1)
    net = NormPair().eval()
    x = torch.randn(2, C_IN, H, W)
    _, _, info = pruning.prune_conv_layer(net, "prod", _whole(), keep=KEEP, post_bn_name="bn")
    assert info["sibling_norm"] == "affine"
    assert net.bn.normalized_shape == (len(KEEP),)
    assert net.bn.weight.shape == (len(KEEP),)
    with torch.inference_mode():
        net(x)


def test_affine_norm_slicing_copies_and_declines_what_it_does_not_own():
    norm = nn.LayerNorm(P)
    with torch.no_grad():
        norm.weight.copy_(torch.arange(P, dtype=torch.float32))
    sliced = surgery.slice_channel_affine_norm(norm, KEEP)
    assert sliced is not norm and norm.weight.shape == (P,), "the input was modified"
    assert torch.equal(sliced.weight, torch.tensor(KEEP, dtype=torch.float32))
    # BatchNorms carry running statistics and a mode; `pruning._slice_bn` does those.
    assert surgery.slice_channel_affine_norm(nn.BatchNorm2d(P), KEEP) is None
    # Modules without a 1-D affine weight are not norms to this function.
    assert surgery.slice_channel_affine_norm(nn.ReLU(), KEEP) is None


def test_a_groupnorm_that_no_longer_divides_is_refused():
    gn = nn.GroupNorm(4, 12)
    assert surgery.slice_channel_affine_norm(gn, list(range(8))).num_channels == 8
    with pytest.raises(ValueError, match="num_groups"):
        surgery.slice_channel_affine_norm(gn, KEEP)          # 7 survivors, 4 groups


# -----------------------------------------------------------------------------
# What consumer discovery does not wire
# -----------------------------------------------------------------------------

class FlattenedCNN(nn.Module):
    """Convolution, flatten, Linear: a classifier head, not a channel pair."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(C_IN, P, 1)
        self.fc = nn.Linear(P * H * W, 4)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


def test_a_flatten_between_producer_and_linear_is_not_wired():
    """After the flatten the Linear has C*H*W inputs, not C; wiring the pair
    would index the Linear with channel numbers on the wrong axis."""
    found, _ = discover_consumers(FlattenedCNN().eval(), (2, C_IN, H, W))
    assert found["conv"] == [], f"conv was wired to fc: {found['conv']}"


class TokenTail(nn.Module):
    """Linear, GELU, LayerNorm, Linear: the shape of a transformer MLP tail."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(C_IN, P)
        self.norm = nn.LayerNorm(P)
        self.fc2 = nn.Linear(P, C_OUT)

    def forward(self, x):
        return self.fc2(self.norm(torch.nn.functional.gelu(self.fc1(x))))


def test_a_linear_pair_across_a_layernorm_is_found_cut_and_runs():
    net = TokenTail().eval()
    x = torch.randn(2, 9, C_IN)
    found, _ = discover_consumers(copy.deepcopy(net), (2, 9, C_IN))
    assert found["fc1"] == [{"name": "fc2", "offset": 0, "length": P, "kind": "linear"}]
    pruning.prune_linear_layer(net, "fc1", found["fc1"], keep=KEEP, post_norm_name="norm")
    assert net.fc1.out_features == net.fc2.in_features == len(KEEP)
    with torch.inference_mode():
        assert net(x).shape == (2, 9, C_OUT)


class PackedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        h, _ = self.attn(x, x, x, need_weights=False)
        return self.out(h)


def test_multihead_attention_is_outside_the_traced_linears():
    """`nn.MultiheadAttention` keeps q, k and v as row blocks of one parameter,
    `in_proj_weight`, not as Linear modules; only `out_proj` is a module. The
    value-to-output pair exists mathematically but the tracer, which follows
    `nn.Linear`, does not see it."""
    net = PackedAttention().eval()
    packed = net.attn.in_proj_weight
    assert packed.shape == (24, 8) and not isinstance(packed, nn.Module)
    linear_paths = {name for name, mod in net.named_modules() if isinstance(mod, nn.Linear)}
    assert "attn.out_proj" in linear_paths and "attn.in_proj" not in linear_paths

    found, _ = discover_consumers(net, (2, 5, 8))
    assert found.get("attn.out_proj", []) == [], \
        "nothing downstream of out_proj reads its channels here"


# -----------------------------------------------------------------------------
# The sequential repair driver on the Linear path
# -----------------------------------------------------------------------------
# Experiments run through `repair_plan_sequential`, not through the functions
# above, so the same comparison is repeated at that level: both spellings,
# every repair arm, and the error decomposition the driver reports.

def _one_item_plan():
    return [{"conv_name": "prod", "next_layer_names": ["cons"], "keep": list(KEEP)}]


def _repair_both_routes(arm: str):
    """Repair the conv pair and the Linear pair with the same plan and arm."""
    from suture.engine.decomposition import repair_plan_sequential

    conv, lin, x_img, x_tok = _matched_pair()
    opts = dict(arm=arm, selection="l2", device="cpu", ridge_form="absolute")
    conv_rep = repair_plan_sequential(conv, _one_item_plan(), [x_img], **opts)
    lin_rep = repair_plan_sequential(lin, _one_item_plan(), [x_tok], **opts)
    return conv, lin, x_img, x_tok, conv_rep, lin_rep


@pytest.mark.parametrize("arm", REPAIR_ARMS)
def test_the_driver_repairs_both_spellings_identically(arm):
    """Compared on the network output, which is what a metric is computed from
    and which also exposes correct numbers stored in the wrong layout."""
    conv, lin, x_img, x_tok, _, _ = _repair_both_routes(arm)
    with torch.no_grad():
        a, b = _as_tokens(conv(x_img)), lin(x_tok)
    assert torch.allclose(a, b, atol=1e-9, rtol=0), \
        f"arm {arm}: max|d| {float((a - b).abs().max()):.3e}"


@pytest.mark.parametrize("arm", SOLVING_ARMS)
def test_the_decomposition_runs_on_a_linear_consumer_and_matches(arm):
    """The evaluation refuses a result without its route-gap check, so a
    decomposition that failed on a Linear would block every Linear repair."""
    from suture.engine.decomposition import ROUTE_GAP_GATE

    _, _, _, _, conv_rep, lin_rep = _repair_both_routes(arm)
    dec_l = lin_rep[0]["consumers"]["cons"]["decomposition"]
    dec_c = conv_rep[0]["consumers"]["cons"]["decomposition"]
    assert dec_l is not None and dec_c is not None
    assert dec_l["route_gap_rel"] < ROUTE_GAP_GATE
    # One row per channel on both routes: a 1x1 kernel and a Linear.
    assert dec_l["consumer_k"] == 1 and dec_c["consumer_k"] == 1
    for key in ("J_uncomp", "J_mean", "J_star", "mean_term", "corr_term"):
        assert dec_l[key] == pytest.approx(dec_c[key], rel=1e-9, abs=1e-12), key


@pytest.mark.parametrize("arm", SOLVING_ARMS)
def test_the_layer_residual_matches_between_routes(arm):
    _, _, _, _, conv_rep, lin_rep = _repair_both_routes(arm)
    rel_c = conv_rep[0]["consumers"]["cons"]["residual"]["rel"]
    rel_l = lin_rep[0]["consumers"]["cons"]["residual"]["rel"]
    assert rel_l == pytest.approx(rel_c, rel=1e-9, abs=1e-12)


def test_the_repair_arms_improve_on_no_repair_for_a_linear():
    """Guards against a driver that does nothing on a Linear, which the
    agreement tests above would not notice."""
    from suture.engine.decomposition import repair_plan_sequential

    objective = {}
    for arm in REPAIR_ARMS:
        _, lin, _, x_tok = _matched_pair()
        rep = repair_plan_sequential(lin, _one_item_plan(), [x_tok], arm=arm,
                                     selection="l2", device="cpu", ridge_form="absolute")
        objective[arm] = rep[0]["consumers"]["cons"]["residual"]["J"]
    assert objective["full"] < objective["mean_shift"] < objective["none"]
    # `full` minimises the least-squares objective on this support.
    assert objective["full"] <= min(objective.values()) + 1e-12


def test_bn_variance_correction_without_a_batchnorm_is_refused():
    """`varcorr_sigma='bn'` with `post_bn_fn=None` must raise rather than fall
    back to the captured variance, which would report the default arm under
    the ablation's name."""
    from suture.engine.decomposition import repair_plan_sequential

    _, lin, _, x_tok = _matched_pair()
    with pytest.raises(ValueError, match="post_bn_fn"):
        repair_plan_sequential(lin, _one_item_plan(), [x_tok], arm="full_var",
                               varcorr_sigma="bn", post_bn_fn=None, selection="l2",
                               ridge_form="absolute")


def test_slicing_keeps_the_dtype_of_the_source_layer():
    """A float64 layer must come back float64; a silent float32 copy breaks the
    next forward of a float64 model."""
    conv = nn.Conv2d(4, 6, 3).double()
    fc = nn.Linear(4, 6).double()
    for sliced in (surgery.slice_conv_input(conv, [0, 2]),
                   surgery.slice_conv_output(conv, [0, 2]),
                   surgery.slice_linear_input(fc, [0, 2]),
                   surgery.slice_linear_output(fc, [0, 2])):
        assert sliced.weight.dtype == torch.float64


def test_route_gap_is_defined_when_every_arm_reconstructs_exactly():
    """The gate is min(vs_J, vs_energy), and vs_J skips arms whose objective is
    at float precision relative to the output energy. When all of them are,
    vs_J is undefined (nan) and the energy-normalised gap must stand in, rather
    than an error ending the run."""
    from suture.engine.decomposition import decompose_consumer

    torch.manual_seed(0)
    net = LinearPair().double().eval()
    with torch.no_grad():
        # Removed channels contribute nothing (zero producer rows and zero
        # consumer columns), so every arm reconstructs the output exactly.
        removed = [c for c in range(P) if c not in KEEP]
        net.prod.weight[removed] = 0.0
        net.prod.bias[removed] = 0.0
        net.cons.weight[:, removed] = 0.0
    x = torch.randn(2, 9, C_IN, dtype=torch.float64)
    grams = comp.accumulate_consumer_grams(net, net.cons, [x], list(range(P)))
    dec = decompose_consumer(grams, net.cons, list(KEEP), ridge_form="absolute")
    assert math.isnan(dec["route_gap_vs_J"])
    assert dec["route_gap_rel"] == dec["route_gap_vs_energy"]
    assert dec["route_gap_rel"] < 1e-3
