"""
Channel importance scores and the selection rule (`suture.algo.scoring`):
L2 against torch's norm, WVR against hand-computed values of its definition
(including the 1x1 fallback), the gradient-based scores against their
formulas, input validation, and the keep/prune split.
"""

import pytest
import torch

from suture.algo import scoring as sc
from thesis.engine import importance as imp


# -----------------------------------------------------------------------------
# L2
# -----------------------------------------------------------------------------

def test_l2_of_a_conv_weight_is_each_filters_norm():
    torch.manual_seed(0)
    weight = torch.randn(8, 4, 3, 3)
    got = sc.get_l2_scores(weight)
    reference = torch.tensor([weight[k].norm() for k in range(8)])
    assert got.shape == (8,)
    assert torch.allclose(got, reference, atol=1e-6)


def test_l2_of_a_linear_weight_is_each_rows_norm():
    torch.manual_seed(0)
    weight = torch.randn(16, 32)
    got = sc.get_l2_scores(weight)
    assert got.shape == (16,)
    assert torch.allclose(got, weight.norm(dim=1), atol=1e-6)


def test_l2_refuses_a_vector():
    with pytest.raises(ValueError, match="at least 2 dims"):
        sc.get_l2_scores(torch.zeros(10))


# -----------------------------------------------------------------------------
# WVR
# -----------------------------------------------------------------------------

def test_wvr_of_a_single_3x3_kernel_is_its_population_variance():
    kernel = torch.arange(1.0, 10.0).view(3, 3)      # 1..9, mean 5
    got = sc.get_wvr_scores(kernel.view(1, 1, 3, 3))
    assert got.shape == (1,)
    # One input channel, so nothing to average: the score is that variance.
    assert torch.allclose(got, kernel.var(unbiased=False).unsqueeze(0), atol=1e-6)


def test_wvr_centres_each_kernel_on_its_own_mean():
    # Channel 0 is constant (variance 0 about its mean 1); channel 1 is
    # [[0, 0], [4, 4]] (variance 4 about its mean 2). Averaged: 2.
    # Centring on the filter's overall mean, 1.5, would instead give
    # (4 * 0.25 + 2 * 2.25 + 2 * 6.25) / 8 = 2.25.
    flat_channel = torch.ones(2, 2)
    split_channel = torch.tensor([[0., 0.], [4., 4.]])
    weight = torch.stack([flat_channel, split_channel]).unsqueeze(0)    # [1, 2, 2, 2]
    got = sc.get_wvr_scores(weight)
    assert torch.allclose(got, torch.tensor([2.0]), atol=1e-6)
    assert not torch.allclose(got, torch.tensor([2.25]), atol=1e-6)


def test_wvr_returns_one_score_per_filter():
    torch.manual_seed(1)
    assert sc.get_wvr_scores(torch.randn(32, 16, 3, 3)).shape == (32,)


def test_wvr_of_a_pointwise_conv_is_not_degenerate():
    # Per-kernel variance of a 1x1 kernel is always zero; the fallback must
    # give scores that actually separate the filters.
    torch.manual_seed(2)
    got = sc.get_wvr_scores(torch.randn(8, 16, 1, 1))
    assert got.shape == (8,)
    assert (got > 0).sum() >= 7, f"pointwise WVR collapsed to zeros: {got}"


def test_wvr_of_a_pointwise_conv_is_the_variance_across_inputs():
    torch.manual_seed(3)
    weight = torch.randn(4, 8, 1, 1)
    reference = weight.view(4, 8).var(dim=1, unbiased=False)
    assert torch.allclose(sc.get_wvr_scores(weight), reference, atol=1e-6)


@pytest.mark.parametrize("shape", [(8, 16), (4, 4, 3, 3, 3)], ids=["linear", "conv3d"])
def test_wvr_accepts_only_conv2d_weights(shape):
    with pytest.raises(ValueError, match="defined for Conv2d"):
        sc.get_wvr_scores(torch.zeros(*shape))


def test_wvr_and_l2_rank_differently():
    # Filter 0: large and constant (high norm, no spatial variation).
    # Filter 1: small horizontal ramps (low norm, high spatial variance).
    ramp = 0.3 * torch.tensor([[-1., 0., 1.]]).repeat(3, 1)
    constant = torch.full((4, 3, 3), 2.0)
    ramps = ramp.expand(4, 3, 3).clone()
    weight = torch.stack([constant, ramps])                  # [2, 4, 3, 3]
    l2, wvr = sc.get_l2_scores(weight), sc.get_wvr_scores(weight)
    assert l2[0] > l2[1]
    assert wvr[1] > wvr[0]


# -----------------------------------------------------------------------------
# Keep/prune split
# -----------------------------------------------------------------------------

def test_the_lowest_scores_are_pruned():
    # Ascending order of scores: 1, 3, 2, 4, 0. 40 % of 5 removes two.
    keep, prune = sc.select_indices_to_prune(torch.tensor([5.0, 1.0, 3.0, 2.0, 4.0]),
                                             target_ratio=0.4)
    assert sorted(prune) == [1, 3]
    assert sorted(keep) == [0, 2, 4]
    assert len(keep) + len(prune) == 5


def test_a_zero_ratio_prunes_nothing():
    keep, prune = sc.select_indices_to_prune(torch.randn(10), target_ratio=0.0)
    assert (keep, prune) == (list(range(10)), [])


def test_both_lists_come_back_sorted():
    torch.manual_seed(4)
    keep, prune = sc.select_indices_to_prune(torch.randn(20), target_ratio=0.3)
    assert keep == sorted(keep)
    assert prune == sorted(prune)
    assert len(prune) == 6


@pytest.mark.parametrize("ratio", [1.0, -0.1])
def test_a_ratio_outside_the_unit_interval_is_refused(ratio):
    with pytest.raises(ValueError, match="target_ratio"):
        sc.select_indices_to_prune(torch.randn(5), target_ratio=ratio)


# -----------------------------------------------------------------------------
# Gradient-based scores
# -----------------------------------------------------------------------------

def test_taylor_is_the_squared_inner_product_per_filter():
    torch.manual_seed(0)
    weight, grad = torch.randn(6, 3, 3, 3), torch.randn(6, 3, 3, 3)
    got = imp.get_taylor_scores(weight, grad)
    reference = torch.tensor([(grad[k] * weight[k]).sum() ** 2 for k in range(6)])
    assert got.shape == (6,)
    assert torch.allclose(got, reference, atol=1e-5)
    assert bool((got >= 0).all())


def test_fisher_trace_sums_each_filter():
    torch.manual_seed(1)
    fisher = torch.rand(5, 4, 3, 3)
    got = imp.get_fisher_trace_scores(fisher)
    assert got.shape == (5,)
    assert torch.allclose(got, fisher.reshape(5, -1).sum(dim=1), atol=1e-6)


def test_fisher_saliency_is_half_the_fisher_weighted_square_norm():
    torch.manual_seed(2)
    weight, fisher = torch.randn(7, 2, 3, 3), torch.rand(7, 2, 3, 3)
    reference = 0.5 * (fisher * weight ** 2).reshape(7, -1).sum(dim=1)
    assert torch.allclose(imp.get_fisher_saliency_scores(weight, fisher), reference, atol=1e-6)


def test_an_isotropic_fisher_makes_saliency_a_scaled_l2_energy():
    # With E[g^2] = c everywhere, saliency = (c / 2) * ||F_i||^2, so the two
    # orderings coincide.
    torch.manual_seed(3)
    weight = torch.randn(10, 4, 3, 3)
    c = 0.37
    saliency = imp.get_fisher_saliency_scores(weight, torch.full_like(weight, c))
    energy = sc.get_l2_scores(weight) ** 2
    assert torch.allclose(saliency, 0.5 * c * energy, atol=1e-5)
    assert torch.equal(saliency.argsort(), energy.argsort())


def test_snr_of_one_weight_is_root_two_obd():
    # One weight per filter: SNR = |w| sqrt(F) and OBD = F w^2 / 2.
    weight = torch.tensor([3.0, -2.0]).view(2, 1, 1, 1)
    fisher = torch.tensor([4.0, 9.0]).view(2, 1, 1, 1)
    snr = imp.get_snr_scores(weight, fisher)
    obd = imp.get_fisher_saliency_scores(weight, fisher)
    assert torch.allclose(snr, torch.sqrt(2 * obd), atol=1e-6)
    assert torch.allclose(snr, torch.tensor([6.0, 6.0]), atol=1e-6)


def test_a_statistic_of_the_wrong_shape_is_refused():
    weight = torch.randn(4, 3, 3, 3)
    with pytest.raises(ValueError, match="must match"):
        imp.get_taylor_scores(weight, torch.randn(4, 3, 3, 2))
    with pytest.raises(ValueError, match="must match"):
        imp.get_snr_scores(weight, torch.randn(4, 2, 3, 3))


def test_all_importances_at_once_agree_with_the_single_scorers():
    torch.manual_seed(5)
    weight, grad, fisher = torch.randn(8, 4, 3, 3), torch.randn(8, 4, 3, 3), torch.rand(8, 4, 3, 3)
    table = imp.compute_filter_importances(weight, grad, fisher)
    assert set(table) == {"l2", "l2_energy", "wvr", "taylor",
                          "fisher_trace", "fisher_saliency", "snr"}
    for key, value in table.items():
        assert value.shape == (8,), key
    assert torch.allclose(table["taylor"], imp.get_taylor_scores(weight, grad))
    assert torch.allclose(table["fisher_saliency"], imp.get_fisher_saliency_scores(weight, fisher))


def test_all_importances_need_a_conv2d_weight():
    with pytest.raises(ValueError, match="4-D"):
        imp.compute_filter_importances(torch.randn(8, 4), torch.randn(8, 4), torch.rand(8, 4))
