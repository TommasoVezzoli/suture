"""
Variance correction of the solved consumer weights
(`suture.engine.compensation.variance_correct`), and how it is reached through
`build_compensated_consumer` and the ``full_var`` repair arm.

The checks, most important first:

  1. After correction the repaired layer reproduces both the mean and the
     variance of the calibration target. This is read off a real Conv2d
     forward, so a write-back or reshape error fails it too.
  2. When the fit is exact the scale is 1 and the solution is unchanged, and
     leaving the flag off gives exactly the plain solve.
  3. Least squares only ever shrinks the output spread, so every scale is at
     least 1; an all-zero output row keeps scale 1 instead of dividing by ~0;
     a substituted target variance is the one that gets matched.
  4. Argument combinations that would quietly write a wrong layer raise.
  5. The ``bn`` target reaches the layer the driver writes.
"""

import pytest
import torch
import torch.nn as nn

from suture.engine.compensation import (ConsumerGramAccumulator,
                                        build_compensated_consumer, variance_correct)
from suture.engine.decomposition import (REPAIR_ARMS, VARCORR_SIGMA,
                                         repair_plan_sequential, restrict_accumulator)

RIDGE = 1e-12          # effectively no regularisation
F64 = torch.float64


def _problem(seed, n_kept=5, n_cut=3, n_out=4, n_rows=4000):
    """Inputs, targets and the surviving input indices of a linear layer.

    Inputs are mixed by a random matrix, so the cut channels stay correlated
    with the kept ones: the restricted fit is inexact and its variance shrinks.
    """
    torch.manual_seed(seed)
    width = n_kept + n_cut
    mix = torch.randn(width, width, dtype=F64)
    latent = torch.randn(width, n_rows, dtype=F64)
    offset = torch.randn(width, 1, dtype=F64)
    inputs = mix @ latent + offset
    weight = torch.randn(n_out, width, dtype=F64)
    bias = torch.randn(n_out, dtype=F64)
    targets = weight @ inputs + bias[:, None]
    return inputs, targets, list(range(n_kept))


def _kept_stats(inputs, targets, kept):
    """Accumulate the full Gram, then restrict it to `kept`, as the repair does.

    The consumer is 1x1, so each patch row is one input channel.
    """
    stats = ConsumerGramAccumulator(d_in=inputs.shape[0], c_out=targets.shape[0])
    stats.update(inputs, targets)
    return restrict_accumulator(stats, kept)


def _as_images(inputs, kept):
    """The kept rows as a batch of 1x1 images, one per column."""
    return inputs[kept].t().reshape(inputs.shape[1], len(kept), 1, 1)


def _layer_output(layer, inputs, kept, n_out):
    """Run `layer` on the kept inputs; return outputs as (channels, rows)."""
    return layer(_as_images(inputs, kept)).reshape(inputs.shape[1], n_out).t()


def _mean_var(rows):
    """Per-row mean and population variance."""
    return rows.mean(dim=1), rows.var(dim=1, unbiased=False)


def _bare_consumer(n_in, n_out):
    return nn.Conv2d(n_in, n_out, kernel_size=1, bias=False).double()


def _plain_solution(seed):
    """The restricted statistics and the uncorrected weights for one seed."""
    stats = _kept_stats(*_problem(seed))
    weight, _ = stats.solve(l2=RIDGE, fit_bias=True, ridge_form="absolute")
    return stats, weight


# 1. Both moments are matched -------------------------------------------------

def test_correction_matches_target_mean_and_variance():
    inputs, targets, kept = _problem(0)
    n_out = targets.shape[0]
    stats = _kept_stats(inputs, targets, kept)
    layer = build_compensated_consumer(_bare_consumer(len(kept), n_out), stats,
                                       l2=RIDGE, varcorr=True, ridge_form="absolute")

    out_mean, out_var = _mean_var(_layer_output(layer, inputs, kept, n_out))
    ref_mean, ref_var = _mean_var(targets)
    assert torch.allclose(out_mean, ref_mean, rtol=1e-8, atol=1e-8)
    assert torch.allclose(out_var, ref_var, rtol=1e-8, atol=1e-8)


def test_uncorrected_fit_has_the_right_mean_and_too_little_variance():
    """The premise of the arm: the plain least-squares fit gets the mean right
    and the spread short. Without this the correction would have no purpose."""
    inputs, targets, kept = _problem(5)
    n_out = targets.shape[0]
    stats = _kept_stats(inputs, targets, kept)
    layer = build_compensated_consumer(_bare_consumer(len(kept), n_out), stats,
                                       l2=RIDGE, ridge_form="absolute")

    out_mean, out_var = _mean_var(_layer_output(layer, inputs, kept, n_out))
    ref_mean, ref_var = _mean_var(targets)
    assert torch.allclose(out_mean, ref_mean, rtol=1e-8, atol=1e-8)
    assert (out_var < ref_var).all(), "a least-squares fit should lose variance"


# 2. No-op cases ----------------------------------------------------------------

def test_scale_is_one_when_no_channel_is_cut():
    """Keeping every input makes the fit exact, so the target spread equals the
    fitted one and nothing is rescaled."""
    inputs, targets, _ = _problem(2)
    stats = _kept_stats(inputs, targets, list(range(inputs.shape[0])))
    weight, bias = stats.solve(l2=RIDGE, fit_bias=True, ridge_form="absolute")

    new_weight, new_bias, scale = variance_correct(weight, stats)
    for got, want in ((scale, torch.ones_like(scale)), (new_weight, weight),
                      (new_bias, bias)):
        assert torch.allclose(got, want, rtol=1e-6, atol=1e-6)


def test_flag_off_equals_flag_absent_exactly():
    """With ``varcorr`` left at its default the written layer is bit-identical
    to the one written with ``varcorr=False``."""
    inputs, targets, kept = _problem(4)
    stats = _kept_stats(inputs, targets, kept)
    consumer = _bare_consumer(len(kept), targets.shape[0])

    default = build_compensated_consumer(consumer, stats, l2=1e-3, ridge_form="absolute")
    explicit = build_compensated_consumer(consumer, stats, l2=1e-3, varcorr=False,
                                          ridge_form="absolute")
    assert torch.equal(default.weight, explicit.weight)
    assert torch.equal(default.bias, explicit.bias)


# 3. Direction, zero rows, substituted target ----------------------------------

def test_no_scale_is_below_one():
    stats, weight = _plain_solution(6)
    scale = variance_correct(weight, stats)[2]
    assert (scale >= 1.0 - 1e-9).all()


def test_all_zero_output_row_keeps_scale_one():
    """A zero weight row has no fitted variance to scale up, so it gets 1."""
    stats, weight = _plain_solution(8)
    weight[0] = 0.0
    scale = variance_correct(weight, stats)[2]
    assert scale[0] == 1.0
    assert (scale[1:] > 1.0).all()


def test_given_target_variance_is_the_one_reproduced():
    """``dense_sigma2`` is how the ``bn`` variant injects its target: the layer
    must come out with exactly that variance."""
    inputs, targets, kept = _problem(9)
    n_out = targets.shape[0]
    stats = _kept_stats(inputs, targets, kept)
    wanted = torch.full((n_out,), 3.0, dtype=F64)

    layer = build_compensated_consumer(_bare_consumer(len(kept), n_out), stats,
                                       l2=RIDGE, varcorr=True, dense_sigma2=wanted,
                                       ridge_form="absolute")
    out_var = _mean_var(_layer_output(layer, inputs, kept, n_out))[1]
    assert torch.allclose(out_var, wanted, rtol=1e-8, atol=1e-8)


# 4. Refused argument combinations ----------------------------------------------

def _consumer_and_stats(seed):
    inputs, targets, kept = _problem(seed)
    stats = _kept_stats(inputs, targets, kept)
    return _bare_consumer(len(kept), targets.shape[0]), stats, targets.shape[0]


def test_correction_needs_an_intercept():
    consumer, stats, _ = _consumer_and_stats(10)
    with pytest.raises(ValueError, match="fit_bias"):
        build_compensated_consumer(consumer, stats, varcorr=True, fit_bias=False,
                                   ridge_form="absolute")


def test_target_variance_without_the_correction_raises():
    consumer, stats, n_out = _consumer_and_stats(11)
    unused = torch.ones(n_out, dtype=F64)
    with pytest.raises(ValueError, match="ignored"):
        build_compensated_consumer(consumer, stats, dense_sigma2=unused,
                                   ridge_form="absolute")


def test_correction_rejects_the_unrestricted_gram():
    """Scaling against the full-width Gram would use the wrong surviving-input
    covariance and still produce a believable layer, so it must raise."""
    inputs, targets, kept = _problem(12)
    whole = ConsumerGramAccumulator(d_in=inputs.shape[0], c_out=targets.shape[0])
    whole.update(inputs, targets)
    weight, _ = restrict_accumulator(whole, kept).solve(
        l2=RIDGE, fit_bias=True, ridge_form="absolute")
    with pytest.raises(ValueError, match="restricted"):
        variance_correct(weight, whole)


def test_arm_and_target_names():
    assert "full_var" in REPAIR_ARMS
    assert VARCORR_SIGMA == ("captured", "bn")


# 5. The ``bn`` target through the driver ---------------------------------------

class _ConsumerFollowedByNorm(nn.Module):
    """Conv, BatchNorm, ReLU, then a 1x1 consumer with its own BatchNorm.

    ``varcorr_sigma='bn'`` reads the consumer's BatchNorm. The networks in
    `test_decomposition.py` have none after the consumer, so there the
    substitution would have nothing to read and change nothing.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)
        self.act = nn.ReLU()
        self.cons = nn.Conv2d(8, 6, kernel_size=1)
        self.cons_bn = nn.BatchNorm2d(6)

    def forward(self, x):
        hidden = self.act(self.bn(self.conv(x)))
        return self.cons_bn(self.cons(hidden))


_HALF_CUT = [{"conv_name": "conv", "post_bn_name": "bn", "ratio": 0.5,
              "next_layer_names": ["cons"]}]


def _net_and_calibration():
    """A network with non-trivial running statistics, and 12 calibration batches."""
    torch.manual_seed(23)
    net = _ConsumerFollowedByNorm().train()
    with torch.no_grad():
        for _ in range(4):
            net(torch.randn(4, 3, 16, 16))
    net.eval()
    return net, [torch.randn(2, 3, 16, 16) for _ in range(12)]


def _norm_after(model, consumer_name):
    if consumer_name == "cons":
        return model.cons_bn
    return None


def _repair_with(target):
    net, calib = _net_and_calibration()
    repair_plan_sequential(net, _HALF_CUT, calib, arm="full_var", selection="l2",
                           l2=1e-4, device="cpu", decompose=False, progress=False,
                           varcorr_sigma=target, post_bn_fn=_norm_after,
                           ridge_form="absolute")
    return net


def test_bn_target_changes_the_repaired_weights():
    """If the ``bn`` target stopped reaching the arm, the two variants would write
    the same layer and the ablation would silently repeat the default."""
    from_capture = _repair_with("captured")
    from_norm = _repair_with("bn")
    assert torch.isfinite(from_norm.cons.weight).all()
    assert not torch.allclose(from_capture.cons.weight, from_norm.cons.weight, atol=1e-7)


def test_bn_target_requires_post_bn_fn():
    net, calib = _net_and_calibration()
    with pytest.raises(ValueError, match="post_bn_fn"):
        repair_plan_sequential(net, _HALF_CUT, calib, arm="full_var", device="cpu",
                               varcorr_sigma="bn", progress=False, selection="l2",
                               ridge_form="absolute")
