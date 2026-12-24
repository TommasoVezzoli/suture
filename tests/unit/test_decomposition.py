"""
Tests for `suture.engine.decomposition` (the mean/correlation split of the
closed-form repair, the repair arms and the plan-level driver) and for
`suture.utils.bn_stats`, the guard that keeps BatchNorm buffer reads safe.

What the main checks protect:

  - `residual_energy_per_channel` equals a brute-force per-sample residual, so
    the moment expansion every J below is read through is correct.
  - Each repair arm is computed by two independent routes, the moment algebra
    (tr(W_P Σ W_Pᵀ) and related terms) and the residual of the parameters
    actually written into the layer, and the routes agree.
  - The variance identity Σ_i(σ_i² − σ*_i²) = tr(W_P Σ_{P|S} W_Pᵀ) holds to float64 precision. Its two sides
    share no code, so agreement checks the whole moment path.
  - The gain split of CORP Eq. (12) is operational: the mean term is what
    refitting the bias alone recovers, the correlation term what the full
    re-solve adds on top.
  - The BatchNorm lemma, numerically: with Σ_PS = 0 by construction the closed
    form reduces to mean-shift compensation (W* = W_S, b* = b + W_P μ_P), the
    most a repair built from per-channel statistics can reach.
  - Capturing every input and restricting afterwards writes the same weights as
    capturing only the survivors, so the ``full`` arm and the production repair
    build the same layer.
"""

import copy

import pytest
import torch
import torch.nn as nn

from suture.algo.surgery import slice_conv_input
from suture.engine.compensation import (ConsumerGramAccumulator, accumulate_consumer_grams,
                                        build_compensated_consumer,
                                        compensate_plan_sequential,
                                        consumer_reconstruction_error)
from suture.engine.decomposition import (
    accumulate_paired_grams,
    accumulate_unrestricted_grams,
    build_mean_shift_consumer,
    decompose_consumer,
    mean_shift_bias,
    repair_plan_sequential,
    residual_energy_per_channel,
    restrict_accumulator,
)
from suture.utils import bn_stats


# ---------------------------------------------------------------------------
# Synthetic fixtures: a 1×1 "consumer" over a hand-built joint distribution, so
# every moment in the algebra is something we chose rather than something we hope.
# ---------------------------------------------------------------------------
def _conv_from_weight(W: torch.Tensor, b: torch.Tensor | None = None) -> nn.Conv2d:
    """A 1×1 Conv2d whose im2col weight matrix is exactly `W` ([c_out, d]).

    Widened to float64 before the copy: rounding W through float32 first would
    put a ~1e-7 relative error into W_P, and the identities below are checked at
    float64 precision precisely so that a real defect in the moment path cannot
    hide behind the fixture's own rounding.
    """
    c_out, d = W.shape
    conv = nn.Conv2d(d, c_out, 1, bias=b is not None).double().eval()
    with torch.no_grad():
        conv.weight.copy_(W.reshape(c_out, d, 1, 1))
        if b is not None:
            conv.bias.copy_(b)
    return conv


def _accumulator(X: torch.Tensor, Y: torch.Tensor) -> ConsumerGramAccumulator:
    acc = ConsumerGramAccumulator(d_in=X.shape[0], c_out=Y.shape[0])
    acc.update(X, Y)
    return acc


def _joint(d_s=5, d_p=3, c_out=4, n=4000, *, decorrelate=False, mu_p_shift=0.0, seed=0):
    """Build (X, Y, W, b, keep_in).

    With `decorrelate` the pruned block is replaced by its residual after
    regression on the surviving block, so the sample cross-covariance Σ_PS is
    exactly zero: the hypothesis of the lemma in `docs/METHOD.md` §5,
    met exactly rather than approximately. `mu_p_shift` then gives the pruned
    block a non-zero mean, which Σ_PS = 0 allows, so a mean term remains.
    """
    torch.manual_seed(seed)
    width = d_s + d_p
    mixing = torch.randn(width, width, dtype=torch.float64)
    latent = torch.randn(width, n, dtype=torch.float64)
    X = mixing @ latent + torch.randn(width, 1, dtype=torch.float64)
    if decorrelate:
        Xs, Xp = X[:d_s], X[d_s:]
        Xs_c = Xs - Xs.mean(dim=1, keepdim=True)
        B = torch.linalg.lstsq(Xs_c.t(), (Xp - Xp.mean(dim=1, keepdim=True)).t()).solution.t()
        Xp_res = Xp - Xp.mean(dim=1, keepdim=True) - B @ Xs_c
        X = torch.cat([Xs, Xp_res + mu_p_shift], dim=0)
    W = torch.randn(c_out, width, dtype=torch.float64)
    b = torch.randn(c_out, dtype=torch.float64)
    Y = W @ X + b[:, None]
    return X, Y, W, b, list(range(d_s))


# ---------------------------------------------------------------------------
# 1. The moment expansion of the residual
# ---------------------------------------------------------------------------
def test_residual_energy_matches_bruteforce():
    X, Y, W, b, keep_in = _joint()
    acc = _accumulator(X, Y)
    torch.manual_seed(7)
    W_hat = torch.randn(Y.shape[0], len(keep_in), dtype=torch.float64)
    b_hat = torch.randn(Y.shape[0], dtype=torch.float64)

    got = residual_energy_per_channel(acc, W_hat, b_hat, keep_in)
    want = ((Y - W_hat @ X[keep_in] - b_hat[:, None]) ** 2).mean(dim=1)
    assert torch.allclose(got, want, rtol=1e-9, atol=1e-9)


def test_residual_energy_with_no_bias():
    X, Y, W, b, keep_in = _joint(seed=3)
    acc = _accumulator(X, Y)
    W_hat = W[:, keep_in]
    got = residual_energy_per_channel(acc, W_hat, None, keep_in)
    want = ((Y - W_hat @ X[keep_in]) ** 2).mean(dim=1)
    assert torch.allclose(got, want, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. The three arms, both routes, and the identities
# ---------------------------------------------------------------------------
def test_arms_ordered_and_routes_agree():
    X, Y, W, b, keep_in = _joint(seed=1)
    acc = _accumulator(X, Y)
    dec = decompose_consumer(acc, _conv_from_weight(W, b), keep_in, l2=1e-12, ridge_form="absolute")
    s = dec.scalars

    # No repair ≥ bias refitted ≥ full solve, strictly here (both terms non-zero).
    assert s["J_uncomp"] > s["J_mean"] > s["J_star"] > 0.0
    # Moment algebra vs achieved residual: same numbers by two disjoint routes.
    assert s["route_gap_rel"] < 1e-10, s["route_gap_rel"]
    # Both terms of CORP Eq. (12) are non-negative, as their proof requires.
    assert s["mean_term"] >= 0.0 and s["corr_term"] >= 0.0
    assert s["mean_share"] == pytest.approx(
        s["mean_term"] / (s["mean_term"] + s["corr_term"]))


def test_gain_split_is_the_two_implementable_repairs():
    """CORP's split is operational: refitting the bias recovers the mean term,
    re-solving recovers the rest.

    So the mean term's share is a statement about a repair, not only an algebraic
    identity.
    """
    X, Y, W, b, keep_in = _joint(seed=2)
    acc = _accumulator(X, Y)
    s = decompose_consumer(acc, _conv_from_weight(W, b), keep_in, l2=1e-12, ridge_form="absolute").scalars

    assert s["mean_term"] == pytest.approx(s["J_uncomp"] - s["J_mean"], rel=1e-9)
    assert s["corr_term"] == pytest.approx(s["J_mean"] - s["J_star"], rel=1e-9)
    assert s["gain_total"] == pytest.approx(s["J_uncomp"] - s["J_star"], rel=1e-9)


def test_variance_identity():
    """Σ_i(σ_i² − σ*_i²) = tr(W_P Σ_{P|S} W_Pᵀ), with no code shared by the sides.

    The left side comes from output variances (`y_sq` and diag(W* Σ_SS W*ᵀ)),
    the right from the pruned weights and a Schur complement.
    """
    for seed in (0, 1, 2):
        X, Y, W, b, keep_in = _joint(seed=seed)
        acc = _accumulator(X, Y)
        s = decompose_consumer(acc, _conv_from_weight(W, b), keep_in, l2=1e-12, ridge_form="absolute").scalars
        assert s["var_identity_rel_gap"] < 1e-10, (seed, s["var_identity_rel_gap"])
        assert s["var_identity_lhs"] == pytest.approx(s["var_identity_rhs"], rel=1e-8)


def test_shrinkage_is_never_upward():
    """σ*_i ≤ σ_i on every output channel."""
    X, Y, W, b, keep_in = _joint(seed=4)
    acc = _accumulator(X, Y)
    dec = decompose_consumer(acc, _conv_from_weight(W, b), keep_in, l2=1e-12, ridge_form="absolute")
    assert bool((dec.vectors["sigma_star"] <= dec.vectors["sigma"] + 1e-12).all())
    assert dec.scalars["shrink_ratio_max"] <= 1.0 + 1e-12
    # Undoing the shrinkage costs a second-order amount ("The penalty is second
    # order in the shrinkage"), below the distortion itself on a well-fitted layer.
    assert 0.0 <= dec.scalars["var_corr_cost"] < dec.scalars["J_star_direct_exact"]


def test_ridge_costs_something_and_is_reported():
    """λ>0 moves the solve off the minimiser; the gap must be positive and small."""
    X, Y, W, b, keep_in = _joint(seed=5)
    acc = _accumulator(X, Y)
    s = decompose_consumer(acc, _conv_from_weight(W, b), keep_in, l2=1e-3, ridge_form="absolute").scalars
    assert s["ridge_cost"] > 0.0
    assert s["J_star_direct"] >= s["J_star_direct_exact"] - 1e-12


# ---------------------------------------------------------------------------
# 3. The lemma: marginal statistics alone give only the mean term
# ---------------------------------------------------------------------------
def test_bn_only_lemma_collapses_to_mean_shift():
    """With Σ_PS = 0 the closed form *is* mean-shift compensation.

    See `docs/METHOD.md` §5. Per-channel
    marginals can only support treating channels as uncorrelated, and then
    W* = W_S and b* = b + W_P μ_P: the correlation term is zero and the whole
    gain is the mean term. Checked here on numbers.
    """
    X, Y, W, b, keep_in = _joint(decorrelate=True, mu_p_shift=0.8, seed=11)
    acc = _accumulator(X, Y)
    conv = _conv_from_weight(W, b)
    s = decompose_consumer(acc, conv, keep_in, l2=1e-12, ridge_form="absolute").scalars

    # The correlation term vanishes; the mean term does not.
    assert s["corr_term"] / s["energy_centred"] < 1e-16
    assert s["mean_share"] == pytest.approx(1.0, abs=1e-12)
    assert s["J_star"] == pytest.approx(s["J_mean"], rel=1e-10)

    # ... and the solved parameters are literally the mean-shift ones.
    rows_p = list(range(len(keep_in), X.shape[0]))
    W_star, b_star = restrict_accumulator(acc, keep_in).solve(l2=1e-12, fit_bias=True, ridge_form="absolute")
    assert torch.allclose(W_star, W[:, keep_in], atol=1e-6)
    assert torch.allclose(b_star, mean_shift_bias(acc, conv, keep_in), atol=1e-6)
    mu_p = acc.x_sum[rows_p] / acc.count
    assert torch.allclose(b_star, b + W[:, rows_p] @ mu_p, atol=1e-6)


def test_mean_var_matches_both_output_moments():
    """Arm (b+): the variance-corrected mean-shift matches σ_i *and* the mean exactly.

    That is its defining property, and the reason it isolates "restoring both marginal
    moments" from "using cross-channel information" (which only the full solve does).
    """
    X, Y, W, b, keep_in = _joint(seed=41)
    acc = _accumulator(X, Y)
    conv = _conv_from_weight(W, b)
    from suture.engine.decomposition import mean_var_parameters
    W_mv, b_mv, s = mean_var_parameters(acc, conv, keep_in)

    Yhat = W_mv @ X[keep_in] + b_mv[:, None]
    assert torch.allclose(Yhat.mean(dim=1), Y.mean(dim=1), rtol=1e-9, atol=1e-9)
    assert torch.allclose(Yhat.var(dim=1, unbiased=False), Y.var(dim=1, unbiased=False),
                          rtol=1e-8, atol=1e-8)
    # `s` is NOT bounded below by 1: it exceeds 1 only where the deleted channels
    # co-vary *positively* with the kept ones through W, which is the expected regime
    # for post-rectifier activations but not for a random W. So this fixture sees
    # both directions, and only the two moment identities above are guaranteed.
    assert bool((s > 0).all()) and s.shape == (Y.shape[0],)


def test_mean_var_reduces_to_mean_shift_at_unit_scale():
    """Passing σ* as the target variance gives s = 1, i.e. exactly mean-shift."""
    X, Y, W, b, keep_in = _joint(seed=42)
    acc = _accumulator(X, Y)
    conv = _conv_from_weight(W, b)
    from suture.engine.decomposition import mean_var_parameters
    n = float(acc.count)
    idx = keep_in
    x_bar = acc.x_sum[idx] / n
    sig = acc.XtX[idx][:, idx] / n - torch.outer(x_bar, x_bar)
    W_s = W[:, idx]
    star2 = ((W_s @ sig) * W_s).sum(dim=1)

    W_mv, b_mv, s = mean_var_parameters(acc, conv, keep_in, dense_sigma2=star2)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-9)
    assert torch.allclose(W_mv, W_s, atol=1e-9)
    assert torch.allclose(b_mv, mean_shift_bias(acc, conv, keep_in), atol=1e-8)


def test_mean_var_reported_in_the_decomposition():
    X, Y, W, b, keep_in = _joint(seed=43)
    acc = _accumulator(X, Y)
    sig2_bn = Y.var(dim=1, unbiased=False)
    s = decompose_consumer(acc, _conv_from_weight(W, b), keep_in, l2=1e-12,
                           dense_sigma2=sig2_bn, ridge_form="absolute").scalars
    assert s["rel_mean_var"] > 0.0
    assert s["mean_var_scale_min"] > 0.0 <= s["mean_var_scale_median"]
    # An exact σ² hands the diagnostic a ratio of exactly 1.
    assert s["sigma_bn_over_sigma_median"] == pytest.approx(1.0, abs=1e-9)
    # It is NOT bounded by J_mean: mean-shift already minimises over {W_S, any b}.
    assert s["J_mean_var_direct"] >= s["J_star_direct_exact"] - 1e-9


def test_mean_shift_bias_is_b_plus_Wp_muP():
    X, Y, W, b, keep_in = _joint(seed=12)
    acc = _accumulator(X, Y)
    conv = _conv_from_weight(W, b)
    rows_p = list(range(len(keep_in), X.shape[0]))
    mu_p = acc.x_sum[rows_p] / acc.count
    assert torch.allclose(mean_shift_bias(acc, conv, keep_in),
                          b + W[:, rows_p] @ mu_p, rtol=1e-12, atol=1e-12)


def test_mean_shift_bias_refuses_a_restricted_gram():
    """A restricted capture has thrown Σ_PP / μ_P away; asking it for μ_P must fail."""
    X, Y, W, b, keep_in = _joint(seed=13)
    acc = _accumulator(X[keep_in], Y)          # restricted, i.e. survivors only
    with pytest.raises(ValueError, match="UNRESTRICTED"):
        mean_shift_bias(acc, _conv_from_weight(W, b), keep_in)


def test_decompose_refuses_a_restricted_gram_and_a_full_keep():
    X, Y, W, b, keep_in = _joint(seed=14)
    conv = _conv_from_weight(W, b)
    with pytest.raises(ValueError, match="UNRESTRICTED"):
        decompose_consumer(_accumulator(X[keep_in], Y), conv, keep_in, ridge_form="absolute")
    with pytest.raises(ValueError, match="nothing is pruned"):
        decompose_consumer(_accumulator(X, Y), conv, list(range(X.shape[0])), ridge_form="absolute")


# ---------------------------------------------------------------------------
# 4. On a real (tiny) network: capture equivalences and the arm ordering
# ---------------------------------------------------------------------------
class _Stage(nn.Module):
    """Producer conv, BatchNorm, ReLU, then a consumer conv with a k x k kernel."""

    def __init__(self, c_in, c_mid, c_out, k=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_mid, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c_mid)
        self.act = nn.ReLU()
        self.cons = nn.Conv2d(c_mid, c_out, kernel_size=k, padding=k // 2)

    def forward(self, x):
        return self.cons(self.act(self.bn(self.conv(x))))


class _TwoStageNet(nn.Module):
    def __init__(self, k=1):
        super().__init__()
        self.s1 = _Stage(3, 8, 6, k)
        self.s2 = _Stage(6, 8, 5, k)

    def forward(self, x):
        return self.s2(self.s1(x))


def _warmed_net(k=1, seed=21):
    torch.manual_seed(seed)
    net = _TwoStageNet(k).eval()
    with torch.no_grad():
        for _ in range(3):
            net(torch.randn(2, 3, 16, 16))
    return net.eval(), [torch.randn(2, 3, 16, 16) for _ in range(12)]


@pytest.mark.parametrize("k", [1, 3])
def test_unrestricted_capture_restricts_to_the_production_capture(k):
    """Restricting the unrestricted Gram == capturing only the survivors.

    Pruning removes channels without altering what the survivors compute
    (`docs/METHOD.md` §3), so the two captures must agree, and so must
    the weights each one writes. This is why the ``full`` arm and the production
    repair can be treated as the same model.
    """
    net, calib = _warmed_net(k)
    consumer = net.s1.cons
    keep = sorted(range(0, consumer.in_channels, 2))

    acc_restricted = accumulate_consumer_grams(net, consumer, calib, keep, device="cpu")
    acc_full = accumulate_unrestricted_grams(net, consumer, calib, device="cpu")
    kh, kw = consumer.kernel_size
    from suture.engine._wiring import channel_patch_rows
    acc_sliced = restrict_accumulator(acc_full, channel_patch_rows(keep, kh, kw))

    assert acc_sliced.count == acc_restricted.count
    assert torch.allclose(acc_sliced.XtX, acc_restricted.XtX, rtol=1e-10, atol=1e-10)
    assert torch.allclose(acc_sliced.YtX, acc_restricted.YtX, rtol=1e-10, atol=1e-10)
    assert torch.allclose(acc_sliced.x_sum, acc_restricted.x_sum, rtol=1e-10, atol=1e-10)

    pruned = slice_conv_input(consumer, keep)
    a = build_compensated_consumer(pruned, acc_sliced, l2=1e-4, ridge_form="absolute")
    bb = build_compensated_consumer(pruned, acc_restricted, l2=1e-4, ridge_form="absolute")
    assert torch.allclose(a.weight, bb.weight, atol=1e-6)
    assert torch.allclose(a.bias, bb.bias, atol=1e-6)


def test_arm_ordering_on_a_real_consumer():
    """none ≥ mean_shift ≥ full, measured on the layer objects themselves."""
    net, calib = _warmed_net(k=3)
    consumer = net.s1.cons
    keep = sorted(range(0, consumer.in_channels, 2))
    acc = accumulate_unrestricted_grams(net, consumer, calib, device="cpu")

    pruned = slice_conv_input(consumer, keep)
    ms = build_mean_shift_consumer(pruned, acc, orig_consumer=consumer, keep_in=keep)
    from suture.engine._wiring import channel_patch_rows
    rows_s = channel_patch_rows(keep, *consumer.kernel_size)
    full = build_compensated_consumer(pruned, restrict_accumulator(acc, rows_s), l2=1e-6, ridge_form="absolute")

    acc_s = restrict_accumulator(acc, rows_s)
    e_none = consumer_reconstruction_error(acc_s, pruned)
    e_ms = consumer_reconstruction_error(acc_s, ms)
    e_full = consumer_reconstruction_error(acc_s, full)
    assert e_full <= e_ms + 1e-12 <= e_none + 1e-9
    # Mean-shift changes only the bias.
    assert torch.allclose(ms.weight, pruned.weight)


# ---------------------------------------------------------------------------
# 5. The plan-level driver
# ---------------------------------------------------------------------------
_PLAN = [
    {"conv_name": "s1.conv", "next_layer_names": ["s1.cons"],
     "post_bn_name": "s1.bn", "ratio": 0.5},
    {"conv_name": "s2.conv", "next_layer_names": ["s2.cons"],
     "post_bn_name": "s2.bn", "ratio": 0.5},
]


@pytest.mark.parametrize("arm", ["none", "mean_shift", "mean_var", "full", "full_var"])
def test_repair_plan_runs_every_arm(arm):
    net, calib = _warmed_net(k=3)
    p0 = sum(p.numel() for p in net.parameters())
    reports = repair_plan_sequential(net, _PLAN, calib, arm=arm, selection="l2",
                                     l2=1e-4, device="cpu", progress=False, ridge_form="absolute")
    assert len(reports) == 2
    assert sum(p.numel() for p in net.parameters()) < p0
    out = net(torch.randn(1, 3, 16, 16))
    assert out.shape[1] == 5 and torch.isfinite(out).all()
    for rep in reports:
        for rec in rep["consumers"].values():
            s = rec["decomposition"].scalars
            # J-relative, so looser than the float64 fixtures above: the target Y here
            # is a real float32 conv output, which agrees with W·X + b only to float32.
            assert s["route_gap_rel"] < 1e-6, s["route_gap_rel"]
            assert s["J_uncomp"] >= s["J_mean"] >= s["J_star"] >= 0.0


def test_full_arm_equals_the_production_compensation_path():
    """`compensate_plan_sequential` is `repair_plan_sequential(arm='full')`: one
    sequential engine, so the two build the same model bit for bit."""
    net_a, calib = _warmed_net(k=3)
    net_b = copy.deepcopy(net_a)

    repair_plan_sequential(net_a, _PLAN, calib, arm="full", selection="l2", l2=1e-4,
                           device="cpu", decompose=False, progress=False, ridge_form="absolute")
    compensate_plan_sequential(net_b, _PLAN, calib, selection="l2", l2=1e-4, device="cpu", ridge_form="absolute")

    sd_a, sd_b = net_a.state_dict(), net_b.state_dict()
    assert set(sd_a) == set(sd_b)
    for key in sd_a:
        assert torch.equal(sd_a[key], sd_b[key]), key


@pytest.mark.parametrize("engine", ["repair_plan_sequential", "compensate_plan_sequential"])
def test_a_plan_runs_in_execution_order_whatever_its_list_order(engine):
    """A plan listed downstream-first is repaired exactly as one listed forwards.

    The sequential protocol calibrates each layer on the model with every UPSTREAM
    planned layer already cut and repaired. A plan's list order need not be that
    order (plan files list producers alphabetically), so the engine reads the
    order off a forward pass.
    """
    run = {"repair_plan_sequential": lambda n, p, c: repair_plan_sequential(
               n, p, c, arm="full", selection="l2", l2=1e-4, device="cpu",
               decompose=False, progress=False, ridge_form="absolute"),
           "compensate_plan_sequential": lambda n, p, c: compensate_plan_sequential(
               n, p, c, selection="l2", l2=1e-4, device="cpu", ridge_form="absolute"),
           }[engine]
    net_a, calib = _warmed_net(k=3)
    net_b = copy.deepcopy(net_a)
    run(net_a, _PLAN, calib)
    reports = run(net_b, _PLAN[::-1], calib)
    assert [r["conv_name"] for r in reports] == ["s1.conv", "s2.conv"]
    sd_b = net_b.state_dict()
    for key, v in net_a.state_dict().items():
        assert torch.equal(v, sd_b[key]), key


def test_repair_plan_rejects_an_unknown_arm():
    net, calib = _warmed_net()
    with pytest.raises(ValueError, match="arm must be one of"):
        repair_plan_sequential(net, _PLAN, calib, arm="magic", device="cpu", selection="l2", ridge_form="absolute")


# ---------------------------------------------------------------------------
# 6. The BatchNorm guard
# ---------------------------------------------------------------------------
def test_normalisation_scale_value_and_eval_guard():
    bn = nn.BatchNorm2d(4).eval()
    with torch.no_grad():
        bn.weight.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        bn.running_var.copy_(torch.tensor([1.0, 4.0, 9.0, 16.0]))
    alpha = bn_stats.normalisation_scale(bn, name="bn")
    want = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64) / torch.sqrt(
        torch.tensor([1.0, 4.0, 9.0, 16.0], dtype=torch.float64) + bn.eps)
    assert torch.allclose(alpha, want)

    bn.train()
    with pytest.raises(RuntimeError, match="TRAIN mode"):
        bn_stats.normalisation_scale(bn, name="bn")


def test_num_batches_tracked_mismatch_is_refused():
    bn = nn.BatchNorm2d(3).eval()
    bn_stats.assert_readable(bn, name="bn", expect_num_batches_tracked=0)
    with torch.no_grad():
        bn.num_batches_tracked.fill_(7)
    with pytest.raises(RuntimeError, match="drifted"):
        bn_stats.assert_readable(bn, name="bn", expect_num_batches_tracked=0)


def test_groupnorm_has_nothing_to_read():
    """Where the lemma stops applying: GroupNorm keeps no running statistics."""
    gn = nn.GroupNorm(2, 4).eval()
    assert not bn_stats.is_running_stats_norm(gn)
    with pytest.raises(TypeError, match="no running statistics"):
        bn_stats.normalisation_scale(gn, name="gn")


def test_snapshot_catches_a_train_mode_forward():
    """A train-mode forward rewrites the buffers; a before/after snapshot sees it."""
    net, _ = _warmed_net()
    before = bn_stats.snapshot_bn_state(net)
    bn_stats.assert_all_eval(net)
    bn_stats.assert_bn_state_unchanged(net, before)      # eval forward: no drift
    with torch.no_grad():
        net(torch.randn(2, 3, 16, 16))
    bn_stats.assert_bn_state_unchanged(net, before)

    net.s1.bn.train()
    with pytest.raises(RuntimeError, match="train mode"):
        bn_stats.assert_all_eval(net)
    with torch.no_grad():
        net(torch.randn(2, 3, 16, 16))
    with pytest.raises(RuntimeError, match="rewritten"):
        bn_stats.assert_bn_state_unchanged(net, before)


def test_snapshot_tolerates_surgery_resizing_a_bn():
    """Surgery replaces a pruned BatchNorm with a smaller one; that is not drift
    and must not raise."""
    net, calib = _warmed_net()
    before = bn_stats.snapshot_bn_state(net)
    repair_plan_sequential(net, _PLAN, calib, arm="none", selection="l2",
                           device="cpu", decompose=False, progress=False, ridge_form="absolute")
    bn_stats.assert_bn_state_unchanged(net, before)


# ---------------------------------------------------------------------------
# 7. The α-weighted residual
# ---------------------------------------------------------------------------
def test_weighted_residual_is_a_different_number_but_the_same_fit():
    """`docs/METHOD.md` §8: α changes the reported error, not the fit."""
    X, Y, W, b, keep_in = _joint(c_out=4, seed=31)
    acc = _accumulator(X, Y)
    conv = _conv_from_weight(W, b)
    alpha = torch.tensor([0.1, 1.0, 5.0, 20.0], dtype=torch.float64)

    plain = decompose_consumer(acc, conv, keep_in, l2=1e-12, ridge_form="absolute")
    weighted = decompose_consumer(acc, conv, keep_in, l2=1e-12, out_scale=alpha, ridge_form="absolute")

    assert plain.scalars["weighted"] is False
    assert weighted.scalars["weighted"] is True
    # Same fit: identical per-channel residuals and identical J.
    assert torch.allclose(plain.vectors["resid_full"], weighted.vectors["resid_full"])
    assert weighted.scalars["J_star_direct"] == pytest.approx(plain.scalars["J_star_direct"])
    # Different number: the α-weighted relative residual is its own scalar.
    assert weighted.scalars["rel_full_w"] != pytest.approx(weighted.scalars["rel_full"])
    assert weighted.scalars["rel_full_w_over_unw"] == pytest.approx(
        weighted.scalars["rel_full_w"] / weighted.scalars["rel_full"])

    with pytest.raises(ValueError, match=r"\[c_out"):
        decompose_consumer(acc, conv, keep_in, out_scale=alpha[:2], ridge_form="absolute")


# ---------------------------------------------------------------------------
# 8. The non-propagating sequential protocol (target='dense')
#
# See `docs/METHOD.md` §6.1. The key check is that a plan cutting
# only the first layer has no upstream damage, so both protocols give the same
# result. A fault in the paired capture (batches out of step, a hook on the wrong
# module, a transposed target) breaks that equality.
# ---------------------------------------------------------------------------
def test_paired_capture_with_identical_models_is_the_ordinary_capture():
    net, calib = _warmed_net(k=3)
    ref = copy.deepcopy(net)
    cons = net.get_submodule("s2.cons")
    plain = accumulate_unrestricted_grams(net, cons, calib, device="cpu")
    paired = accumulate_paired_grams(net, cons, ref, ref.get_submodule("s2.cons"),
                                     calib, device="cpu")
    assert paired.count == plain.count
    for attr in ("XtX", "YtX", "x_sum", "y_sum", "y_sq"):
        assert torch.allclose(getattr(paired, attr), getattr(plain, attr), atol=1e-9), attr


def test_dense_target_equals_propagated_on_the_first_cut():
    """No upstream cut, no drift to correct: the two protocols must coincide exactly."""
    first_only = [_PLAN[0]]
    net_a, calib = _warmed_net(k=3)
    net_b = copy.deepcopy(net_a)
    repair_plan_sequential(net_a, first_only, calib, arm="full", l2=1e-4,
                           device="cpu", decompose=False, progress=False, selection="l2", ridge_form="absolute")
    repair_plan_sequential(net_b, first_only, calib, arm="full", target="dense",
                           l2=1e-4, device="cpu", decompose=False, progress=False, selection="l2", ridge_form="absolute")
    sd_a, sd_b = net_a.state_dict(), net_b.state_dict()
    assert set(sd_a) == set(sd_b)
    for key in sd_a:
        assert torch.allclose(sd_a[key], sd_b[key], atol=1e-6), key


def test_dense_target_differs_once_there_is_upstream_damage():
    """On the second cut the targets genuinely differ, or the variant is a no-op."""
    net_a, calib = _warmed_net(k=3)
    net_b = copy.deepcopy(net_a)
    repair_plan_sequential(net_a, _PLAN, calib, arm="full", l2=1e-4,
                           device="cpu", decompose=False, progress=False, selection="l2", ridge_form="absolute")
    repair_plan_sequential(net_b, _PLAN, calib, arm="full", target="dense",
                           l2=1e-4, device="cpu", decompose=False, progress=False, selection="l2", ridge_form="absolute")
    w_a = net_a.state_dict()["s2.cons.weight"]
    w_b = net_b.state_dict()["s2.cons.weight"]
    assert w_a.shape == w_b.shape
    assert not torch.allclose(w_a, w_b, atol=1e-6)
    # The first stage saw no upstream cut, so it must still agree.
    assert torch.allclose(net_a.state_dict()["s1.cons.weight"],
                          net_b.state_dict()["s1.cons.weight"], atol=1e-6)


def test_dense_target_runs_and_reports_a_residual():
    net, calib = _warmed_net(k=3)
    p0 = sum(p.numel() for p in net.parameters())
    reports = repair_plan_sequential(net, _PLAN, calib, arm="full", target="dense",
                                     l2=1e-4, device="cpu", progress=False, selection="l2", ridge_form="absolute")
    assert sum(p.numel() for p in net.parameters()) < p0
    out = net(torch.randn(1, 3, 16, 16))
    assert out.shape[1] == 5 and torch.isfinite(out).all()
    for rep in reports:
        assert rep["target"] == "dense"
        for rec in rep["consumers"].values():
            # The decomposition is undefined against a dense target and is disabled;
            # the residual is what the two protocols are compared on.
            assert rec["decomposition"] is None
            r = rec["residual"]
            assert r is not None and r["rel"] >= 0.0 and r["rel"] == r["rel"]


def test_propagated_target_still_reports_a_residual_and_decomposition():
    net, calib = _warmed_net(k=3)
    reports = repair_plan_sequential(net, _PLAN, calib, arm="full", l2=1e-4,
                                     device="cpu", progress=False, selection="l2", ridge_form="absolute")
    for rep in reports:
        assert rep["target"] == "propagated"
        for rec in rep["consumers"].values():
            assert rec["decomposition"] is not None
            # Same quantity by two routes: the residual computed here at the
            # written-back parameters, and the decomposition's own 'full' arm.
            assert rec["residual"]["rel"] == pytest.approx(
                rec["decomposition"].scalars["rel_full"], rel=1e-6)


def test_dense_target_rejects_the_marginal_moment_arms():
    net, calib = _warmed_net(k=3)
    for arm in ("mean_shift", "mean_var"):
        with pytest.raises(ValueError, match="supports arms"):
            repair_plan_sequential(net, _PLAN, calib, arm=arm, target="dense",
                                   device="cpu", progress=False, selection="l2", ridge_form="absolute")


def test_repair_plan_rejects_an_unknown_target():
    net, calib = _warmed_net()
    with pytest.raises(ValueError, match="target must be one of"):
        repair_plan_sequential(net, _PLAN, calib, target="magic", device="cpu", selection="l2", ridge_form="absolute")


# ---------------------------------------------------------------------------
# A Linear consumer reached through a flatten (conv -> flatten -> Linear).
# Getting its geometry wrong raises nothing, so values are checked.
# ---------------------------------------------------------------------------
def _folded_consumer(c_in=8, kh=4, kw=4, c_out=6, seed=3):
    """A Linear standing in for a channel-major spatial flatten of `c_in` maps."""
    torch.manual_seed(seed)
    return nn.Linear(c_in * kh * kw, c_out)


def test_a_folded_linear_consumer_maps_channels_onto_BLOCKS_not_rows():
    """Each surviving channel of a folded Linear owns kh*kw input rows.

    Without the patch, `consumer_geometry` reports `c_in * kh * kw` channels with
    a 1x1 footprint, and `channel_patch_rows` maps a keep-set of channels onto
    the same number of single rows. The removed set is then off by the fold
    factor, yet `mean_shift_bias` still returns a bias of the right shape, so no
    error is raised and the repaired layer is simply wrong.
    """
    from suture.engine._wiring import channel_patch_rows, consumer_geometry

    c_in, kh, kw = 8, 4, 4
    cons = _folded_consumer(c_in, kh, kw)
    keep = [0, 1, 2, 3, 4, 5, 6]          # 7 of 8 channels survive

    unfolded = consumer_geometry(cons)
    folded = consumer_geometry(cons, (kh, kw))
    assert (unfolded["c_in"], unfolded["kh"]) == (c_in * kh * kw, 1)
    assert (folded["c_in"], folded["kh"], folded["kw"]) == (c_in, kh, kw)

    # The whole defect in two numbers: one channel owns kh*kw rows, not one.
    assert len(channel_patch_rows(keep, folded["kh"], folded["kw"])) == 7 * kh * kw
    assert len(channel_patch_rows(keep, unfolded["kh"], unfolded["kw"])) == 7
    d_in = c_in * kh * kw
    assert d_in - 7 * kh * kw == kh * kw          # 16 removed rows = one channel
    assert d_in - 7 == 121                        # vs 121 "removed" unpatched:
    #   109 of those 121 rows are SURVIVORS, and their means land in the bias.


def test_mean_shift_bias_on_a_folded_edge_needs_the_patch():
    """The bias must be built from the fold's removed BLOCK, not from raw rows."""
    c_in, kh, kw, c_out = 8, 4, 4, 6
    cons = _folded_consumer(c_in, kh, kw, c_out)
    keep = list(range(c_in - 1))                  # drop the last channel only

    torch.manual_seed(5)
    X = torch.randn(c_in * kh * kw, 500, dtype=torch.float64)
    Y = torch.randn(c_out, 500, dtype=torch.float64)
    acc = _accumulator(X, Y)

    got = mean_shift_bias(acc, cons, keep, patch=(kh, kw))

    # The reference, written out: b + W_P mu_P over the 16 rows of channel 7.
    rows_p = list(range((c_in - 1) * kh * kw, c_in * kh * kw))
    idx_p = torch.tensor(rows_p, dtype=torch.long)
    mu_p = acc.x_sum.index_select(0, idx_p) / float(acc.count)
    W_full = cons.weight.detach().to(torch.float64)
    want = cons.bias.detach().to(torch.float64) + W_full.index_select(1, idx_p) @ mu_p
    assert torch.allclose(got, want, atol=1e-10)

    # Without the patch the result is wrong but has the same shape, so only a
    # value comparison can tell.
    silent = mean_shift_bias(acc, cons, keep)
    assert silent.shape == got.shape
    assert not torch.allclose(silent, got, atol=1e-6)


def test_mean_var_on_a_folded_edge_matches_the_pruned_geometry():
    """With the patch, the corrected weights have the pruned folded width."""
    from suture.engine.decomposition import mean_var_parameters

    c_in, kh, kw, c_out = 8, 4, 4, 6
    cons = _folded_consumer(c_in, kh, kw, c_out)
    keep = list(range(c_in - 1))

    torch.manual_seed(6)
    X = torch.randn(c_in * kh * kw, 500, dtype=torch.float64)
    Y = torch.randn(c_out, 500, dtype=torch.float64)
    acc = _accumulator(X, Y)

    W_t, b_t, s = mean_var_parameters(acc, cons, keep, patch=(kh, kw))
    assert W_t.shape == (c_out, (c_in - 1) * kh * kw)
    assert b_t.shape == (c_out,) and s.shape == (c_out,)
    # Without the patch the width shrinks to the channel count, a shape no
    # pruned folded consumer can have.
    assert mean_var_parameters(acc, cons, keep)[0].shape == (c_out, c_in - 1)


def test_the_build_wrappers_FORWARD_the_patch_they_accept():
    """The layer builders pass `patch` on to the parameter functions.

    The plan driver calls `build_mean_shift_consumer` and
    `build_mean_var_consumer`, not the parameter functions, so a builder that
    accepted `patch` and dropped it would go unnoticed by tests of the latter.
    Each builder's output is compared with the parameter function called with
    the patch, and, for the bias, with the unpatched result it must differ from.
    """
    from suture.engine.decomposition import (build_mean_var_consumer,
                                            mean_var_parameters)

    c_in, kh, kw, c_out = 8, 4, 4, 6
    cons = _folded_consumer(c_in, kh, kw, c_out)
    keep = list(range(c_in - 1))

    torch.manual_seed(7)
    X = torch.randn(c_in * kh * kw, 400, dtype=torch.float64)
    Y = torch.randn(c_out, 400, dtype=torch.float64)
    acc = _accumulator(X, Y)

    pruned = nn.Linear((c_in - 1) * kh * kw, c_out)

    ms = build_mean_shift_consumer(pruned, acc, orig_consumer=cons,
                                   keep_in=keep, patch=(kh, kw))
    want_b = mean_shift_bias(acc, cons, keep, patch=(kh, kw))
    assert torch.allclose(ms.bias.detach().to(torch.float64), want_b, atol=1e-10)
    # and it must NOT equal the unpatched bias, or the patch never arrived
    assert not torch.allclose(ms.bias.detach().to(torch.float64),
                              mean_shift_bias(acc, cons, keep), atol=1e-6)

    mv = build_mean_var_consumer(pruned, acc, orig_consumer=cons,
                                 keep_in=keep, patch=(kh, kw))
    want_W, want_b2, _ = mean_var_parameters(acc, cons, keep, patch=(kh, kw))
    assert torch.allclose(mv.weight.detach().to(torch.float64),
                          want_W.reshape(mv.weight.shape), atol=1e-10)
    assert torch.allclose(mv.bias.detach().to(torch.float64), want_b2, atol=1e-10)
