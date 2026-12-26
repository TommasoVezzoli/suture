"""Tests for the conditional-covariance measurement (`scripts/conditional_covariance.py`).

Two things can silently corrupt this measurement and neither raises:

  1. the channel-major `F.unfold` layout — indexing Σ by channel instead of by
     patch-row block mixes channels for any kernel > 1x1 and returns a
     *plausible* wrong number;
  2. the conditional-R² algebra itself.

So both are checked against ground truth computed a different way: an explicit
least-squares regression on the raw unfolded activations.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "thesis"))

from suture.engine._wiring import channel_patch_rows  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "thesis" / "scripts"))
from conditional_covariance import (_conditional_r2,  # noqa: E402
                                    _effective_rank,
                                    _offdiag_energy_fraction,
                                    _partition_rows)


def _sigma_from_patches(X):
    """Centred second moment of a [d, M] patch matrix, as the script forms it."""
    n = X.shape[1]
    xbar = X.mean(dim=1, keepdim=True)
    return (X.double() @ X.double().t()) / n - xbar.double() @ xbar.double().t()


def _direct_r2(X, rows_k, rows_p, ridge, w_pruned=None):
    """Ground truth by regression, not by Schur complement.

    Fit the pruned rows on the kept rows by ridge least squares (both centred),
    then read the explained variance fraction off the residual. With
    `w_pruned`, push both through the consumer's weights first — the direct
    analogue of R²_y.

    The ridge is ABSOLUTE on the per-sample moment, `Σ + λI`, because that is
    what the engine does (`compensation.py:141`: `(l2*n)*I` on the unnormalised
    Gram). Any diagonal scaling here would gate the wrong convention in.
    """
    Xd = X.double()
    Xc = Xd - Xd.mean(dim=1, keepdim=True)
    K, P = Xc[rows_k], Xc[rows_p]
    n = Xc.shape[1]
    A = (K @ K.t()) / n + ridge * torch.eye(len(rows_k), dtype=torch.float64)
    W = torch.linalg.solve(A, (K @ P.t()) / n)          # [|K|, |P|]
    resid = P - W.t() @ K
    if w_pruned is not None:
        Wp = w_pruned.double()
        resid, P = Wp @ resid, Wp @ P
    return 1.0 - float((resid * resid).sum()) / float((P * P).sum())


@pytest.mark.parametrize("kh,kw", [(1, 1), (3, 3)])
@pytest.mark.parametrize("ridge", [1e-3, 1e-12])
def test_r2_matches_direct_regression(kh, kw, ridge):
    """The reported R² must equal an explicit ridge regression's, at any λ."""
    torch.manual_seed(0)
    c_in, H, W_, N = 8, 7, 7, 6
    x = torch.randn(N, c_in, H, W_)
    # Correlate channels so there is something to recover.
    x[:, 4:] = 0.7 * x[:, :4] + 0.3 * torch.randn(N, 4, H, W_)
    X = F.unfold(x, (kh, kw)).permute(1, 0, 2).reshape(c_in * kh * kw, -1)

    keep, pruned = [0, 1, 2, 3], [4, 5, 6, 7]
    rows_k = channel_patch_rows(keep, kh, kw)
    rows_p = channel_patch_rows(pruned, kh, kw)

    res = _conditional_r2(_sigma_from_patches(X), rows_k, rows_p, ridge)
    want = _direct_r2(X, rows_k, rows_p, ridge)
    assert res["r2_x"] == pytest.approx(want, abs=1e-9), f'{res["r2_x"]} vs {want}'
    # The design's Schur form is NOT a residual once λ > 0. It must converge
    # to the true one as λ -> 0, and may differ at λ = 1e-3 — that difference is
    # the thing this asserts, so neither form can drift unnoticed.
    if ridge <= 1e-12:
        assert res["r2_x_schur"] == pytest.approx(res["r2_x"], abs=1e-7)


def test_naive_channel_indexing_is_wrong_for_3x3():
    """The trap the design warns about, asserted rather than assumed.

    Indexing Σ by channel index instead of by patch-row block must give a
    DIFFERENT answer for a 3x3 kernel — that is what makes the bug silent.
    """
    torch.manual_seed(1)
    c_in, kh, kw = 8, 3, 3
    x = torch.randn(4, c_in, 7, 7)
    x[:, 4:] = 0.7 * x[:, :4] + 0.3 * torch.randn(4, 4, 7, 7)
    X = F.unfold(x, (kh, kw)).permute(1, 0, 2).reshape(c_in * kh * kw, -1)
    sigma = _sigma_from_patches(X)

    keep, pruned = [0, 1, 2, 3], [4, 5, 6, 7]
    correct = _conditional_r2(sigma, channel_patch_rows(keep, kh, kw),
                              channel_patch_rows(pruned, kh, kw), 1e-3)["r2_x"]
    naive = _conditional_r2(sigma, keep, pruned, 1e-3)["r2_x"]
    assert abs(correct - naive) > 1e-3, (
        "naive channel indexing agreed with the correct row mapping; the "
        "regression test for the unfold trap is not exercising it")
    # ...and the naive one is a plausible number, which is why it is dangerous.
    assert 0.0 <= naive <= 1.0


def test_1x1_kernel_is_the_identity_mapping():
    """For kh=kw=1 the two indexings must coincide — the base case."""
    assert channel_patch_rows([0, 3, 5], 1, 1) == [0, 3, 5]


def test_exactly_predictable_channels_give_r2_one():
    """Pruned channels an exact linear function of kept ones -> R² = 1."""
    torch.manual_seed(2)
    base = torch.randn(4, 100)
    X = torch.cat([base, 2.0 * base[:2] - 0.5 * base[2:]], dim=0)   # [6, 100]
    r2 = _conditional_r2(_sigma_from_patches(X), [0, 1, 2, 3], [4, 5], 1e-12)["r2_x"]
    assert r2 == pytest.approx(1.0, abs=1e-6)


def test_a_constant_pruned_block_gives_a_complete_record_with_undefined_ratios():
    """A removed block with no variance (an input identical for every image, such as a
    decoder's learned queries) has nothing to predict. The record must still carry every
    field the aggregation reads, with zero energies and undefined ratios, and its producer
    must aggregate rather than crash: the early return that omitted them crashed RF-DETR."""
    torch.manual_seed(5)
    X = torch.cat([torch.randn(4, 200), torch.full((2, 200), 3.0)], dim=0)   # rows 4, 5 constant
    sigma = _sigma_from_patches(X)
    W = torch.randn(3, 6, dtype=sigma.dtype)
    y = (W @ X.to(sigma.dtype))
    ybar = y.mean(1, keepdim=True)
    xbar = X.to(sigma.dtype).mean(1, keepdim=True)
    S_YK_full = (y @ X.to(sigma.dtype).t()) / X.shape[1] - ybar @ xbar.t()
    tr_YY = float(((y - ybar) ** 2).sum() / X.shape[1])
    rec = _conditional_r2(sigma, [0, 1, 2, 3], [4, 5], 1e-3, w_pruned=W[:, [4, 5]],
                          y_moments=(S_YK_full, tr_YY))
    for key in ("tr_residual", "tr_pp", "tr_residual_y", "tr_pp_y",
                "tr_residual_y_exact", "d_pruned", "eff_rank_kk"):
        assert key in rec, key
    assert rec["tr_pp"] == pytest.approx(0.0, abs=1e-12)
    assert rec["r2_x"] != rec["r2_x"] and rec["r2_y_exact"] != rec["r2_y_exact"]   # NaN
    agg, dropped = aggregate_by_producer(
        [{"producer": "p", "consumer": "c", "n_patches": 200, "ratios": {"0.5": rec}}], "0.5")
    assert not dropped and agg["p"]["r2_y_exact"] != agg["p"]["r2_y_exact"]


def test_independent_channels_give_r2_near_zero():
    """Nothing to borrow from the survivors -> R² ~ 0, and the repair cannot help."""
    torch.manual_seed(3)
    X = torch.randn(6, 20000)
    r2 = _conditional_r2(_sigma_from_patches(X), [0, 1, 2], [3, 4, 5], 1e-3)["r2_x"]
    assert abs(r2) < 0.02, r2


def test_offdiag_energy_fraction_endpoints():
    d = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    assert _offdiag_energy_fraction(d) == pytest.approx(0.0)
    ones = torch.ones(4, 4, dtype=torch.float64)
    assert _offdiag_energy_fraction(ones) == pytest.approx(12 / 16)


def test_effective_rank_endpoints():
    assert _effective_rank(torch.ones(8, dtype=torch.float64)) == pytest.approx(8.0)
    spike = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    assert _effective_rank(spike) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Each quantity is checked against ground truth computed a different way.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kh,kw", [(1, 1), (3, 3)])
@pytest.mark.parametrize("ridge", [1e-3, 1e-12])
def test_r2_y_matches_direct_weighted_regression(kh, kw, ridge):
    """The consumer-weighted form is the one the repair optimises.

    Ground truth: regress on raw activations as above, then push the residual
    and the target through the consumer's weights before taking the energy
    ratio — a different route to the same number than `W_P Σ_e W_Pᵀ`.
    """
    torch.manual_seed(4)
    c_in, H, W_, N, c_out = 8, 7, 7, 6, 5
    x = torch.randn(N, c_in, H, W_)
    x[:, 4:] = 0.7 * x[:, :4] + 0.3 * torch.randn(N, 4, H, W_)
    X = F.unfold(x, (kh, kw)).permute(1, 0, 2).reshape(c_in * kh * kw, -1)

    rows_k = channel_patch_rows([0, 1, 2, 3], kh, kw)
    rows_p = channel_patch_rows([4, 5, 6, 7], kh, kw)
    weight = torch.randn(c_out, c_in, kh, kw).reshape(c_out, -1).double()

    res = _conditional_r2(_sigma_from_patches(X), rows_k, rows_p, ridge,
                          w_pruned=weight[:, rows_p])
    want = _direct_r2(X, rows_k, rows_p, ridge, w_pruned=weight[:, rows_p])
    assert res["r2_y"] == pytest.approx(want, abs=1e-9), f'{res["r2_y"]} vs {want}'


def test_r2_y_equals_r2_x_when_the_consumer_weights_are_the_identity():
    """The weighted form must REDUCE to the unweighted one at W_P = I.

    This is what makes R²_y a generalisation of R²_x rather than a second,
    unrelated number.
    """
    torch.manual_seed(5)
    X = torch.randn(4, 400)
    X = torch.cat([X, 0.6 * X[:2] + 0.4 * torch.randn(2, 400)], dim=0)
    res = _conditional_r2(_sigma_from_patches(X), [0, 1, 2, 3], [4, 5], 1e-3,
                          w_pruned=torch.eye(2, dtype=torch.float64))
    assert res["r2_y"] == pytest.approx(res["r2_x"], abs=1e-12)


def test_r2_y_ignores_a_removed_channel_the_consumer_does_not_read():
    """The point of the weighting, asserted rather than asserted-in-prose.

    Append a removed channel that is pure noise (unpredictable, so it drags
    R²_x down) but which the consumer reads with weight ZERO. R²_y must not
    move; R²_x must.
    """
    torch.manual_seed(6)
    base = torch.randn(4, 4000)
    pred = 0.9 * base[:1] + 0.1 * torch.randn(1, 4000)     # predictable
    noise = 3.0 * torch.randn(1, 4000)                     # not, and loud
    X = torch.cat([base, pred, noise], dim=0)              # [6, M]
    sigma = _sigma_from_patches(X)
    kept, pruned = [0, 1, 2, 3], [4, 5]

    w_read_both = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    w_ignore_noise = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    both = _conditional_r2(sigma, kept, pruned, 1e-3, w_pruned=w_read_both)
    ignore = _conditional_r2(sigma, kept, pruned, 1e-3, w_pruned=w_ignore_noise)

    only_pred = _conditional_r2(sigma, kept, [4], 1e-3)["r2_x"]
    assert ignore["r2_y"] == pytest.approx(only_pred, abs=1e-9)
    assert ignore["r2_y"] > both["r2_y"] + 0.3
    assert ignore["r2_y"] > both["r2_x"] + 0.3


def test_ridge_is_absolute_not_diagonal_scaled():
    """The ridge is added as it is, not scaled by the Gram's diagonal.

    Scale Σ DOWN by 1e-4 at a fixed λ. Under the engine's ABSOLUTE `Σ + λI` the
    ridge then dominates the Gram and the predictor is damped towards zero, so
    R² must collapse; under a diagonal-scaled `λ·mean(diag Σ)·I` it would be
    exactly invariant. Scaling UP does not discriminate — there the ridge is
    negligible under both conventions and the two agree to 5e-7, which is how
    a weak version of this test passes against the wrong code.
    """
    torch.manual_seed(7)
    X = torch.randn(3, 500)
    X = torch.cat([X, 0.5 * X[:2] + 0.5 * torch.randn(2, 500)], dim=0)
    sigma = _sigma_from_patches(X)
    kept, pruned = [0, 1, 2], [3, 4]

    unit = _conditional_r2(sigma, kept, pruned, 1e-3)["r2_x"]
    tiny = _conditional_r2(1e-4 * sigma, kept, pruned, 1e-3)["r2_x"]
    assert unit > 0.4, unit
    assert unit - tiny > 0.3, (
        f"R² survived a 1e-4 rescaling of Σ ({unit} -> {tiny}) — the ridge is "
        "diagonal-scaled, not the engine's absolute Sigma + lambda*I")
    # ...and at a negligible λ the rescaled Σ must recover the same answer, so
    # the collapse is the ridge doing its job and not a conditioning bug.
    assert (_conditional_r2(1e-4 * sigma, kept, pruned, 1e-14)["r2_x"]
            == pytest.approx(_conditional_r2(sigma, kept, pruned, 1e-14)["r2_x"],
                             abs=1e-6))


def test_ridge_convention_matches_the_engines_solve():
    """Gate against the ENGINE, not against a re-derivation of it.

    `ConsumerGramAccumulator.solve` adds `(l2*n)*I` to the unnormalised centred
    Gram. Reconstructing one block of Σ with that solver's own arithmetic must
    reproduce this script's predictor exactly.
    """
    from suture.engine.compensation import ConsumerGramAccumulator

    torch.manual_seed(8)
    d_k, d_p, M, ridge = 3, 2, 400, 1e-3
    Xk = torch.randn(d_k, M)
    Xp = 0.7 * torch.cat([Xk[:1], Xk[1:2]], 0) + 0.3 * torch.randn(d_p, M)

    # The engine solving "predict Xp from Xk" — Xp plays the consumer output.
    acc = ConsumerGramAccumulator(d_in=d_k, c_out=d_p, device="cpu")
    acc.update(Xk, Xp)
    W_engine, _ = acc.solve(l2=ridge, fit_bias=True, ridge_form="absolute")

    # The script's predictor, off the same centred moments.
    sigma = _sigma_from_patches(torch.cat([Xk, Xp], dim=0))
    K = list(range(d_k))
    P = list(range(d_k, d_k + d_p))
    A = sigma[K][:, K] + ridge * torch.eye(d_k, dtype=torch.float64)
    W_script = torch.linalg.solve(A, sigma[P][:, K].t()).t()

    assert torch.allclose(W_engine, W_script, atol=1e-10), (
        f"predictors differ:\n{W_engine}\n{W_script}")


def test_survivor_set_keeps_protected_branches_on_a_cat_route():
    """On a concatenation route the consumer reads channels the cut never
    touches, and the real repair re-solves over those too.

    A producer of 16 channels sitting at offset 16 inside a 48-channel consumer
    input: removing 4 of its outputs must leave 44 survivors, not 12.
    """
    c_in, c_out, offset, kh, kw = 48, 16, 16, 3, 3
    pruned = [2, 5, 9, 13]
    rows_k, rows_p = _partition_rows(c_in, offset, pruned, kh, kw)

    assert len(rows_p) == len(pruned) * kh * kw
    assert len(rows_k) == (c_in - len(pruned)) * kh * kw
    assert set(rows_k).isdisjoint(rows_p)
    assert sorted(rows_k + rows_p) == list(range(c_in * kh * kw))
    # the other branches' channels are in S, which is the whole point
    for ch in (0, 15, 32, 47):
        assert set(channel_patch_rows([ch], kh, kw)) <= set(rows_k)
    # and the removed ones are the producer's, mapped through the offset
    assert rows_p == channel_patch_rows([offset + j for j in pruned], kh, kw)


def test_survivor_set_is_unchanged_when_the_producer_spans_the_input():
    """The ResNet-20 case: offset 0, full span — the correction does
    nothing there."""
    c_out, kh, kw = 16, 3, 3
    pruned = [1, 4, 7]
    keep = [c for c in range(c_out) if c not in pruned]
    rows_k, rows_p = _partition_rows(c_out, 0, pruned, kh, kw)
    assert rows_k == channel_patch_rows(keep, kh, kw)
    assert rows_p == channel_patch_rows(pruned, kh, kw)


def test_r2_y_exact_is_the_engines_own_objective_on_the_DENSE_OUTPUT():
    """The gate `test_ridge_convention_matches_the_engines_solve` does NOT give.

    That test hands the engine `X_P` as its target, so it cannot see that the
    real repair regresses X_K -> Y = W_K X_K + W_P X_P directly, whose
    residual also shrinks the SURVIVING W_K contribution by `(I − Σ_KK A⁻¹)`.
    Here the engine is given the true dense output, and `r2_y_exact` must
    reproduce its residual exactly at λ = 1e-3 — while `r2_y`, the predictive
    diagnostic, must NOT.
    """
    from suture.engine.compensation import ConsumerGramAccumulator

    torch.manual_seed(11)
    d_k, d_p, c_out, M, lam = 6, 4, 3, 4000, 1e-3
    Xk = torch.randn(d_k, M)
    Xp = 0.6 * Xk[:d_p] + 0.4 * torch.randn(d_p, M)
    Wk, Wp = torch.randn(c_out, d_k), torch.randn(c_out, d_p)
    Y = Wk @ Xk + Wp @ Xp

    acc = ConsumerGramAccumulator(d_in=d_k, c_out=c_out, device="cpu")
    acc.update(Xk, Y)
    W_star, _ = acc.solve(l2=lam, fit_bias=True, ridge_form="absolute")
    ctr = lambda A: (A - A.mean(dim=1, keepdim=True)).double()      # noqa: E731
    res_engine = float(((ctr(Y) - W_star @ ctr(Xk)) ** 2).sum()) / M
    den = float(((Wp.double() @ ctr(Xp)) ** 2).sum()) / M

    X = torch.cat([Xk, Xp], dim=0)
    got = _conditional_r2(
        _sigma_from_patches(X), list(range(d_k)),
        list(range(d_k, d_k + d_p)), lam,
        w_pruned=Wp.double(),
        y_moments=(_sigma_from_patches(torch.cat([Y, X], 0))[:c_out, c_out:],
                   float(torch.diagonal(_sigma_from_patches(Y)).sum())))

    assert got["r2_y_exact"] == pytest.approx(1.0 - res_engine / den, abs=1e-9)
    # and the predictive diagnostic is NOT the same quantity at λ > 0 — the
    # whole point. It must differ, and only by O(λ).
    assert got["r2_y"] != pytest.approx(got["r2_y_exact"], abs=1e-11)
    assert got["r2_y"] == pytest.approx(got["r2_y_exact"], abs=1e-3)


# ===========================================================================
# Multi-consumer aggregation.
#
# Every ResNet-20 producer has one consumer, so an error here would show only as
# a plausible wrong number on YOLO-NAS-Pose-N.
# ===========================================================================
from conditional_covariance import aggregate_by_producer  # noqa: E402


def _pair(producer, consumer, ratio="0.5", *, tr_pp=10.0, tr_res=5.0,
          tr_pp_y=100.0, tr_res_y=40.0, tr_res_y_exact=30.0,
          eff_rank=8.0, d_pruned=4, n_patches=1000):
    """One (producer, consumer) record shaped like the real emitter's.

    `n_patches` is RECORD-level and load-bearing: Σ is a per-patch average, so
    every trace is an average energy and the total is `n_patches · trace`.
    """
    return {"producer": producer, "consumer": consumer, "n_patches": n_patches,
            "ratios": {ratio: {"tr_pp": tr_pp, "tr_residual": tr_res,
                               "tr_pp_y": tr_pp_y, "tr_residual_y": tr_res_y,
                               "tr_residual_y_exact": tr_res_y_exact,
                               "eff_rank_kk": eff_rank, "d_pruned": d_pruned}}}


def test_single_consumer_is_the_identity():
    """ResNet-20's case: aggregating a 1:1 producer must change nothing."""
    rec = _pair("p", "c")
    agg, dropped = aggregate_by_producer([rec], "0.5")
    assert not dropped
    st = rec["ratios"]["0.5"]
    assert agg["p"]["r2_x"] == pytest.approx(1.0 - st["tr_residual"] / st["tr_pp"])
    assert agg["p"]["r2_y"] == pytest.approx(1.0 - st["tr_residual_y"] / st["tr_pp_y"])
    assert agg["p"]["r2_y_exact"] == pytest.approx(
        1.0 - st["tr_residual_y_exact"] / st["tr_pp_y"])
    assert agg["p"]["n_consumers"] == 1


def test_sums_before_dividing_rather_than_averaging_ratios():
    """THE rule. A big well-predicted consumer must outweigh a tiny bad one."""
    big = _pair("p", "big", tr_pp_y=900.0, tr_res_y_exact=90.0)    # R² = 0.90
    small = _pair("p", "small", tr_pp_y=100.0, tr_res_y_exact=70.0)  # R² = 0.30
    agg, _ = aggregate_by_producer([big, small], "0.5")

    # summed: 1 - (90+70)/(900+100) = 0.84
    assert agg["p"]["r2_y_exact"] == pytest.approx(0.84)
    # NOT the mean of the two ratios, which the energy weighting must beat
    assert agg["p"]["r2_y_exact"] != pytest.approx((0.90 + 0.30) / 2)
    assert agg["p"]["n_consumers"] == 2


def test_three_consumers_aggregate_and_n_collapses_to_one_producer():
    """A producer with three consumers is one point, not three."""
    recs = [_pair("p", f"c{i}", tr_pp_y=100.0 * (i + 1),
                  tr_res_y_exact=10.0 * (i + 1)) for i in range(3)]
    agg, _ = aggregate_by_producer(recs, "0.5")
    assert list(agg) == ["p"]
    assert agg["p"]["n_consumers"] == 3
    # 1 - (10+20+30)/(100+200+300) = 0.9
    assert agg["p"]["r2_y_exact"] == pytest.approx(0.9)


def test_producers_stay_separate():
    recs = [_pair("p1", "a"), _pair("p1", "b"), _pair("p2", "c")]
    agg, _ = aggregate_by_producer(recs, "0.5")
    assert sorted(agg) == ["p1", "p2"]
    assert agg["p1"]["n_consumers"] == 2 and agg["p2"]["n_consumers"] == 1


def test_a_skipped_consumer_DROPS_its_producer_rather_than_partially_summing():
    """A partial aggregate is a different quantity wearing the same name."""
    recs = [_pair("p", "kept"),
            {"producer": "p", "consumer": "huge", "skipped": "patch dim too big"}]
    agg, dropped = aggregate_by_producer(recs, "0.5")
    assert "p" not in agg
    assert "p" in dropped and "skipped" in dropped["p"]


def test_a_missing_ratio_DROPS_its_producer():
    recs = [_pair("p", "a", ratio="0.5"), _pair("p", "b", ratio="0.75")]
    agg, dropped = aggregate_by_producer(recs, "0.5")
    assert "p" not in agg and "p" in dropped


def test_zero_denominator_is_nan_not_a_division_error():
    rec = _pair("p", "c", tr_pp_y=0.0, tr_res_y_exact=0.0)
    agg, _ = aggregate_by_producer([rec], "0.5")
    assert agg["p"]["r2_y_exact"] != agg["p"]["r2_y_exact"]  # nan


def test_effective_rank_is_energy_weighted_not_a_plain_mean():
    """It is not an energy, so it is a WEIGHTED SUMMARY -- pinned, not assumed."""
    a = _pair("p", "a", tr_pp_y=900.0, eff_rank=10.0)
    b = _pair("p", "b", tr_pp_y=100.0, eff_rank=20.0)
    agg, _ = aggregate_by_producer([a, b], "0.5")
    assert agg["p"]["eff_rank_kk"] == pytest.approx((10.0 * 900 + 20.0 * 100) / 1000)
    assert agg["p"]["eff_rank_kk"] != pytest.approx(15.0)   # not the plain mean
    assert agg["p"]["eff_rank_kk_is_weighted_mean"] is True


def test_numerator_and_denominator_are_retained_for_audit():
    """Retained in TOTAL-energy units, i.e. already `n_patches`-weighted."""
    recs = [_pair("p", "a", n_patches=1000, tr_pp_y=100.0, tr_res_y_exact=10.0),
            _pair("p", "b", n_patches=1000, tr_pp_y=300.0, tr_res_y_exact=20.0)]
    agg, _ = aggregate_by_producer(recs, "0.5")
    assert agg["p"]["r2_y_exact_den"] == pytest.approx(1000 * 400.0)
    assert agg["p"]["r2_y_exact_num"] == pytest.approx(1000 * 30.0)


def test_aggregation_is_order_independent():
    a = _pair("p", "a", tr_pp_y=700.0, tr_res_y_exact=35.0)
    b = _pair("p", "b", tr_pp_y=300.0, tr_res_y_exact=60.0)
    fwd, _ = aggregate_by_producer([a, b], "0.5")
    rev, _ = aggregate_by_producer([b, a], "0.5")
    assert fwd["p"]["r2_y_exact"] == pytest.approx(rev["p"]["r2_y_exact"])


# ===========================================================================
# The join on seeds. A detector has one checkpoint and writes an empty seed
# column; `conditional_covariance.py` stamps `seed: null` to match.
# ===========================================================================
from covariance_recovery_table import _norm_seed  # noqa: E402


@pytest.mark.parametrize("raw", ["", "  ", None, "none", "null", "NULL"])
def test_seedless_values_normalise_to_None_rather_than_raising(raw):
    assert _norm_seed(raw) is None


@pytest.mark.parametrize("raw,expected", [("0", 0), ("7", 7), (42, 42), (" 7 ", 7)])
def test_real_seeds_still_parse_as_ints(raw, expected):
    assert _norm_seed(raw) == expected


def test_both_sides_of_the_join_normalise_the_same_way():
    """A CSV's "" and a covariance JSON's None must produce the SAME key."""
    assert _norm_seed("") == _norm_seed(None)
    assert _norm_seed("0") == _norm_seed(0)


# --- n_patches weighting -------------------------------------------------
# Σ is a PER-PATCH AVERAGE covariance, so a trace off it is an average energy.
# The total that sums across consumers is `n_patches · trace`. A stride-2
# consumer sees a quarter the patches of a stride-1 one at the same input, so
# unweighted sums would give them equal say.


def test_n_patches_weights_the_traces():
    """Equal per-patch traces, 4:1 patch counts -> the busy consumer dominates."""
    busy = _pair("p", "busy", n_patches=4000, tr_pp_y=100.0, tr_res_y_exact=10.0)
    quiet = _pair("p", "quiet", n_patches=1000, tr_pp_y=100.0, tr_res_y_exact=50.0)
    agg, _ = aggregate_by_producer([busy, quiet], "0.5")
    # (4000*10 + 1000*50) / (4000*100 + 1000*100) = 90000/500000 = 0.18
    assert agg["p"]["r2_y_exact"] == pytest.approx(1.0 - 0.18)
    # the UNWEIGHTED answer would be 1 - 60/200 = 0.70 -- must not be that
    assert agg["p"]["r2_y_exact"] != pytest.approx(0.70)


def test_equal_patch_counts_reproduce_the_unweighted_answer():
    """The weighting is a no-op when every consumer sees the same patches."""
    a = _pair("p", "a", n_patches=2048, tr_pp_y=900.0, tr_res_y_exact=90.0)
    b = _pair("p", "b", n_patches=2048, tr_pp_y=100.0, tr_res_y_exact=70.0)
    agg, _ = aggregate_by_producer([a, b], "0.5")
    assert agg["p"]["r2_y_exact"] == pytest.approx(0.84)   # as before weighting


def test_single_consumer_R2_is_unaffected_by_n_patches():
    """A lone consumer's weight cancels in the ratio."""
    a = aggregate_by_producer([_pair("p", "c", n_patches=7)], "0.5")[0]["p"]
    b = aggregate_by_producer([_pair("p", "c", n_patches=999999)], "0.5")[0]["p"]
    assert a["r2_y_exact"] == pytest.approx(b["r2_y_exact"])


def test_single_consumer_num_den_are_STILL_total_energy():
    """The ratio cancels the weight; the stored num/den must NOT.

    A 1:1 producer recorded at weight 1.0 would store per-patch energies under
    the same field names a fan-out producer uses for totals.
    """
    rec = _pair("p", "c", n_patches=512, tr_pp_y=100.0, tr_res_y_exact=10.0)
    agg, _ = aggregate_by_producer([rec], "0.5")
    assert agg["p"]["r2_y_exact_den"] == pytest.approx(512 * 100.0)
    assert agg["p"]["r2_y_exact_num"] == pytest.approx(512 * 10.0)
    assert agg["p"]["n_patches"] == [512]


def test_a_1to1_producer_missing_n_patches_is_ALSO_dropped():
    rec = _pair("p", "c")
    del rec["n_patches"]
    agg, dropped = aggregate_by_producer([rec], "0.5")
    assert "p" not in agg and "n_patches" in dropped["p"]


def test_a_fanout_producer_missing_n_patches_is_DROPPED():
    """Refuse rather than silently fall back to an unweighted sum."""
    good = _pair("p", "a")
    bad = _pair("p", "b")
    del bad["n_patches"]
    agg, dropped = aggregate_by_producer([good, bad], "0.5")
    assert "p" not in agg and "n_patches" in dropped["p"]


def test_effective_rank_weighting_includes_n_patches():
    a = _pair("p", "a", n_patches=3000, tr_pp_y=100.0, eff_rank=10.0)
    b = _pair("p", "b", n_patches=1000, tr_pp_y=100.0, eff_rank=20.0)
    agg, _ = aggregate_by_producer([a, b], "0.5")
    # weights 3000*100 and 1000*100 -> (10*3 + 20*1)/4 = 12.5
    assert agg["p"]["eff_rank_kk"] == pytest.approx(12.5)


def test_depth_is_execution_order_and_is_required():
    """Depth is where a producer runs in the forward pass, never its list position:
    the wiring is alphabetical, which puts a detector's context module first."""
    from covariance_recovery_table import _depth_index
    cov = {"execution_order": ["stem", "stage1", "context_module"],
           "layers": [{"producer": "context_module"}, {"producer": "stage1"},
                      {"producer": "stem"}]}
    assert _depth_index(cov) == {"stem": 0, "stage1": 1, "context_module": 2}
    with pytest.raises(SystemExit, match="execution order"):
        _depth_index({"layers": cov["layers"]})
