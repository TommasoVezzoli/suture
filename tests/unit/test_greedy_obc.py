"""Unit tests for the greedy structured OBC channel ordering.

The incremental block downdate is checked against a direct ridge solve on every
intermediate support, the ordering is compared with an L2 baseline on data with
redundant channels, and the ``span`` and ``groups`` options are checked against
exact objectives and a brute-force greedy. Two tests cover the explicit ``keep``
of `prune_conv_layer`.
"""

import pytest
import torch
import torch.nn as nn

from suture.algo.pruning import prune_conv_layer
from suture.engine.ranking import ConsumerGramAccumulator as Acc
from suture.engine.ranking import greedy_structured_obc_order_multi as greedy
from thesis.engine.compensation import recon_error_for_support as support_error

F64 = torch.float64


def _filled(X, Y):
    """An accumulator holding one batch, ``X`` ``[d, M]`` and ``Y`` ``[c_out, M]``."""
    acc = Acc(d_in=X.shape[0], c_out=Y.shape[0])
    acc.update(X, Y)
    return acc


def _synthetic(n_channels, k, c_out, n_pos, *, redundant=False, seed=0):
    """Random patches ``[n_channels * k, n_pos]`` and a noisy linear target.

    With ``redundant`` the second half of the channels are near copies of the
    first half.
    """
    torch.manual_seed(seed)
    X = torch.randn(n_channels * k, n_pos, dtype=F64)
    if redundant:
        half = n_channels // 2
        for dup in range(half, n_channels):
            orig = dup - half
            noise = 0.01 * torch.randn(k, n_pos, dtype=F64)
            X[dup * k:(dup + 1) * k] = X[orig * k:(orig + 1) * k] + noise
    mixing = torch.randn(c_out, n_channels * k, dtype=F64)
    return X, mixing @ X + 0.05 * torch.randn(c_out, n_pos, dtype=F64)


def _supports(order, n_channels):
    """The kept channel set before the first removal and after each one."""
    gone = []
    yield sorted(range(n_channels))
    for ch in order:
        gone.append(ch)
        yield sorted(set(range(n_channels)) - set(gone))


def _exact(acc, k, kept, l2=1e-4):
    return support_error(acc, k, kept, l2=l2, fit_bias=True, ridge_form="absolute")


# ---------------------------------------------------------------------------
# the downdate against a direct solve
# ---------------------------------------------------------------------------
def test_woodbury_downdate_is_exact():
    """Each point of the curve equals the direct solve on the same support."""
    acc = _filled(*_synthetic(8, 3, 4, 3000, seed=1))
    out = greedy([{"accumulator": acc, "k_per_channel": 3}], l2=1e-4, fit_bias=True,
                 target_keep_channels=1, saliency_weight="energy", ridge_form="absolute")
    supports = list(_supports(out["removal_order"], 8))
    assert len(supports) == len(out["recon_curve"])
    for step, ((n_keep, maintained), kept) in enumerate(zip(out["recon_curve"], supports)):
        assert n_keep == len(kept)
        direct = _exact(acc, 3, kept)
        assert abs(maintained - direct) < 1e-6, f"step {step}: {maintained} vs {direct}"


def test_multi_consumer_downdate_is_exact_per_consumer():
    """Two consumers of one six-channel producer, with different kernel sizes:
    the curve's mean equals the mean of the two direct solves at every step."""
    acc_a = _filled(*_synthetic(6, 1, 4, 3000, seed=10))
    acc_b = _filled(*_synthetic(6, 2, 2, 3000, seed=11))
    out = greedy([{"accumulator": acc_a, "k_per_channel": 1},
                  {"accumulator": acc_b, "k_per_channel": 2}],
                 l2=1e-4, fit_bias=True, target_keep_channels=1, ridge_form="absolute")
    supports = list(_supports(out["removal_order"], 6))
    assert len(supports) == len(out["recon_curve"])
    for step, ((n_keep, mean), kept) in enumerate(zip(out["recon_curve"], supports)):
        assert n_keep == len(kept)
        both = 0.5 * (_exact(acc_a, 1, kept) + _exact(acc_b, 2, kept))
        assert abs(mean - both) < 1e-6, f"step {step}: {mean} vs {both}"


def test_greedy_beats_l2_on_redundant_channels():
    """At equal channel counts the greedy support is never worse than keeping the
    highest-energy channels, and strictly better at least once."""
    X, Y = _synthetic(10, 1, 5, 4000, redundant=True, seed=2)
    acc = _filled(X, Y)
    # k = 1, so a channel's L2 score is the energy of its single row
    by_energy = torch.argsort((X ** 2).reshape(10, -1).sum(dim=1), descending=True).tolist()
    removed = greedy([{"accumulator": acc, "k_per_channel": 1}], l2=1e-4, fit_bias=True,
                     target_keep_channels=1, saliency_weight="energy",
                     ridge_form="absolute")["removal_order"]
    strict_wins = 0
    for n_keep in range(9, 2, -1):
        e_greedy = _exact(acc, 1, sorted(set(range(10)) - set(removed[:10 - n_keep])))
        e_l2 = _exact(acc, 1, sorted(by_energy[:n_keep]))
        assert e_greedy <= e_l2 + 1e-9, f"n_keep={n_keep}: greedy {e_greedy} > L2 {e_l2}"
        strict_wins += e_greedy < e_l2 - 1e-6
    assert strict_wins >= 1


# ---------------------------------------------------------------------------
# prune_conv_layer with an explicit keep
# ---------------------------------------------------------------------------
def _conv_bn_conv(bn=True):
    net = nn.Sequential()
    net.add_module("p", nn.Conv2d(3, 4, 3, padding=1, bias=False))
    if bn:
        net.add_module("bn", nn.BatchNorm2d(4))
    net.add_module("c", nn.Conv2d(4, 5, 1, bias=True))
    return net


def test_prune_conv_layer_keep_override():
    """``keep`` cuts producer, norm and consumer to exactly those channels and
    leaves the surviving filters unchanged."""
    net = _conv_bn_conv().eval()
    before = net.p.weight.detach().clone()
    keep, _, stats = prune_conv_layer(net, "p", ["c"], post_bn_name="bn", keep=[0, 2, 3])
    assert keep == stats["keep_indices"] == [0, 2, 3]
    assert (net.p.out_channels, net.bn.num_features, net.c.in_channels) == (3, 3, 3)
    assert torch.equal(net.p.weight.detach(), before[[0, 2, 3]])
    net(torch.randn(1, 3, 8, 8))


def test_prune_conv_layer_empty_keep_raises():
    """An empty ``keep`` is an error, not a conv with no output channels."""
    with pytest.raises(ValueError, match="non-empty"):
        prune_conv_layer(_conv_bn_conv(bn=False), "p", ["c"], keep=[])


# ---------------------------------------------------------------------------
# span: a producer occupying part of a consumer's input
# ---------------------------------------------------------------------------
class _MomentsOnly:
    """Just enough of the accumulator interface, over moments given directly."""

    ridge = Acc.ridge
    batches = None

    def __init__(self, Mc, Pc, Syy, n):
        self.d_in, self.count = Mc.shape[0], n
        self._moments = (Mc, Pc, Syy, float(n))

    def centered_moments(self, *, centered=True):
        return tuple(m.clone() if torch.is_tensor(m) else m for m in self._moments)

    def input_scale(self):
        Mc, n = self._moments[0], self._moments[3]
        return float(Mc.diagonal().sum() / (n * self.d_in))


def _random_moments(d, c_out, seed=0):
    gen = torch.Generator().manual_seed(seed)
    X = torch.randn(d, 400, generator=gen, dtype=F64)
    Y = torch.randn(c_out, 400, generator=gen, dtype=F64) + 0.7 * X[:c_out]
    return X @ X.t(), Y @ X.t(), (Y * Y).sum(1), 400


def _stub(d, c_out, seed):
    return _MomentsOnly(*_random_moments(d, c_out, seed=seed))


def _ridge_objective(Mc, Pc, Syy, lam, rows):
    """Optimal value of ``||Y - W X_rows||^2 + lam ||W||^2``, from the moments.

    This is the damped objective the solve minimises, which is what a block OBS
    saliency measures the increase of; the bare squared error gives the same
    ranking but a different size. At the optimum ``W = P A^{-1}`` with
    ``A = M + lam I`` the value is ``Syy - tr(P A^{-1} P^T)``. All the rows
    passed in are re-solved.
    """
    idx = torch.tensor(rows, dtype=torch.long)
    A = Mc.index_select(0, idx).index_select(1, idx) + lam * torch.eye(len(rows), dtype=Mc.dtype)
    P = Pc.index_select(1, idx)
    return float(Syy.sum()) - float(((P @ torch.linalg.inv(A)) * P).sum())


def test_span_full_is_byte_identical_to_no_span():
    """A span covering the whole input must change nothing."""
    acc = _stub(24, 5, seed=3)
    plain = greedy([{"accumulator": acc, "k_per_channel": 3}], l2=1e-3, ridge_form="absolute")
    spanned = greedy([{"accumulator": acc, "k_per_channel": 3, "span": (0, 8)}],
                     l2=1e-3, ridge_form="absolute")
    assert (plain["removal_order"], plain["saliencies"]) == \
        (spanned["removal_order"], spanned["saliencies"])


def test_offset_saliency_equals_the_exact_objective_increase():
    """With a partial span, the first removal is the channel whose removal raises
    the ridge objective least, with all other rows (outside the span too)
    re-solved, and its saliency equals that increase.

    The raw (``'energy'``) saliency is used: the default divides by the output
    energy, which suits ranking but not a comparison with an absolute value.
    """
    K, lo, width = 3, 3, 4                       # 8 channels of 3 rows; span 3..6
    Mc, Pc, Syy, n = _random_moments(24, 4, seed=11)
    out = greedy([{"accumulator": _MomentsOnly(Mc, Pc, Syy, n), "k_per_channel": K,
                   "span": (lo, width)}],
                 l2=1e-3, target_keep_channels=1, saliency_weight="energy",
                 ridge_form="absolute")

    lam = 1e-3 * n
    everything = list(range(24))
    full = _ridge_objective(Mc, Pc, Syy, lam, everything)
    increase = {}
    for j in range(width):
        dropped = range((lo + j) * K, (lo + j + 1) * K)
        rest = [r for r in everything if r not in dropped]
        increase[j] = _ridge_objective(Mc, Pc, Syy, lam, rest) - full

    first = out["removal_order"][0]
    assert first == min(increase, key=increase.get)
    assert out["saliencies"][0] == pytest.approx(increase[first], rel=1e-9)
    assert set(out["removal_order"]) <= set(range(width))
    assert len(out["removal_order"]) == width - 1


def test_offset_greedy_never_removes_a_protected_channel():
    out = greedy([{"accumulator": _stub(20, 3, seed=5), "k_per_channel": 2, "span": (6, 3)}],
                 l2=1e-3, target_keep_channels=1, ridge_form="absolute")
    assert set(out["removal_order"]) <= {0, 1, 2}
    assert len(out["removal_order"]) == 2


def test_span_is_validated():
    """Spans that do not fit a six-channel (12-row, k = 2) input are refused."""
    acc = _stub(12, 2, seed=7)
    for bad in [(-1, 2), (0, 0), (4, 3)]:
        with pytest.raises(ValueError, match="span"):
            greedy([{"accumulator": acc, "k_per_channel": 2, "span": bad}],
                   l2=1e-3, ridge_form="absolute")


def test_two_consumers_at_different_offsets_stay_synchronised():
    """One producer read at different offsets by consumers of different widths."""
    specs = [{"accumulator": _stub(24, 4, seed=2), "k_per_channel": 3, "span": (1, 4)},
             {"accumulator": _stub(30, 3, seed=9), "k_per_channel": 3, "span": (5, 4)}]
    out = greedy(specs, l2=1e-3, target_keep_channels=1, ridge_form="absolute")
    assert set(out["removal_order"]) <= {0, 1, 2, 3}
    assert len(out["removal_order"]) == 3


class _TwoBranchNet(nn.Module):
    """Two producers concatenated into one consumer."""

    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(3, 4, 3, padding=1)
        self.c = nn.Conv2d(8, 2, 3, padding=1)

    def forward(self, x):
        return self.c(torch.cat([self.a(x), self.b(x)], dim=1))


def test_consumer_grams_accepts_a_cat_slice_and_reports_its_span():
    """For the second branch of a concatenation the selection module returns a
    Gram over the consumer's whole input with the branch's span, and the greedy
    ordering only removes that branch's channels."""
    from thesis.engine.selection import _consumer_grams

    torch.manual_seed(0)
    net = _TwoBranchNet().eval()
    calib = [torch.randn(2, 3, 8, 8) for _ in range(2)]
    item = {"conv_name": "b", "c_out": 4,
            "next_layer_names": [{"name": "c", "offset": 4, "length": 4, "kind": "conv"}]}
    specs = _consumer_grams(net, item, calib, device="cpu")
    assert [s["span"] for s in specs] == [(4, 4)]
    assert specs[0]["accumulator"].d_in == 8 * 3 * 3
    out = greedy(specs, l2=1e-3, target_keep_channels=1, ridge_form="absolute")
    assert set(out["removal_order"]) <= {0, 1, 2, 3}


def test_one_pass_gives_the_statistics_of_a_pass_per_item():
    """With every position read, the one-pass collection must equal the other one."""
    from thesis.engine.selection import _consumer_grams
    from suture.engine.ranking import sampled_consumer_grams

    torch.manual_seed(0)
    net = _TwoBranchNet().eval()
    calib = [torch.randn(2, 3, 8, 8) for _ in range(2)]
    items = [{"conv_name": name, "c_out": 4, "next_layer_names": [
        {"name": "c", "offset": offset, "length": 4, "kind": "conv"}]}
        for name, offset in (("a", 0), ("b", 4))]
    for item, (got,) in zip(items, sampled_consumer_grams(net, items, calib, positions=64)):
        want, = _consumer_grams(net, item, calib, device="cpu")
        assert (got["span"], got["k_per_channel"]) == (want["span"], want["k_per_channel"])
        for a, b in zip(got["accumulator"].centered_moments(),
                        want["accumulator"].centered_moments()):
            torch.testing.assert_close(a, b)


def test_act_var_reads_the_producers_rows_not_another_branchs():
    """The activation-variance score takes the producer's own rows of the Gram,
    starting at its offset."""
    from thesis.engine.selection import _act_var_from_gram

    k, n_axis = 4, 5
    diag = torch.arange(n_axis * k, dtype=F64) * 100.0

    class _Gram:
        count = 100
        XtX = torch.diag(diag)
        x_sum = torch.zeros(n_axis * k, dtype=F64)

    # producer owns channels 2..4 of the five
    got = _act_var_from_gram(_Gram(), k, 3, offset=2)
    want = (diag / 100.0)[2 * k:5 * k].reshape(3, k).mean(1).float()
    assert torch.allclose(got, want)
    # offset 0 over the whole axis
    got_all = _act_var_from_gram(_Gram(), k, n_axis, offset=0)
    want_all = torch.arange(n_axis * k, dtype=F64).reshape(n_axis, k).mean(1).float()
    assert torch.allclose(got_all, want_all)


# ---------------------------------------------------------------------------
# groups: balanced cuts
# ---------------------------------------------------------------------------
def test_grouped_greedy_is_the_constrained_brute_force_greedy():
    """With ``groups`` the ordering equals a brute-force greedy that, at each
    step, re-solves the objective for every channel of the currently largest
    groups; the groups are balanced after each round. Neighbouring groups are
    correlated so that the order matters."""
    n_groups, size, c_out, n = 4, 6, 5, 300
    gen = torch.Generator().manual_seed(3)
    raw = torch.randn(n_groups * size, n, generator=gen, dtype=F64)
    X = raw + 0.8 * raw.roll(size, 0)
    Y = torch.randn(c_out, n_groups * size, generator=gen, dtype=F64) @ X
    acc = _filled(X, Y)
    got = greedy([{"accumulator": acc, "k_per_channel": 1}], l2=1e-3, ridge_form="relative",
                 target_keep_channels=1, groups=n_groups)["removal_order"]

    Mc, Pc, Syy, count = acc.centered_moments(centered=True)
    lam = acc.ridge(1e-3, "relative") * count

    def group_sizes(chs):
        return [sum(1 for ch in chs if ch // size == g) for g in range(n_groups)]

    alive, want = list(range(n_groups * size)), []
    while len(alive) > 1:
        sizes = group_sizes(alive)
        candidates = [ch for ch in alive if sizes[ch // size] == max(sizes)]
        pick = min(candidates, key=lambda j: _ridge_objective(
            Mc, Pc, Syy, lam, [ch for ch in alive if ch != j]))
        want.append(pick)
        alive.remove(pick)
    assert got == want
    for r in range(1, size):
        assert group_sizes(got[:r * n_groups]) == [r] * n_groups


def test_groups_must_divide_the_channels():
    acc = _filled(*_synthetic(6, 1, 3, 100))
    with pytest.raises(ValueError, match="equal groups"):
        greedy([{"accumulator": acc, "k_per_channel": 1}], ridge_form="relative", groups=4)
