"""
Tests for the shared MAC/param core (`thesis.engine.flops`).

`conv2d_macs(divide_groups=True, mul_batch=False)` must reproduce the exact
formula `yolo_runner.total_conv_macs` used inline — groups-aware, per-sample —
and the oracle is recomputed here from output shapes via independent hooks
rather than from the implementation under test.

The authority for a REPORTED operation count is `flops.aten_macs`, gated by
`thesis.engine.accounting.verify`. Nothing here may be quoted.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from thesis.engine.flops import count_params, conv2d_macs, model_macs, realized_plan_cost


class GroupedNet(nn.Module):
    """Mixes a plain conv, a grouped conv, and a depthwise conv to exercise the
    groups handling, plus a stride to move the output spatial dims."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(4, 8, kernel_size=3, padding=1)            # groups=1
        self.c2 = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=4)  # grouped
        self.c3 = nn.Conv2d(8, 8, kernel_size=3, stride=2, padding=1, groups=8)  # depthwise

    def forward(self, x):
        return self.c3(self.c2(self.c1(x)))


def _oracle_total_conv_macs(model, input_size):
    """Independent reimplementation of the pre-refactor total_conv_macs loop."""
    counts, hooks = [], []

    def make_hook(conv):
        kh, kw = conv.kernel_size
        per_pixel = (conv.out_channels * conv.in_channels * kh * kw) // max(conv.groups, 1)

        def hook(_m, _i, out):
            counts.append(per_pixel * int(out.shape[-2]) * int(out.shape[-1]))
        return hook

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(make_hook(m)))
    try:
        with torch.inference_mode():
            model(torch.zeros(input_size))
    finally:
        for h in hooks:
            h.remove()
    return sum(counts)


def test_count_params_matches_sum():
    net = GroupedNet()
    assert count_params(net) == sum(p.numel() for p in net.parameters())


def test_conv2d_macs_groups_aware_matches_old_formula():
    net = GroupedNet().eval()
    size = (1, 4, 16, 16)
    assert conv2d_macs(net, size, 'cpu', divide_groups=True, mul_batch=False) \
        == _oracle_total_conv_macs(net, size)


class UpsampleNet(nn.Module):
    """Conv → k=2,s=2 transpose-conv upsample → Conv, to exercise the transpose
    branch (input-driven MACs) alongside plain Conv2d (output-driven)."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, stride=2, padding=1)     # 16 -> 8
        self.up = nn.ConvTranspose2d(8, 4, 2, stride=2)       # 8 -> 16
        self.c2 = nn.Conv2d(4, 4, 3, padding=1)               # 16 -> 16

    def forward(self, x):
        return self.c2(self.up(self.c1(x)))


def test_model_macs_covers_conv_transpose_input_driven():
    net = UpsampleNet().eval()
    size = (1, 3, 16, 16)
    full = model_macs(net, size, 'cpu')
    conv_only = conv2d_macs(net, size, 'cpu')
    ct = full - conv_only

    # Transpose-conv MACs are INPUT-driven: kernel applied once per input pixel.
    # c1 halves 16x16 -> 8x8, so the transpose reads an 8x8 map (NOT the 16x16 out).
    kh, kw = 2, 2
    per_pixel = 4 * 8 * kh * kw          # C_out * C_in * k^2 (groups=1)
    expected_ct = per_pixel * (8 * 8)    # input map 8x8
    assert ct == expected_ct
    # Guard against the historical output-resolution overcount (4x for k=s=2).
    assert ct != per_pixel * (16 * 16)
    # conv2d_macs must stay Conv2d-only (unchanged) — the transpose is invisible to it.
    assert conv_only == conv2d_macs(net, size, 'cpu')


# --- realized_plan_cost: closed-form joint cost of a layer plan --------------
class ProducerConsumerNet(nn.Module):
    """Producer conv (with sibling BN) feeding a bias-less consumer conv — the
    minimal shape that exercises producer rows, BN, consumer input columns, and
    the compensation bias a bias-less consumer gains."""
    def __init__(self):
        super().__init__()
        self.prod = nn.Conv2d(4, 8, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)
        self.cons = nn.Conv2d(8, 6, 3, padding=1, bias=False)

    def forward(self, x):
        return self.cons(F.relu(self.bn(self.prod(x))))


def test_realized_plan_cost_closed_form_matches_manual():
    net = ProducerConsumerNet().eval()
    size = (1, 4, 8, 8)                    # padding='same' → every map is 8x8
    plan = [{
        'conv_name': 'prod',
        'next_layer_names': ['cons'],
        'post_bn_name': 'bn',
        'keep_count': 5,                  # 8 -> 5 output filters
    }]
    rc = realized_plan_cost(net, plan, input_size=size, device='cpu')

    # Manual bookkeeping (dC = 3):
    #   producer weight  8*4*9 -> 5*4*9   : remove 108
    #   BN (2 per chan)  2*(8-5)           : remove 6
    #   consumer columns 6*8*9 -> 6*5*9    : remove 162
    #   comp bias (cons had none, final 6) : add back 6
    expected_removed = 108 + 6 + 162 - 6
    assert rc['params_removed'] == expected_removed
    assert rc['params_final'] == count_params(net) - expected_removed
    # MACs: bias/BN don't count; weight deltas scale by each conv's HxW (=64).
    assert rc['macs_removed'] == (108 + 162) * 64
    assert rc['macs_final'] == conv2d_macs(net, size, 'cpu') - rc['macs_removed']


def test_realized_plan_cost_no_compensation_bias_flag():
    net = ProducerConsumerNet().eval()
    size = (1, 4, 8, 8)
    plan = [{'conv_name': 'prod', 'next_layer_names': ['cons'],
             'post_bn_name': 'bn', 'keep_count': 5}]
    with_bias = realized_plan_cost(net, plan, input_size=size, device='cpu')
    no_bias = realized_plan_cost(net, plan, input_size=size, device='cpu',
                                 add_compensation_bias=False)
    # Turning off the added bias removes 6 more params (the bias-less consumer's
    # final out-channels), so more is "removed".
    assert no_bias['params_removed'] - with_bias['params_removed'] == 6


# =============================================
# Shape probes must not mutate the model
# =============================================

class _BNNet(nn.Module):
    """A net whose BatchNorm carries non-trivial running statistics."""

    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 6, 3, padding=1)
        self.bn = nn.BatchNorm2d(6)

    def forward(self, x):
        return self.bn(self.c(x))


def _warmed_bn_net():
    net = _BNNet()
    net.train()
    with torch.no_grad():
        for _ in range(10):
            net(torch.randn(4, 3, 8, 8))
    return net


def test_mac_probe_does_not_disturb_batchnorm_state():
    """A MAC count is a shape query and must leave the model byte-identical.

    The probe is a real forward, so a BatchNorm in train mode would normalise on
    the dummy input's batch statistics and write a momentum update into its
    running stats. `inference_mode` does not stop that — only eval mode does.
    Two probes in a row must therefore still leave the model where it started.
    """
    for train_mode in (False, True):
        net = _warmed_bn_net()
        net.train(train_mode)
        size = (1, 3, 8, 8)
        before = (net.bn.running_mean.clone(), net.bn.running_var.clone(),
                  net.bn.num_batches_tracked.clone())

        for probe in (conv2d_macs, model_macs):
            probe(net, size, 'cpu')
            probe(net, size, 'cpu')

        assert torch.equal(net.bn.running_mean, before[0])
        assert torch.equal(net.bn.running_var, before[1])
        assert torch.equal(net.bn.num_batches_tracked, before[2])
        # and the probe restored the mode it found
        assert net.bn.training is train_mode
        assert net.training is train_mode


def test_mac_probe_restores_a_mixed_train_eval_model():
    """Partially-pruned models are legitimately a mix of modes, so the probe
    restores each module's own flag rather than blanket-setting the tree."""
    net = _warmed_bn_net().eval()
    net.bn.train()                      # eval model holding one train-mode BN
    conv2d_macs(net, (1, 3, 8, 8), 'cpu')
    assert net.training is False and net.c.training is False
    assert net.bn.training is True


# ---------------------------------------------------------------------------
# The linear layers' operations
# ---------------------------------------------------------------------------
def test_linear_macs_counts_every_position_a_linear_is_applied_at():
    """`out x in x positions`, with the position count read off the traced shape.

    Convolutions are a small part of a transformer's operations.
    """
    import torch.nn as nn

    from thesis.engine.flops import conv2d_macs, linear_macs, model_macs

    class Tokens(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 5)

        def forward(self, x):               # [B, T, 8] -> [B, T, 5]
            return self.fc(x)

    m = Tokens().eval()
    # 9 tokens x 5 x 8, per sample.
    assert linear_macs(m, (2, 9, 8)) == 9 * 5 * 8
    assert linear_macs(m, (2, 9, 8), mul_batch=True) == 2 * 9 * 5 * 8
    # A flat [B, C] Linear is one position.
    flat = nn.Sequential(nn.Linear(8, 5)).eval()
    assert linear_macs(flat, (3, 8)) == 5 * 8
    # And the conv counters are untouched by a Linear-only model.
    assert conv2d_macs(m, (2, 9, 8)) == 0
    assert model_macs(m, (2, 9, 8)) == 0


# ---------------------------------------------------------------------------
# realized_plan_cost on a Linear producer, and on a norm that is not a BatchNorm
# ---------------------------------------------------------------------------
def test_realized_plan_cost_prices_a_linear_producer_like_the_real_surgery():
    """The predicted cost is the cost of the network the surgery leaves."""
    import copy

    import torch.nn as nn

    from suture.algo.pruning import prune_producer_layer
    from thesis.engine.flops import linear_macs, realized_plan_cost

    class FFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(6)
            self.fc1 = nn.Linear(6, 12)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(12, 6)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(self.norm(x))))

    size = (1, 5, 6)                       # [B, T, C] — 5 token positions
    plan = [{'conv_name': 'fc1', 'next_layer_names': ['fc2'], 'ratio': 0.5}]

    net = FFN().eval()
    priced = realized_plan_cost(net, plan, input_size=size, device='cpu',
                                add_compensation_bias=False)
    surg = copy.deepcopy(net)
    prune_producer_layer(surg, 'fc1', ['fc2'], 0.5, selection='l2', device='cpu')
    surg.eval()

    assert priced['params_final'] == sum(p.numel() for p in surg.parameters())
    assert priced['macs_linear_final'] == linear_macs(surg, size, 'cpu')
    # Conv-only columns are untouched and say so: this model has no convolution.
    assert priced['macs0'] == 0 and priced['mac_red_pct'] == 0.0
    assert priced['macs_total0'] == priced['macs_linear0']


def test_realized_plan_cost_charges_a_non_batchnorm_sibling_norm():
    """A LayerNorm sibling is sliced by the surgery, so it must be priced.

    The cost per channel is read off the module, so an affine BatchNorm/LayerNorm charges 2 and an affine=False
    BatchNorm charges 0 rather than a hard-coded 2.
    """
    import copy

    import torch.nn as nn

    from suture.algo.pruning import prune_producer_layer
    from thesis.engine.flops import realized_plan_cost

    class ConvLN(nn.Module):
        """`conv -> channel LayerNorm -> act -> conv`, RF-DETR's `ConvX` shape."""

        def __init__(self):
            super().__init__()
            self.producer = nn.Conv2d(3, 8, 3, padding=1)
            self.bn = nn.GroupNorm(1, 8)      # per-channel affine, no running stats
            self.act = nn.ReLU()
            self.consumer = nn.Conv2d(8, 4, 3, padding=1)

        def forward(self, x):
            return self.consumer(self.act(self.bn(self.producer(x))))

    size = (1, 3, 8, 8)
    plan = [{'conv_name': 'producer', 'next_layer_names': ['consumer'],
             'post_bn_name': 'bn', 'ratio': 0.5}]

    net = ConvLN().eval()
    priced = realized_plan_cost(net, plan, input_size=size, device='cpu',
                                add_compensation_bias=False)
    surg = copy.deepcopy(net)
    prune_producer_layer(surg, 'producer', ['consumer'], 0.5, post_bn_name='bn',
                         selection='l2', device='cpu')
    surg.eval()
    assert priced['params_final'] == sum(p.numel() for p in surg.parameters())
    # And the norm really was charged: 2 params per removed channel, 4 removed.
    assert surg.bn.weight.numel() == 4


def test_realized_plan_cost_charges_a_module_invoked_several_times_per_forward():
    """A shared module does its work once per CALL, not once per module.

    A transformer decoder can call one block once per layer.
    """
    import copy

    import torch.nn as nn

    from suture.algo.pruning import prune_producer_layer
    from thesis.engine.flops import linear_macs, realized_plan_cost

    class Shared(nn.Module):
        """`fc1 -> fc2` applied to THREE separate token groups in one forward."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(4, 8)
            self.fc2 = nn.Linear(8, 4)

        def forward(self, x):
            return sum(self.fc2(self.fc1(x[:, i:i + 2])) for i in (0, 2, 4))

    size = (1, 6, 4)                        # 3 calls x 2 token positions each
    plan = [{'conv_name': 'fc1', 'next_layer_names': ['fc2'], 'ratio': 0.5}]

    net = Shared().eval()
    priced = realized_plan_cost(net, plan, input_size=size, device='cpu',
                                add_compensation_bias=False)
    surg = copy.deepcopy(net)
    prune_producer_layer(surg, 'fc1', ['fc2'], 0.5, selection='l2', device='cpu')
    surg.eval()

    assert priced['macs_linear0'] == linear_macs(net, size, 'cpu')
    assert priced['macs_linear_final'] == linear_macs(surg, size, 'cpu')
    assert priced['params_final'] == sum(p.numel() for p in surg.parameters())
    # And it really is 3 calls: pricing one call would be a third of this.
    assert priced['macs_linear0'] == 3 * 2 * (4 * 8 + 8 * 4)


def test_realized_plan_cost_counts_a_sequence_first_linears_positions():
    """Axis 0 of a Linear's output is not always the batch.

    RF-DETR's sequence-first modules hand their linear layers ``[T, B, C]``.
    Counting ``out.shape[1:-1]`` read the batch as the position count, so a
    Linear there was priced as if it ran at one position.
    """
    import copy

    import torch.nn as nn

    from suture.algo.pruning import prune_producer_layer
    from thesis.engine.flops import linear_macs, realized_plan_cost

    class SeqFirst(nn.Module):
        """``[B, T, C]`` in, ``fc1 -> fc2`` applied sequence-first."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(6, 12)
            self.fc2 = nn.Linear(12, 6)

        def forward(self, x):
            return self.fc2(self.fc1(x.transpose(0, 1))).transpose(0, 1)

    size = (1, 5, 6)                        # 5 token positions, sequence-first inside
    plan = [{'conv_name': 'fc1', 'next_layer_names': ['fc2'], 'ratio': 0.5}]

    net = SeqFirst().eval()
    priced = realized_plan_cost(net, plan, input_size=size, device='cpu',
                                add_compensation_bias=False)
    surg = copy.deepcopy(net)
    prune_producer_layer(surg, 'fc1', ['fc2'], 0.5, selection='l2', device='cpu')
    surg.eval()

    assert priced['macs_linear0'] == linear_macs(net, size, 'cpu') == 5 * (6 * 12 + 12 * 6)
    assert priced['macs_linear_final'] == linear_macs(surg, size, 'cpu')


def test_linear_macs_counts_a_window_axis_not_just_the_token_axis():
    """A leading axis that is NOT the batch must be counted as positions.

    A windowed vision transformer reshapes to ``[B * n_windows, T, C]`` before its
    linear layers, so axis 0 is not the batch there.
    """
    import torch
    import torch.nn as nn
    from thesis.engine.flops import linear_macs

    class Windowed(nn.Module):
        """[B, 8, C] -> four windows of two tokens -> one Linear -> back."""

        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 6)

        def forward(self, x):                       # x: [B, 8, 4]
            b = x.shape[0]
            w = x.reshape(b * 4, 2, 4)              # the window axis
            return self.fc(w).reshape(b, 8, 6)

    net = Windowed().eval()
    per_position = 4 * 6

    # batch 1: eight positions are computed, not two.
    assert linear_macs(net, (1, 8, 4), 'cpu') == 8 * per_position

    # batch 2, per-sample: still eight, because the batch is divided out and
    # the window axis is not.
    assert linear_macs(net, (2, 8, 4), 'cpu') == 8 * per_position

    # batch 2, per-batch: sixteen.
    assert linear_macs(net, (2, 8, 4), 'cpu', mul_batch=True) == 16 * per_position


def test_aten_macs_is_unchanged_by_a_bias():
    """A bias is an addition, so a repaired layer costs the same in MACs.

    The closed-form solve writes a bias onto consumers that had none, which is
    why a repaired variant carries more PARAMETERS than the uncompensated one
    at the same plan. `scripts/mac_table.py` reports one multiply-accumulate
    figure per operating point on the strength of this.
    """
    import torch.nn as nn
    from thesis.engine.flops import aten_macs

    def net(bias):
        return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=bias),
                             nn.Flatten(),
                             nn.Linear(8 * 8 * 8, 5, bias=bias)).eval()

    with_bias = aten_macs(net(True), (1, 3, 8, 8), 'cpu')
    without = aten_macs(net(False), (1, 3, 8, 8), 'cpu')
    assert with_bias['total'] == without['total']
    assert with_bias['total'] == 8 * 3 * 9 * 64 + 512 * 5


def test_aten_macs_counts_attention_products_against_hand_arithmetic():
    """The reason the aten counter was adopted, pinned to a known shape.

    `FlopCounterMode` is formula-based: an operator with no registered
    handler contributes zero and reports nothing. On CPU,
    `scaled_dot_product_attention` dispatches to exactly such an operator, so
    without the forced math backend the attention products vanish silently.
    This test fails if that ever regresses.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from thesis.engine.flops import aten_macs

    b, h, t, dh = 2, 3, 64, 16

    class SDPA(nn.Module):
        """The query, key and value are CONTIGUOUS on purpose.

        A transposed, non-contiguous input makes the dispatcher fall back to
        the math path, which is counted whether or not the backend is forced,
        so such a test passes even when the guard has been removed. Contiguous
        inputs take the CPU flash path, which contributes zero, so this shape
        fails the moment the forced backend goes.
        """

        def forward(self, q):                       # q: [b, h, t, dh]
            return F.scaled_dot_product_attention(q, q, q)

    got = aten_macs(SDPA(), (b, h, t, dh), 'cpu')
    # Q K^T is t*t*dh per head, and the value product the same again.
    assert got['total'] == 2 * b * h * t * t * dh, got

    # And a real attention module: both projections plus both products.
    d, heads, n = 16, 4, 5

    class MHA(nn.Module):
        def __init__(self):
            super().__init__()
            self.att = nn.MultiheadAttention(d, heads, batch_first=True)

        def forward(self, x):
            return self.att(x, x, x, need_weights=False)[0]

    got = aten_macs(MHA().eval(), (1, n, d), 'cpu')
    in_proj = n * d * 3 * d          # a bare Parameter, invisible to a module hook
    out_proj = n * d * d
    products = 2 * n * n * d         # summed over heads, so the head count cancels
    assert got['total'] == in_proj + out_proj + products, got
    assert got.get('aten.bmm', 0) == products, got
