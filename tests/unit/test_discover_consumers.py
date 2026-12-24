"""
Checks on the forward trace (`suture.utils.topology.discover_consumers`) and on
the admission probe that follows it (`suture.algo.discovery.admit_prunable`).

A transposed convolution plays two roles in the trace: it starts a channel axis
of its own, so nothing downstream of it is credited to its input producer, and
it is a consumer the surgery cannot slice, tagged ``conv_transpose`` so that the
producer feeding it can be refused instead of breaking the forward pass.
"""

import torch
from torch import nn
import torch.nn.functional as F

import suture.algo.discovery as D
from suture.utils.topology import discover_consumers


class _SplitToUpsample(nn.Module):
    """``mid`` feeds a 1x1 convolution and, in parallel, a 2x upsampling deconvolution."""

    def __init__(self):
        super().__init__()
        self.stem, self.reduce = nn.Conv2d(3, 16, 3, padding=1), nn.Conv2d(16, 8, 1)
        self.tail = nn.Conv2d(8, 4, 1)
        self.up, self.after_up = nn.ConvTranspose2d(8, 8, 2, stride=2), nn.Conv2d(8, 4, 1)

    def forward(self, x):
        mid = self.reduce(self.stem(x))
        return self.tail(mid), self.after_up(self.up(mid))


class _ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel axis of an NCHW tensor."""

    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.normalized_shape = (c,)

    def forward(self, x):
        y = F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias)
        return y.permute(0, 3, 1, 2)


class _ConvNormConv(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.p = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = norm
        self.c = nn.Conv2d(8, 4, 1)

    def forward(self, x):
        return self.c(torch.relu(self.bn(self.p(x))))


def test_a_transposed_conv_is_both_a_tagged_consumer_and_a_new_producer():
    links, _ = discover_consumers(_SplitToUpsample().eval(), input_size=(1, 3, 16, 16),
                                  device="cpu")

    kinds = {link["name"]: link["kind"] for link in links["reduce"]}
    assert kinds["tail"] == "conv"
    assert kinds["up"] == "conv_transpose"

    # `after_up` reads the deconvolution's channels, not those of `reduce`.
    assert [link["name"] for link in links["up"]] == ["after_up"]
    assert "after_up" not in kinds


def test_a_channel_norm_between_producer_and_consumer_is_refused():
    """BatchNorm acts channel by channel, so the kept channels arrive unchanged and
    the cut is admitted. A LayerNorm across channels rescales them after the cut,
    so a repair calibrated on the dense network would see the wrong inputs."""
    item = {"conv_name": "p", "next_layer_names": ["c"], "post_bn_name": "bn", "c_out": 8}
    for norm, expected in ((nn.BatchNorm2d(8), True), (_ChannelLayerNorm(8), False)):
        admitted, rejected = D.admit_prunable(_ConvNormConv(norm).eval(), [dict(item)],
                                              (2, 3, 8, 8))
        assert bool(admitted) is expected, rejected
        if not expected:
            assert rejected[0]["reason"].startswith("survivors_change")


def test_the_probe_runs_without_tf32_and_restores_the_flags(monkeypatch):
    """TF32 rounding on a GPU is about as large as the admission tolerance, so the
    probe switches it off and gives the caller's flags back afterwards."""
    flags_seen = []
    real = D._consumer_inputs

    def spy(*args, **kwargs):
        flags_seen.append((torch.backends.cudnn.allow_tf32,
                           torch.backends.cuda.matmul.allow_tf32))
        return real(*args, **kwargs)

    monkeypatch.setattr(D, "_consumer_inputs", spy)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.Conv2d(8, 4, 1))
    item = {"conv_name": "0", "next_layer_names": ["2"], "post_bn_name": "1", "c_out": 8}
    # Set by hand: these flags are computed attributes, which monkeypatch cannot restore.
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    saved = cudnn.allow_tf32, matmul.allow_tf32
    cudnn.allow_tf32 = matmul.allow_tf32 = True
    try:
        admitted, _ = D.admit_prunable(net.eval(), [item], (2, 3, 8, 8))
        restored = cudnn.allow_tf32, matmul.allow_tf32
    finally:
        cudnn.allow_tf32, matmul.allow_tf32 = saved
    assert admitted and flags_seen and set(flags_seen) == {(False, False)}
    assert restored == (True, True)
