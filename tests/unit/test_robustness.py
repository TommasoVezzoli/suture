"""
===============================================================================
File:               test_robustness.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Networks and inputs the library was not built for: each is
                    cut correctly, or refused with a reason that is true.
===============================================================================
"""
from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn as nn

import suture


class Branched(nn.Module):
    """A layer read by a convolution and, through ``mix``, by an operation on all channels."""

    def __init__(self, mix):
        super().__init__()
        self.a, self.b = nn.Conv2d(3, 16, 3, padding=1), nn.Conv2d(16, 16, 3, padding=1)
        self.head, self.mix = nn.Linear(16, 5), mix

    def forward(self, x):
        x = torch.relu(self.a(x))
        return self.mix(x, self.head(torch.relu(self.b(x)).mean((2, 3))))


@pytest.fixture
def images():
    g = torch.Generator().manual_seed(1)
    return [torch.randn(32, 3, 8, 8, generator=g) for _ in range(4)]


@pytest.mark.parametrize("mix", [
    lambda x, y: (y, x.square().mean(1)),
    lambda x, y: (y, x.mean((2, 3)) @ x.mean((2, 3)).T),
    lambda x, y: y / x.flatten(1).norm(dim=1, keepdim=True),
    lambda x, y: y * torch.sigmoid(x.mean((1, 2, 3)))[:, None],
], ids=["attention_map", "similarity", "norm", "gate"])
def test_a_layer_also_read_by_an_operation_on_all_channels_is_refused(images, mix):
    torch.manual_seed(0)
    items, refused = suture.find_prunable(Branched(mix).eval(), images[0].shape)
    assert [i["conv_name"] for i in items] == ["b"]
    assert "a" in refused


def test_a_layer_whose_inputs_never_vary_keeps_its_output(images):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 8, 3), nn.ReLU(),
                        nn.Conv2d(8, 4, 3)).eval()
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].bias.copy_(torch.arange(-3.0, 5.0))
        before = net(images[0])
    for selection in ("l2", "obc_greedy"):
        out = suture.compress(net, images, ratio={"0": 0.5}, selection=selection)
        with torch.no_grad():
            assert torch.allclose(out.model(images[0]), before, atol=1e-5)


def test_a_half_precision_network_is_compressed(images):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU(),
                        nn.Conv2d(16, 8, 3)).eval()
    full = suture.compress(net, images, ratio=0.5, selection="l2")
    half = suture.compress(net.to(torch.bfloat16), images, ratio=0.5, selection="l2")
    assert len(half.plan) == len(full.plan) == 1
    assert next(half.model.parameters()).dtype == torch.bfloat16


@pytest.mark.parametrize("net, size, hint", [
    (nn.Sequential(nn.Conv3d(3, 8, 3), nn.ReLU(), nn.Conv3d(8, 4, 3)), (2, 3, 6, 6, 6), "Conv3d"),
    (nn.Sequential(nn.Flatten(), nn.Linear(192, 32), nn.ReLU(), nn.Linear(32, 5)),
     (8, 3, 8, 8), "linear=True"),
], ids=["conv3d", "linear"])
def test_a_network_that_comes_back_uncut_says_why(net, size, hint):
    with pytest.warns(UserWarning, match=hint):
        out = suture.compress(net.eval(), [torch.randn(size)], ratio=0.5)
    assert out.plan == []


def test_a_ratio_of_zero_is_not_a_surprise(images):
    net = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 4, 3)).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert suture.compress(net, images, ratio=0.0).plan == []


def test_images_that_are_not_finite_are_refused(images):
    net = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 4, 3)).eval()
    with pytest.raises(ValueError, match=r"images\[1\]"):
        suture.compress(net, [images[0], images[1] * float("nan")], ratio=0.5)


def test_the_error_left_in_every_repaired_layer_is_returned(images):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.Conv2d(16, 8, 3), nn.ReLU(),
                        nn.Conv2d(8, 4, 3)).eval()
    out = suture.compress(net, images, ratio=0.5)
    assert [r["layer"] for r in out.repairs] == ["0", "2", "4"] and not out.skipped
    assert out.repairs[0]["error"] < 1e-9        # it lost filters and no inputs
    assert all(0.0 < r["error"] < 1.0 and r["samples"] > r["inputs"] for r in out.repairs[1:])
    assert suture.compress(net, images, ratio=0.5, repair="none").repairs == []


class Gated(nn.Module):
    """A gated feed-forward block, as in most language models."""

    def __init__(self):
        super().__init__()
        self.up, self.gate, self.down = nn.Linear(16, 32), nn.Linear(16, 32), nn.Linear(32, 16)
        self.head = nn.Linear(16, 5)

    def forward(self, x):
        return self.head(self.down(self.up(x) * torch.sigmoid(self.gate(x))))


def test_a_layer_read_through_a_product_is_not_called_terminal():
    _, refused = suture.find_prunable(Gated().eval(), (4, 16), linear=True)
    assert refused["up"].startswith("untraced") and "mul" in refused["up"]
    assert refused["head"].startswith("terminal")


class Text(nn.Module):
    """A classifier of token ids that is called with keywords, as in Hugging Face."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(50, 16)
        self.up, self.down, self.head = nn.Linear(16, 32), nn.Linear(32, 16), nn.Linear(16, 5)

    def forward(self, input_ids=None, mask=None):
        x = self.down(torch.relu(self.up(self.embed(input_ids))))
        return {"logits": self.head((x * mask[..., None]).sum(1))}


def test_batches_may_be_dictionaries_of_keyword_arguments():
    torch.manual_seed(0)
    net, g = Text().eval(), torch.Generator().manual_seed(2)
    batches = [{"input_ids": torch.randint(0, 50, (16, 12), generator=g),
                "mask": torch.ones(16, 12)} for _ in range(4)]
    out = suture.compress(net, batches, ratio={"up": 0.5}, linear=True)
    assert out.model.up.out_features == 16
    assert out.model(**batches[0])["logits"].shape == (16, 5)


# Per-channel layers that are not a plain BatchNorm.

class _NormWithActivation(nn.BatchNorm2d):
    """A BatchNorm that applies its activation itself, as those of `timm` do."""

    def __init__(self, width):
        super().__init__(width)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(super().forward(x))


class _FrozenNorm(nn.Module):
    """A BatchNorm whose values are all buffers, as in the detectors of torchvision."""

    def __init__(self, width):
        super().__init__()
        for name in ("weight", "bias", "running_mean", "running_var"):
            self.register_buffer(name, torch.rand(width) + 0.5)

    def forward(self, x):
        weight, bias, mean, var = (t.view(1, -1, 1, 1) for t in (
            self.weight, self.bias, self.running_mean, self.running_var))
        return (x - mean) * weight / var.sqrt() + bias


@pytest.mark.parametrize("norm", [
    _NormWithActivation, _FrozenNorm, nn.PReLU,
    lambda width: nn.Sequential(nn.BatchNorm2d(width), nn.PReLU(width))])
def test_other_per_channel_layers_are_cut_with_the_layer_before_them(norm):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3), norm(8), nn.Conv2d(8, 8, 3, groups=8), norm(8),
                        nn.Conv2d(8, 4, 1)).eval()
    with torch.no_grad():
        net[4].weight[:, 4:] = 0            # the last layer uses four channels only
    images = [torch.randn(16, 3, 8, 8)]
    small = suture.compress(net, images, ratio={"0": 0.5}, repair="none")
    assert small.plan[0]["keep"] == [0, 1, 2, 3]
    assert [type(a) for a in small.model.modules()] == [type(a) for a in net.modules()]
    with torch.no_grad():
        torch.testing.assert_close(small.model(images[0]), net(images[0]))
