"""
===============================================================================
File:               test_attention.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Gates for `suture/algo/attention.py`: attention made cuttable
                    at its value channels. Each test carries the fault it exists
                    to catch, injected, so it is proven able to fail.
===============================================================================
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from suture.algo.attention import (
    MultiheadAttentionHeads, SelfAttentionHeads, convert_attention, value_groups)

C, H = 16, 4


class HFSelfAttention(nn.Module):
    """The separate-projection convention (ViT, DINOv2, BERT), SDPA flavour."""

    def __init__(self):
        super().__init__()
        self.num_attention_heads, self.attention_head_size = H, C // H
        self.query, self.key, self.value = nn.Linear(C, C), nn.Linear(C, C), nn.Linear(C, C)

    def _t(self, x):
        return x.view(x.size()[:-1] + (H, C // H)).permute(0, 2, 1, 3)

    def forward(self, h, output_attentions=False):
        ctx = F.scaled_dot_product_attention(self._t(self.query(h)), self._t(self.key(h)),
                                             self._t(self.value(h)), None, 0.0,
                                             is_causal=False, scale=None)
        ctx = ctx.permute(0, 2, 1, 3).contiguous()
        return (ctx.view(ctx.size()[:-2] + (C,)), None)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn, self.dense = HFSelfAttention(), nn.Linear(C, C)
        self.mha = nn.MultiheadAttention(C, H, batch_first=True)
        self.head = nn.Linear(C, 3)

    def forward(self, x):
        y = x + self.dense(self.attn(x)[0])
        q = y + 1.0                           # query/key differ from value, as in DETR
        return self.head(y + self.mha(q, q, y, need_weights=False)[0])


def _block():
    torch.manual_seed(0)
    return Block().eval()


PROBE = (2, 7, C)


def test_conversion_preserves_the_output_for_both_implementations():
    m = _block()
    x = torch.randn(PROBE)
    got = convert_attention(m, x)
    assert sorted(got["converted"]) == ["attn", "mha"] and got["rel_diff"] < 1e-6
    assert isinstance(m.attn, SelfAttentionHeads) and isinstance(m.mha, MultiheadAttentionHeads)
    assert value_groups(m) == {"attn.value": H, "mha.value": H}
    # INJECTION: a wrong head count splits the same channels differently.
    ref = m(x)
    m.attn.num_heads = 2
    assert not torch.equal(m(x), ref)


def test_a_wrong_conversion_is_refused(monkeypatch):
    """A converter that splits the heads wrongly computes another function."""
    wrong = SelfAttentionHeads.from_module

    def halved(m):
        out = wrong(m)
        out.num_heads = H // 2
        return out

    monkeypatch.setattr(SelfAttentionHeads, "from_module", staticmethod(halved))
    with pytest.raises(RuntimeError, match="refusing"):
        convert_attention(_block(), torch.randn(PROBE))


@torch.no_grad()
def test_cutting_value_channels_leaves_the_surviving_context_unchanged():
    """Unchanged to float rounding: a narrower value projection is a differently
    shaped matrix product, as for any pruned layer. The attention itself moves no
    channel."""
    m = _block()
    convert_attention(m, torch.randn(PROBE))
    x = torch.randn(PROBE)
    full = m.attn.attend(x, x, x)
    keep = [g * (C // H) + i for g in range(H) for i in (0, 2)]            # 2 per head
    cut = copy.deepcopy(m.attn)
    cut.value = nn.Linear(C, len(keep))
    with torch.no_grad():
        cut.value.weight.copy_(m.attn.value.weight[keep])
        cut.value.bias.copy_(m.attn.value.bias[keep])
    assert float((cut.attend(x, x, x) - full[..., keep]).abs().max()) < 1e-6
    # INJECTION: an uneven keep-set whose size still divides by the head count runs,
    # and silently moves channels into the wrong heads.
    uneven = [0, 1, 2, 3, 4, 5, 6, 8]
    cut.value = nn.Linear(C, len(uneven))
    with torch.no_grad():
        cut.value.weight.copy_(m.attn.value.weight[uneven])
        cut.value.bias.copy_(m.attn.value.bias[uneven])
    assert float((cut.attend(x, x, x) - full[..., uneven]).abs().max()) > 0.1


def test_keep_counts_and_keep_sets_respect_the_head_groups():
    from suture.algo.pruning import prune_linear_layer
    from suture.algo.scoring import resolve_keep_count, select_indices_to_prune

    assert resolve_keep_count(16, ratio=0.3, groups=4) == 12      # 4 per head - int(4*0.3)
    with pytest.raises(ValueError, match="multiple"):
        resolve_keep_count(16, keep_count=10, groups=4)
    keep, _ = select_indices_to_prune(torch.arange(16.0).flip(0), keep_count=8, groups=4)
    assert [sum(1 for i in keep if i // 4 == g) for g in range(4)] == [2, 2, 2, 2]

    m = _block()
    convert_attention(m, torch.randn(PROBE))
    spec = [{"name": "dense", "offset": 0, "length": C, "kind": "linear"}]
    with pytest.raises(ValueError, match="same number"):
        prune_linear_layer(copy.deepcopy(m), "attn.value", spec,
                           keep=[0, 1, 2, 3, 4, 5, 6, 8], groups=H)
    kept, _, _ = prune_linear_layer(m, "attn.value", spec, keep_count=8, groups=H)
    assert [sum(1 for i in kept if i // 4 == g) for g in range(4)] == [2, 2, 2, 2]
    m(torch.randn(PROBE))                                           # still runs


def test_the_tracer_pairs_value_with_the_output_projection():
    from suture.utils.topology import discover_consumers

    m = _block()
    cmap, _ = discover_consumers(copy.deepcopy(m), PROBE)
    assert cmap.get("attn.value", []) == []              # INJECTION: unconverted, unreached
    convert_attention(m, torch.randn(PROBE))
    cmap, _ = discover_consumers(m, PROBE)
    assert [(e["name"], e["offset"], e["length"]) for e in cmap["attn.value"]] == [("dense", 0, C)]
    assert [e["name"] for e in cmap["mha.value"]] == ["mha.out"]
    assert cmap.get("attn.query", []) == [] and cmap.get("attn.key", []) == []


def test_admission_carries_the_head_groups_and_the_cut_model_runs():
    from suture.algo.discovery import linear_prunable_set
    from suture.algo.pruning import apply_plan_surgery

    m = _block()
    convert_attention(m, torch.randn(PROBE))
    admitted = {it["conv_name"]: it for it in linear_prunable_set(m, PROBE, probe_ratio=0.5)}
    assert admitted["attn.value"]["groups"] == H and admitted["mha.value"]["groups"] == H
    assert "attn.query" not in admitted and "mha.key" not in admitted
    plan = [{**admitted[n], "keep_count": 8} for n in ("attn.value", "mha.value")]
    apply_plan_surgery(m, plan, selection="l2")
    assert m.dense.in_features == 8 and m.mha.out.in_features == 8
    assert m(torch.randn(PROBE)).shape == (2, 7, 3)
