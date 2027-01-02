"""
===============================================================================
File:               test_activation_deviation.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The layer-by-layer deviation compares only activations that
                    refer to the same objects in both networks.
===============================================================================
"""
import torch
import torch.nn as nn

from thesis.engine.layer_profile import activation_deviation


class _TwoStage(nn.Module):
    """Score every token, keep the top half by score, then refine the kept ones."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(4, 8)
        self.score = nn.Linear(8, 1)
        self.refine = nn.Linear(8, 8)

    def forward(self, x):
        h = self.embed(x)
        idx = self.score(h).squeeze(-1).topk(x.shape[1] // 2, dim=1).indices
        sel = torch.gather(h, 1, idx[..., None].expand(-1, -1, h.shape[-1]))
        return self.score(self.refine(sel))               # `score` runs again


def _pair():
    torch.manual_seed(0)
    dense = _TwoStage().eval()
    arm = _TwoStage().eval()
    arm.load_state_dict(dense.state_dict())
    with torch.no_grad():
        arm.embed.weight.add_(0.3 * torch.randn_like(arm.embed.weight))
    return dense, arm


def test_the_profile_stops_at_the_selection():
    dense, arm = _pair()
    rows = activation_deviation(dense, arm, [torch.randn(2, 16, 4)], stop_at="refine")
    assert [r["layer"] for r in rows] == ["embed", "score"]      # first `score` call only
    assert all(r["paired"] for r in rows)


def test_without_a_stop_every_layer_is_compared():
    dense, arm = _pair()
    rows = activation_deviation(dense, arm, [torch.randn(2, 16, 4)])
    assert [r["layer"] for r in rows] == ["embed", "score", "refine"]
