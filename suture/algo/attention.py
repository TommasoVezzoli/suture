"""
===============================================================================
File:               attention.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Multi-head attention as a layer the method can cut.

                    The attention weights mix tokens, never channels, so every
                    value channel reaches exactly one channel of the attention
                    output. Cutting value channels leaves each surviving output
                    channel unchanged (to the rounding of a narrower projection,
                    as for any pruned layer), and the output projection then faces
                    what an MLP's second layer faces: fewer inputs, survivors
                    unchanged, the same closed-form repair. Query and key
                    channels feed the softmax, have no closed-form repair, and
                    are never cut here.

                    Implementations split heads at one width shared by query,
                    key and value, so a narrower value breaks their forward.
                    `convert_attention` replaces each recognised implementation
                    with one that reads the value width from its value
                    projection at every call:

                      separate projections   `query`, `key`, `value` nn.Linear
                                             and `num_attention_heads` (the ViT,
                                             DINOv2 and BERT convention)
                      nn.MultiheadAttention  packed input projection, output
                                             projection inside

                    Every conversion is checked against the original on a
                    probe input, and a difference beyond rounding is refused.
                    Value channels are cut in equal groups, one per head
                    (`scoring.check_group_balance`): heads are split by
                    position, so an uneven cut would run with channels in the
                    wrong heads. Masks and returned attention weights are
                    refused, never approximated.
===============================================================================
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from suture.utils.modules import replace_layer


class _HeadAttention(nn.Module):
    """Query, key and value projections, split into heads, through SDPA.

    `context` is an identity whose output the graph tracer stamps with the value
    projection's channels, which is how the output projection is found as that
    projection's consumer.
    """

    #: Read by `utils.topology`: this module's `context` carries `value`'s channels.
    VALUE_CHANNELS_SURVIVE = True

    def __init__(self, query: nn.Linear, key: nn.Linear, value: nn.Linear, num_heads: int):
        super().__init__()
        self.query, self.key, self.value = query, key, value
        self.num_heads = int(num_heads)
        self.context = nn.Identity()

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size()[:-1] + (self.num_heads, x.size(-1) // self.num_heads)
                      ).permute(0, 2, 1, 3)

    def _project(self, q_in, k_in, v_in):
        return self.query(q_in), self.key(k_in), self.value(v_in)

    def attend(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        """Batch-first attention, with the head width read from `value` at each call.

        Raises `ValueError` when the value channels do not split evenly into heads.
        """
        if self.value.out_features % self.num_heads:
            raise ValueError(f"{self.value.out_features} value channels do not split into "
                             f"{self.num_heads} heads")
        q, k, v = (self._heads(t) for t in self._project(q_in, k_in, v_in))
        ctx = F.scaled_dot_product_attention(q, k, v, None, 0.0, is_causal=False, scale=None)
        ctx = ctx.permute(0, 2, 1, 3).contiguous()
        return self.context(ctx.view(ctx.size()[:-2] + (ctx.size(-2) * ctx.size(-1),)))


class SelfAttentionHeads(_HeadAttention):
    """Stands in for a separate-projection self-attention; the output projection
    stays where it was, outside this module.

    `forward` returns as many outputs as the original did, one or two, with `None`
    in place of the attention weights, and raises `NotImplementedError` when asked
    for attention weights or given a mask or any other non-None argument.
    """

    def __init__(self, query, key, value, num_heads: int, n_outputs: int):
        super().__init__(query, key, value, num_heads)
        self.n_outputs = int(n_outputs)

    def forward(self, hidden_states: torch.Tensor, output_attentions: bool = False,
                *args, **kwargs):
        if output_attentions or any(a is not None for a in args) or \
                any(v is not None for v in kwargs.values()):
            raise NotImplementedError("attention weights, masks and extra arguments are "
                                      "not supported by the converted attention")
        ctx = self.attend(hidden_states, hidden_states, hidden_states)
        return (ctx, None)[:self.n_outputs]

    @classmethod
    def recognises(cls, m: nn.Module) -> bool:
        return (not isinstance(m, _HeadAttention)
                and all(isinstance(getattr(m, a, None), nn.Linear)
                        for a in ("query", "key", "value"))
                and isinstance(getattr(m, "num_attention_heads", None), int))

    @classmethod
    def from_module(cls, m: nn.Module) -> "SelfAttentionHeads":
        """Reuse `m`'s projections; one zero-input forward counts `m`'s outputs."""
        probe = torch.zeros(1, 1, m.query.in_features,
                            dtype=m.query.weight.dtype, device=m.query.weight.device)
        with torch.no_grad():
            out = m(probe)
        n_outputs = len(out) if isinstance(out, tuple) else 1
        if n_outputs not in (1, 2):
            raise NotImplementedError(f"{type(m).__name__} returns {n_outputs} outputs")
        return cls(m.query, m.key, m.value, m.num_attention_heads, n_outputs)


class MultiheadAttentionHeads(_HeadAttention):
    """Stands in for an `nn.MultiheadAttention`, output projection included.

    `forward` must be called with `need_weights=False` and without masks, and
    returns `(output, None)`.
    """

    def __init__(self, query, key, value, out: nn.Linear, num_heads: int, batch_first: bool):
        super().__init__(query, key, value, num_heads)
        self.out = out
        self.batch_first = bool(batch_first)

    def _project(self, q_in, k_in, v_in):
        # Shared inputs are projected in one matrix product, the grouping
        # `F.multi_head_attention_forward` uses, so the converted module repeats
        # the original's arithmetic. Three separate products would agree with it
        # only to rounding.
        lins = (self.query, self.key, self.value)
        w = lambda ls: torch.cat([m.weight for m in ls])                    # noqa: E731
        b = lambda ls: (torch.cat([m.bias for m in ls])                     # noqa: E731
                        if ls[0].bias is not None else None)
        sizes = [m.out_features for m in lins]
        if k_in is v_in and q_in is k_in:
            return F.linear(q_in, w(lins), b(lins)).split(sizes, dim=-1)
        if k_in is v_in:
            return (self.query(q_in),
                    *F.linear(k_in, w(lins[1:]), b(lins[1:])).split(sizes[1:], dim=-1))
        return self.query(q_in), self.key(k_in), self.value(v_in)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        if key_padding_mask is not None or attn_mask is not None or is_causal:
            raise NotImplementedError("masks are not supported by the converted attention")
        if need_weights:
            raise NotImplementedError("the converted attention returns no weights; call it "
                                      "with need_weights=False")
        if not self.batch_first:
            query, key, value = (t.transpose(0, 1) for t in (query, key, value))
        out = self.out(self.attend(query, key, value))
        return (out if self.batch_first else out.transpose(0, 1)), None

    @classmethod
    def recognises(cls, m: nn.Module) -> bool:
        return isinstance(m, nn.MultiheadAttention)

    @classmethod
    def from_module(cls, m: nn.MultiheadAttention) -> "MultiheadAttentionHeads":
        """Unpack `m`'s input projection into three `nn.Linear`; keep `out_proj`.

        Raises `NotImplementedError` for separate key/value widths,
        `bias_k`/`bias_v` and `add_zero_attn`.
        """
        if not m._qkv_same_embed_dim or m.bias_k is not None or m.add_zero_attn:
            raise NotImplementedError("separate key/value widths, bias_k/bias_v and "
                                      "add_zero_attn are not supported")
        e = m.embed_dim
        w, b = m.in_proj_weight.detach(), m.in_proj_bias
        proj = []
        for i in range(3):
            lin = nn.Linear(e, e, bias=b is not None).to(w.device, w.dtype)
            with torch.no_grad():
                lin.weight.copy_(w[i * e:(i + 1) * e])
                if b is not None:
                    lin.bias.copy_(b.detach()[i * e:(i + 1) * e])
            proj.append(lin)
        return cls(*proj, m.out_proj, m.num_heads, m.batch_first)


CONVERTERS = (SelfAttentionHeads, MultiheadAttentionHeads)


def _tensors(x):
    """Every tensor in a nest of dicts, lists and tuples, depth first."""
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _tensors(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _tensors(v)


@torch.no_grad()
def convert_attention(model: nn.Module, probe: torch.Tensor, *, rtol: float = 1e-2) -> dict:
    """Replace every recognised attention implementation, in place.

    The same arithmetic grouped differently rounds differently, by about 1e-3
    relative under a GPU's TF32 and less on a CPU, while a wrong conversion moves
    the output by its own size. So the largest change of the model's output on
    `probe` must stay under `rtol` times the output's largest magnitude. On
    success the model's training mode is restored.

    Returns:
        ``{'converted': [module paths], 'rel_diff': float}``.

    Raises:
        RuntimeError: if the conversion changes the output structure or moves the
            output by more than `rtol`. The model is then left converted and in
            eval mode, for the caller to discard.
    """
    was_training = model.training
    model.eval()
    before = [t.clone() for t in _tensors(model(probe))]
    done = []
    for name, m in list(model.named_modules()):
        for conv in CONVERTERS:
            if name and conv.recognises(m):
                replace_layer(model, name, conv.from_module(m))
                done.append(name)
                break
    after = list(_tensors(model(probe)))
    if len(after) != len(before) or any(a.shape != b.shape for a, b in zip(after, before)):
        raise RuntimeError("attention conversion changed the model's output structure")
    diff = max((float((a - b).abs().max()) for a, b in zip(after, before) if a.numel()),
               default=0.0)
    scale = max((float(b.abs().max()) for b in before if b.numel()), default=0.0)
    rel = diff / scale if scale > 0 else diff
    if rel > rtol:
        raise RuntimeError(f"attention conversion moved the output by {rel:.2e} of its "
                           f"magnitude (allowed {rtol:.0e}); refusing it")
    model.train(was_training)
    return {"converted": done, "rel_diff": rel}


def value_groups(model: nn.Module) -> dict[str, int]:
    """`{value projection path: head count}` for every converted attention.

    `algo.discovery` reads it so value channels are cut in whole groups, one per head.
    """
    return {f"{n}.value": m.num_heads for n, m in model.named_modules()
            if isinstance(m, _HeadAttention)}
