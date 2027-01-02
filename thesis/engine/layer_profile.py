"""
===============================================================================
File:               layer_profile.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Per-layer parameter and multiply-accumulate cost, and the
                    paired activation deviation, over Conv2d and Linear layers
                    alike, so that a network that is mostly Linear (the
                    transformer detector) is profiled as fully as a
                    convolutional one.

                    Two measurements; neither evaluates anything or reads an
                    annotation:

                      `layer_costs`   one record per weighted layer, in
                                      execution order, with parameters and
                                      multiply-accumulates at a stated input
                                      size. One forward pass.
                      `activation_deviation`
                                      the paired relative deviation
                                      ||A_arm - A_dense||_F / ||A_dense||_F at
                                      every watched layer, both networks seeing
                                      the identical batches in the identical
                                      order.

                    A layer whose output width changed has no paired
                    counterpart. It comes back NaN and is marked, never
                    dropped: a cut producer is where the damage enters, and
                    omitting it would hide exactly that.

                    Execution order is read from the forward pass, not from
                    `named_modules()`: on a branching detector the declaration
                    order is not the order in which layers run.
===============================================================================
"""

from __future__ import annotations

import torch
import torch.nn as nn

# The detector's usual macro-sections, extended by one for the transformer.
# Colours belong to the figure code; the section names belong here.
SECTIONS = ("backbone", "neck", "transformer", "head", "other")


def classify_section(path: str) -> str:
    """Map a dot-path to a macro-section, for all four networks.

    The tests run in order, and the order matters: RF-DETR's projector sits under
    `backbone.0.`, so the projector test must come before the backbone test or the
    whole neck is classed as backbone.
    """
    p = path.lower()
    if "projector" in p:
        return "neck"
    # RF-DETR's prediction heads sit under `transformer.`, so the head test must
    # precede the transformer test.
    if any(k in p for k in ("bbox_embed", "class_embed", "ref_point_head",
                            "enc_out", "query_")):
        return "head"
    if "transformer" in p or p.startswith("encoder.") or p.startswith("decoder."):
        return "transformer"
    top = p.split(".", 1)[0]
    if "backbone" in top or top.startswith("layer") or top in ("conv1", "bn1",
                                                               "stem"):
        return "backbone"
    if "neck" in top:
        return "neck"
    if top in ("head", "heads", "fc", "linear", "classifier"):
        return "head"
    if top.startswith("fc"):
        return "head"
    if top.startswith("conv"):
        return "backbone"
    return "other"


def _primary_tensor(out):
    """The activation a module produced, or None if it produced none.

    Selecting a module is not the same as capturing it: `nn.MultiheadAttention`
    returns ``(attn_output, attn_weights)``, so a plain ``torch.is_tensor(out)``
    guard would silently skip every attention module while still counting it as
    watched.

    A tuple or list yields its first tensor element, which is the output by
    convention for every such module in these networks; a dict-like yields the
    first tensor value in insertion order.
    """
    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if torch.is_tensor(item):
                return item
        return None
    if hasattr(out, "values") and callable(out.values):
        try:
            for item in out.values():
                if torch.is_tensor(item):
                    return item
        except Exception:
            return None
    return None


# The modules that mix channels under learned weights, on every architecture
# handled here. `nn.ConvTranspose2d` is not a subclass of `nn.Conv2d`, so it is
# named explicitly; leaving it out would drop YOLO-NAS-Pose-N's upsampling
# deconvolutions.
_OPERATORS = (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.MultiheadAttention)


def _weighted(model: nn.Module, scope: str = "operators"):
    """The ``(name, module)`` pairs to watch under `scope`.

    ``operators`` (the default) is the layers that carry the computation:
    convolutions, transposed convolutions, linear maps and attention blocks. It is
    the scope a propagation figure wants, because each such module is one place
    where the representation is transformed.

    ``conv_linear`` is Conv2d and Linear only. It misses a great deal on a
    transformer: `nn.MultiheadAttention` runs its projections functionally, so its
    ``out_proj`` hook never fires. ``operators`` names MultiheadAttention itself
    and so sees the attention output.

    ``owns_parameters`` watches every module holding parameters of its own. It
    reaches all of the parameter mass, but interleaves each convolution with its
    own normalisation, which measures the same place after a per-channel affine
    rescaling. Use it to account for parameters, not to draw a profile.

    Raises:
        ValueError: `scope` is none of the three.
    """
    if scope == "operators":
        return [(n, m) for n, m in model.named_modules()
                if isinstance(m, _OPERATORS)]
    if scope == "conv_linear":
        return [(n, m) for n, m in model.named_modules()
                if isinstance(m, (nn.Conv2d, nn.Linear))]
    if scope == "owns_parameters":
        return [(n, m) for n, m in model.named_modules()
                if any(True for _ in m.parameters(recurse=False))]
    raise ValueError(f"unknown scope {scope!r}")


def _forward(model: nn.Module, x, forward_fn=None):
    """Push `x` through `model` under `inference_mode`, via `forward_fn` if given."""
    with torch.inference_mode():
        if forward_fn is not None:
            forward_fn(model, x)
        else:
            model(x)


def layer_costs(model: nn.Module, example, *, forward_fn=None) -> list[dict]:
    """One record per Conv2d and Linear layer, in execution order, with its cost.

    A module reached more than once is recorded at its first call only. A
    Linear's MACs multiply its weight count by every output axis except the
    feature axis, the batch axis included, so give `example` one sample. Puts
    `model` in eval mode.

    Args:
        model:      the network, in eval mode.
        example:    one input the network accepts, already on its device.
        forward_fn: how to push `example` through, when the adapter needs one.

    Returns:
        ``[{index, layer, kind, section, c_in, c_out, params, macs,
            h_out, w_out}]``.  A layer never reached by the forward pass is
        absent: it costs nothing that is run.
    """
    model.eval()
    seen: dict[str, dict] = {}
    hooks = []

    def _mk(name, mod):
        def hook(_m, inp, out):
            if name in seen:
                return                       # a shared module, counted once
            if isinstance(mod, nn.Conv2d):
                kh, kw = mod.kernel_size
                g = max(mod.groups, 1)
                w = (mod.out_channels * mod.in_channels * kh * kw) // g
                h_o, w_o = int(out.shape[-2]), int(out.shape[-1])
                macs = w * h_o * w_o
                c_in, c_out = mod.in_channels, mod.out_channels
            else:
                w = mod.out_features * mod.in_features
                # A Linear applied over tokens costs once per token.
                n_tok = 1
                for s in out.shape[:-1]:
                    n_tok *= int(s)
                macs = w * n_tok
                h_o, w_o, c_in, c_out = None, None, mod.in_features, mod.out_features
            seen[name] = {
                "index": len(seen), "layer": name,
                "kind": "conv" if isinstance(mod, nn.Conv2d) else "linear",
                "section": classify_section(name),
                "c_in": int(c_in), "c_out": int(c_out),
                "params": int(w + (mod.bias.numel() if mod.bias is not None else 0)),
                "macs": int(macs), "h_out": h_o, "w_out": w_o,
            }
        return hook

    # The scope is pinned rather than taken from `_weighted`'s default: the
    # architecture profiles and the sensitivity map's x-axis are drawn on
    # Conv2d and Linear rows, and widening it would change them without anything
    # failing. Whole-model accounting is derived separately.
    for n, m in _weighted(model, "conv_linear"):
        hooks.append(m.register_forward_hook(_mk(n, m)))
    try:
        _forward(model, example, forward_fn)
    finally:
        for h in hooks:
            h.remove()
    return list(seen.values())


def activation_deviation(dense: nn.Module, arm: nn.Module, batches, *,
                         forward_fn=None, scope: str = "conv_linear",
                         stop_at: str | None = None) -> list[dict]:
    """Paired relative deviation at every weighted layer, in execution order.

    Both networks see the identical tensor in the identical order, so the
    comparison is element-wise and no data-ordering effect can enter it.

    A layer whose output shape changed (a cut producer, or a consumer whose token
    count moved) has no paired counterpart and returns NaN with ``paired``
    False. Those are the cut points, to be marked on a figure rather than dropped.

    Use held-out images: the calibration set would flatter the repaired network,
    which was fitted on it.

    A module can run more than once per forward (RF-DETR's
    `enc_out_class_embed.0` is called on two different tensors). The k-th call in
    one network is paired with the k-th call in the other, the row pools every
    call, and a module whose call count differs between the two raises.

    A deviation is defined only where the two networks' activations refer to the
    same objects. A selection inside the forward that depends on the data (the
    top-k query selection of a two-stage detector) breaks that: after it, the
    compressed network's tensors index different proposals. ``stop_at`` names the
    first module whose input depends on such a selection; every call from its first
    call on is left out, and a module called on both sides keeps only its earlier
    calls. The profile of a network without such a selection covers every layer.

    The deviation is relative to the dense output, so it has no upper bound:
    above 1 the error carries more energy than the output itself, which happens
    where the output is small, such as a box-regression head after several cuts.

    Returns:
        ``[{index, layer, kind, section, deviation, paired}]``, in the dense
        network's execution order.

    Raises:
        RuntimeError: `stop_at` is never called, or a module's call count differs
            between the two networks.
    """
    dense.eval()
    arm.eval()
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    unpaired: set[str] = set()
    order: list[tuple[str, str]] = []

    for batch in batches:
        ref: dict[str, list[torch.Tensor]] = {}
        seq: list[tuple[str, str]] = []
        stopped = [False]

        def _cap(name, mod):
            def hook(_m, _i, out):
                tensor = _primary_tensor(out)
                if name == stop_at:
                    stopped[0] = True
                if tensor is None or stopped[0]:
                    return
                if name not in ref:
                    ref[name] = []
                    seq.append((name, "conv" if isinstance(mod, nn.Conv2d)
                                else "linear" if isinstance(mod, nn.Linear)
                                else type(mod).__name__))
                ref[name].append(tensor.detach().float().to("cpu"))
            return hook

        hs = [m.register_forward_hook(_cap(n, m)) for n, m in _weighted(dense, scope)]
        try:
            _forward(dense, batch, forward_fn)
        finally:
            for h in hs:
                h.remove()
        if stop_at is not None and not stopped[0]:
            raise RuntimeError(f"stop_at={stop_at!r} is never called in the forward pass")
        order = seq
        calls: dict[str, int] = {}

        def _cmp(name):
            def hook(_m, _i, out):
                tensor = _primary_tensor(out)
                if tensor is None or name not in ref:
                    return
                k = calls.get(name, 0)
                calls[name] = k + 1
                if k >= len(ref[name]):
                    return
                a, b = tensor.detach().float().to("cpu"), ref[name][k]
                if a.shape != b.shape:
                    unpaired.add(name)
                    return
                num[name] = num.get(name, 0.0) + float(((a - b) ** 2).sum())
                den[name] = den.get(name, 0.0) + float((b ** 2).sum())
            return hook

        hs = [m.register_forward_hook(_cmp(n)) for n, m in _weighted(arm, scope)]
        try:
            _forward(arm, batch, forward_fn)
        finally:
            for h in hs:
                h.remove()
        # Past the stop a module may be called more often than it was recorded;
        # only the recorded calls are compared. Without a stop the counts must match.
        differ = {n: (len(v), calls.get(n, 0)) for n, v in ref.items()
                  if calls.get(n, 0) != 0 and (calls[n] < len(v)
                                               or (stop_at is None and calls[n] != len(v)))}
        if differ:
            raise RuntimeError(f"call counts differ between the two networks "
                               f"(dense, compressed): {differ}")

    out = []
    for i, (name, kind) in enumerate(order):
        paired = name not in unpaired and den.get(name, 0.0) > 0
        out.append({"index": i, "layer": name, "kind": kind,
                    "section": classify_section(name),
                    "deviation": (num[name] / den[name]) ** 0.5 if paired
                    else float("nan"),
                    "paired": bool(paired)})
    return out
