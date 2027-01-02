"""
===============================================================================
File:               flops.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Counting parameters and multiply-accumulates (MACs), and
                    pricing a pruning plan from layer shapes alone. Depends on
                    torch only.

                    The reference count is `aten_macs`, which asks torch's
                    operator-level FLOP counter and therefore includes matrix
                    products and attention that belong to no layer. The
                    hook-based counters are narrower by design: `conv2d_macs`
                    covers Conv2d, `model_macs` adds ConvTranspose2d and
                    `linear_macs` covers Linear. `realized_plan_cost` gives the
                    size of a pruned network without building it, and
                    `count_params` is the parameter count used everywhere.
===============================================================================
"""

from __future__ import annotations

import contextlib
import math

import torch
from torch import nn
from torch.nn import attention
from torch.utils import flop_counter


@contextlib.contextmanager
def _probe_eval(model: nn.Module):
    """Hold every module of `model` in eval mode for a shape probe.

    The probe is a genuine forward pass, and a BatchNorm in train mode would fold
    the dummy batch into its running statistics even under `inference_mode`.
    On exit each module gets back its own flag, since a network can mix modes.
    """
    saved = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield model
    finally:
        for module, flag in saved:
            module.training = flag


def _hooked_probe(model, input_size, device, hooks_for) -> None:
    """Attach `hooks_for(name, module)` (a hook or None) to every module, run
    one zero-input forward under eval and `inference_mode`, then detach."""
    dev = device or next(model.parameters()).device
    handles = []
    for name, module in model.named_modules():
        hook = hooks_for(name, module)
        if hook is not None:
            handles.append(module.register_forward_hook(hook))
    try:
        with _probe_eval(model), torch.inference_mode():
            model(torch.zeros(input_size, device=dev))
    finally:
        for handle in handles:
            handle.remove()


def _kernel_weights(layer, divide_groups: bool) -> int:
    """Weights one output position touches: out * in * kh * kw, optionally
    divided by the group count (the product is taken first, then divided)."""
    kh, kw = layer.kernel_size
    n = layer.out_channels * layer.in_channels * kh * kw
    if divide_groups:
        n //= max(layer.groups, 1)
    return n


def _leading_positions(out) -> int:
    """Product of every axis of `out` except the last (feature) axis."""
    return math.prod(int(d) for d in out.shape[:-1])


def count_params(model: nn.Module) -> int:
    """Number of parameter elements in `model`; buffers are excluded."""
    return sum(p.numel() for p in model.parameters())


def conv2d_macs(model: nn.Module, input_size: tuple[int, ...],
                   device: str | torch.device | None = None, *,
                   divide_groups: bool = True, mul_batch: bool = False) -> int:
    """Total Conv2d MACs of one forward pass at `input_size`.

    Every call of every Conv2d contributes

        out_ch * in_ch * kh * kw  [// groups]  * H_out * W_out  [* batch]

    with the output grid read from the traced tensor. The probe is a zero input,
    run in eval mode under `inference_mode`.

    Args:
        model:         a module containing Conv2d layers.
        input_size:    shape of the dummy input, (N, C, H, W).
        device:        where to run; the model's own device if omitted.
        divide_groups: divide by `groups`, which prices grouped and depthwise
                       convolutions correctly.
        mul_batch:     multiply by the batch size; False gives a per-sample cost.

    Returns:
        The MAC total, as an int.
    """
    tally: list[int] = []

    def hooks_for(_name, module):
        if not isinstance(module, nn.Conv2d):
            return None
        weights = _kernel_weights(module, divide_groups)

        def record(_module, _inputs, out):
            batch = int(out.shape[0]) if mul_batch else 1
            tally.append(batch * weights * int(out.shape[-2]) * int(out.shape[-1]))
        return record

    _hooked_probe(model, input_size, device, hooks_for)
    return sum(tally)


def model_macs(model: nn.Module, input_size: tuple[int, ...],
               device: str | torch.device | None = None, *,
               divide_groups: bool = True, mul_batch: bool = False) -> int:
    """MACs of every ``Conv2d`` and ``ConvTranspose2d`` over one forward pass.

    The per-layer cost is the one of `conv2d_macs`, multiplied by the number of
    places the kernel is applied. For a ``Conv2d`` that is the output grid. A
    ``ConvTranspose2d`` scatters one kernel per input pixel, so it is priced on
    its input grid; using the output grid would make a stride-2 upsampler four
    times too expensive.

    Linear layers and attention are left out; see `aten_macs` for a full count.
    The arguments are those of `conv2d_macs`. Returns an int.
    """
    tally: list[int] = []

    def hooks_for(_name, module):
        if isinstance(module, nn.Conv2d):
            on_input = False
        elif isinstance(module, nn.ConvTranspose2d):
            on_input = True
        else:
            return None
        weights = _kernel_weights(module, divide_groups)

        def record(_module, inputs, out):
            batch = int(out.shape[0]) if mul_batch else 1
            grid = inputs[0] if on_input else out
            tally.append(batch * weights * (int(grid.shape[-2]) * int(grid.shape[-1])))
        return record

    _hooked_probe(model, input_size, device, hooks_for)
    return sum(tally)


def linear_macs(model: nn.Module, input_size: tuple[int, ...],
                device: str | torch.device | None = None, *,
                mul_batch: bool = False) -> int:
    """Total ``nn.Linear`` MACs of one forward pass at `input_size`.

    Kept apart from the convolution counters so that their figures stay as they
    are. It matters for transformers, where most weights and most prunable
    layers are Linear and a convolution-only count would show no saving.

    Each call costs ``out_features * in_features`` times the number of positions
    the layer was applied at, i.e. the product of all output axes but the last,
    read from the traced output (token counts depend on the input resolution).
    Without `mul_batch`, the probe's batch size is divided out of the final sum.
    It is not taken from axis 0 of each output, because windowed attention
    feeds its Linear layers ``[B * n_windows, T, C]`` tensors and that would
    divide by the number of windows as well.

    The arguments are those of `conv2d_macs`. Returns an int.
    """
    tally: list[int] = []

    def hooks_for(_name, module):
        if not isinstance(module, nn.Linear):
            return None
        weights = int(module.out_features) * int(module.in_features)

        def record(_module, _inputs, out):
            if torch.is_tensor(out) and out.ndim >= 1:
                tally.append(weights * _leading_positions(out))
        return record

    _hooked_probe(model, input_size, device, hooks_for)
    macs = sum(tally)
    if mul_batch:
        return macs
    # Per-sample figure: divide by the probe's batch size once, here, because
    # a hook cannot tell a batch axis from a window axis.
    n = int(input_size[0]) if len(input_size) > 1 else 1
    return macs // max(n, 1)


def aten_macs(model: nn.Module, input_size: tuple[int, ...],
              device: str | torch.device | None = None) -> dict[str, int]:
    """Whole-network MACs as counted by torch at the ATen operator level.

    This is the reference count; `module_costs` is checked against it.
    `torch.utils.flop_counter.FlopCounterMode` knows the cost of convolutions,
    all matrix-product variants and scaled-dot-product attention, so it also
    counts work no layer hook sees, such as the attention products and the
    `in_proj_weight` projection of `nn.MultiheadAttention`. It reports FLOPs,
    which are halved here to MACs.

    An operator without a formula silently counts as zero, which dictates how
    the probe is run:

      * Attention is forced onto the math backend. Otherwise CPU attention may
        use a fused kernel with no formula and count zero on one device but not
        another. The math backend lowers to `aten.bmm`, which is counted; the
        unit tests compare the attention figure with a hand calculation.
      * Gradients stay enabled (the counter's module tracking relies on
        `grad_fn`), so eval mode, not `inference_mode`, keeps the running
        statistics fixed.
      * The dummy input does not require grad: an in-place write into a padded
        tensor would refuse it.

    Returns a dict holding `total` plus one MAC entry per ATen operator, at
    `input_size` (callers pass a single sample).
    """
    where = device or next(model.parameters()).device
    flop_mode = flop_counter.FlopCounterMode(display=False, depth=None)
    dummy = torch.zeros(input_size, device=where)
    with _probe_eval(model), flop_mode, attention.sdpa_kernel(attention.SDPBackend.MATH):
        model(dummy)

    by_op: dict[str, int] = {}
    global_scope = flop_mode.get_flop_counts().get("Global", {})
    for op, flops in global_scope.items():
        key = str(op)
        by_op[key] = by_op.get(key, 0) + int(flops) // 2
    by_op["total"] = sum(v for k, v in by_op.items() if k != "total")
    return by_op


def _get(model: nn.Module, path: str) -> nn.Module:
    """The submodule at dotted `path`, found by repeated `getattr`."""
    node = model
    for part in path.split('.'):
        node = getattr(node, part)
    return node


def _application_counts(model, input_size, device) -> dict[str, int]:
    """Per layer name, how many positions its kernel is applied at, summed over
    every call in one forward pass.

    Conv2d: H_out * W_out. Linear: the product of all output axes but the last,
    divided by the probe's batch size on each call. Axis 0 is not assumed to be
    the batch (sequence-first and windowed layouts differ). Summing over calls
    prices a layer that runs several times per forward, such as a head reused by
    every decoder layer, at the work it actually does.
    """
    batch = max(int(input_size[0]), 1) if len(input_size) > 1 else 1
    counts: dict[str, int] = {}

    def hooks_for(name, module):
        if isinstance(module, nn.Conv2d):
            def record(_module, _inputs, out):
                counts[name] = counts.get(name, 0) + int(out.shape[-2]) * int(out.shape[-1])
            return record
        if isinstance(module, nn.Linear):
            def record_linear(_module, _inputs, out):
                if torch.is_tensor(out) and out.ndim >= 1:
                    counts[name] = counts.get(name, 0) + _leading_positions(out) // batch
            return record_linear
        return None

    _hooked_probe(model, input_size, device, hooks_for)
    return counts


def _kept_filters(item: dict, producer: nn.Module) -> int:
    """Filters the plan item keeps on `producer`, by the same rule the surgery
    and the sequential repair use, so pricing and building cannot diverge."""
    from suture.algo.scoring import resolve_keep_count
    from suture.engine._wiring import producer_out_width
    return resolve_keep_count(
        producer_out_width(producer),
        keep=item.get('keep'),
        keep_count=item.get('keep_count'),
        ratio=float(item.get('ratio', 0.0)),
        groups=item.get('groups', 1),
    )


def _input_sliceable(model: nn.Module, name: str) -> bool:
    """Whether surgery can drop input channels of `name`: any Linear, or a
    Conv2d with groups == 1. A missing module is not sliceable."""
    try:
        layer = _get(model, name)
    except AttributeError:
        return False
    if isinstance(layer, nn.Linear):
        return True
    return isinstance(layer, nn.Conv2d) and layer.groups == 1


def _norm_params_removed(norm: nn.Module, kept: int) -> int:
    """Parameters lost when a per-channel normalisation is cut to `kept`
    channels.

    The surgery slices BatchNorm2d and other per-channel affine norms alike, so
    the cost is read from the module's own parameters rather than its class:
    two per channel for an affine BatchNorm or LayerNorm, one for RMSNorm, none
    for a BatchNorm with ``affine=False``.
    """
    owned = sum(t.numel() for t in norm.parameters(recurse=False))
    channels = getattr(norm, 'num_features', None)
    if channels is None:
        weight = getattr(norm, 'weight', None)
        channels = int(weight.shape[0]) if (weight is not None and weight.dim() == 1) else 0
    if not (channels and owned and owned % channels == 0):
        return 0
    return (owned // channels) * (channels - kept)


def realized_plan_cost(model: nn.Module, plan,
                       input_size: tuple[int, ...] = (1, 3, 640, 640),
                       device: str | torch.device | None = None, *,
                       divide_groups: bool = True,
                       add_compensation_bias: bool = True) -> dict:
    """Parameters and MACs a whole plan removes, in closed form, without
    performing the surgery.

    Each plan item narrows a producer and, through ``next_layer_names``, the
    matching inputs of its consumers. Adding up single-layer costs counts twice
    the ``dC_A * dC_B * k_B^2`` block shared by a pruned producer that feeds
    another pruned producer. Here every affected layer's final shape is computed
    once, which makes the parameter count agree with the built network.

    Only Linear and groups == 1 Conv2d consumers can lose inputs; others are
    skipped, as the surgery would not admit their producer. Bias entries follow
    the kept filters. With ``add_compensation_bias`` a consumer without a bias
    is charged one of its final output width, since the repair always fits an
    intercept.

    Args:
        model:          the dense model the plan was made for.
        plan:           items with ``conv_name``, ``next_layer_names`` (names, or
                        ``{'name', ...}`` dicts that may hold a ``patch`` for a
                        conv -> flatten -> Linear edge), optionally
                        ``post_bn_name`` and ``coupled``, and the kept count as ``keep_count``,
                        a ``keep`` list or a ``ratio``.
        input_size:     dummy-input shape for the forward that reads positions.
        divide_groups:  group-aware Conv2d MACs in the dense ``macs0``.
        add_compensation_bias: charge the biases the repair adds.

    Returns:
        A dict with ``params0``, ``params_final``, ``params_removed`` and
        ``param_red_pct``; Conv2d MACs as ``macs0``, ``macs_final``,
        ``macs_removed`` and ``mac_red_pct``; Linear MACs as ``macs_linear0``,
        ``macs_linear_final`` and ``macs_linear_removed``; and their sums as
        ``macs_total0``, ``macs_total_final``, ``macs_total_removed`` and
        ``mac_total_red_pct``. ConvTranspose2d is not counted; a plan never
        changes it.
    """
    dev = device or next(model.parameters()).device
    positions = _application_counts(model, input_size, dev)

    from suture.engine._wiring import consumer_geometry, producer_out_width

    out_width: dict[str, int] = {}     # producer -> filters kept
    lost_inputs: dict[str, int] = {}   # consumer -> input features removed
    norms: list[tuple[str, int]] = []  # normalisation, channels kept
    repaired: set[str] = set()         # sliceable consumers, for the added bias
    for item in plan:
        producer_name = item['conv_name']
        producer = _get(model, producer_name)
        kept = _kept_filters(item, producer)
        out_width[producer_name] = kept
        norms.append((item.get('post_bn_name'), kept))
        for entry in item.get('coupled', ()):
            # A coupled entry is a layer with its norm, or a norm on a sum.
            layer = _get(model, entry['name'])
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                out_width[entry['name']] = kept
                norms.append((entry.get('norm'), kept))
            else:
                norms.append((entry['name'], kept))
        removed = producer_out_width(producer) - kept
        for spec in (item.get('next_layer_names') or []):
            consumer = spec if isinstance(spec, str) else spec['name']
            if not _input_sliceable(model, consumer):
                continue
            repaired.add(consumer)
            # Across a folded conv -> flatten -> Linear edge each producer
            # channel feeds kh * kw input features (64 for patch (8, 8)).
            per_channel = 1
            if isinstance(spec, dict) and spec.get('patch'):
                per_channel = int(spec['patch'][0]) * int(spec['patch'][1])
            lost_inputs[consumer] = lost_inputs.get(consumer, 0) + removed * per_channel

    params_removed = 0
    conv_macs_removed = 0
    linear_macs_removed = 0
    for name in set(out_width) | set(lost_inputs):
        layer = _get(model, name)
        geom = consumer_geometry(layer)          # kh = kw = 1 for a Linear
        groups = max(getattr(layer, 'groups', 1), 1)
        kh, kw, c_out, c_in = geom['kh'], geom['kw'], geom['c_out'], geom['c_in']
        new_out = out_width.get(name, c_out)
        new_in = c_in - lost_inputs.get(name, 0)
        delta = (c_out * (c_in // groups) * kh * kw
                 - new_out * (new_in // groups) * kh * kw)
        params_removed += delta
        if layer.bias is not None:
            params_removed += (c_out - new_out)
        if geom['kind'] == 'linear':
            linear_macs_removed += delta * positions.get(name, 0)
        else:
            conv_macs_removed += delta * positions.get(name, 0)

    for norm_name, kept in norms:
        if not norm_name:
            continue
        try:
            norm = _get(model, norm_name)
        except AttributeError:
            continue
        params_removed += _norm_params_removed(norm, kept)

    if add_compensation_bias:
        for name in repaired:
            layer = _get(model, name)
            if layer.bias is None:
                params_removed -= out_width.get(name, consumer_geometry(layer)['c_out'])

    params0 = count_params(model)
    macs0 = conv2d_macs(model, input_size, dev,
                        divide_groups=divide_groups, mul_batch=False)
    # The Conv2d columns keep their meaning; on a transformer read the
    # `mac_total_*` columns, which add the Linear layers.
    lin0 = linear_macs(model, input_size, dev, mul_batch=False)
    total0 = macs0 + lin0
    total_removed = conv_macs_removed + linear_macs_removed
    return {
        'params0':             int(params0),
        'params_final':        int(params0 - params_removed),
        'params_removed':      int(params_removed),
        'param_red_pct':       100.0 * params_removed / params0,
        'macs0':               int(macs0),
        'macs_final':          int(macs0 - conv_macs_removed),
        'macs_removed':        int(conv_macs_removed),
        'mac_red_pct':         100.0 * conv_macs_removed / macs0 if macs0 else 0.0,
        'macs_linear0':        int(lin0),
        'macs_linear_final':   int(lin0 - linear_macs_removed),
        'macs_linear_removed': int(linear_macs_removed),
        'macs_total0':         int(total0),
        'macs_total_final':    int(total0 - total_removed),
        'macs_total_removed':  int(total_removed),
        'mac_total_red_pct':   100.0 * total_removed / total0 if total0 else 0.0,
    }
