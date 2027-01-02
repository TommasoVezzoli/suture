"""
===============================================================================
File:               module_costs.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Parameters and MACs of a whole network, broken down by
                    module with nothing unassigned.

                    Hooks on Conv2d and Linear only record a layer whose own
                    `__call__` runs. Attention networks defeat that twice:
                    `nn.MultiheadAttention` applies its projections as plain
                    functions (so ``out_proj`` never fires), and the attention
                    products have no module at all. This file avoids hooks:

                    * a parameter is credited to the module that owns it, which
                      reaches every parameter, norms and raw `nn.Parameter`
                      attributes included;
                    * MACs come from the scopes of torch's `FlopCounterMode`,
                      which counts at operator level. Scopes are cumulative, so
                      a scope's own share is its figure minus that of its
                      tracked children. (`flops.aten_macs` reads only the
                      ``Global`` scope.)

                    A scope's parent is the longest other tracked scope that is
                    a dotted prefix of it. Splitting the dotted path instead
                    would break when the root scope carries a class name, and
                    would count a scope twice when its direct parent is not
                    tracked. A module entered twice under nested scopes can
                    push a bucket below zero; such buckets are reported as they
                    are.

                    `verify()` checks the result against `flops.aten_macs`.
===============================================================================
"""
import torch
from torch import nn
from torch.nn import attention
from torch.utils import flop_counter

__all__ = ['module_costs', 'verify']

_NOTE = (
    "params cover 100 % by ownership. MACs are an exact partition of the "
    "ATen-level total, which includes attention products; a negative bucket "
    "means a module was entered twice under nested scopes and is reported, "
    "never clipped."
)


def _param_owners(model: nn.Module) -> dict:
    """Parameter elements per owning module name ("" is the root)."""
    owned: dict[str, int] = {}
    for full_name, tensor in model.named_parameters():
        module_name, _, _ = full_name.rpartition(".")
        owned[module_name] = owned.get(module_name, 0) + int(tensor.numel())
    return owned


def _nearest_tracked_parent(scope: str, scopes) -> str | None:
    """Longest scope in `scopes`, other than `scope`, that prefixes it at a dot."""
    found = None
    for candidate in scopes:
        if candidate == scope or not scope.startswith(candidate + "."):
            continue
        if found is None or len(candidate) > len(found):
            found = candidate
    return found


def _partition(counts: dict) -> tuple:
    """Split cumulative scope counts into own MACs per scope.

    `counts` is what `FlopCounterMode.get_flop_counts()` returns (scope ->
    operator -> FLOPs, each scope including its children). Returns the own MACs
    per scope, the ``Global`` MACs, and the MACs that fall outside every root
    scope.
    """
    cumulative = {scope: sum(per_op.values()) // 2 for scope, per_op in counts.items()}
    global_macs = cumulative.pop("Global", 0)

    parents = {scope: _nearest_tracked_parent(scope, cumulative) for scope in cumulative}
    own = dict(cumulative)
    for scope, parent in parents.items():
        if parent is not None:
            own[parent] -= cumulative[scope]
    in_roots = sum(cumulative[scope] for scope, parent in parents.items() if parent is None)
    return own, global_macs, global_macs - in_roots


def module_costs(model: nn.Module, input_size, device=None):
    """Parameters and MACs per module, accounting for the whole network.

    Args:
        model:      the network; it is put in `eval()`, so running statistics
                    stay as they are.
        input_size: shape of a single sample, such as ``(1, 3, 640, 640)``.
        device:     the model's own device if omitted.

    Returns a dict with the ``params`` and ``macs`` maps, ``params_total``,
    ``macs_total`` and a ``coverage`` entry reporting the residual and any
    negative bucket.

    Gradients stay enabled during the probe because the counter's module
    tracking needs a ``grad_fn``; `inference_mode` would leave it empty. The
    dummy input itself does not require grad, since an in-place write into a
    padded tensor would reject it.
    """
    where = device or next(model.parameters()).device
    restore_train = model.training
    model.eval()
    flop_mode = flop_counter.FlopCounterMode(depth=None, display=False)  # tracks modules
    try:
        with flop_mode, attention.sdpa_kernel(attention.SDPBackend.MATH):
            model(torch.zeros(input_size, device=where))
    finally:
        if restore_train:
            model.train(True)

    macs, macs_total, outside = _partition(flop_mode.get_flop_counts())
    owners = _param_owners(model)
    n_params = int(sum(t.numel() for t in model.parameters()))
    attributed = sum(owners.values())
    below_zero = {scope: v for scope, v in macs.items() if v < 0}
    if macs_total:
        negative_share = round(100.0 * sum(abs(v) for v in below_zero.values()) / macs_total, 4)
    else:
        negative_share = 0.0

    return dict(
        params=owners, macs=macs, params_total=n_params, macs_total=macs_total,
        coverage={
            "params_attributed": int(attributed),
            "params_coverage_pct": round(100.0 * attributed / n_params, 4),
            "macs_partition_sum": int(sum(macs.values()) + outside),
            "macs_residual_outside_roots": int(outside),
            "negative_buckets": {scope: int(v) for scope, v in below_zero.items()},
            "negative_share_pct": negative_share,
            "note": _NOTE,
        },
    )


def verify(model: nn.Module, input_size, device=None):
    """Return `module_costs` only if it agrees with `flops.aten_macs`.

    Raises `AssertionError` if the totals differ, if the buckets do not add up
    to the total, or if any parameter is unattributed.
    """
    from thesis.engine.flops import aten_macs

    costs = module_costs(model, input_size, device)
    total, cov = costs["macs_total"], costs["coverage"]
    reference = aten_macs(model, input_size, device=device)["total"]
    checks = (
        (total == reference, f"module_costs gives {total} MACs, aten_macs {reference}"),
        (cov["macs_partition_sum"] == total,
         f"buckets add to {cov['macs_partition_sum']}, not {total}: the scope tree is wrong"),
        (cov["params_coverage_pct"] == 100.0,
         f"only {cov['params_coverage_pct']} % of parameters attributed, expected 100"),
    )
    for passed, message in checks:
        if not passed:
            raise AssertionError(message)
    return costs
