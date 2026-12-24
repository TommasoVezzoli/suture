"""
===============================================================================
File:               bn_stats.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Read-only access to the running statistics of normalisation
                    layers, with the guard that makes reading them safe.

                    `running_mean`, `running_var` and `num_batches_tracked` are
                    mutable buffers. One forward pass in train mode overwrites
                    them with a momentum update on whatever input it received,
                    and `torch.inference_mode()` does not prevent that; only
                    eval mode does. A freshly constructed `nn.BatchNorm2d`
                    defaults to train mode, so a pruned model can silently
                    re-estimate its statistics on a probe input. Moments read
                    from drifted buffers look normal and are wrong, so every
                    read here goes through a guard, and callers that run
                    forward passes between loading and reading bracket them
                    with `snapshot_bn_state` / `assert_bn_state_unchanged`.

                    Two reads are provided: the per-channel scale
                    α = γ/√(v+ε) a following normalisation layer applies, used
                    by the σ-weighted reconstruction residual
                    (docs/METHOD.md §8), and the stored running moments,
                    used by the decomposition's running-variance diagnostic and
                    by `varcorr_sigma='bn'`. The latter are moments of the
                    normalisation layer's input, not of the consumer's input
                    (docs/METHOD.md §5.1).
===============================================================================
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


def is_running_stats_norm(module: nn.Module) -> bool:
    """True for a normalisation layer that stores per-channel running moments.

    `BatchNorm{1,2,3}d` and torchvision's `FrozenBatchNorm2d` qualify; `GroupNorm`
    and `LayerNorm` do not, since they normalise per sample and store nothing.
    Detected by the buffer, not the class name, so a wrapper subclass counts.
    """
    return getattr(module, "running_mean", None) is not None


def _named_norms(model: nn.Module) -> Iterable[tuple[str, nn.Module]]:
    """Every running-statistics norm layer in `model`, with its name."""
    for name, module in model.named_modules():
        if is_running_stats_norm(module):
            yield name, module


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------
def assert_readable(bn: nn.Module, *, name: str = "<bn>",
                    expect_num_batches_tracked: int | None = None) -> None:
    """Refuse to read `bn`'s statistics unless they are the trained ones.

    Two checks. The layer must be in eval mode: in train mode the next forward
    rewrites the buffers, and a model in train mode has probably already run one.
    And, when `expect_num_batches_tracked` is given, the momentum-update counter
    must still equal the value recorded at load time, which is the cheapest
    positive evidence that no train-mode forward has run since. Omit it only when
    there is nothing to compare against.

    Raises:
        TypeError: `bn` stores no running statistics (GroupNorm, LayerNorm).
        RuntimeError: `bn` is in train mode, or its counter has moved. This is an
            error rather than a warning because a wrong statistic produces a
            wrong result that no downstream number reveals.
    """
    if not is_running_stats_norm(bn):
        raise TypeError(
            f"{name!r} ({type(bn).__name__}) stores no running statistics; there "
            "is nothing to read. GroupNorm / LayerNorm normalise per sample."
        )
    if bn.training:
        raise RuntimeError(
            f"{name!r} is in TRAIN mode. Its running statistics are about to be "
            "overwritten by the next forward pass (and may already have been). "
            "Call model.eval() before reading them — inference_mode() does not "
            "switch the flag."
        )
    if expect_num_batches_tracked is not None:
        seen = getattr(bn, "num_batches_tracked", None)
        seen = None if seen is None else int(seen)
        if seen != int(expect_num_batches_tracked):
            raise RuntimeError(
                f"{name!r} has num_batches_tracked={seen}, the checkpoint had "
                f"{int(expect_num_batches_tracked)}. The buffers have drifted — a "
                "train-mode forward pass ran after the weights were loaded, so "
                "running_mean/running_var no longer describe the trained model."
            )


def assert_all_eval(model: nn.Module) -> None:
    """Raise unless every running-statistics norm layer in `model` is in eval mode.

    Other module types may legitimately mix modes, but not these: one train-mode
    BatchNorm upstream of a calibration capture corrupts the captured activations
    as well as its own buffers.
    """
    offenders = [name for name, mod in _named_norms(model) if mod.training]
    if offenders:
        raise RuntimeError(
            f"{len(offenders)} normalisation layer(s) are in train mode: "
            f"{offenders[:6]}{' …' if len(offenders) > 6 else ''}. Every forward "
            "pass from here rewrites their running statistics. Call model.eval()."
        )


# ---------------------------------------------------------------------------
# Snapshot / verify around a forward-pass-heavy stretch
# ---------------------------------------------------------------------------
def snapshot_bn_state(model: nn.Module) -> dict[str, dict]:
    """Exact copy of every running-statistics buffer in `model`, keyed by name.

    Take one right after loading the checkpoint, before any forward pass, and hand
    it to :func:`assert_bn_state_unchanged` afterwards. This covers a whole stretch
    of forwards rather than one module: if any forward of a calibration pass met a
    train-mode norm layer, both the captured Grams and the buffers are wrong.

    The buffers are small, so the snapshot is an exact clone rather than a hash,
    and a mismatch can name the layer that moved.

    Returns:
        ``{name: {running_mean, running_var, num_batches_tracked, training}}``,
        with the tensors cloned to CPU.
    """
    state: dict[str, dict] = {}
    for name, mod in _named_norms(model):
        nbt = getattr(mod, "num_batches_tracked", None)
        state[name] = {
            "running_mean": mod.running_mean.detach().cpu().clone(),
            "running_var": mod.running_var.detach().cpu().clone(),
            "num_batches_tracked": None if nbt is None else int(nbt),
            "training": bool(mod.training),
        }
    return state


def assert_bn_state_unchanged(model: nn.Module, snapshot: dict[str, dict], *,
                              what: str = "the preceding forward passes") -> None:
    """Raise if any running-statistics buffer moved since `snapshot` was taken.

    A layer whose channel count changed was replaced by surgery, which is
    legitimate: it is printed as resized and skipped, not treated as drift. A
    layer absent from the snapshot was created after it and is skipped too.

    Raises:
        RuntimeError: a buffer or `num_batches_tracked` differs from the snapshot.
    """
    drifted: list[str] = []
    resized: list[str] = []
    for name, mod in _named_norms(model):
        ref = snapshot.get(name)
        if ref is None:
            continue
        if mod.running_mean.shape != ref["running_mean"].shape:
            resized.append(name)
            continue
        nbt = getattr(mod, "num_batches_tracked", None)
        nbt = None if nbt is None else int(nbt)
        if (nbt != ref["num_batches_tracked"]
                or not torch.equal(mod.running_mean.detach().cpu(), ref["running_mean"])
                or not torch.equal(mod.running_var.detach().cpu(), ref["running_var"])):
            drifted.append(name)
    if drifted:
        raise RuntimeError(
            f"{len(drifted)} normalisation layer(s) had their running statistics "
            f"rewritten by {what}: {drifted[:6]}"
            f"{' …' if len(drifted) > 6 else ''}. Something ran in train mode; both "
            "the buffers and any activations captured in that stretch are suspect."
        )
    if resized:
        print(f"  [bn_stats] {len(resized)} norm layer(s) resized by surgery "
              f"(not drift): {resized[:4]}{' …' if len(resized) > 4 else ''}",
              flush=True)


# ---------------------------------------------------------------------------
# The reads themselves
# ---------------------------------------------------------------------------
@torch.no_grad()
def normalisation_scale(bn: nn.Module, *, name: str = "<bn>",
                        expect_num_batches_tracked: int | None = None) -> torch.Tensor:
    """The per-channel gain ``α_i = γ_i/√(v_i+ε)`` a frozen norm layer applies.

    At inference a normalisation layer is the affine map ``α_i z_i + τ_i``, so
    targeting the post-norm output instead of the conv's raw output reweights row
    ``i`` of the reconstruction objective by ``α_i²``. That leaves the minimiser
    unchanged (exactly, at ``λ=0``) but changes the reported residual
    (docs/METHOD.md §8); these are the weights for reporting it.

    Returns:
        A ``float64`` ``[c]`` tensor. The sign is kept, since the objective uses
        ``α²``.
    """
    assert_readable(bn, name=name, expect_num_batches_tracked=expect_num_batches_tracked)
    var = bn.running_var.detach().to(torch.float64)
    eps = float(getattr(bn, "eps", 1e-5))
    gamma = (bn.weight.detach().to(torch.float64)
             if getattr(bn, "weight", None) is not None
             else torch.ones_like(var))
    return gamma / torch.sqrt(var + eps)


@torch.no_grad()
def running_moments(bn: nn.Module, *, name: str = "<bn>",
                    expect_num_batches_tracked: int | None = None
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """The stored marginal moments ``(m, v)``, in ``float64``.

    These are moments of this layer's input, the producer conv's raw output
    before normalisation and activation. They are not ``μ_P``, the mean of the
    post-activation consumer input, which lies one ``φ ∘ BN`` further on
    (docs/METHOD.md §5.1). Recovering ``μ_P`` from them needs a stated
    distributional assumption and an error bound.
    """
    assert_readable(bn, name=name, expect_num_batches_tracked=expect_num_batches_tracked)
    return (bn.running_mean.detach().to(torch.float64),
            bn.running_var.detach().to(torch.float64))
