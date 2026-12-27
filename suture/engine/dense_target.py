"""
===============================================================================
File:               dense_target.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Repair of a network that is already pruned, by any tool.
                    Given the original network, each layer after the first cut is
                    fitted again so that it gives the original layer's output
                    from the inputs it now receives. The layers are taken in the
                    order they run, so each one also makes up for what the
                    earlier ones could not restore.

                    Only the filters that each layer kept must be known, not how
                    the network is wired. `find_kept` reads them from the
                    weights, because pruning copies the filters it keeps.
===============================================================================
"""
from __future__ import annotations

import threading
from typing import Mapping, Sequence

import torch
import torch.nn as nn

from suture.algo.plain import has_own_forward
from suture.engine._wiring import patches_at
from suture.engine.compensation import ConsumerGramAccumulator
from suture.utils.batches import first, run

_FITTED = (nn.Conv2d, nn.Linear)
_WITH_FILTERS = (nn.modules.conv._ConvNd, nn.Linear)


# Which filters each layer kept.

def _filters(layer: nn.Module) -> torch.Tensor:
    """The weight with one row per output channel."""
    weight = layer.weight.detach()
    if isinstance(layer, nn.modules.conv._ConvTransposeNd):
        weight = weight.transpose(0, 1)
    return weight.flatten(1)


def _match_filters(small: nn.Module, large: nn.Module) -> list[int] | None:
    """For each filter of ``small``, the filter of ``large`` it was copied from.

    The inputs that were removed are not known, so filters cannot be compared whole.
    Single values can: nearly every weight of a trained layer is unique in it. A filter
    is matched when all its unique values come from one filter of ``large``. Filters
    that are all zero give the same output, so they are matched in order.
    """
    ours, theirs = _filters(small), _filters(large).to(small.weight.device)
    values, where = theirs.flatten().sort()
    unique = torch.ones_like(values, dtype=torch.bool)
    same = values[1:] == values[:-1]
    unique[1:] &= ~same
    unique[:-1] &= ~same
    at = torch.searchsorted(values, ours.contiguous()).clamp_max(len(values) - 1)
    found = (values[at] == ours) & unique[at]
    source = where[at] // theirs.shape[1]
    lowest = torch.where(found, source, theirs.shape[0]).amin(1)
    highest = torch.where(found, source, -1).amax(1)
    dead = ~ours.any(1)
    spare = iter((~theirs.any(1)).nonzero().flatten().tolist())
    kept = [next(spare, None) if empty else source if sure else None for source, sure, empty in
            zip(lowest.tolist(), (found.any(1) & (lowest == highest)).tolist(), dead.tolist())]
    return kept if None not in kept and len(set(kept)) == len(kept) else None


def find_kept(original: nn.Module, pruned: nn.Module,
              given: Mapping[str, Sequence[int]] | None = None) -> dict[str, list[int]]:
    """``{layer: filters of the original it kept}`` for every layer that lost some.

    ``given`` names the ones already known.

    Raises:
        ValueError: the networks do not have the same layers, ``given`` does not fit
            them, or the filters of a layer are not copies of the original's.
    """
    layers = {n: m for n, m in original.named_modules() if isinstance(m, _WITH_FILTERS)}
    kept, unknown, given = {}, [], dict(given or {})
    for name, small in pruned.named_modules():
        if not isinstance(small, _WITH_FILTERS):
            continue
        large = layers.get(name)
        if large is None:
            raise ValueError(f"the original network has no layer named {name!r}; the two "
                             "must differ only in the filters removed.")
        n, width = _filters(small).shape[0], _filters(large).shape[0]
        if name in given:
            rows = [int(c) for c in given.pop(name)]
            if len(rows) != n or len(set(rows)) != n or min(rows) < 0 or max(rows) >= width:
                raise ValueError(f"kept[{name!r}] must hold {n} different filters of the "
                                 f"{width} in the original layer.")
            kept[name] = rows
        elif n != width:
            kept[name] = _match_filters(small, large)
            if kept[name] is None:
                unknown.append(name)
    if given:
        raise ValueError(f"kept names layers the pruned network does not have: {sorted(given)}")
    if unknown:
        raise ValueError(
            f"cannot tell which filters these layers kept: {unknown[:5]}. Their weights are "
            "not copies of the original ones, as after fine-tuning, or are too coarse to "
            "tell apart, as in half precision. Repair the network before either, or name "
            "the filters: kept={layer: [indices]}.")
    return kept


# The layers' inputs and outputs, at a few positions of each image.

class _Stop(Exception):
    """Ends a forward pass once the layer of interest has run."""


def _positions(layer: nn.Module, out: torch.Tensor) -> int:
    """How many outputs one sample gives: pixels of a map, or tokens."""
    shape = out.shape[2:] if isinstance(layer, nn.Conv2d) else out.shape[1:-1]
    return int(torch.Size(shape).numel())


def _outputs(layer, out, at) -> torch.Tensor:
    """``out`` at positions ``at``, as ``[channels, samples]``."""
    if isinstance(layer, nn.Conv2d):
        return out.flatten(2)[:, :, at].transpose(0, 1).flatten(1)
    return out.reshape(out.shape[0], -1, out.shape[-1])[:, at].flatten(0, 1).T


def _inputs(layer, x, at) -> torch.Tensor:
    """What produces those outputs, as ``[inputs, samples]``."""
    if isinstance(layer, nn.Conv2d):
        return patches_at(layer, x, at).transpose(0, 1).flatten(1)
    return _outputs(layer, x, at)


@torch.no_grad()
def _targets(original, names, kept, images, positions):
    """``{layer: [(positions, output there), ...]}``, one entry per call of the layer.

    One pass over the images serves every layer. The positions are drawn at random with
    a fixed seed.
    """
    draw = torch.Generator().manual_seed(0)
    found = {name: [[] for _ in images] for name in names}
    batch = 0

    def recorder(name):
        def hook(layer, _inputs, out):
            at = torch.randperm(_positions(layer, out), generator=draw)[:positions].to(out.device)
            y = _outputs(layer, out, at)
            found[name][batch].append((at, y[kept[name]] if name in kept else y.clone()))
        return hook

    layers = dict(original.named_modules())
    handles = [layers[name].register_forward_hook(recorder(name)) for name in names]
    try:
        for batch, x in enumerate(images):
            run(original, x)
    finally:
        for handle in handles:
            handle.remove()
    return found


@torch.no_grad()
def _received(net, layer, images, targets):
    """The samples to fit ``layer`` on, one entry per call: what it now receives where its
    targets were read, those targets, and how many of them each image gives.

    Each batch runs up to the last call of the layer.
    """
    for x, calls in zip(images, targets):
        seen = []

        def hook(_layer, args, _out):
            seen.append(_inputs(layer, args[0], calls[len(seen)][0]))
            if len(seen) == len(calls):
                raise _Stop

        handle = layer.register_forward_hook(hook)
        try:
            run(net, x)
        except _Stop:
            pass
        finally:
            handle.remove()
        yield from ((x_at, y, len(at)) for x_at, (at, y) in zip(seen, calls))


class _PausedPass(threading.Thread):
    """One forward pass that stops before each layer, so that the layer can be fitted.

    The thread is only a way to leave a forward pass and come back to it: `advance`
    hands over to it and waits, so one thing runs at a time.
    """

    def __init__(self, net, x, layers: Mapping[str, nn.Module]):
        super().__init__(daemon=True)
        self.net, self.x, self.layers = net, x, layers
        self.go, self.paused = threading.Semaphore(0), threading.Semaphore(0)
        self.at: str | None = None          # the layer it waits before; None at the end
        self.input: torch.Tensor | None = None
        self.error: BaseException | None = None
        self.stopped = False
        self.start()

    def run(self) -> None:
        self.go.acquire()
        met = set()

        def before(name):
            def hook(_layer, args):
                if threading.current_thread() is not self or name in met:
                    return
                met.add(name)
                self.at, self.input = name, args[0]
                self.paused.release()
                self.go.acquire()
                self.input = None
                if self.stopped:
                    raise _Stop
            return hook

        handles = [m.register_forward_pre_hook(before(n)) for n, m in self.layers.items()]
        try:
            if not self.stopped:
                with torch.no_grad():
                    run(self.net, self.x)
        except _Stop:
            pass
        except BaseException as error:  # noqa: BLE001  (raised again in `advance`)
            self.error = error
        finally:
            for handle in handles:
                handle.remove()
            self.at = None
            self.paused.release()

    def advance(self) -> None:
        """Run to the next layer, or to the end."""
        self.go.release()
        self.paused.acquire()
        if self.error is not None:
            raise self.error

    def stop(self) -> None:
        self.stopped = True
        self.go.release()
        self.join()


def _fit_all(net, names, images, targets, fit, low_memory: bool) -> None:
    """Call ``fit(name, samples)`` for each layer in turn, on what it then receives."""
    layers = dict(net.named_modules())
    once = {n for n in names if all(len(calls) == 1 for calls in targets[n])}
    if low_memory:
        once = set()
    passes = [_PausedPass(net, x, {n: layers[n] for n in names}) for x in images] if once else []
    try:
        for p in passes:
            p.advance()
        for name in names:
            wanted = targets.pop(name)
            if name in once and all(p.at == name for p in passes):
                fit(name, [(_inputs(layers[name], p.input, at), y, len(at))
                           for p, [(at, y)] in zip(passes, wanted)])
            else:           # it runs several times: its later inputs are still to come
                fit(name, list(_received(net, layers[name], images, wanted)))
            for p in passes:
                if p.at == name:
                    p.advance()
    finally:
        for p in passes:
            p.stop()


# The fit.

def _split(samples):
    """Hold out every fifth image: ``(fitted, held out)``, pairs of inputs and outputs."""
    fitted, held_out, images = [], [], 0
    few = sum(X.shape[1] // n for X, _, n in samples) < 5
    for X, Y, n in samples:
        n = 1 if few else n         # too few images: hold out positions instead
        image = images + torch.arange(X.shape[1], device=X.device) // n
        images += X.shape[1] // n
        out = image % 5 == 4
        fitted.append((X[:, ~out], Y[:, ~out]))
        held_out.append((X[:, out], Y[:, out]))
    return fitted, held_out


def _fit(weight, fitted, held_out, ridges):
    """``(weight, bias, ridge, error)`` of the best fit of outputs to inputs.

    The ridge pulls towards ``weight``, not towards zero. Its strength is the one of
    ``ridges`` that does best on ``held_out``, and ``weight`` stays as it is, with a new
    bias, when none does better than that. The fit is then repeated on all the samples.
    ``error`` is the squared error on ``held_out``.
    """
    moments = ConsumerGramAccumulator(weight.shape[1], len(weight), device=weight.device)

    def add(samples):
        for X, Y in samples:
            moments.update(X, Y.double() - weight @ X.double())

    def fit(ridge):
        if ridge is None:
            return weight, moments.y_sum / moments.count
        step, bias = moments.solve(ridge, ridge_form="relative")
        return weight + step, bias

    def error(ridge):
        fitted_weight, bias = fit(ridge)
        return sum(float((Y - fitted_weight @ X.double() - bias[:, None]).square().sum())
                   for X, Y in held_out)

    add(fitted)
    errors = {None: error(None)}
    if not moments.input_is_constant():
        errors.update((ridge, error(ridge)) for ridge in ridges)
    best = min(errors, key=errors.get)
    add(held_out)
    return *fit(best), best, errors[best]


@torch.no_grad()
def _refit(layer, samples, ridges) -> dict:
    """Fit ``layer`` in place on ``samples``, each group of a grouped one by itself.

    The error returned is the part of the held-out outputs, about their mean, that the
    fitted layer does not give.
    """
    weight = layer.weight.flatten(1).double()
    groups = getattr(layer, "groups", 1)
    fitted, held_out = _split(samples)
    # an input channel gives one row per position of the kernel
    outs = torch.arange(len(weight)).chunk(groups)
    ins = torch.arange(len(fitted[0][0])).chunk(groups)
    fits = [_fit(weight[o], *([(X[i[0]:i[-1] + 1], Y[o[0]:o[-1] + 1]) for X, Y in part]
                              for part in (fitted, held_out)), ridges)
            for o, i in zip(outs, ins)]
    layer.weight.copy_(torch.cat([f[0] for f in fits]).view_as(layer.weight))
    if layer.bias is None:
        layer.bias = nn.Parameter(layer.weight.new_empty(len(weight)),
                                  requires_grad=layer.weight.requires_grad)
    layer.bias.copy_(torch.cat([f[1] for f in fits]))
    wanted = torch.cat([Y for _, Y in held_out], dim=1).double()
    spread = float((wanted - wanted.mean(1, keepdim=True)).square().sum())
    return {"error": sum(f[3] for f in fits) / max(spread, 1e-30),
            "samples": sum(X.shape[1] for X, _, _ in samples), "inputs": weight.shape[1]}


def _run_order(net, example) -> list[str]:
    """The convolutions and linear layers, in the order they first run."""
    order: dict[str, None] = {}
    handles = [m.register_forward_hook(lambda *_, name=n: order.setdefault(name))
               for n, m in net.named_modules() if isinstance(m, _WITH_FILTERS)]
    try:
        with torch.no_grad():
            run(net, example)
    finally:
        for handle in handles:
            handle.remove()
    return list(order)


def _not_fitted(layer, shared) -> str | None:
    if not isinstance(layer, _FITTED):
        return f"a {type(layer).__name__}"
    if has_own_forward(layer):
        return "computes more than a convolution or a linear map"
    if id(layer.weight) in shared:
        return "shares its weight with another layer"
    return None


def repair_to_original(original, pruned, images, kept, *, positions: int,
                       ridges: Sequence[float], low_memory: bool = False,
                       ) -> tuple[list[dict], dict[str, str]]:
    """Fit the layers of ``pruned`` in place, from the first one cut to the last.

    Args:
        original, pruned: the two networks, in eval mode.
        images:           the calibration batches.
        kept:             from `find_kept`.
        positions:        outputs read per image and layer.
        ridges:           strengths to choose from, relative to the mean variance of a
                          layer's inputs.
        low_memory:       run the network once per layer, one batch at a time, instead
                          of once in all with every batch in memory. Same result.

    Returns:
        ``(repairs, skipped)``: a record per fitted layer, and ``{layer: reason}`` for
        those that were cut, or run after a cut, and cannot be fitted.
    """
    layers, uncut = dict(pruned.named_modules()), dict(original.named_modules())
    order = _run_order(pruned, first(images[0], 1))
    narrowed = [n for n in order if layers[n].weight.shape != uncut[n].weight.shape]
    order = order[order.index(narrowed[0]):] if narrowed else []

    owners: dict[int, int] = {}
    for module in pruned.modules():
        weight = module._parameters.get("weight")
        if weight is not None:
            owners[id(weight)] = owners.get(id(weight), 0) + 1
    shared = {key for key, count in owners.items() if count > 1}
    skipped = {n: why for n in order if (why := _not_fitted(layers[n], shared))}
    names = [n for n in order if n not in skipped]

    targets = _targets(original, names, kept, images, positions)
    repairs = []

    def fit(name, samples):
        repairs.append({"layer": name, **_refit(layers[name], samples, ridges)})

    _fit_all(pruned, names, images, targets, fit, low_memory)
    return repairs, skipped
