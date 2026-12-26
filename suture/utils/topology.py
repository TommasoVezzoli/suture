"""
===============================================================================
File:               topology.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Wiring discovery by tracing. One forward pass on a zero input
                    tags every tensor with the producer whose channels it
                    carries, and from those tags recovers, per producer: the
                    layers that read its channels and at which offset of their
                    input; the producers it is summed with; and the norm that
                    reads it first. Tags follow additions, channel
                    concatenations, channel-preserving ops and, on request, a
                    channel-major flatten into a Linear.

                    No labels and no knowledge of the architecture are needed.
                    What comes out is only a proposal: a producer becomes
                    prunable once `algo.discovery.admit_prunable` has cut it and
                    checked the forward.
===============================================================================
"""
from __future__ import annotations

import torch
import torch.nn as nn

from suture.utils.batches import run
from suture.utils.modules import get_layer

# A record is the tag attached to a traced tensor. Its 'kind' is one of
#   'conv' / 'linear'  a producer's own output: name, axis, length, maybe fold;
#   'cat'              a channel concatenation: contributions with offsets;
#   'residual'         a sum: the records of its traced operands (members), maybe fold.

_PRODUCER_KINDS = ('conv', 'linear')

# The axis a consumer reads its input channels from.
_INPUT_AXIS = {'conv': 1, 'conv_transpose': 1, 'linear': -1}

# Consumer types and the kind each is tagged with, tested in this order.
_CONSUMER_TYPES = ((nn.Conv2d, 'conv'), (nn.ConvTranspose2d, 'conv_transpose'),
                   (nn.Linear, 'linear'))


def _find_sibling_bn(
    model: nn.Module, conv_path: str, parent_path: str,
) -> tuple[nn.BatchNorm2d | None, str | None]:
    """A BatchNorm2d next to the convolution, in the same parent, of matching width.

    The first such norm declared after the convolution wins (the usual conv then
    norm order, which also covers a re-parameterised block whose norm follows
    its fused convolution). Failing that, the last one declared before it.
    Returns ``(module, path)`` or ``(None, None)``.
    """
    conv = get_layer(model, conv_path)
    before = None
    conv_passed = False
    for child_name, child in get_layer(model, parent_path).named_children():
        if child is conv:
            conv_passed = True
            continue
        if not (isinstance(child, nn.BatchNorm2d)
                and child.num_features == conv.out_channels):
            continue
        path = f"{parent_path}.{child_name}" if parent_path else child_name
        if conv_passed:
            return child, path
        before = (child, path)
    return before if before else (None, None)


def _flatten_producer(record: dict) -> list[dict]:
    """The producers behind a record, as ``{producer, offset, length, axis}`` entries.

    ``offset`` is where the producer's channels start along the tagged axis, and
    ``axis`` is that axis: 1 for convolution outputs (NCHW), -1 for a Linear's
    ``[..., features]`` output. A producer entry also carries ``fold``, the
    ``(H, W)`` of a channel-major flatten met on the way (None otherwise).

    A concatenation shifts each contribution by its offset; a folded
    contribution is left out, since its offsets would then count flattened
    features. A sum lists every operand's producers at their own offsets, once
    each, recursing so that nested sums resolve to every producer involved.
    """
    kind = record.get('kind')
    if kind in _PRODUCER_KINDS:
        return [{'producer': record['name'], 'offset': 0, 'length': record['length'],
                 'axis': record.get('axis', 1), 'fold': record.get('fold')}]
    if kind == 'cat':
        shifted: list[dict] = []
        for part in record['contributions']:
            base = part['cat_offset']
            for entry in _flatten_producer(part['producer']):
                if entry.get('fold') is None:
                    shifted.append({'producer': entry['producer'],
                                    'offset': base + entry['offset'],
                                    'length': entry['length'],
                                    'axis': entry['axis']})
        return shifted
    if kind == 'residual':
        merged: list[dict] = []
        taken: set[tuple[str, int]] = set()
        for member in record.get('members', ()):
            for entry in _flatten_producer(member):
                tag = (entry['producer'], entry['offset'])
                if tag not in taken:
                    taken.add(tag)
                    merged.append({**entry, 'fold': record.get('fold') or entry.get('fold')})
        return merged
    return []


def _channel_consumer_entries(src: dict, x, consumer_name: str, kind: str,
                              *, fold_linear: bool = False) -> list[dict]:
    """The checked links from the producers behind ``src`` to one consumer.

    ``src`` is the record on the consumer's input ``x``. Because the trace does
    not model reshapes or permutations of the channel axis, a record can reach a
    tensor whose channel axis no longer matches its producer's. Such links are
    dropped, never emitted with a meaningless offset, by two checks:

    * the producer's axis must be the consumer's input axis (on a 2-D tensor the
      two coincide, and the second check carries the load);
    * a producer reached directly, not through a concatenation or a sum, must
      span the consumer's whole input axis, and so must each term of a sum that
      was flattened.

    The second check would also drop a ``conv -> flatten -> Linear`` link. With
    ``fold_linear`` that link is kept when the flatten was channel-major and
    ``length * H * W`` equals the Linear's input width exactly, so that channel
    ``c`` owns rows ``[c*H*W, (c+1)*H*W)``; the link then carries
    ``patch=(H, W)``. The option is off by default because it changes what a
    network admits. A transformer head split changes the last axis from model
    width to head width and so breaks the record; converting the attention with
    `algo.attention.convert_attention` exposes a traceable ``context`` instead.
    """
    axis = _INPUT_AXIS[kind]
    if x.ndim < 2:
        return []
    width = int(x.shape[axis])
    fold = src.get('fold')
    direct = src.get('kind') in _PRODUCER_KINDS or fold is not None
    links: list[dict] = []
    for entry in _flatten_producer(src):
        if entry['producer'] == consumer_name:
            continue
        if entry['axis'] % x.ndim != axis % x.ndim:
            continue
        length, offset = int(entry['length']), int(entry['offset'])
        if direct and length != width:
            folds_exactly = (fold_linear and kind == 'linear' and fold is not None
                             and entry['axis'] == 1
                             and length * int(fold[0]) * int(fold[1]) == width)
            if folds_exactly:
                h, w = int(fold[0]), int(fold[1])
                links.append({'producer': entry['producer'], 'name': consumer_name,
                              'offset': offset * h * w, 'length': length,
                              'kind': kind, 'patch': (h, w)})
            continue
        if 0 <= offset and offset + length <= width:
            links.append({'producer': entry['producer'], 'name': consumer_name,
                          'offset': offset, 'length': length, 'kind': kind})
    return links


class _Trace:
    """Mutable state of one trace: tensor tags and everything learnt from them.

    Tags are keyed on ``id(tensor)``, so every tagged tensor is also kept alive
    in ``held`` until the trace ends, or a freed id could be reused.
    """

    def __init__(self, consumer_names, fold_linear: bool):
        self.tag: dict[int, dict] = {}
        self.held: list[torch.Tensor] = []
        self.links: dict[str, list[dict]] = {n: [] for n in consumer_names}
        self.norm_after: dict[str, str] = {}
        self.norm_reads: dict[str, set[str]] = {}
        self.sums: list[frozenset[str]] = []
        #: Producers whose channels reach an operation the trace does not follow.
        self.lost: dict[str, str] = {}
        self.fold_linear = fold_linear
        #: The norm that is running. What it does inside is not traced.
        self.inside: nn.Module | None = None

    def lose(self, record: dict, where: str) -> None:
        for entry in _flatten_producer(record):
            self.lost.setdefault(entry['producer'], where)

    def stamp(self, tensor, record: dict) -> None:
        self.held.append(tensor)
        self.tag[id(tensor)] = record

    def first_tagged(self, tensors):
        return next((t for t in tensors if torch.is_tensor(t) and id(t) in self.tag),
                    None)

    # Module hooks.

    def producer_output(self, name: str, axis: int):
        """Forward hook: a convolution or Linear starts a new channel identity."""
        kind = 'linear' if axis == -1 else 'conv'

        def hook(_module, _inputs, output):
            if torch.is_tensor(output):
                length = int(output.shape[axis]) if output.ndim >= 2 else 0
                self.stamp(output, {'kind': kind, 'name': name, 'axis': axis,
                                    'length': length})
        return hook

    def passthrough_output(self, _module, inputs, output):
        """Forward hook on any other leaf: the output keeps a tag the ops inside
        the module already gave it (a flatten's fold), else takes its first
        tagged input's."""
        if not torch.is_tensor(output):
            return
        self.held.append(output)
        if id(output) in self.tag:
            return
        source = self.first_tagged(inputs)
        if source is not None:
            self.tag[id(output)] = self.tag[id(source)]

    def consumer_input(self, name: str, kind: str):
        """Forward pre-hook on a consumer: link it to the producers behind its input."""
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return
            record = self.tag.get(id(inputs[0]))
            if record is None:              # the network input, or an untagged tensor
                return
            links = _channel_consumer_entries(record, inputs[0], name, kind,
                                              fold_linear=self.fold_linear)
            for link in links:
                self.links.setdefault(link.pop('producer'), []).append(link)
            if not links:
                self.lose(record, 'reshape')
        return hook

    def norm_input(self, name: str):
        """Forward pre-hook on a norm: note every producer behind its input.

        The first norm to read a producer's own output is also its `norm_after`.
        """
        def hook(module, inputs):
            self.inside = module
            if not inputs or not torch.is_tensor(inputs[0]):
                return
            record = self.tag.get(id(inputs[0]))
            if record is None:
                return
            self.norm_reads.setdefault(name, set()).update(
                entry['producer'] for entry in _flatten_producer(record))
            if record.get('kind') in _PRODUCER_KINDS:
                self.norm_after.setdefault(record['name'], name)
        return hook

    def norm_output(self, module, inputs, output):
        """Forward hook on a norm: channel ``c`` in is channel ``c`` out."""
        self.inside = None
        self.passthrough_output(module, inputs, output)

    def value_context(self, value_name: str):
        """Forward hook on a converted attention's ``context``, whose channels are
        those of its value projection, one to one."""
        def hook(_module, _inputs, output):
            self.stamp(output, {'kind': 'linear', 'name': value_name, 'axis': -1,
                                'length': int(output.shape[-1])})
        return hook

    # Stand-in for torch.cat while tracing.

    def wrap_cat(self, real_cat):
        def cat(tensors, dim=0, *args, **kwargs):
            result = real_cat(tensors, *args, dim=dim, **kwargs)
            if torch.is_tensor(result):
                self.held.append(result)
                self._tag_cat(tensors, dim, result)
            return result
        return cat

    def _tag_cat(self, tensors, dim, result) -> None:
        # Concatenating Linear outputs along dim 1 of [B, T, C] joins tokens, so
        # the channel axis is the last one only when every tagged input is a Linear's.
        axes = {entry['axis'] for t in tensors if torch.is_tensor(t)
                for entry in _flatten_producer(self.tag.get(id(t)) or {})}
        axis = -1 if axes == {-1} else 1
        if not (result.ndim >= 2 and dim % result.ndim == axis % result.ndim):
            source = self.first_tagged(tensors)
            if source is not None:
                self.tag[id(result)] = self.tag[id(source)]
            return
        parts, start = [], 0
        for t in tensors:
            if not torch.is_tensor(t):
                continue
            size = int(t.shape[axis]) if t.ndim >= 2 else 0
            record = self.tag.get(id(t))
            if record is not None:
                parts.append({'producer': record, 'cat_offset': start, 'cat_length': size})
            start += size
        self.tag[id(result)] = {'kind': 'cat', 'contributions': parts}


class _OpTracer(torch.overrides.TorchFunctionMode):
    """Follows tags through plain tensor ops during the trace.

    A sum whose operands share a channel width ties their producers into a
    residual group. Otherwise an op with exactly one tagged input passes its tag
    to the result, noting a channel-major flatten when it sees one.
    """
    _SUMS = frozenset(('add', 'add_', '__add__', '__iadd__', '__radd__'))
    # Reordering axes destroys the channel-major layout a flatten fold relies on,
    # and a later `contiguous()` would hide it, so the tag is marked here.
    _REORDERS = frozenset(('t', 'transpose', 'permute', 'swapaxes', 'swapdims',
                           'movedim', 'moveaxis'))

    def __init__(self, trace: _Trace):
        super().__init__()
        self.trace = trace

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if not torch.is_tensor(result) or self.trace.inside is not None:
            return result
        tag = self.trace.tag
        operands = [a for a in args if torch.is_tensor(a)]
        records = [tag[id(a)] for a in operands if id(a) in tag]
        op = getattr(func, '__name__', '')
        fresh = id(result) not in tag

        if op in self._REORDERS and len(records) == 1 and fresh:
            self.trace.stamp(result, {**records[0], 'reordered': True})
        elif op in self._SUMS and records and self._same_width(operands, records):
            self._tie(records)
            self.trace.stamp(result, {'kind': 'residual', 'members': list(records)})
        elif len(records) == 1 and fresh:
            self.trace.stamp(result, self._maybe_fold(records[0], operands, result))
        elif len(records) > 1 and fresh:
            for record in records:
                self.trace.lose(record, op.strip('_'))
        return result

    @staticmethod
    def _same_width(operands, records) -> bool:
        """Do all operands of a sum agree on the channel width?

        An untagged operand counts too: a fixed-width tensor added to a
        producer's output constrains that producer as much as another producer
        would. A scalar or broadcast add yields several widths, or none, and
        ties nothing. The axis is the last one when any producer involved is a
        Linear, else axis 1.
        """
        if len(operands) < 2:
            return False
        axis = -1 if any(entry['axis'] == -1 for record in records
                         for entry in _flatten_producer(record)) else 1
        widths = {int(t.shape[axis]) if t.ndim >= 2 else None for t in operands}
        return len(widths) == 1 and None not in widths

    def _tie(self, records) -> None:
        group = {entry['producer'] for record in records
                 for entry in _flatten_producer(record)}
        if group:
            self.trace.sums.append(frozenset(group))

    def _maybe_fold(self, record: dict, operands, result) -> dict:
        """Add ``fold=(H, W)`` to a record flattened channel-major to 2-D: that of a
        convolution, or of a sum whose every term spans the channels.

        Deliberately strict (4-D contiguous, never reordered, to 2-D with batch
        and element count kept), so a head-split view or a spatial-major flatten
        does not qualify.
        """
        source = next((t for t in operands if id(t) in self.trace.tag), None)
        if (source is None or source.ndim != 4 or result.ndim != 2
                or record.get('kind') not in ('conv', 'residual')
                or record.get('reordered') or not source.is_contiguous()):
            return record
        n, c, h, w = (int(s) for s in source.shape)
        if any(entry['axis'] != 1 or entry['offset'] or entry['length'] != c
               for entry in _flatten_producer(record)):
            return record
        if int(result.shape[0]) != n or int(result.shape[1]) != c * h * w:
            return record
        return {**record, 'fold': (h, w)}


def is_channel_norm(module: nn.Module) -> bool:
    """Whether ``module`` is a normalisation, or a PReLU, with one value per channel.

    `algo.surgery.norm_channels` finds the values. The BatchNorm family always
    qualifies, affine or not, because its running statistics are per channel. Any
    other class qualifies by its name, for instance ``RMSNorm``. A norm may hold other
    modules, such as an activation, as long as they have no parameters.
    """
    from suture.algo.surgery import norm_channels

    if any(True for child in module.children() for _ in child.parameters()):
        return False
    channels = norm_channels(module)
    if isinstance(module, nn.PReLU):
        return channels is not None and channels > 1
    return channels is not None and (
        isinstance(module, (nn.modules.batchnorm._NormBase, nn.LayerNorm, nn.GroupNorm))
        or 'norm' in type(module).__name__.lower())


def _unique(items, key):
    """``items`` in order, without later items whose key was already seen."""
    kept, seen = [], set()
    for item in items:
        k = key(item)
        if k not in seen:
            seen.add(k)
            kept.append(item)
    return kept


def discover_consumers(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 640, 640),
    *,
    device: str | None = None,
    with_norms: bool = False,
    with_norm_reads: bool = False,
    with_lost: bool = False,
    fold_linear: bool = False,
):
    """Trace one forward pass; return ``(consumer_map, residual_groups)``.

    Producers are ``Conv2d``, ``ConvTranspose2d`` and ``Linear`` layers.
    ``consumer_map[producer]`` lists one ``{name, offset, length, kind}`` link
    per leaf that reads the producer's channels: ``offset`` locates them in the
    consumer's input axis (non-zero after a channel concatenation), ``length``
    is the producer's width, and ``kind`` is ``'conv'``, ``'conv_transpose'``
    or ``'linear'``. The surgery re-slices ungrouped ``'conv'`` and ``'linear'``
    consumers only, and callers use ``kind`` to exclude the rest. A link through
    a channel-major flatten (``fold_linear``) also has ``patch``.

    ``residual_groups`` are the sets of producers whose outputs meet in an
    addition. They are reported, not pruned jointly. The channel axis is 1 for
    convolution outputs and the last axis for Linear outputs, and links across
    mismatched axes are dropped.

    With ``with_norms=True`` a third value maps each producer to the first
    normalisation the trace saw read its output, of any norm type. With
    ``with_norm_reads=True`` a last value maps each normalisation to the set of
    producers behind its input, through sums and concatenations too. With
    ``with_lost=True`` one more maps a producer to the operation, such as a product
    or a reshape, past which the trace could not follow its channels.

    ``input_size`` is a shape, or a batch to run (`utils.batches`).

    Only a concatenation along the channel axis joins channels. Reshapes and
    permutations of the channel axis are not followed (apart from the opt-in
    flatten), and a link across one is dropped rather than guessed.
    """
    model.eval()
    first = next(model.parameters())
    trace = _Trace((n for n, m in model.named_modules()
                    if isinstance(m, (nn.Conv2d, nn.Linear))), fold_linear)
    hooks: list = []

    for name, module in model.named_modules():
        if module is model:
            continue
        if is_channel_norm(module):
            hooks.append(module.register_forward_pre_hook(trace.norm_input(name)))
            hooks.append(module.register_forward_hook(trace.norm_output))
            continue
        if any(True for _ in module.children()):
            continue
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            axis = -1 if isinstance(module, nn.Linear) else 1
            hooks.append(module.register_forward_hook(trace.producer_output(name, axis)))
        else:
            hooks.append(module.register_forward_hook(trace.passthrough_output))
        kind = next((k for t, k in _CONSUMER_TYPES if isinstance(module, t)), None)
        if kind is not None:
            hooks.append(module.register_forward_pre_hook(trace.consumer_input(name, kind)))

    # Registered after the leaf hooks, so this tag replaces the leaf's own.
    for name, module in model.named_modules():
        if getattr(module, "VALUE_CHANNELS_SURVIVE", False):
            hooks.append(module.context.register_forward_hook(
                trace.value_context(f"{name}.value")))

    real_cat = torch.cat
    torch.cat = trace.wrap_cat(real_cat)
    try:
        with _OpTracer(trace), torch.inference_mode():
            if isinstance(input_size, (tuple, list, torch.Size)):
                input_size = torch.zeros(tuple(input_size), device=device or first.device)
            run(model, input_size)
    finally:
        torch.cat = real_cat
        for handle in hooks:
            handle.remove()
        trace.held.clear()

    # The same link can arrive along several record paths; keep its first copy.
    consumer_map = {
        producer: _unique(links, lambda link: (link['name'], link['offset'], link['length']))
        for producer, links in trace.links.items()}
    residual_groups = _unique(trace.sums, lambda group: group)
    found = [consumer_map, residual_groups]
    if with_norms:
        found.append(trace.norm_after)
    if with_norm_reads:
        found.append(trace.norm_reads)
    if with_lost:
        found.append(trace.lost)
    return tuple(found)
