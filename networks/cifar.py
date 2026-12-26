"""
===============================================================================
File:               cifar.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The two CIFAR-10 classifiers behind the registry's
                    adapter functions.

                    SimpleCNN  conv, pool, conv, pool, a three-layer MLP head:
                               a plain chain.
                    ResNet-20  He et al.'s CIFAR variant: three stages of
                               three BasicBlocks, BatchNorm throughout. A
                               conv that feeds a residual sum is not pruned.

                    Neither model is defined here: the architectures are
                    imported from `networks/simplecnn/` and
                    `networks/resnet20/`, the only definition of each.

                    The checkpoint formats differ. SimpleCNN's is a state dict
                    loaded strictly, so a key mismatch is fatal rather than
                    silent. ResNet-20's is a pickled object, so its class must
                    be importable under the path it was saved from.

                    The two checkpoints were trained under different input
                    normalisations, and feeding one the other's fails
                    silently, with a plausible and wrong accuracy. `NORM`
                    holds the pair that reproduces each model's own accuracy.
===============================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

from networks import splits as _splits_module
from suture.adapters.registry import ModelSpec, register
from suture.algo.discovery import conv_prunable_set, linear_prunable_set

_REPO = Path(__file__).resolve().parents[1]
DATA_DIR = _REPO / "data"
SIMPLE_CNN_CKPT = _REPO / "networks" / "simplecnn" / "checkpoints" / "simple_cnn_cifar10.pt"
RESNET20_DIR = _REPO / "networks" / "resnet20"

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
NORM = {
    "simplecnn": (CIFAR_MEAN, (0.2470, 0.2435, 0.2616)),   # its own training code
    "resnet20": (CIFAR_MEAN, (0.2023, 0.1994, 0.2010)),    # the classic CIFAR-10 std
}
INPUT_SIZE = (1, 3, 32, 32)


# ---------------------------------------------------------------------------
# Architectures — both imported, neither reproduced
# ---------------------------------------------------------------------------
def _simplecnn_cls():
    """`SimpleCNN`, imported lazily from the module that also trains it.

    A second copy of the architecture here could drift and still load the state
    dict strictly, so there is only one.
    """
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    from networks.simplecnn.model import SimpleCNN
    return SimpleCNN


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _transform(key: str):
    import torchvision.transforms as T
    return T.Compose([T.ToTensor(), T.Normalize(*NORM[key])])


def _dataset(key: str, *, train: bool):
    import torchvision
    if not (DATA_DIR / "cifar-10-batches-py").is_dir():
        raise FileNotFoundError(
            f"CIFAR-10 is not in {DATA_DIR}. It is public and `data/` is "
            f"gitignored: download it there once (torchvision download=True).")
    return torchvision.datasets.CIFAR10(str(DATA_DIR), train=train, download=False,
                                        transform=_transform(key))


def _calibrate(key: str, *, n_batches: int, batch_size: int, seed: int = 0,
               device: str = "cpu", draw: int = 0) -> list[torch.Tensor]:
    """The first `n_batches` batches of `_calibration_stream`."""
    return list(_calibration_stream(key, n_batches=n_batches, batch_size=batch_size,
                                    seed=seed, device=device, draw=draw))


def _calibration_stream(key: str, *, first_batch: int = 0, n_batches: int,
                        batch_size: int, seed: int = 0, device: str = "cpu",
                        draw: int = 0):
    """A fixed, label-free calibration draw from the CIFAR-10 training split.

    Images only, in one fixed order, without augmentation (`docs/METHOD.md`
    §9), and disjoint from the test split the metric is read on.

    The draw is a seeded `randperm` prefix, not a prefix of the pool. The indices
    come from `networks.splits` (`calib_kind='randperm'`), so there is one
    definition of which images these are, and the planning slice is drawn from
    their complement. Declaring it a prefix there would put planning images
    inside the calibration draw.

    `seed` is the driver's `--calib-seed`; a value other than the frozen
    `calib_seed` is a protocol deviation, and a run that passes one must say so.
    `draw` selects a replicate (`splits.calibration_order`): 0 is the protocol's,
    and a replicate is disjoint from it and from the planning slice, which a
    different `seed` is not.
    """
    from networks.splits import calibration_order, frozen_order

    from networks.splits import get as _split_row

    ds = _dataset(key, train=True)
    first = int(first_batch) * int(batch_size)
    n_images = first + int(n_batches) * int(batch_size)
    row = _split_row(key)
    if draw:
        if seed != row.calib_seed:
            raise SystemExit(f"{key}: a replicate draw is defined on the frozen "
                             f"order; it does not combine with --calib-seed {seed}.")
        idx = calibration_order(key, len(ds), draw=draw)[:n_images]
    elif row.calib_kind == "randperm" and seed == row.calib_seed:
        # The indices come from `splits`, so this draw and the planning slice's
        # complement have one definition. There is no cap: held-out images past
        # the draw are read by the calibration check and the propagation probes,
        # and the repair drivers assert the frozen size themselves
        # (`sensitivity._assert_frozen_calib`).
        idx = frozen_order(key, len(ds))[:n_images]
    else:
        # At the frozen seed both CIFAR rows take the branch above, and the two
        # spellings give identical indices (`tests/integration/test_splits.py`). This branch
        # serves an off-protocol `seed`, such as the selection panel's replicate
        # streams, whose draw the frozen slice does not describe.
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(ds), generator=g)[:n_images].tolist()
    for i in range(first, len(idx), batch_size):
        yield torch.stack([ds[j][0] for j in idx[i:i + batch_size]]).to(device)


def _calibrate_labelled(key: str, *, n_batches: int, batch_size: int, seed: int = 0,
                        device: str = "cpu") -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The labelled twin of :func:`_calibrate`: the same images, plus their labels.

    Drawn with the same generator seed and the same `randperm` prefix rule, so
    batch `i` here holds exactly the images of batch `i` of `_calibrate`, and the
    selection panel's gradient streams and the repair's Grams rest on one draw.

    This is the only place in the registry that reads a label. It feeds the
    gradient-based selection metrics and nothing else; the repair never sees it.
    """
    ds = _dataset(key, train=True)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[: n_batches * batch_size].tolist()
    out = []
    for i in range(0, len(idx), batch_size):
        chunk = [ds[j] for j in idx[i:i + batch_size]]
        out.append((torch.stack([c[0] for c in chunk]).to(device),
                    torch.tensor([c[1] for c in chunk]).to(device)))
    return out


def _cifar_loss(model: nn.Module, batch) -> torch.Tensor:
    """Cross-entropy on one `(x, y)` batch — the loss both checkpoints were trained under."""
    import torch.nn.functional as F
    x, y = batch
    return F.cross_entropy(model(x), y)


@torch.no_grad()
def _accuracy(key: str, model: nn.Module, *, device: str = "cpu",
              max_samples: int | None = None, batch_size: int = 512,
              workers: int = 2, split: str = "evaluation") -> dict:
    """Top-1 accuracy on CIFAR-10, called once per process.

    `split` names the data role, not a dataset:

      ``evaluation``  the 10,000-image test split, on which the reported metric
                      is read. `max_samples` bounds it to a deterministic prefix.
      ``planning``    the frozen held-out planning slice of the training split
                      (`networks.splits`), on which single-layer sensitivity
                      is measured and the operating point is chosen. Labels are
                      read here, which is permitted; reading the evaluation
                      split to build a plan is not (`docs/PROTOCOL.md` §2.6).
                      Its size is frozen protocol, so `max_samples` is refused
                      (`SystemExit`) rather than applied.

    Both roles go through one accuracy loop: a planning measurement computed by a
    second code path would differ from the metric it predicts for reasons that
    are not the model.
    """
    from networks.splits import (assert_valid, eval_role_split,
                                     planning_indices)

    role_split = eval_role_split(key, split)
    if split == "planning":
        if max_samples is not None:
            raise SystemExit(
                f"{key}: --max-samples is refused on the planning slice. Its size "
                f"is frozen protocol (splits.py: n_plan), and a truncated slice is "
                f"a different slice — the plan would then be selected on images "
                f"the provenance record does not name.")
        ds = _dataset(key, train=True)
        prov = assert_valid(key, len(ds))
        ds = torch.utils.data.Subset(ds, planning_indices(key, len(ds)))
    else:
        prov = None
        ds = _dataset(key, train=False)
        if max_samples is not None and max_samples < len(ds):
            ds = torch.utils.data.Subset(ds, list(range(max_samples)))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                         num_workers=workers)
    model.eval()
    right = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        right += int((model(x).argmax(1) == y).sum())
        total += int(y.numel())
    return {"metric": right / max(total, 1), "n_images": total,
            "n_correct": right, "split": split, "split_name": role_split,
            "split_sha256": (prov or {}).get("planning_sha256", "")}


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------
def build_simplecnn(*, seed: int | None = None, device: str = "cpu") -> nn.Module:
    """Load SimpleCNN's state dict strictly, in eval mode; `seed` is unused."""
    if not SIMPLE_CNN_CKPT.is_file():
        raise FileNotFoundError(f"{SIMPLE_CNN_CKPT} is missing; nothing here trains.")
    model = _simplecnn_cls()()
    model.load_state_dict(torch.load(SIMPLE_CNN_CKPT, map_location="cpu",
                                     weights_only=False))
    return model.to(device).eval()


def build_resnet20(*, seed: int | None = None, device: str = "cpu") -> nn.Module:
    """Unpickle the vendored ResNet-20 object, with `networks/resnet20/` on `sys.path`.

    The checkpoint is a pickled model, not a state dict, so its class must be
    importable under the module path it was saved from (`models.resnet_cifar`).
    `seed` selects `resnet20_cifar10_seed{seed}.pt`, with `None` read as 0.
    """
    if str(RESNET20_DIR) not in sys.path:
        sys.path.insert(0, str(RESNET20_DIR))
    path = RESNET20_DIR / "checkpoints" / f"resnet20_cifar10_seed{seed or 0}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; nothing here trains.")
    model = torch.load(path, map_location="cpu", weights_only=False)
    return model.to(device).eval()


def _post_bn_fn(model: nn.Module, consumer_name: str):
    """The BatchNorm a CIFAR consumer's output passes through, or None.

    Both architectures spell it as a sibling of the conv with the matching
    width — `conv1`/`bn1` in a ResNet BasicBlock, nothing at all in SimpleCNN —
    so the tracer's own sibling rule covers both and no naming table is needed.
    """
    from suture.utils.topology import _find_sibling_bn
    parent = consumer_name.rsplit(".", 1)[0] if "." in consumer_name else ""
    try:
        bn, _ = _find_sibling_bn(model, consumer_name, parent)
    except Exception:  # noqa: BLE001 — an absent path is the expected miss
        return None
    return bn


def _prunable(model, input_size, *, device, probe_ratio, with_rejects,
              include_linear: bool, fold_linear: bool = False,
              depthwise: bool = False, streams: bool = False):
    """Trace and admit convolutions, and `nn.Linear` producers if `include_linear`.

    `include_linear` is opt-in per model: ResNet-20's admitted set is a fixed
    input of the pipeline, and turning the option on for every model could change
    it. SimpleCNN needs it because nearly all its parameters sit in `fc1`, so a
    conv-only set cannot compress it. `fold_linear` lets the conv tracer follow a
    conv -> flatten -> Linear edge. RF-DETR-Large uses the same construction
    (`rfdetr.prunable_set`): both kinds go through `admit_prunable`, so
    "prunable" means the same thing on every network.
    """
    convs = conv_prunable_set(model, input_size, probe_ratio=probe_ratio,
                              device=device, with_rejects=with_rejects,
                              fold_linear=fold_linear,
                              depthwise=depthwise, streams=streams)
    if not include_linear:
        return convs
    lins = linear_prunable_set(model, input_size, probe_ratio=probe_ratio,
                               device=device, with_rejects=with_rejects,
                               streams=streams)
    if with_rejects:
        return convs[0] + lins[0], convs[1] + lins[1]
    return convs + lins


def _make_spec(key: str, build, *, seeds, notes: str,
               include_linear: bool = False,
               fold_linear: bool = False,
               calib_batches: int = 4,
               calib_batch: int = 32) -> ModelSpec:
    """The `ModelSpec` of one CIFAR classifier.

    `calib_batches * calib_batch` must equal this model's frozen `n_calib` in
    `networks.splits`. A driver that passes no `--calib-batches` falls back to
    these defaults, so a disagreement would make the split row declare one draw
    while every cell takes another (`tests/integration/test_registry.py`).
    """
    return ModelSpec(
        name=key,
        task="classification",
        metric_name="accuracy",
        input_size=INPUT_SIZE,
        build=build,
        calibrate=lambda **kw: _calibrate(key, **kw),
        calibration_stream=lambda **kw: _calibration_stream(key, **kw),
        evaluate=lambda model, **kw: _accuracy(key, model, **kw),
        prunable_set=lambda model, *, device="cpu", probe_ratio=0.5,
        with_rejects=False, **coupling: _prunable(
            model, INPUT_SIZE, device=device, probe_ratio=probe_ratio,
            with_rejects=with_rejects, include_linear=include_linear,
            fold_linear=fold_linear, **coupling),
        post_bn_fn=_post_bn_fn,
        calibrate_labelled=lambda **kw: _calibrate_labelled(key, **kw),
        loss_fn=_cifar_loss,
        seeds=seeds,
        default_calib_batches=calib_batches,
        default_calib_batch=calib_batch,
        default_timeout=1800.0,
        notes=notes,
        splits=_splits_module,
    )


register(_make_spec(
    "simplecnn", build_simplecnn, seeds=(None,), include_linear=True,
    fold_linear=True,
    # 512 x 32 = 16,384 images, not the CIFAR default of 4 x 32. The folded
    # `conv2 -> fc1` consumer has d_in = 4,096 and gives one Gram row per image
    # (a conv consumer gives one per spatial position), so 128 images would
    # solve a 4,096-dimensional ridge from 128 samples, below the interpolation
    # peak at n ~ d (`docs/PROTOCOL.md` §3.1).
    calib_batches=512, calib_batch=32,
    notes="Producers conv1, conv2, fc1 and fc2: linear producers "
          "(include_linear) and the flattened conv2 -> fc1 edge (fold_linear), "
          "whose patch=(8,8) gives each conv2 channel its 64 features of fc1."))

register(_make_spec(
    "resnet20", build_resnet20, seeds=(0,),   # one trained instance, like every network
    calib_batches=16, calib_batch=32,          # 512 images (docs/PROTOCOL.md §3.1)
    notes="The first convolution of each block; the second is tied to the "
          "others of its stage by the residual sums."))
