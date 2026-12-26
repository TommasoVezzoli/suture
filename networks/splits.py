"""
===============================================================================
File:               splits.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Which images each model may see, and for what: the one
                    place the three data roles are defined, per model, with
                    their disjointness asserted rather than assumed
                    (`docs/PROTOCOL.md` §5.2).

                      calibration  what the repair fits on. It reads no
                                   annotation; a COCO loader parses the
                                   annotation file only to enumerate and order
                                   the split.
                      planning     held out from calibration. Sensitivity is
                                   measured and the operating point chosen
                                   here, and labels are permitted.
                      evaluation   the reported metric's split, read by the
                                   final measurement alone.

                    Measuring sensitivity on the evaluation split and then
                    scoring the plan there is selection against the reported
                    measure; the planning role exists to refuse it.

                    The calibration draw reproduces the adapter's own (a prefix
                    on RF-DETR-Large, a seeded `randperm` prefix on the CIFAR
                    networks, and on YOLO-NAS-Pose-N a `listed` draw chosen for
                    representative content, `scripts/representative_draws.py`).
                    The planning slice is a seeded draw from the pool minus the
                    first protocol draw, so the two are disjoint by
                    construction; under `listed` it is that slice, frozen. The split seed belongs to the protocol, not
                    to a checkpoint: all of ResNet-20's checkpoints share one
                    planning slice.

                    Replicate calibration draws (`calibration_order`, draw >= 1)
                    exist only to price the choice of draw: each is disjoint
                    from the protocol draw, the planning slice and every other
                    replicate, and no reported point estimate uses one.

                    Disjointness from the evaluation split is structural (two
                    different dataset splits), so it is checked as a
                    declaration: `assert_valid` refuses a pool named like the
                    evaluation split, and a planning slice on a model that
                    calibrates on its whole pool. It cannot certify that two
                    upstream corpora are disjoint.

                    A calibration size follows from the consumer geometry, not
                    from the pool, and is never inherited across models: a
                    convolutional consumer contributes one Gram row per spatial
                    position, a flattened one a single row per image. Each
                    row's `n_calib` must equal its adapter's
                    `default_calib_batches * default_calib_batch`, which
                    `tests/integration/test_registry.py` pins.
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

#: The protocol's split seed. It is not a checkpoint seed: every checkpoint of a
#: model shares one planning slice.
SPLIT_SEED = 20260905


@dataclass(frozen=True)
class DataSplits:
    """The frozen data-role row for one model.

    Args:
        pool:         the source the calibration and planning draws come from,
                      named as it is named in the dataset. Never the evaluation
                      split.
        eval_split:   the split the reported metric is computed on.
        n_calib:      images in the calibration draw, the deterministic prefix.
        n_plan:       images in the held-out planning slice; ``0`` means the model
                      has none, which is only admissible when it allocates nothing.
        calib_kind:   how the adapter actually draws, reproduced rather than
                      prescribed: ``'prefix'`` (the first ``n_calib`` of the
                      pool, both detectors), ``'randperm'`` (the first
                      ``n_calib`` of ``torch.randperm(n_pool, calib_seed)``, both
                      CIFAR networks), ``'listed'`` (blocks chosen by content
                      from a seeded order of the pool minus a frozen planning
                      slice, read from ``draws_file``; YOLO-NAS-Pose-N) or
                      ``'all'`` (the whole pool, which forbids a planning slice).
                      A wrong kind makes the planning slice avoid images the
                      repair never sees and include images it does.
        calib_seed:   the generator seed ``'randperm'`` draws under. It is the
                      driver's ``--calib-seed``, whose default is 0 everywhere;
                      unused by the other two kinds.
        why_n_plan:   why this size and not another, kept in the row so a run log
                      carries the justification and not just the number.
        draws_file:   ``'listed'`` only: the draws file's name in the model's
                      inputs directory (`results_layout.inputs_dir`).
    """

    pool: str
    eval_split: str
    n_calib: int
    n_plan: int
    calib_kind: str = "prefix"
    calib_seed: int = 0
    why_n_plan: str = ""
    draws_file: str = ""


#: The frozen table. A change here is a protocol change, and no value may be
#: altered in response to an accuracy result.
SPLITS: dict[str, DataSplits] = {
    # SimpleCNN. `frozen_order` under this row is the adapter's own shuffle, pinned by
    # `tests/integration/test_splits.py`. `n_plan` is ResNet-20's, since the pool, task and
    # evaluation split are the same. The two CIFAR networks still draw different
    # planning slices, each from its own calibration complement; what they share
    # is the calibration ordering, so ResNet-20's draw is a prefix of this one.
    # `n_calib` is not inherited: SimpleCNN's folded conv2 -> fc1 consumer takes
    # one Gram row per image, not one per spatial position, so the draw must be
    # several times that consumer's input width to stay clear of the
    # interpolation peak at n ~ d (`docs/PROTOCOL.md` §3.1). It must equal the
    # adapter's `default_calib_batches * default_calib_batch`, or a driver that
    # passes no flag silently draws something else.
    "simplecnn": DataSplits(
        pool="cifar10-train", eval_split="cifar10-test",
        n_calib=16_384, n_plan=10_000, calib_kind="randperm", calib_seed=0,
        why_n_plan="matched to the 10,000-image test split, so the "
                   "planning measurement is no noisier than the metric it predicts"),
    # ResNet-20. The planning slice matches the size of the evaluation split (the
    # CIFAR-10 test set), so the sensitivity table resolves differences as finely
    # as the metric it predicts; a noisier planning measurement would rank layers
    # by noise. The kind is `randperm`, not a prefix: `cifar._calibrate` shuffles
    # under `--calib-seed` and takes the first `n_calib`, so declaring a prefix
    # would put planning images inside the real calibration draw.
    "resnet20": DataSplits(
        pool="cifar10-train", eval_split="cifar10-test",
        n_calib=512, n_plan=10_000, calib_kind="randperm", calib_seed=0,
        why_n_plan="matched to the 10,000-image test split, so the planning "
                   "measurement is no noisier than the metric it predicts"),
    # YOLO-NAS-Pose-N. The planning slice keeps the sample size of a ranking
    # subset of the evaluation split, so that ranking on held-out training images
    # differs from ranking on the evaluation split in provenance alone.
    # The calibration draws are `listed`: the first blocks of a seeded order whose
    # content lies in the middle of 1,000 random draws
    # (`thesis/scripts/representative_draws.py`), because a block of consecutive
    # images need not hold people at the pool's rate.
    "yolo_nas_pose_n": DataSplits(
        pool="coco-train2017-keypoints", eval_split="coco-val2017-keypoints",
        n_calib=256, n_plan=1_024, calib_kind="listed", calib_seed=0,
        draws_file="calibration_draws_yolo_nas_pose_n.json",
        why_n_plan="enough images to rank the layers at an affordable cost"),
    # RF-DETR-Large. The pool is COCO `train2017` detection and the evaluation
    # split `val2017`; the planning slice is sized as the pose detector's, drawn
    # from the same corpus family.
    "rfdetr_large": DataSplits(
        pool="coco-train2017", eval_split="coco-val2017",
        n_calib=512, n_plan=1_024,
        why_n_plan="as YOLO-NAS-Pose-N's: the same corpus, a slice of the same "
                   "size drawn from training data"),
}


def get(model: str) -> DataSplits:
    """The frozen row for `model`, refusing an undeclared one.

    A missing row is a refusal, not a default: a silent fallback to the first N
    images of whatever split is at hand is the leak the data roles exist to
    prevent. Exits with `SystemExit`.
    """
    try:
        return SPLITS[model]
    except KeyError:
        raise SystemExit(
            f"no data-split row for {model!r}. Every model's calibration, "
            f"planning and evaluation roles are declared in "
            f"networks/splits.py, and a new model needs a row there before it "
            f"can draw either slice. Declared: "
            f"{sorted(SPLITS)}") from None


def _randperm(n_pool: int, seed: int) -> list[int]:
    """``torch.randperm(n_pool, manual_seed(seed))`` as a Python list.

    Factored out because it must reproduce `cifar._calibrate` exactly, and a second
    spelling of the same shuffle could silently diverge from it.
    """
    import torch

    g = torch.Generator().manual_seed(int(seed))
    return torch.randperm(int(n_pool), generator=g).tolist()


def frozen_order(model: str, n_pool: int) -> list[int]:
    """The model's frozen image order over the pool: an ordering, not a role.

    :func:`calibration_indices` is the calibration role and is capped at the
    frozen size; this is the sequence that role is a prefix of, and a caller
    needing held-out images past it (the calibration check, the propagation
    probes) takes them from here. The first ``n_calib`` entries are the
    calibration draw either way.
    """
    row = get(model)
    if row.calib_kind == "randperm":
        return _randperm(int(n_pool), row.calib_seed)
    if row.calib_kind == "listed":
        return _listed_order(model, int(n_pool))
    return list(range(int(n_pool)))


def listed_candidates(n_pool: int, planning: list[int], seed: int) -> list[int]:
    """The pool minus the planning slice in a seeded order; a `listed` model's
    candidate draws are its consecutive blocks. The one spelling of that order,
    shared with `scripts/representative_draws.py`."""
    plan = set(planning)
    rest = [i for i in range(int(n_pool)) if i not in plan]
    return [rest[j] for j in _randperm(len(rest), seed)]


_LISTED: dict[str, dict] = {}


def _listed_doc(model: str) -> dict:
    """The draws file of a `listed` model, read once and checked against its row."""
    if model not in _LISTED:
        import json
        from thesis.results_layout import inputs_dir
        row = get(model)
        path = inputs_dir(model) / row.draws_file
        if not row.draws_file or not path.is_file():
            raise SystemExit(f"{model}: calib_kind 'listed' needs its draws file {path}; "
                             "it is written by scripts/representative_draws.py.")
        doc = json.loads(path.read_text())
        if doc["model"] != model or int(doc["n_calib"]) != int(row.n_calib) \
                or len(doc["planning"]) != int(row.n_plan):
            raise SystemExit(f"{model}: the draws file {path.name} does not match the row "
                             "(model, n_calib or n_plan)")
        _LISTED[model] = doc
    return _LISTED[model]


def _listed_order(model: str, n_pool: int) -> list[int]:
    """The accepted blocks first (the protocol draw, then the replicates), then
    the rest of the candidate order; the planning slice is never in it."""
    doc = _listed_doc(model)
    if int(doc["n_pool"]) != int(n_pool):
        raise SystemExit(f"{model}: the draws file was made on a pool of "
                         f"{doc['n_pool']:,} images and the adapter reports {n_pool:,}")
    n = int(doc["n_calib"])
    order = listed_candidates(n_pool, doc["planning"], int(doc["seed"]))
    accepted = [int(b) for b in doc["accepted_blocks"]]
    blocks = [order[b * n:(b + 1) * n] for b in accepted]
    for r, blk in enumerate(blocks):
        if blk != [int(i) for i in doc["draws"][str(r)]]:
            raise SystemExit(f"{model}: draw {r} recomputed from the rule differs from the "
                             "draws file; the order is not the one the file was made with")
    taken = {i for blk in blocks for i in blk}
    return [i for blk in blocks for i in blk] + [i for i in order if i not in taken]


def calibration_order(model: str, n_pool: int, *, draw: int = 0) -> list[int]:
    """The order a calibration stream reads for draw `draw`.

    Draw 0 is the protocol's: :func:`frozen_order`, whose first ``n_calib``
    entries are the calibration draw and past which held-out readers draw. Every
    reported point estimate is measured on it.

    Draw ``r >= 1`` is a REPLICATE, measured only to price the choice of draw: the
    ``r``-th block of ``n_calib`` images in the frozen order that are in neither
    the protocol draw nor the planning slice. So every replicate is disjoint from
    the protocol draw, from the planning slice and from every other replicate,
    and it is exactly ``n_calib`` long. Exits with `SystemExit` when the pool
    cannot hold it, rather than shortening or overlapping a draw.
    """
    draw = int(draw)
    if draw == 0:
        return frozen_order(model, n_pool)
    if draw < 0:
        raise SystemExit(f"{model}: calibration draw {draw} is not a draw.")
    row = get(model)
    n_pool = int(n_pool)
    taken = set(calibration_indices(model, n_pool)) | set(planning_indices(model, n_pool))
    rest = [i for i in frozen_order(model, n_pool) if i not in taken]
    lo, hi = (draw - 1) * int(row.n_calib), draw * int(row.n_calib)
    if hi > len(rest):
        raise SystemExit(
            f"{model}: replicate calibration draw {draw} needs images {lo:,} to "
            f"{hi:,} of the {len(rest):,} that remain in {row.pool!r} outside the "
            f"protocol draw and the planning slice; the pool holds "
            f"{len(rest) // int(row.n_calib)} replicate(s).")
    return rest[lo:hi]


def calibration_indices(model: str, n_pool: int, *, n: int | None = None) -> list[int]:
    """The calibration draw's pool indices, in the order the adapter uses them.

    Three kinds, each reproducing what its adapter does:

      ``prefix``    ``range(n_calib)``, both detectors.
      ``randperm``  the first ``n_calib`` of ``torch.randperm(n_pool, calib_seed)``,
                    both CIFAR networks. Not sorted: the adapter consumes this
                    order, and only the set matters to disjointness.
      ``all``       the whole pool, which forbids a planning slice.

    `n` asks for a shorter draw than the frozen one: the prefix of the same
    ordering, which is what an adapter called with fewer batches takes, so it
    stays inside the frozen set and disjointness still holds. A longer draw, or a
    frozen draw larger than the pool, exits with `SystemExit`: a calibration size
    is frozen protocol.
    """
    row = get(model)
    n_pool = int(n_pool)
    frozen = n_pool if row.calib_kind == "all" else int(row.n_calib)
    if frozen > n_pool:
        raise SystemExit(
            f"{model}: the calibration draw asks for {frozen:,} images and the pool "
            f"{row.pool!r} holds {n_pool:,}. Refusing rather than silently "
            f"shortening the draw — a calibration size is frozen protocol "
            f"(docs/PROTOCOL.md §2).")
    if n is not None and int(n) > frozen:
        raise SystemExit(
            f"{model}: asked for {int(n):,} calibration images; the frozen draw is "
            f"{frozen:,} (docs/PROTOCOL.md §2). Raising it changes the protocol.")
    take = frozen if n is None else int(n)
    if row.calib_kind == "randperm":
        return _randperm(n_pool, row.calib_seed)[:take]
    if row.calib_kind == "listed":
        return _listed_order(model, n_pool)[:take]
    return list(range(take))


def planning_indices(model: str, n_pool: int, *, seed: int | None = None) -> list[int]:
    """The held-out planning slice's pool indices, sorted ascending.

    Drawn from ``pool \\ calibration`` under :data:`SPLIT_SEED`, so disjointness
    from the calibration draw holds by construction. Returns ``[]`` for a model
    with no planning slice.

    `seed` exists so a replicate slice can be drawn to price the choice of slice.
    It defaults to the frozen protocol seed, which every reported number uses; a
    run that overrides it must say so. Exits with `SystemExit` if the pool minus
    the calibration draw is smaller than the slice.
    """
    row = get(model)
    if row.n_plan == 0:
        return []
    n_pool = int(n_pool)
    if row.calib_kind == "listed":
        # The frozen slice the file carries, never redrawn: the calibration draw
        # changed, the planning images did not.
        if seed is not None and int(seed) != SPLIT_SEED:
            raise SystemExit(f"{model}: a replicate planning slice is not defined for "
                             "the 'listed' kind")
        doc = _listed_doc(model)
        if int(doc["n_pool"]) != n_pool:
            raise SystemExit(f"{model}: the draws file was made on a pool of "
                             f"{doc['n_pool']:,} images, not {n_pool:,}")
        return sorted(int(i) for i in doc["planning"])
    # The set of the frozen draw, whatever order the adapter takes it in. Under
    # `randperm` it is scattered through the pool rather than sitting at the front,
    # so excluding a prefix would leave calibration images in the planning slice.
    calib = set(calibration_indices(model, n_pool))
    remaining = [i for i in range(n_pool) if i not in calib]
    if len(remaining) < row.n_plan:
        raise SystemExit(
            f"{model}: the planning slice asks for {row.n_plan:,} images and "
            f"{len(remaining):,} remain in {row.pool!r} after the "
            f"{len(calib):,}-image calibration draw.")
    # torch rather than `random`: a seeded `torch.randperm` is the permutation the
    # rest of the package already uses for its controls, so one seeding discipline
    # covers the selection panel's `random` stream and this.
    import torch

    g = torch.Generator().manual_seed(int(SPLIT_SEED if seed is None else seed))
    perm = torch.randperm(len(remaining), generator=g)[: row.n_plan]
    return sorted(remaining[int(i)] for i in perm)


def planning_digest(model: str, n_pool: int, *, seed: int | None = None) -> str:
    """A 12-hex digest of the realised planning slice: which images, not which role.

    "Measured on the planning split" is a claim about provenance, and it is only
    checkable if the plan file records the slice itself, so that a later run can
    prove it used the same images rather than as many others drawn the same way.
    An empty slice gives ``""``: a model that allocates nothing has nothing to
    record.
    """
    import hashlib

    idx = planning_indices(model, n_pool, seed=seed)
    if not idx:
        return ""
    payload = f"{model}|{int(n_pool)}|{int(SPLIT_SEED if seed is None else seed)}|" \
              + ",".join(str(i) for i in idx)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def assert_valid(model: str, n_pool: int, *, seed: int | None = None) -> dict:
    """Check the model's three roles and return them for a run log.

    Asserts, in order:

      1. the pool is not the evaluation split, refused by name. This is a
         declaration check: it cannot certify that two upstream corpora are
         disjoint, only that the model does not draw its plan from the split it
         reports on;
      2. a model calibrating on the whole pool declares no planning slice;
      3. both draws fit in the pool and are exactly their frozen sizes;
      4. calibration ∩ planning = ∅.

    Checks 1, 2 and 4 exit with `SystemExit`; check 3 is an `assert`.

    Returns ``{'model', 'pool', 'eval_split', 'n_pool', 'n_calib', 'n_plan',
    'split_seed', 'why_n_plan', 'calib_kind', 'planning_sha256'}``: the row a run
    log records beside the checkpoint's md5, and the provenance record a plan file
    carries.
    """
    row = get(model)
    if row.pool == row.eval_split:
        raise SystemExit(
            f"{model}: pool and evaluation split are both {row.pool!r}. A "
            f"plan chosen on the split it is scored on reports its own selection "
            f"(docs/PROTOCOL.md §2.6).")
    if row.calib_kind == "all" and row.n_plan:
        raise SystemExit(
            f"{model}: calibrates on the whole pool {row.pool!r} yet declares a "
            f"{row.n_plan}-image planning slice. There is nothing left to hold "
            f"out; a model in this position must allocate nothing.")
    calib = calibration_indices(model, n_pool)
    plan = planning_indices(model, n_pool, seed=seed)
    expected_calib = int(n_pool) if row.calib_kind == "all" else int(row.n_calib)
    assert len(calib) == expected_calib, (
        f"{model}: calibration draw is {len(calib)}, frozen at {expected_calib}")
    assert len(plan) == int(row.n_plan), (
        f"{model}: planning slice is {len(plan)}, frozen at {row.n_plan}")
    overlap = set(calib) & set(plan)
    if overlap:
        raise SystemExit(
            f"{model}: {len(overlap)} image(s) are in BOTH the calibration draw "
            f"and the planning slice (e.g. {sorted(overlap)[:5]}). The repair "
            f"would then be fitted on images the plan was chosen on.")
    return {"model": model, "pool": row.pool, "eval_split": row.eval_split,
            "n_pool": int(n_pool), "n_calib": len(calib), "n_plan": len(plan),
            "calib_kind": row.calib_kind,
            "split_seed": int(SPLIT_SEED if seed is None else seed),
            # Which images, not just how many: the only form of this record a
            # later run can check itself against.
            "planning_sha256": planning_digest(model, n_pool, seed=seed),
            "why_n_plan": row.why_n_plan}


def describe(model: str) -> str:
    """One line for a run log or a driver's banner."""
    row = get(model)
    plan = (f"planning {row.n_plan:,} @ seed {SPLIT_SEED}" if row.n_plan
            else "planning NONE (allocates nothing)")
    return (f"{model}: calibration {row.n_calib:,} ({row.calib_kind}) from "
            f"{row.pool}; {plan}; evaluation on {row.eval_split}")


#: The two data roles a cell may be evaluated on. `planning` is not a smaller
#: evaluation split but a different corpus (the training pool), and a metric read
#: on it is never a reported metric (`docs/PROTOCOL.md` §2.6).
EVAL_ROLES: tuple[str, ...] = ("evaluation", "planning")


def eval_role_split(model: str, role: str) -> str:
    """The dataset split a given evaluation `role` reads, refusing an impossible one.

    The one place the mapping from role to corpus is written down, so an adapter
    cannot quietly answer "planning" with evaluation images. An unknown role, or
    "planning" on a model with no planning slice, exits with `SystemExit` rather
    than falling back to the evaluation split, since that fallback is exactly the
    leak (`docs/PROTOCOL.md` §2.6).
    """
    if role not in EVAL_ROLES:
        raise SystemExit(f"unknown evaluation role {role!r}; expected one of "
                         f"{list(EVAL_ROLES)}.")
    row = get(model)
    if role == "evaluation":
        return row.eval_split
    if not row.n_plan:
        raise SystemExit(
            f"{model} declares NO planning slice (splits.py: n_plan=0), so it "
            f"cannot be evaluated on one. That is the protocol and not a gap: "
            f"this model allocates nothing, so it was never exposed to the "
            f"oracle-selection defect the planning role exists to remove "
            f"(docs/PROTOCOL.md §2.2, §5.2). Refusing rather than falling back "
            f"to {row.eval_split!r}, which would be that defect.")
    return row.pool
