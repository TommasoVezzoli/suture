"""
===============================================================================
File:               test_splits.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Pins `networks.splits` — the calibration / planning /
                    evaluation roles and their disjointness
                    (`docs/PROTOCOL.md` §5.2).

                    The property under test is not "the function returns a list".
                    It is that the planning slice cannot overlap the calibration
                    draw, that the split seed does not vary with the checkpoint
                    seed, and that a model calibrating on its whole pool is
                    refused a planning slice — the three ways this could quietly
                    reintroduce the oracle-selection defect it exists to remove.
===============================================================================
"""

from __future__ import annotations

import pytest

from networks import splits as S


@pytest.fixture
def no_plan_model():
    """A synthetic row declaring no planning slice, registered and removed.

    Each of the four networks declares one, and the rules for a network that does
    not still hold.
    """
    name = "_no_plan_probe"
    S.SPLITS[name] = S.DataSplits(
        pool="p", eval_split="e", n_calib=10, n_plan=0, calib_kind="all",
        why_n_plan="synthetic: pins the slice-less rules")
    try:
        yield name
    finally:
        S.SPLITS.pop(name, None)


# ---------------------------------------------------------------------------
# The frozen table
# ---------------------------------------------------------------------------
def test_every_declared_model_has_a_pool_that_is_not_its_evaluation_split():
    for name, row in S.SPLITS.items():
        assert row.pool != row.eval_split, name
        assert row.why_n_plan, f"{name} declares no reason for its planning size"


def test_an_undeclared_model_is_refused_not_defaulted():
    with pytest.raises(SystemExit, match="no data-split row"):
        S.get("no_such_model")


# ---------------------------------------------------------------------------
# Disjointness
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model,n_pool", [
    ("simplecnn", 50_000),
    ("resnet20", 50_000),
    ("yolo_nas_pose_n", 118_287),
    ("rfdetr_large", 118_287),
])
def test_calibration_and_planning_are_disjoint(model, n_pool):
    calib = S.calibration_indices(model, n_pool)
    plan = S.planning_indices(model, n_pool)
    assert not set(calib) & set(plan)
    # Only a `prefix` draw has this shape.
    if S.get(model).calib_kind == "prefix":
        assert calib == list(range(len(calib)))
        assert min(plan) >= len(calib)
    assert len(plan) == S.get(model).n_plan
    assert plan == sorted(plan)


@pytest.mark.parametrize("model,n_pool", [
    ("simplecnn", 50_000), ("resnet20", 50_000), ("yolo_nas_pose_n", 118_287),
    ("rfdetr_large", 118_287),
])
def test_assert_valid_returns_the_row_a_run_log_records(model, n_pool):
    row = S.assert_valid(model, n_pool)
    assert row["model"] == model
    assert row["split_seed"] == S.SPLIT_SEED
    assert row["n_plan"] == S.get(model).n_plan
    assert row["pool"] != row["eval_split"]


# ---------------------------------------------------------------------------
# The seed is the protocol's, not the checkpoint's
# ---------------------------------------------------------------------------
def test_the_planning_slice_is_identical_across_calls():
    a = S.planning_indices("resnet20", 50_000)
    b = S.planning_indices("resnet20", 50_000)
    assert a == b


def test_the_planning_slice_takes_no_checkpoint_seed():
    """ResNet-20's three checkpoints must share one slice.

    Load-bearing: a per-checkpoint slice would confound the between-checkpoint
    spread — which A5 measures and reports — with a between-slice one.
    """
    import inspect
    sig = inspect.signature(S.planning_indices)
    # `seed` exists only to price the choice of slice, and defaults to the frozen
    # protocol seed; there is no per-model or per-checkpoint seed anywhere.
    assert sig.parameters["seed"].default is None
    assert S.planning_indices("resnet20", 50_000) == \
        S.planning_indices("resnet20", 50_000, seed=None)


def test_an_override_seed_gives_a_different_slice_of_the_same_size():
    base = S.planning_indices("resnet20", 50_000)
    other = S.planning_indices("resnet20", 50_000, seed=1)
    assert len(base) == len(other)
    assert base != other


# ---------------------------------------------------------------------------
# SimpleCNN's row, and the whole-pool rule
# ---------------------------------------------------------------------------
def test_simplecnn_holds_out_a_planning_slice():
    row = S.get("simplecnn")
    assert row.calib_kind == "randperm"
    assert (row.n_calib, row.n_plan, row.calib_seed) == (16_384, 10_000, 0)
    plan = S.planning_indices("simplecnn", 50_000)
    calib = S.calibration_indices("simplecnn", 50_000)
    assert len(plan) == 10_000 and len(calib) == 16_384
    assert not (set(plan) & set(calib))
    # The two CIFAR networks have different planning slices, each drawn from the
    # images its own calibration leaves. They share the calibration order, so
    # ResNet-20's draw is a prefix of SimpleCNN's.
    resnet_plan = S.planning_indices("resnet20", 50_000)
    assert plan != resnet_plan
    assert 0 < len(set(plan) & set(resnet_plan)) < 10_000
    assert set(S.calibration_indices("resnet20", 50_000)) <= set(calib)


def test_whole_pool_calibration_plus_a_planning_slice_is_refused():
    """The combination is arithmetically impossible and is refused as such."""
    bad = S.DataSplits(pool="p", eval_split="e", n_calib=10, n_plan=5,
                       calib_kind="all", why_n_plan="x")
    S.SPLITS["_bad_all_plus_plan"] = bad
    try:
        with pytest.raises(SystemExit, match="nothing left to hold out"):
            S.assert_valid("_bad_all_plus_plan", 10)
    finally:
        del S.SPLITS["_bad_all_plus_plan"]


def test_a_pool_equal_to_the_evaluation_split_is_refused():
    """A plan must never be chosen on the split it is scored on."""
    bad = S.DataSplits(pool="coco-val2017", eval_split="coco-val2017",
                       n_calib=4, n_plan=8, why_n_plan="x")
    S.SPLITS["_bad_same_split"] = bad
    try:
        with pytest.raises(SystemExit, match="reports its own selection"):
            S.assert_valid("_bad_same_split", 100)
    finally:
        del S.SPLITS["_bad_same_split"]


# ---------------------------------------------------------------------------
# A pool too small is refused, never silently shortened
# ---------------------------------------------------------------------------
def test_a_short_pool_is_refused_not_truncated():
    with pytest.raises(SystemExit, match="Refusing rather than silently"):
        S.calibration_indices("resnet20", 100)


def test_a_pool_that_cannot_hold_both_draws_is_refused():
    with pytest.raises(SystemExit, match="remain in"):
        S.planning_indices("resnet20", 5_000)


# ---------------------------------------------------------------------------
# The declared calibration draw is the one the adapter takes
# ---------------------------------------------------------------------------
def test_the_cifar_networks_declare_the_randperm_they_draw():
    """The regression this exists for.

    `splits.py` originally declared *every* calibration draw a prefix.
    `cifar._calibrate` has always drawn `torch.randperm(len(pool), seed)[:n]`, so
    the declaration described images the adapter does not use and the planning
    slice overlapped the real draw in 25 images. The test is not "randperm is
    used" — it is that this module reproduces the adapter's own spelling.
    """
    import torch

    row = S.get("resnet20")
    assert row.calib_kind == "randperm"
    g = torch.Generator().manual_seed(row.calib_seed)
    historical = torch.randperm(50_000, generator=g)[: row.n_calib].tolist()
    assert S.calibration_indices("resnet20", 50_000) == historical


def test_the_planning_slice_avoids_the_actual_draw_not_a_prefix():
    """0 overlap, where the prefix declaration left 25."""
    calib = set(S.calibration_indices("resnet20", 50_000))
    assert not calib & set(S.planning_indices("resnet20", 50_000))
    # And it really is scattered — a prefix would make the test vacuous.
    assert max(calib) > 1_000


def test_a_shorter_calibration_draw_stays_inside_the_frozen_set():
    """An adapter called with fewer batches must not leave the frozen draw.

    Otherwise a small run would calibrate on images the planning slice contains.
    """
    frozen = set(S.calibration_indices("resnet20", 50_000))
    n_calib = S.get("resnet20").n_calib
    for n in (1, 32, n_calib // 2, n_calib):
        assert set(S.calibration_indices("resnet20", 50_000, n=n)) <= frozen
    with pytest.raises(SystemExit, match="frozen draw is"):
        S.calibration_indices("resnet20", 50_000, n=n_calib + 1)


def test_rfdetr_is_still_a_prefix():
    assert S.get("rfdetr_large").calib_kind == "prefix"
    assert S.calibration_indices("rfdetr_large", 118_287) == list(range(S.get("rfdetr_large").n_calib))


# ---------------------------------------------------------------------------
# YOLO-NAS-Pose-N's listed draws, chosen on their content
# ---------------------------------------------------------------------------
def test_yolo_listed_draws_keep_the_planning_slice_every_plan_was_chosen_on():
    assert S.get("yolo_nas_pose_n").calib_kind == "listed"
    assert S.planning_digest("yolo_nas_pose_n", 118_287) == "4b3476cc7dd9"


def test_yolo_listed_draws_are_disjoint_and_match_the_file():
    import json
    from thesis.results_layout import inputs_dir
    m, N = "yolo_nas_pose_n", 118_287
    doc = json.loads((inputs_dir(m) / S.get(m).draws_file).read_text())
    n = S.get(m).n_calib
    draws = [S.calibration_indices(m, N)] + [S.calibration_order(m, N, draw=r) for r in (1, 2)]
    for r, d in enumerate(draws):
        assert d == doc["draws"][str(r)] and len(d) == n
    plan = set(S.planning_indices(m, N))
    sets = [set(d) for d in draws]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert not any(s & plan for s in sets)
    # The held-out tail past the protocol draw (the propagation probes) starts
    # with the replicates and never reaches a planning image.
    order = S.frozen_order(m, N)
    assert order[:n] == draws[0] and not set(order) & plan


def test_yolo_listed_draws_refuse_another_pool():
    with pytest.raises(SystemExit, match="pool of"):
        S.calibration_indices("yolo_nas_pose_n", 118_000)


# ---------------------------------------------------------------------------
# The provenance record: which images, not only which role
# ---------------------------------------------------------------------------
def test_the_planning_digest_names_the_slice_not_the_role(no_plan_model):
    a = S.planning_digest("resnet20", 50_000)
    assert a and a == S.planning_digest("resnet20", 50_000)
    # A different slice drawn the same way must not share the record.
    assert a != S.planning_digest("resnet20", 50_000, seed=1)
    assert a != S.planning_digest("yolo_nas_pose_n", 118_287)
    # The two CIFAR networks draw different slices, so the digests differ on the
    # images as well as on the model name.
    b = S.planning_digest("simplecnn", 50_000)
    assert b and b != a
    assert S.planning_indices("simplecnn", 50_000) \
        != S.planning_indices("resnet20", 50_000)
    # A model with no slice has nothing to record.
    assert S.planning_digest(no_plan_model, 100) == ""


def test_assert_valid_carries_the_digest_for_a_run_log():
    row = S.assert_valid("resnet20", 50_000)
    assert row["planning_sha256"] == S.planning_digest("resnet20", 50_000)
    assert row["calib_kind"] == "randperm"


# ---------------------------------------------------------------------------
# role -> corpus, and the refusal that is the whole point
# ---------------------------------------------------------------------------
def test_the_evaluation_role_reads_the_evaluation_split():
    assert S.eval_role_split("resnet20", "evaluation") == "cifar10-test"
    assert S.eval_role_split("yolo_nas_pose_n", "evaluation") \
        == "coco-val2017-keypoints"


def test_the_planning_role_reads_the_TRAINING_pool():
    """Not a smaller evaluation split — a different corpus."""
    assert S.eval_role_split("resnet20", "planning") == "cifar10-train"
    assert S.eval_role_split("yolo_nas_pose_n", "planning") \
        == "coco-train2017-keypoints"


def test_a_model_without_a_planning_slice_is_refused_not_given_the_eval_split(
        no_plan_model):
    with pytest.raises(SystemExit, match="cannot be evaluated on one"):
        S.eval_role_split(no_plan_model, "planning")


def test_an_unknown_role_is_refused():
    with pytest.raises(SystemExit, match="unknown evaluation role"):
        S.eval_role_split("resnet20", "val")


@pytest.mark.needs("cifar10")
def test_routing_the_adapter_through_splits_did_not_move_either_cifar_draw():
    """Both draws are the first images of `torch.randperm` at seed 0."""
    import torch

    from networks.cifar import _calibrate, _dataset

    for key in ("simplecnn", "resnet20"):
        ds = _dataset(key, train=True)
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(ds), generator=g)[:64].tolist()
        want = [torch.stack([ds[j][0] for j in idx[i:i + 32]])
                for i in range(0, 64, 32)]
        got = _calibrate(key, n_batches=2, batch_size=32, seed=0, device="cpu")
        assert len(got) == len(want)
        assert all(torch.equal(a, b) for a, b in zip(got, want)), key


# --- replicate calibration draws ----------------------------------------------

@pytest.mark.parametrize("model, n_pool", [("resnet20", 50_000), ("yolo_nas_pose_n", 118_287),
                                           ("rfdetr_large", 118_287)])
def test_replicate_draws_are_disjoint_from_the_protocol_draw_the_slice_and_each_other(
        model, n_pool):
    """A replicate prices the choice of draw only if it shares no image with the draw it
    replicates, with the planning slice the plan was chosen on, or with another replicate."""
    calib = set(S.calibration_indices(model, n_pool))
    plan = set(S.planning_indices(model, n_pool))
    d1 = S.calibration_order(model, n_pool, draw=1)
    d2 = S.calibration_order(model, n_pool, draw=2)
    n = S.get(model).n_calib
    assert len(d1) == len(d2) == n
    assert not set(d1) & calib and not set(d1) & plan
    assert not set(d2) & calib and not set(d2) & plan and not set(d1) & set(d2)


@pytest.mark.parametrize("model, n_pool", [("simplecnn", 50_000), ("rfdetr_large", 118_287)])
def test_draw_zero_is_the_frozen_order_so_no_protocol_number_moves(model, n_pool):
    assert S.calibration_order(model, n_pool) == S.frozen_order(model, n_pool)
    assert S.calibration_order(model, n_pool, draw=0) == S.frozen_order(model, n_pool)


def test_a_replicate_the_pool_cannot_hold_is_refused_not_shortened():
    """SimpleCNN: 50,000 - 16,384 - 10,000 leaves room for exactly one replicate."""
    assert len(S.calibration_order("simplecnn", 50_000, draw=1)) == 16_384
    with pytest.raises(SystemExit, match="holds 1 replicate"):
        S.calibration_order("simplecnn", 50_000, draw=2)
    with pytest.raises(SystemExit, match="not a draw"):
        S.calibration_order("resnet20", 50_000, draw=-1)
