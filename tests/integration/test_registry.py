"""
===============================================================================
File:               test_registry.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The gates the ladder's generalisation must not lose
                    (`docs/PROTOCOL.md`, A1).

                    Every test here pins an invariant that is SILENT when it
                    breaks — a mis-cut layer that still forwards, a second
                    evaluation in a dirty interpreter, a BatchNorm buffer moved
                    by a calibration pass, a decomposition whose two algebraic
                    routes have quietly diverged. None of them pin a number.
===============================================================================
"""

from __future__ import annotations

import re

import pytest
import torch
import torch.nn as nn

from suture.adapters import registry as R
from suture.algo import discovery as D
from suture.engine.decomposition import ROUTE_GAP_GATE
from tests.integration import toy_registry_model as toy

ADAPTER = "tests.integration.toy_registry_model"


# ---------------------------------------------------------------------------
# The prunable set
# ---------------------------------------------------------------------------
def test_trace_excludes_the_residual_pair_and_the_terminal_head():
    """Only `conv1` is independently cuttable; the rest are named, not dropped."""
    model = toy.build()
    candidates, rejected = D.trace_candidates(model, toy.INPUT_SIZE)
    assert [c["conv_name"] for c in candidates] == ["conv1"]
    reasons = {r["conv_name"]: r["reason"] for r in rejected}
    assert "sum_coupled" in reasons["conv2"]
    assert "sum_coupled" in reasons["conv3"]


def test_the_clean_pair_carries_its_wiring_and_its_sibling_batchnorm():
    model = toy.build()
    candidates, _ = D.trace_candidates(model, toy.INPUT_SIZE)
    item = candidates[0]
    assert [e["name"] for e in item["next_layer_names"]] == ["conv2"]
    assert item["post_bn_name"] == "bn1"
    assert item["c_out"] == model.conv1.out_channels


def test_prune_then_forward_rejects_wiring_the_tracer_would_have_accepted():
    """The admission test is the forward pass, not the blocker list.

    `conv2` feeds `conv3` *and* the residual `+`. A candidate that names only
    `conv3` looks perfectly well-formed — one producer, one conv consumer — and
    the surgery accepts it. The add is where it dies, and nothing before the
    forward pass can see that.
    """
    model = toy.build()
    forged = [{"conv_name": "conv2", "next_layer_names": ["conv3"],
               "post_bn_name": "bn2", "c_out": model.conv2.out_channels}]
    admitted, rejected = D.admit_prunable(model, forged, toy.INPUT_SIZE,
                                          probe_ratio=0.5)
    assert admitted == []
    assert rejected[0]["conv_name"] == "conv2"
    assert rejected[0]["reason"]          # carries the exception text


def test_admission_does_not_touch_the_live_model():
    model = toy.build()
    before = {n: p.clone() for n, p in model.named_parameters()}
    candidates, _ = D.trace_candidates(model, toy.INPUT_SIZE)
    D.admit_prunable(model, candidates, toy.INPUT_SIZE, probe_ratio=0.5)
    assert model.conv1.out_channels == before["conv1.weight"].shape[0]
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]), n


# ---------------------------------------------------------------------------
# One cell = one process = one evaluation
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dense_cell():
    return R.run_cell_in_fresh_process("_toy", metric="l2", adapter_module=ADAPTER, ridge_form="absolute")


def test_the_dense_cell_reports_a_metric_with_its_cost(dense_cell):
    assert dense_cell["ok"] is True
    assert dense_cell["metric_name"] == "accuracy"
    assert dense_cell["metric"] == pytest.approx(1.0)     # it IS the reference
    assert dense_cell["params"] > 0
    assert dense_cell["macs_conv"] > 0 and dense_cell["macs_full"] > 0
    assert dense_cell["n_layers"] == 0


def test_a_repaired_cell_reports_the_two_route_gap_under_its_gate(dense_cell):
    """The decomposition's two algebraic routes must agree, or the row is void.

    `scripts/e1_decomposition.py` gates its whole moments stage on this; the
    generalisation returns it on every repaired cell so no driver can report a
    metric without it.
    """
    plan = [dict(it, ratio=0.5) for it in toy.SPEC.prunable_set(toy.build())]
    res = R.run_cell_in_fresh_process("_toy", metric="l2", plan=plan, arm="full",
                                      adapter_module=ADAPTER, ridge_form="absolute")
    assert res["n_layers"] == 1 and res["n_consumers"] >= 1
    assert res["params"] < dense_cell["params"]
    assert res["route_gap_max"] is not None
    assert res["route_gap_max"] < ROUTE_GAP_GATE
    assert res["route_gap_ok"] is True


def test_the_cell_repairs_under_the_ridge_form_it_is_given():
    """The form reaches the child's solve: each consumer row records the λ it
    resolved to, which is the coefficient itself only under the absolute form."""
    plan = [dict(it, ratio=0.5) for it in toy.SPEC.prunable_set(toy.build())]
    lam = {}
    for form in ("absolute", "relative"):
        res = R.run_cell_in_fresh_process("_toy", metric="l2", plan=plan, arm="full", l2=0.05,
                                          ridge_form=form, adapter_module=ADAPTER)
        lam[form] = {row["consumer"]: row["ridge_lambda"] for row in res["consumers"]}
    assert lam["absolute"] and all(v == 0.05 for v in lam["absolute"].values())
    assert all(abs(v - 0.05) > 1e-6 for v in lam["relative"].values())


def test_the_zero_shot_arm_reports_no_gap_because_it_computes_no_decomposition():
    plan = [dict(it, ratio=0.5) for it in toy.SPEC.prunable_set(toy.build())]
    res = R.run_cell_in_fresh_process("_toy", metric="l2", plan=plan, arm="none",
                                      adapter_module=ADAPTER, ridge_form="absolute")
    assert res["route_gap_max"] is None and res["route_gap_ok"] is None


def test_every_arm_shares_the_keep_set_so_only_the_write_back_differs(dense_cell):
    """Same cut, five write-backs: the parameter count cannot move between arms."""
    plan = [dict(it, ratio=0.5) for it in toy.SPEC.prunable_set(toy.build())]
    counts = {}
    for arm in ("none", "mean_shift", "full"):
        res = R.run_cell_in_fresh_process("_toy", metric="l2", plan=plan, arm=arm,
                                          adapter_module=ADAPTER, ridge_form="absolute")
        counts[arm] = res["params"]
    # 'none' adds no compensation bias; the repaired arms add one per consumer,
    # which is the only difference.
    assert counts["mean_shift"] == counts["full"]
    assert counts["none"] <= counts["full"]


def test_a_broken_plan_surfaces_as_a_failure_not_as_a_number():
    bad = [{"conv_name": "no_such_conv", "next_layer_names": ["conv2"],
            "ratio": 0.5}]
    with pytest.raises(RuntimeError):
        R.run_cell_in_fresh_process("_toy", metric="l2", plan=bad, arm="full",
                                    adapter_module=ADAPTER, ridge_form="absolute")


def test_a_train_mode_norm_layer_is_refused_before_anything_is_measured():
    """The BatchNorm guard, from the other side: a dirty model must not evaluate."""
    from suture.utils import bn_stats
    model = toy.build()
    model.bn1.train()
    with pytest.raises(Exception):
        bn_stats.assert_all_eval(model)


# ---------------------------------------------------------------------------
# The registry itself
# ---------------------------------------------------------------------------
def test_the_four_networks_are_registered():
    names = R.available()
    for expected in ("simplecnn", "resnet20", "yolo_nas_pose_n", "rfdetr_large"):
        assert expected in names


def test_the_transformer_is_wired(tmp_path):
    """RF-DETR-Large's adapters are filled.

    No checkpoint is touched: `build` raises a *named* FileNotFoundError rather
    than a partial load when the hub cache is empty. What is asserted is the
    wiring: `notes` refuses a cross-ledger difference and points at the one place
    the baseline lives, and `post_bn_fn` is None because no module carries
    running statistics.
    """
    spec = R.get("rfdetr_large")
    assert spec.metric_name == "AP"
    # The refusal must be in `notes`, and the number must NOT be: a baseline
    # copied into apparatus is one that gets quoted without having been
    # re-derived, and it goes stale in silence.
    assert "results_final/RESULTS.md" in spec.notes
    assert "never differenced" in spec.notes
    assert not re.search(r"0\.\d{4}", spec.notes)
    # `post_bn_fn=None` is what makes `--varcorr-sigma bn` RAISE in
    # `repair_plan_sequential` instead of silently falling back to 'captured'.
    assert spec.post_bn_fn is None
    assert spec.input_size == (1, 3, 704, 704)
    for adapter in (spec.build, spec.calibrate, spec.evaluate, spec.prunable_set):
        assert adapter.__module__ == "networks.rfdetr_large.adapter"

    from networks.rfdetr_large import adapter as rfdetr
    with pytest.raises(FileNotFoundError, match="hub cache|missing"):
        rfdetr.build(weights_path=str(tmp_path / "not-a-checkpoint.pth"))


def test_the_checkpoint_is_pinned_to_its_config_and_native_grid():
    """Two published checkpoints are called "RF-DETR-Large" and differ.

    `rf-detr-large-2026.pth` is `RFDETRLargeConfig` (ViT-S/384, single P4
    projector); `rf-detr-large.pth` is `RFDETRLargeDeprecatedConfig` (ViT-B/768,
    P3+P5, a different convolution graph). A filename does not say which, so the
    config name is pinned beside the file, and the md5 is the one the `rfdetr`
    package itself publishes. The input must be the checkpoint's own grid.
    """
    import os

    from networks.rfdetr_large import adapter as rfdetr

    assert os.path.basename(rfdetr.WEIGHTS) == "rf-detr-large-2026.pth"
    assert rfdetr.CONFIG == "RFDETRLargeConfig"
    assert rfdetr.CHECKPOINT_MD5 == "5cb72153541cbcb9aa6efa26222acc75"
    assert rfdetr.INPUT_PX % 16 == 0 and rfdetr.INPUT_PX // 16 == 44


def test_the_transformer_adapter_refuses_a_batchnorm_model():
    """`assert_no_batchnorm` reads the model instead of assuming.

    It must fail if the architecture ever gains a BatchNorm, since
    `post_bn_fn=None` would then be wrong rather than merely conservative. Tested
    against a model that has one, because a check that can only pass is not one.
    """
    import torch.nn as nn

    from networks.rfdetr_large.adapter import assert_no_batchnorm

    assert assert_no_batchnorm(nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 4))) == 0
    with pytest.raises(AssertionError, match="running_mean"):
        assert_no_batchnorm(nn.Sequential(nn.BatchNorm2d(4)))


def test_an_unknown_model_names_the_known_ones():
    with pytest.raises(KeyError, match="simplecnn"):
        R.get("not_a_model")


def test_importing_the_registry_does_not_pull_super_gradients():
    """The CIFAR networks do not need the detector's package.

    Checked in a subprocess: this interpreter has almost certainly imported it
    already for another test.
    """
    import subprocess
    import sys
    out = subprocess.run(
        [sys.executable, "-c",
         "import sys, suture.adapters.registry as r; "
         "print('super_gradients' in sys.modules)"],
        capture_output=True, text=True, cwd=str(_repo_root()))
    assert out.stdout.strip().endswith("False"), out.stdout + out.stderr


def _repo_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[2]


def test_the_adapter_default_draw_matches_the_frozen_row():
    """A driver that passes no `--calib-batches` falls back to the ADAPTER.

    So `default_calib_batches * default_calib_batch` must equal the model's frozen
    `splits.py` `n_calib`, or the row declares one draw and every cell silently
    takes another.

    The sizes differ between networks: SimpleCNN needs 16,384 images because its
    flattened `conv2 -> fc1` consumer gives one Gram row per image, where a
    convolution gives one per spatial position.
    """
    from suture.adapters import registry as R
    from networks import splits as S

    checked = 0
    for name in R.available():
        try:
            row = S.get(name)
        except SystemExit:
            continue                      # no declared row: nothing to agree with
        spec = R.get(name)
        drawn = spec.default_calib_batches * spec.default_calib_batch
        assert drawn == row.n_calib, (
            f"{name}: adapter default draws {drawn:,} images but the frozen row "
            f"declares n_calib={row.n_calib:,}")
        checked += 1
    assert checked >= 4, f"only {checked} models checked; the guard is not covering"


@pytest.mark.needs("simplecnn", "cifar10")
def test_the_selector_panel_blocks_tile_the_gram_exactly():
    """`k_per_channel * span_length` must equal the Gram's `d_in`.

    The greedy indexes the Gram in blocks of `k_per_channel`, `span_length` of
    them. If the block size is wrong the blocks no longer tile the Gram and the
    greedy ranks the wrong rows without failing: on SimpleCNN's flattened
    `conv2 -> fc1`, a block of one would rank the 64 features of channel 0 alone.
    """
    from suture.adapters import registry as R
    from suture.engine.selection import _consumer_grams

    spec = R.get("simplecnn")
    model = spec.build(device="cpu")
    calib = spec.calibrate(n_batches=1, batch_size=8, device="cpu")

    seen_fold = False
    for item in spec.prunable_set(model, device="cpu"):
        for c in _consumer_grams(model, item, calib, device="cpu"):
            span_len = int(c["span"][1])
            assert c["k_per_channel"] * span_len == int(c["accumulator"].d_in), (
                f"{item['conv_name']}: {c['k_per_channel']} x {span_len} != "
                f"{c['accumulator'].d_in}")
            if c["k_per_channel"] == 64:
                seen_fold = True
    assert seen_fold, "conv2 -> fc1 must report k_per_channel = 64 (the 8x8 fold)"


@pytest.mark.needs("simplecnn")
def test_the_plan_cost_prices_a_folded_edge_by_the_BLOCK():
    """One removed producer channel costs a folded consumer `kh*kw` inputs.

    The allocator budgets against this number, so it must equal what the surgery
    actually leaves, so this asserts against a hand-computed parameter count.
    """
    from suture.adapters import registry as R
    from suture.utils.flops import realized_plan_cost

    spec = R.get("simplecnn")
    model = spec.build(device="cpu")
    admitted = {e["conv_name"]: e for e in spec.prunable_set(model, device="cpu")}
    # conv1 28/32, conv2 24/64, fc1 80/128, fc2 40/64
    plan, keeps = [], {"conv1": 28, "conv2": 24, "fc1": 80, "fc2": 40}
    for name, k in keeps.items():
        item = dict(admitted[name])
        item["keep_count"] = k
        plan.append(item)

    cost = realized_plan_cost(model, plan, input_size=spec.input_size, device="cpu")
    # conv1 28*28 + conv2 24*253 + fc1 80*(24*64)+80 + fc2 40*80+40 + fc3 10*40+10
    want = 28 * 28 + 24 * 253 + (80 * (24 * 64) + 80) + (40 * 80 + 40) + (10 * 40 + 10)
    assert want == 133_466
    assert cost["params_final"] == want, (
        f"folded edge mis-priced: {cost['params_final']} != {want}; a conv2 channel "
        f"owns 64 of fc1's inputs, not 1")
