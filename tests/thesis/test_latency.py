"""
===============================================================================
File:               test_latency.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The latency readout's summary and output comparison, and the
                    ONNX Runtime half's gates: a graph's outputs are checked
                    against the reference, and a requested CUDA provider that
                    is not active is a failure, never a silent CPU timing.
===============================================================================
"""
from __future__ import annotations

import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / "thesis"
sys.path.insert(0, str(ROOT))

from suture.utils.latency import (  # noqa: E402
    aggregate, compare, paired_summary, summarise, time_calls, validate,
)


def test_summary_is_in_milliseconds_with_the_median_reported():
    s = summarise([0.001, 0.003, 0.002, 0.010])
    assert s["n"] == 4 and s["median_ms"] == pytest.approx(2.5)
    assert s["min_ms"] == pytest.approx(1.0) and s["p90_ms"] == pytest.approx(10.0)
    assert time_calls(lambda: None, n_warmup=2, n_timed=5)["n"] == 5


def test_the_paired_speedup_is_the_median_ratio_and_a_drift_moves_both_sides():
    # The device slows by half over the run: each ratio stays 2, the drift shows.
    dense = [0.010, 0.010, 0.012, 0.015, 0.015, 0.015]
    net = [d / 2 for d in dense]
    s = paired_summary(dense, net, batch=4)
    assert s["speedup"] == pytest.approx(2.0) and s["speedup_p10"] == pytest.approx(2.0)
    assert s["dense_drift_pct"] == pytest.approx(50.0)
    assert s["net_ms_per_image"] == pytest.approx(1000 * statistics.median(net) / 4)
    assert s["dense_images_per_s"] == pytest.approx(4 / statistics.median(dense))
    with pytest.raises(ValueError, match="rounds"):
        paired_summary([0.01], [0.01, 0.02], batch=1)


def test_compare_is_relative_to_the_reference_and_refuses_a_shape_change():
    c = compare([np.array([2.0, -4.0])], [np.array([2.0, -3.0])])
    assert c["max_abs_diff"] == pytest.approx(1.0) and c["max_rel_diff"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="shape"):
        compare([np.zeros(3)], [np.zeros(4)])


def test_query_rows_listed_in_another_order_match_after_pairing_and_a_fault_does_not():
    """A top-k over near-tied scores may list two queries in either order: the same
    rows, so they match once paired one to one. A changed value never does."""
    rng = np.random.default_rng(0)
    boxes, logits = rng.random((1, 50, 4)), rng.normal(size=(1, 50, 9))
    order = np.arange(50)
    order[[3, 4]] = [4, 3]
    v = validate([boxes, logits], [boxes[:, order], logits[:, order]], 1e-3)
    assert v["matches"] and v["how"] == "rows matched" and v["rows_moved"] == 2
    assert v["max_rel_diff"] > 1e-3                      # positionally it differs
    assert validate([boxes, logits], [boxes, logits], 1e-3)["how"] == "positional"
    broken = logits.copy()
    broken[0, 7, 2] += 1.0
    assert not validate([boxes, logits], [boxes, broken], 1e-3)["matches"]


def test_a_selection_change_is_tolerated_on_a_minority_of_images_and_only_with_a_selection():
    """A top-k over near-tied proposals can change the selection on one image; a
    wrong graph disagrees on all of them. Without a selection, every image counts."""
    ok = {"matches": True, "max_rel_diff": 1e-6, "rows_moved": 0, "how": "positional"}
    off = {"matches": False, "max_rel_diff": 0.5, "rows_moved": 0,
           "how": "positional; no one-to-one row matching"}
    v = aggregate([ok, off, ok, ok], 1e-3, selection=True)
    assert v["matches"] and v["selection_changes"] == 1 and v["images_agreeing"] == 3
    assert not aggregate([ok, off, ok, ok], 1e-3, selection=False)["matches"]
    # three swaps in eight images still pass; a graph agreeing nowhere does not
    assert aggregate([ok, off, ok, off, ok, off, ok, ok], 1e-3, selection=True)["matches"]
    assert not aggregate([off] * 8, 1e-3, selection=True)["matches"]
    # agreeing only on the traced image (the first) is a frozen trace, not a pass
    assert not aggregate([ok] + [off] * 7, 1e-3, selection=True)["matches"]


def _graph(tmp_path):
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.ReLU()).eval()
    x = torch.rand(1, 3, 8, 8)
    onnx_path, ref_path = tmp_path / "m.onnx", tmp_path / "m.npz"
    kw = {"dynamo": False} if "dynamo" in torch.onnx.export.__code__.co_varnames else {}
    torch.onnx.export(net, (x,), str(onnx_path), opset_version=17,
                      input_names=["images"], **kw)
    with torch.inference_mode():
        y = net(x)
    np.savez(ref_path, n_images=np.int64(1), n_outputs=np.int64(1),
             x0=x.numpy(), y0_0=y.numpy())
    return onnx_path, ref_path


def _run(onnx_path, ref_path, provider, out):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ort_latency.py"), "--onnx", str(onnx_path),
         "--ref", str(ref_path), "--provider", provider, "--warmup", "1", "--timed", "3",
         "--out", str(out)], capture_output=True, text=True)


def test_the_cpu_provider_times_a_graph_that_matches_its_reference(tmp_path):
    import json
    onnx_path, ref_path = _graph(tmp_path)
    p = _run(onnx_path, ref_path, "cpu", tmp_path / "o.json")
    assert p.returncode == 0, p.stderr
    rec = json.loads((tmp_path / "o.json").read_text())
    assert rec["provider"] == "CPUExecutionProvider" and rec["n"] == 3
    assert rec["validation"]["matches"] and rec["validation"]["max_rel_diff_agreeing"] < 1e-5


def test_a_cuda_request_that_falls_back_to_the_cpu_is_refused(tmp_path):
    import onnxruntime as ort
    if "CUDAExecutionProvider" in ort.get_available_providers():
        pytest.skip("this runtime has a working CUDA provider")
    onnx_path, ref_path = _graph(tmp_path)
    p = _run(onnx_path, ref_path, "cuda", tmp_path / "o.json")
    assert p.returncode != 0 and "did not load" in (p.stdout + p.stderr)
    assert not (tmp_path / "o.json").exists()
