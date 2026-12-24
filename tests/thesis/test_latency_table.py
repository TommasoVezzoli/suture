"""
===============================================================================
File:               test_latency_table.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The latency table's refusals, each shown to fire on a small
                    pair of readouts: a failed graph check, a CPU drift, a GPU
                    mode that failed, a noisy GPU instrument, and a network
                    that is not the same in the two readouts.
===============================================================================
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"
_sp = importlib.util.spec_from_file_location("latency_table", ROOT / "scripts" / "latency_table.py")
lt = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(lt)

MODES = ("eager:32", "eager:1", "kernels:1")
NETS = {"params/budget_1.0": 10.0, "params/budget_5.0": 20.0, "macs/budget_5.0": 30.0}


def _readouts():
    env = {"cpu": "a CPU", "logical_cpus": 4}
    lat = {"dense": {"graph_matches": True, "ort_cpu": {"median_ms": 100.0, "ort_version": "x"},
                     "environment": env},
           "dense_repeat": {"graph_matches": True, "ort_cpu": {"median_ms": 100.5}}}
    mode = lambda s: {"speedup": s, "speedup_p10": s, "speedup_p90": s,  # noqa: E731
                      "net_ms_per_image": 1.0 / s, "dense_ms_per_image": 1.0,
                      "kernels_per_call": {"dense": 500, "net": 500}}
    gs = {"dense": {"modes": {m: mode(1.001) for m in MODES},
                    "environment": {"gpu": "a GPU", "torch_version": "y"}}}
    for n, mac in NETS.items():
        rec = {"objective": n.split("/")[0], "cell": n, "plan_sha256": n, "mac_red_pct": mac,
               "param_red_pct": 2 * mac, "params": 1000 - int(mac)}
        lat[n] = {**rec, "graph_matches": True, "ort_cpu": {"median_ms": 100.0 - mac}}
        gs[n] = {**rec, "modes": {m: mode(1.0 + mac / 200) for m in MODES}}
    return lat, gs


def _table(tmp_path, monkeypatch, lat, gs):
    # The protocol blocks the real readouts carry, which the appendix prints.
    (tmp_path / "lat.json").write_text(json.dumps(
        {"protocol": {"cpu_warmup_timed": [5, 30]}, "networks": lat}))
    (tmp_path / "gs.json").write_text(json.dumps(
        {"protocol": {"warmup_calls": 10, "rounds": 20}, "networks": gs}))
    monkeypatch.setattr(lt, "latency_path", lambda k: tmp_path / "lat.json")
    monkeypatch.setattr(lt, "gpu_speedup_path", lambda k: tmp_path / "gs.json")
    return lt.table("yolo_nas_pose_n")


def test_sound_readouts_give_the_median_time_saved_per_share_of_macs(tmp_path, monkeypatch):
    t = _table(tmp_path, monkeypatch, *_readouts())
    s = t["summary"]["gpu_b32"]
    # speed-up 1 + m/2 saves (1 - 1/s)/m of the time per share removed: 0.5/(1 + m/2)
    assert s["time_saved_per_mac_share_median"] == pytest.approx(0.5 / 1.1)
    assert s["spearman_speedup_vs_macs"] == pytest.approx(1.0)
    assert t["summary"]["cpu_b1"]["dense_ms_per_image"] == pytest.approx(100.25)


@pytest.mark.parametrize("fault, message", [
    (lambda lat, gs: lat["params/budget_1.0"].update(graph_matches=False), "graph_matches"),
    (lambda lat, gs: lat["dense_repeat"]["ort_cpu"].update(median_ms=103.0), "drifted"),
    (lambda lat, gs: gs["macs/budget_5.0"]["modes"]["kernels:1"].update(error="E"), "kernels:1"),
    (lambda lat, gs: gs["macs/budget_5.0"]["modes"].pop("eager:1"), "missing"),
    (lambda lat, gs: gs["dense"]["modes"]["eager:32"].update(speedup=1.02), "not quiet"),
    (lambda lat, gs: gs["params/budget_5.0"].update(params=1), "not the same network"),
    (lambda lat, gs: gs.pop("params/budget_1.0"), "different networks"),
])
def test_every_refusal_fires(tmp_path, monkeypatch, fault, message):
    lat, gs = copy.deepcopy(_readouts())
    fault(lat, gs)
    with pytest.raises(SystemExit, match=message):
        _table(tmp_path, monkeypatch, lat, gs)
