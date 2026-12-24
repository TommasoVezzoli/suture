"""
===============================================================================
File:               test_mac_table_resume.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        A multiply-accumulate table assembled across several
                    processes must be BYTE-IDENTICAL to one built in a single
                    process.

                    The MAC counter keeps its whole autograd graph, so memory
                    adds up over the operating points of a network. The table is
                    built one model, and one point, at a time, and `--resume`
                    assembles the parts.

                    That only helps if the assembly is exact: the committed
                    file has ONE byte form and `verify_derived_tables.py`
                    compares bytes, so a resumed run that reorders points or
                    recomputes a dense pass would fail the gate for a reason
                    that has nothing to do with the measurement.

                    A model present in the file may still miss points, because
                    a run can stop part-way; the test that truncates a record
                    checks that the rest are computed.

                    SimpleCNN only: ~5 s, no download, no GPU.
===============================================================================
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"
SCRIPT = ROOT / "scripts" / "mac_table.py"
KEY = "simplecnn"


def _run(out: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--model", KEY, "--out", str(out), *extra],
        cwd=ROOT, capture_output=True, text=True)

pytestmark = pytest.mark.needs("simplecnn")


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """One process, start to finish."""
    out = tmp_path_factory.mktemp("ref") / "mac.json"
    p = _run(out)
    assert p.returncode == 0, p.stdout + p.stderr
    return out.read_bytes(), out.with_suffix(".md").read_bytes()


def test_resume_from_a_partial_model_reproduces_the_bytes(reference, tmp_path):
    """The kill case: a record holding SOME of its points must be completed."""
    ref_json, ref_md = reference
    out = tmp_path / "mac.json"
    out.write_bytes(ref_json)
    out.with_suffix(".md").write_bytes(ref_md)

    doc = json.loads(out.read_text())
    full = len(doc["models"][KEY]["points"])
    assert full >= 4, "need several points for this test to mean anything"
    doc["models"][KEY]["points"] = doc["models"][KEY]["points"][:2]
    out.write_text(json.dumps(doc, indent=2) + "\n")

    p = _run(out, "--resume")
    assert p.returncode == 0, p.stdout + p.stderr
    assert len(json.loads(out.read_text())["models"][KEY]["points"]) == full
    assert out.read_bytes() == ref_json
    assert out.with_suffix(".md").read_bytes() == ref_md


def test_a_finished_model_is_not_recomputed(reference, tmp_path):
    ref_json, ref_md = reference
    out = tmp_path / "mac.json"
    out.write_bytes(ref_json)
    out.with_suffix(".md").write_bytes(ref_md)

    p = _run(out, "--resume")
    assert p.returncode == 0, p.stdout + p.stderr
    # nothing was measured again: no per-point line was printed
    assert "budget_" not in p.stdout, p.stdout
    assert out.read_bytes() == ref_json


def test_resume_refuses_to_mix_two_torch_versions(reference, tmp_path):
    """A table half-measured under one torch is a mixed measurement."""
    ref_json, _ = reference
    out = tmp_path / "mac.json"
    doc = json.loads(ref_json)
    doc["torch_version"] = "0.0.0-not-this-one"
    doc["models"][KEY]["points"] = doc["models"][KEY]["points"][:1]
    out.write_text(json.dumps(doc, indent=2) + "\n")

    p = _run(out, "--resume")
    assert p.returncode != 0
    assert "mix two measurements" in (p.stdout + p.stderr)


def test_points_land_in_canonical_order_however_they_were_computed(reference,
                                                                   tmp_path):
    """The gate compares bytes, so order cannot depend on the resume path."""
    ref_json, ref_md = reference
    out = tmp_path / "mac.json"
    doc = json.loads(ref_json)
    pts = doc["models"][KEY]["points"]
    # keep a NON-prefix subset, reversed: the worst case for ordering
    doc["models"][KEY]["points"] = list(reversed(pts[:1] + pts[3:5]))
    out.write_text(json.dumps(doc, indent=2) + "\n")
    out.with_suffix(".md").write_bytes(ref_md)

    p = _run(out, "--resume")
    assert p.returncode == 0, p.stdout + p.stderr
    assert out.read_bytes() == ref_json
    assert out.with_suffix(".md").read_bytes() == ref_md


# --- provenance: which torch versions the table is known to reproduce under ---
#
# The counter is formula-based, so an operator losing its handler in a torch
# release would shrink a total silently. That is why the version is part of the
# artefact. But the machine with the memory to run RF-DETR-Large and the machine
# carrying the recorded torch need not be the same machine, so the version is
# checked as PROVENANCE and not compared as if it were a measured value.

def _mac_table_module():
    import importlib.util
    sp = importlib.util.spec_from_file_location("mt", SCRIPT)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_a_table_without_the_field_reads_as_verified_under_its_own_torch():
    """A table written before the field existed needs no regeneration."""
    mt = _mac_table_module()
    assert mt.verified_versions({"torch_version": "2.11.0+cu130"}) == ["2.11.0+cu130"]
    assert mt.verified_versions(
        {"torch_version": "2.11.0+cu130",
         "torch_versions_verified": ["2.5.1+cu121", "2.11.0+cu130"]}
    ) == ["2.5.1+cu121", "2.11.0+cu130"]


def test_values_only_ignores_provenance_and_nothing_else():
    mt = _mac_table_module()
    base = {"torch_version": "a", "torch_versions_verified": ["a"],
            "models": {"m": {"points": [{"macs": 1}]}}}
    other = dict(base, torch_version="b", torch_versions_verified=["b", "c"])
    assert mt._values_only(base) == mt._values_only(other)
    moved = json.loads(json.dumps(base))
    moved["models"]["m"]["points"][0]["macs"] = 2
    assert mt._values_only(base) != mt._values_only(moved)


def test_recording_refuses_a_regeneration_whose_values_differ(reference, tmp_path):
    """A record of a reproduction that did not happen is worse than none."""
    ref_json, _ = reference
    committed = tmp_path / "committed.json"
    committed.write_bytes(ref_json)
    regen = tmp_path / "regen.json"
    doc = json.loads(ref_json)
    doc["torch_version"] = "0.0.0-elsewhere"
    doc["models"][KEY]["points"][0]["mac_red_pct"] = 99.999
    regen.write_text(json.dumps(doc, indent=2) + "\n")

    p = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(committed),
         "--record-verified-from", str(regen)],
        cwd=ROOT, capture_output=True, text=True)
    assert p.returncode != 0
    assert "REFUSING" in (p.stdout + p.stderr)
    assert json.loads(committed.read_text()) == json.loads(ref_json), \
        "the committed table must be untouched when the record is refused"


def test_recording_a_genuine_reproduction_is_idempotent(reference, tmp_path):
    ref_json, _ = reference
    committed = tmp_path / "committed.json"
    committed.write_bytes(ref_json)
    regen = tmp_path / "regen.json"
    doc = json.loads(ref_json)
    doc["torch_version"] = "0.0.0-elsewhere"
    doc.pop("torch_versions_verified", None)
    regen.write_text(json.dumps(doc, indent=2) + "\n")

    mt = _mac_table_module()
    for i in range(2):
        p = subprocess.run(
            [sys.executable, str(SCRIPT), "--out", str(committed),
             "--record-verified-from", str(regen)],
            cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
        got = mt.verified_versions(json.loads(committed.read_text()))
        assert got.count("0.0.0-elsewhere") == 1, f"pass {i}: {got}"
    # and the measurement itself was not touched
    assert mt._values_only(json.loads(committed.read_text())) == \
           mt._values_only(json.loads(ref_json))


# --- worker mode: one operating point per PROCESS ----------------------------
#
# The failure unit is the operating point. RF-DETR-Large's resident memory
# grows about 1.25 GiB per point WITHIN a process and resets only on process
# exit, so one process per MODEL still accumulates across its eight points. A
# resumable file makes recovery possible by hand; it does not make the release
# gate reliable. The gate therefore spawns a fresh worker per point, and these
# tests pin the contract that orchestration depends on.

def test_a_worker_computes_at_most_its_budget_then_exits_cleanly(tmp_path):
    out = tmp_path / "mac.json"
    p = _run(out, "--resume", "--max-points", "1")
    assert p.returncode == 0, p.stdout + p.stderr
    doc = json.loads(out.read_text())
    assert len(doc["models"][KEY]["points"]) == 1
    assert "still pending" in p.stdout
    # the dense pass must be PRESERVED, not recomputed by the next worker
    assert doc["models"][KEY]["macs_dense"] > 0


def _n_points(doc: dict) -> int:
    """Points recorded under both allocation objectives."""
    rec = doc["models"].get(KEY, {})
    return sum(len(rec.get(k, [])) for k in ("points", "points_macs"))


def test_one_point_per_process_reproduces_the_single_process_bytes(reference,
                                                                   tmp_path):
    """Interruption after an arbitrary point, continued in fresh processes."""
    ref_json, ref_md = reference
    out = tmp_path / "mac.json"
    n_want = _n_points(json.loads(ref_json))

    workers = 0
    for _ in range(n_want + 2):          # bounded, as the gate bounds it
        doc = json.loads(out.read_text()) if out.is_file() else {"models": {}}
        if _n_points(doc) >= n_want:
            break
        p = _run(out, "--resume", "--max-points", "1")
        assert p.returncode == 0, p.stdout + p.stderr
        workers += 1

    assert workers >= n_want, f"only {workers} workers ran for {n_want} points"
    assert out.read_bytes() == ref_json
    assert out.with_suffix(".md").read_bytes() == ref_md


def test_workers_leave_the_points_in_canonical_order(reference, tmp_path):
    """Order cannot depend on how many processes it took."""
    ref_json, _ = reference
    ref = json.loads(ref_json)["models"][KEY]
    want = {k: [p["cell"] for p in ref.get(k, [])] for k in ("points", "points_macs")}
    out = tmp_path / "mac.json"
    for _ in range(sum(map(len, want.values())) + 2):
        doc = json.loads(out.read_text()) if out.is_file() else {"models": {}}
        if _n_points(doc) >= sum(map(len, want.values())):
            break
        assert _run(out, "--resume", "--max-points", "1").returncode == 0
    rec = json.loads(out.read_text())["models"][KEY]
    assert {k: [p["cell"] for p in rec.get(k, [])] for k in want} == want


def test_the_gate_helpers_read_a_partial_table_without_raising(tmp_path):
    """The orchestrator asks "how far did we get?" before every worker."""
    import importlib.util
    sp = importlib.util.spec_from_file_location(
        "vdt", ROOT / "scripts" / "verify_derived_tables.py")
    vdt = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(vdt)

    missing = tmp_path / "nope.json"
    assert vdt._model_points(missing, KEY) == 0        # absent
    (tmp_path / "junk.json").write_text("not json at all")
    assert vdt._model_points(tmp_path / "junk.json", KEY) == 0   # unreadable
    (tmp_path / "empty.json").write_text('{"models": {}}')
    assert vdt._model_points(tmp_path / "empty.json", KEY) == 0  # no such model
    assert vdt.PER_POINT_ISOLATION == {"rfdetr_large"}
