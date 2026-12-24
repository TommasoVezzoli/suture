"""
File:        tests/thesis/test_verify_gate.py
Project:     suture -- closed-form compensation for structured pruning
Author:      Tommaso Vezzoli
Description: Regression tests for the derived-table gate's transactional guard.

The gate reruns each generator and compares its output with the committed file. A
generator that writes two outputs must not repair the second while the first is
checked, so after the gate has run every file must be byte for byte as it was
found. `_unchanged` decides that, and is what is tested here.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"


def _gate():
    """Load the script by path: `scripts/` is not an importable package."""
    spec = importlib.util.spec_from_file_location(
        "verify_derived_tables", ROOT / "scripts" / "verify_derived_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_guard_restores_bytes_a_generator_rewrote(tmp_path):
    """The original blind spot: a SECOND output repaired behind the check."""
    unchanged = _gate()._unchanged
    a, b = tmp_path / "one.json", tmp_path / "two.tex"
    a.write_bytes(b"committed A")
    b.write_bytes(b"stale B")

    with unchanged([a, b]) as before:
        a.write_bytes(b"regenerated A")
        b.write_bytes(b"regenerated B")          # what the generator repairs
        after = {p: p.read_bytes() for p in (a, b)}

    # The check can still see the drift...
    assert after[b] != before[b]
    # ...and the repository is exactly as it was found, so a real staleness is
    # still there on the next run rather than having been quietly fixed.
    assert a.read_bytes() == b"committed A"
    assert b.read_bytes() == b"stale B"


def test_guard_removes_an_artefact_the_run_invented(tmp_path):
    """An absent output must not be created and left for the next run."""
    unchanged = _gate()._unchanged
    p = tmp_path / "missing.json"

    with unchanged([p]) as before:
        p.write_bytes(b"invented by the generator")
    assert before[p] is None
    assert not p.exists()


def test_guard_restores_an_artefact_the_run_deleted(tmp_path):
    """A generator that deletes an expected output must not lose it."""
    unchanged = _gate()._unchanged
    p = tmp_path / "gone.md"
    p.write_bytes(b"committed")

    with unchanged([p]):
        p.unlink()
    assert p.read_bytes() == b"committed"


def test_guard_restores_when_the_generator_raises(tmp_path):
    """Restoration is in `finally`: a non-zero exit left partial writes."""
    unchanged = _gate()._unchanged
    p = tmp_path / "partial.json"
    p.write_bytes(b"committed")

    with pytest.raises(RuntimeError):
        with unchanged([p]):
            p.write_bytes(b"half-written")
            raise RuntimeError("the generator exited non-zero")
    assert p.read_bytes() == b"committed"
