"""
===============================================================================
File:               test_strict_json.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Every committed JSON must parse under a STRICT parser.

                    Python writes a bare `NaN` for an undefined measurement
                    and reads it back without complaint, but it is not JSON:
                    `jq`, `JSON.parse`, R and Julia all reject it.

                    An undefined measurement is `null`, with the flag that says
                    why it is undefined kept beside it (`paired: false` in the
                    propagation artefacts, a 0/0 objective in the decomposition
                    ones).

                    The scope is what git tracks, which is what a reader of
                    this repository receives.  A tracked file absent from the working tree is
                    counted in the message and ignored, never a failure.

                    One test scans every file, collects every refusal and fails
                    once naming each offending file with its parser's reason;
                    `test_the_gate_names_every_planted_file` proves it can fail.
===============================================================================
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"

from suture.utils.jsonio import (  # noqa: E402
    dumps_strict, sanitise_nonfinite, strict_load,
)


def _tracked_json() -> list[Path]:
    """Every .json under the thesis tree, which is every .json a reader receives."""
    return sorted(p for p in ROOT.rglob("*.json") if "__pycache__" not in p.parts)


TRACKED = _tracked_json()


def test_the_scan_actually_finds_files():
    """A gate that silently scans nothing reports success forever."""
    assert len(TRACKED) > 100, (
        f"only {len(TRACKED)} tracked .json found; the scan is not covering "
        "the repository and would pass whatever the files contained")


def test_committed_json_parses_strictly():
    """No bare NaN, Infinity or -Infinity in anything committed."""
    bad, absent = [], 0
    for path in TRACKED:
        if not path.exists():      # tracked but deleted in the working tree
            absent += 1
            continue
        try:
            strict_load(path)
        except ValueError as exc:
            bad.append(f"{path.relative_to(ROOT)}: {exc}")
    assert not bad, (
        f"{len(bad)} of {len(TRACKED)} tracked .json are not valid JSON "
        f"({absent} absent from the working tree, ignored):\n" + "\n".join(bad))


# --- the fault injections: each PROVES the gate fires -------------------------

def test_the_gate_names_every_planted_file(tmp_path, monkeypatch):
    """Real committed files, copied; two planted, one deleted, one left clean."""
    real = [p for p in TRACKED if p.exists()][:3]
    copies = []
    for src in real:
        dst = tmp_path / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(src.read_text())
        copies.append(dst)
    clean, nan, inf = copies
    nan.write_text('{"planted": NaN, "original": %s}' % nan.read_text())
    inf.write_text('{"planted": -Infinity, "original": %s}' % inf.read_text())
    gone = tmp_path / "gone.json"            # tracked, absent from the tree

    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "TRACKED", [clean, nan, gone, inf])
    with pytest.raises(AssertionError) as err:
        test_committed_json_parses_strictly()
    msg = str(err.value)
    assert msg.startswith("2 of 4 tracked .json") and "(1 absent" in msg
    lines = [ln.strip() for ln in msg.splitlines()]   # pytest indents them
    for planted, token in ((nan, "'NaN'"), (inf, "'-Infinity'")):
        assert any(ln.startswith(f"{planted.relative_to(tmp_path)}: ") and token in ln
                   for ln in lines), (planted, msg)
    assert str(clean.relative_to(tmp_path)) not in msg

    # with the planted files gone, the absent one alone is no failure
    monkeypatch.setattr(mod, "TRACKED", [clean, gone])
    test_committed_json_parses_strictly()


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_load_refuses_each_nonfinite_token(tmp_path, token):
    p = tmp_path / "bad.json"
    p.write_text('{"deviation": %s, "paired": false}' % token)
    # permissive json.load is exactly what hid this for 33 files
    assert json.loads(p.read_text())["deviation"] is not None
    with pytest.raises(ValueError, match="not valid JSON"):
        strict_load(p)


def test_sanitiser_maps_nonfinite_to_none_and_keeps_everything_else():
    src = {"a": float("nan"), "b": float("inf"), "c": float("-inf"),
           "d": 0.0, "e": -1.5, "f": [float("nan"), 2], "g": {"h": None},
           "i": "NaN", "j": True, "k": 7}
    got = sanitise_nonfinite(src)
    assert got == {"a": None, "b": None, "c": None, "d": 0.0, "e": -1.5,
                   "f": [None, 2], "g": {"h": None}, "i": "NaN",
                   "j": True, "k": 7}
    # the caller's object is untouched
    assert math.isnan(src["a"]) and math.isnan(src["f"][0])


def test_dumps_strict_round_trips_finite_floats_exactly():
    """Re-encoding must not move a measured value."""
    vals = [0.1, 1 / 3, 0.600780, 1e-17, 1.7976931348623157e308, -0.0]
    back = json.loads(dumps_strict({"v": vals}))["v"]
    assert back == vals
    assert str(back[-1]) == str(-0.0)


def test_paired_flag_survives_the_null(tmp_path):
    """`null` alone does not say WHY; the flag beside it must be kept."""
    from suture.utils.jsonio import write_json
    p = tmp_path / "prop.json"
    write_json(p, {"series": {"none": [
        {"layer": "cut", "deviation": float("nan"), "paired": False},
        {"layer": "kept", "deviation": 0.25, "paired": True}]}})
    rows = strict_load(p)["series"]["none"]
    assert rows[0]["deviation"] is None and rows[0]["paired"] is False
    assert rows[1]["deviation"] == 0.25 and rows[1]["paired"] is True
