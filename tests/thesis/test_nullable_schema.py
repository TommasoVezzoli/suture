"""
===============================================================================
File:               test_nullable_schema.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        What `null` means in the result files. An undefined
                    measurement is stored as `null`, and a script that treats
                    it as a missing row would miscount without failing, so
                    these tests fix its meaning:

                      * propagation  `paired == false` <=> `deviation is None`
                      * decomposition `mean_share is None` <=> its recorded
                        denominator `gain_total` is zero or undefined

                    The two artefacts establish undefinedness DIFFERENTLY:
                    propagation carries an explicit flag, decomposition carries
                    the denominator.  Both are checkable; neither is assumed.

                    One test per invariant scans every artefact of its family,
                    collects every violation (a file it cannot read under the
                    check counts as one) and fails once naming each file and
                    record; `test_each_gate_names_every_planted_file` proves
                    all three can fail.
===============================================================================
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"
FINAL = ROOT / "results_final"

PROPAGATION = sorted(FINAL.glob("*/diagnostics/activation_propagation_*.json"))
DECOMPOSITION = sorted(FINAL.glob("*/allocated/*/consumers_*.json"))


def _gate(paths: list[Path], check, family: str) -> None:
    """Run ``check`` on every file, then fail once listing every violation."""
    bad = []
    for path in paths:
        name = path.relative_to(FINAL)
        try:
            bad += [f"{name} {v}" for v in check(json.loads(path.read_text()))]
        except Exception as exc:   # a file the check cannot read is a violation
            bad.append(f"{name}: unreadable ({type(exc).__name__}: {exc})")
    assert not bad, (f"{len(bad)} violation(s) across {len(paths)} {family} "
                     "artefacts:\n" + "\n".join(bad))


def test_the_scan_finds_both_artefact_families():
    """A gate that silently scans nothing reports success forever."""
    assert len(PROPAGATION) >= 8, f"only {len(PROPAGATION)} propagation artefacts"
    assert len(DECOMPOSITION) >= 24, f"only {len(DECOMPOSITION)} decomposition artefacts"


# --- propagation: an explicit validity flag ----------------------------------

def _paired_violations(doc: dict) -> list[str]:
    out = []
    for arm, rows in doc["series"].items():
        for r in rows:
            dev, paired, at = r["deviation"], r["paired"], f"{arm}/{r['layer']}"
            if paired:
                if dev is None:
                    out.append(f"{at}: paired with a null deviation. Everything "
                               "downstream does arithmetic on this.")
                elif not math.isfinite(dev):
                    out.append(f"{at}: paired with {dev!r}")
                elif dev < 0.0:
                    out.append(f"{at}: paired with a negative deviation {dev}")
            elif dev is not None:
                out.append(f"{at}: unpaired but carries {dev!r}. An unpaired "
                           "record has no counterpart to compare against, so "
                           "any number here is a sentinel.")
    return out


def test_paired_flag_and_deviation_agree():
    """`paired == false` exactly when the deviation is undefined."""
    _gate(PROPAGATION, _paired_violations, "propagation")


# --- decomposition: the denominator, not a flag ------------------------------

def _mean_share_violations(doc: list) -> list[str]:
    out = []
    for rec in doc:
        if "mean_share" not in rec:
            continue
        share, denom = rec["mean_share"], rec.get("gain_total")
        undefined_denom = denom is None or not math.isfinite(denom) or denom <= 0
        who = rec.get("consumer")
        if share is None:
            if not undefined_denom:
                out.append(f"{who}: mean_share is null but gain_total is "
                           f"{denom!r}, which is a usable denominator. Then "
                           "the null is unexplained.")
        elif not math.isfinite(share):
            out.append(f"{who}: mean_share {share!r}")
        elif undefined_denom:
            out.append(f"{who}: mean_share {share} from gain_total {denom!r}")
    return out


def test_mean_share_is_null_exactly_when_its_denominator_is():
    """No flag here: `gain_total` is what establishes undefinedness."""
    _gate(DECOMPOSITION, _mean_share_violations, "decomposition")


def _sentinel_violations(doc: list) -> list[str]:
    out = []
    for rec in doc:
        for field in ("mean_share", "route_gap_vs_J"):
            v = rec.get(field)
            if not (v is None or isinstance(v, (int, float))) or (
                    isinstance(v, float) and not math.isfinite(v)):
                out.append(f"{rec.get('consumer')}: {field} is {v!r}")
    return out


def test_no_migrated_field_carries_a_sentinel_number():
    """Undefined is `null`, never 0.0 or -1, which read as measurements."""
    _gate(DECOMPOSITION, _sentinel_violations, "decomposition")


# --- the fault injections: each PROVES its gate fires -------------------------

def test_each_gate_names_every_planted_file(tmp_path, monkeypatch):
    """Real committed artefacts, copied; violations planted in some, one left clean."""
    def copy(src: Path) -> Path:
        dst = tmp_path / src.relative_to(FINAL)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(src.read_text())
        return dst

    def plant(path: Path, rows) -> None:
        doc = json.loads(path.read_text())
        if isinstance(doc, dict):
            next(iter(doc["series"].values())).extend(rows)
        else:
            doc.extend(rows)
        path.write_text(json.dumps(doc))   # permissive: writes a bare NaN

    p_clean, p_bad = map(copy, PROPAGATION[:2])
    d_clean, d_share, d_both = map(copy, DECOMPOSITION[:3])
    plant(p_bad, [{"layer": "planted", "deviation": 0.25, "paired": False}])
    share_row = {"consumer": "planted", "mean_share": None, "gain_total": 1.0}
    plant(d_share, [share_row])
    plant(d_both, [share_row, {"consumer": "planted", "route_gap_vs_J": float("nan")}])

    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "FINAL", tmp_path)
    monkeypatch.setattr(mod, "PROPAGATION", [p_clean, p_bad])
    monkeypatch.setattr(mod, "DECOMPOSITION", [d_clean, d_share, d_both])
    for gate, planted, spared in (
            (test_paired_flag_and_deviation_agree, [p_bad], [p_clean]),
            (test_mean_share_is_null_exactly_when_its_denominator_is,
             [d_share, d_both], [d_clean]),
            (test_no_migrated_field_carries_a_sentinel_number,
             [d_both], [d_clean, d_share])):
        with pytest.raises(AssertionError) as err:
            gate()
        msg = str(err.value)
        lines = [ln.strip() for ln in msg.splitlines()]   # pytest indents them
        for p in planted:
            assert any(ln.startswith(f"{p.relative_to(tmp_path)} ") and "planted" in ln
                       for ln in lines), (gate.__name__, p, msg)
        for p in spared:
            assert str(p.relative_to(tmp_path)) not in msg, (gate.__name__, p, msg)
