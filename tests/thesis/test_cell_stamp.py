"""
File:        tests/thesis/test_cell_stamp.py
Project:     suture -- closed-form compensation for structured pruning
Author:      Tommaso Vezzoli
Description: The stamp beside a result states what the result file holds, not
             what a run was asked for.

A run may add variants to an existing directory, so `ladder.py` leaves
`points`, `arms` and `seeds` out of its mismatch check and rewrites them from
the CSV at the end. Stamping the request instead would drop the variants of
earlier runs, or claim one that a failed run never wrote.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

HEADER = "model,seed,point,arm,metric\n"
ROWS = ("m,0,allocated,none,0.9\n"
        "m,0,allocated,full,0.95\n"
        "m,7,allocated,none,0.9\n")


def _ladder():
    spec = importlib.util.spec_from_file_location(
        "ladder_mod", ROOT / "scripts" / "ladder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_restamp_states_contents_not_the_request(tmp_path):
    stamp, csv_path = tmp_path / "cell.json", tmp_path / "ladder_m.csv"
    # what a run that ASKED for two arms wrote before measuring
    stamp.write_text(json.dumps({
        "model": "m", "metric": "obc_greedy",
        "arms": ["mean_shift", "mean_var"], "points": [], "seeds": [],
        "invocations": [{"arms": ["mean_shift", "mean_var"]}]}))
    csv_path.write_text(HEADER + ROWS)

    _ladder()._restamp_from_csv(stamp, csv_path)
    doc = json.loads(stamp.read_text())

    # contents come from the CSV, and the two arms nothing wrote are gone
    assert doc["arms"] == ["none", "full"]
    assert doc["points"] == ["allocated"]
    # typed as the committed stamps are: ints, not the CSV's strings
    assert doc["seeds"] == [0, 7]
    # the request and the protocol are untouched history
    assert doc["invocations"] == [{"arms": ["mean_shift", "mean_var"]}]
    assert doc["metric"] == "obc_greedy"


def test_restamp_writes_an_unseeded_model_as_null_not_empty_string(tmp_path):
    """The CSV writes an absent seed as ""; the stamp must say what that means."""
    stamp, csv_path = tmp_path / "cell.json", tmp_path / "ladder_m.csv"
    stamp.write_text(json.dumps({"model": "m"}))
    rows = [line for line in ROWS.splitlines(keepends=True)]
    header_cols = HEADER.strip().split(",")
    i = header_cols.index("seed")
    unseeded = "".join(",".join("" if j == i else c for j, c in enumerate(r.rstrip("\n").split(","))) + "\n"
                       for r in rows if r.strip())
    csv_path.write_text(HEADER + unseeded)
    _ladder()._restamp_from_csv(stamp, csv_path)
    assert json.loads(stamp.read_text())["seeds"] == [None]


def test_restamp_is_a_no_op_without_a_csv(tmp_path):
    """A run that wrote no rows must not have its stamp emptied."""
    stamp = tmp_path / "cell.json"
    stamp.write_text(json.dumps({"model": "m", "arms": ["none"]}))
    _ladder()._restamp_from_csv(stamp, tmp_path / "absent.csv")
    assert json.loads(stamp.read_text())["arms"] == ["none"]


def _norm(v):
    """CSV writes an absent seed as "", JSON round-trips it as null."""
    return "" if v is None else str(v)


def test_every_committed_stamp_names_all_three_contents_keys():
    """The standing gate: no committed stamp may misstate its own cell.

    All THREE contents keys, not just `arms`: `points` and `seeds` are
    rewritten by the same code path and can drift the same way.
    """
    import csv as _csv
    sys.path.insert(0, str(ROOT))
    from thesis.results_layout import ORDER, allocated_dir

    bad = []
    for key in ORDER:
        parent = allocated_dir(key)
        if not parent.is_dir():
            continue
        for d in sorted(parent.iterdir()):
            s = d / "cell.json"
            if not s.is_file():
                continue
            found = {"points": set(), "arms": set(), "seeds": set()}
            for f in sorted(d.glob("ladder_*.csv")):
                for r in _csv.DictReader(f.open()):
                    found["points"].add(_norm(r["point"]))
                    found["arms"].add(_norm(r["arm"]))
                    found["seeds"].add(_norm(r["seed"]))
            if not found["arms"]:
                continue                  # no CSV: the stamp states nothing
            doc = json.loads(s.read_text())
            for k in ("points", "arms", "seeds"):
                stated = {_norm(v) for v in (doc.get(k) or [])}
                if stated != found[k]:
                    bad.append(f"{key}/{d.name} [{k}]: "
                               f"{sorted(stated)} != {sorted(found[k])}")
    assert not bad, ("these stamps do not match their CSV:\n" + "\n".join(bad))


# ---------------------------------------------------------------------------
# The plan is part of the cell's identity
# ---------------------------------------------------------------------------

def test_a_refill_with_a_different_plan_is_refused():
    """Rows key on (point, arm, seed) alone, so a second plan written into
    one directory would mix two operating points under one name."""
    prev = {"model": "m", "metric": "obc_greedy", "plan_sha256": "aaaaaaaaaaaa"}
    cell = {"model": "m", "metric": "obc_greedy", "plan_sha256": "bbbbbbbbbbbb"}
    assert _ladder()._stamp_conflicts(prev, cell) == {
        "plan_sha256": ("aaaaaaaaaaaa", "bbbbbbbbbbbb")}


def test_the_same_plan_is_not_a_conflict():
    prev = {"model": "m", "plan_sha256": "aaaaaaaaaaaa", "arms": ["none"]}
    cell = {"model": "m", "plan_sha256": "aaaaaaaaaaaa", "arms": ["full"]}
    assert _ladder()._stamp_conflicts(prev, cell) == {}


def test_a_stamp_that_predates_the_digest_is_not_refused():
    """The committed cells were stamped before the digest existed. They must
    still accept a refill, and they acquire the digest on that write."""
    prev = {"model": "m", "metric": "obc_greedy"}
    cell = {"model": "m", "metric": "obc_greedy", "plan_sha256": "bbbbbbbbbbbb"}
    assert _ladder()._stamp_conflicts(prev, cell) == {}


def test_the_digest_is_of_the_cut_not_of_the_annotation():
    """A corrected counter rewrites `cost` without moving the allocation."""
    from thesis.results_layout import plan_digest
    cut = [{"conv_name": "c1", "keep_count": 4, "ratio": 0.5}]
    assert plan_digest(cut) == plan_digest([dict(cut[0])])
    assert plan_digest(cut) != plan_digest([{**cut[0], "keep_count": 5}])

