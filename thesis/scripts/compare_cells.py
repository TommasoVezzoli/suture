"""
===============================================================================
File:               compare_cells.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Compare a cell measured again with the committed one: every column of
                    every row but the timings, and every value of the per-consumer files.

                    The new run may hold fewer variants; only what it produced is compared,
                    and anything the committed cell does not hold is a failure. Given two
                    JSON files, every value is compared within `--rtol`. Exits 0 only when
                    everything agrees.

Usage (from thesis/):
    python scripts/compare_cells.py <committed cell dir> <new cell dir>
    python scripts/compare_cells.py <a.json> <b.json> [--rtol 1e-6]
===============================================================================
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def _timing(k: str) -> bool:
    return k.startswith("t_") or k == "seconds"


def _leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{p}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{p}[{i}]")
    else:
        yield p, x


def compare(ref: Path, new: Path) -> list[str]:
    bad: list[str] = []
    csvs = sorted(new.glob("ladder_*.csv"))
    if not csvs:
        return [f"no ladder CSV in {new}"]
    for nc in csvs:
        rc = ref / nc.name
        if not rc.exists():
            bad.append(f"{nc.name} is not in the committed cell")
            continue
        key = lambda r: (r["point"], r["arm"], r["seed"])     # noqa: E731
        R = {key(r): r for r in csv.DictReader(rc.open())}
        N = {key(r): r for r in csv.DictReader(nc.open())}
        n_vals = 0
        for k, row in N.items():
            if k not in R:
                bad.append(f"row {k} is not in the committed cell")
                continue
            for c, v in row.items():
                if _timing(c):
                    continue
                n_vals += 1
                if R[k].get(c) != v:
                    bad.append(f"{k} {c}: committed {R[k].get(c)!r}, rerun {v!r}")
        print(f"  {nc.name}: {len(N)} row(s), {n_vals} non-timing value(s) compared")
    n_files = n_leaves = 0
    for nj in sorted(new.glob("consumers_*.json")):
        rj = ref / nj.name
        if not rj.exists():
            bad.append(f"{nj.name} is not in the committed cell")
            continue
        a = {k: v for k, v in _leaves(json.loads(rj.read_text())) if ".t_" not in k}
        b = {k: v for k, v in _leaves(json.loads(nj.read_text())) if ".t_" not in k}
        n_files += 1
        n_leaves += len(a)
        bad += [f"{nj.name} {k}: committed {a.get(k)!r}, rerun {b.get(k)!r}"
                for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    print(f"  consumers_*.json: {n_files} file(s), {n_leaves} leaves compared")
    return bad


def compare_json(a: Path, b: Path, rtol: float) -> list[str]:
    x, y = dict(_leaves(json.loads(a.read_text()))), dict(_leaves(json.loads(b.read_text())))
    bad = []
    for k in sorted(set(x) | set(y)):
        u, v = x.get(k), y.get(k)
        num = isinstance(u, (int, float)) and isinstance(v, (int, float)) \
            and not isinstance(u, bool) and not isinstance(v, bool)
        if u != v and not (num and abs(u - v) <= rtol * max(abs(u), abs(v))):
            bad.append(f"{k}: {u!r} -> {v!r}")
    print(f"  {len(x)} leaves compared, rtol {rtol:g}")
    return bad


def main() -> int:
    args = sys.argv[1:]
    rtol = 0.0
    if "--rtol" in args:
        i = args.index("--rtol")
        rtol = float(args[i + 1])
        args = args[:i] + args[i + 2:]
    if len(args) != 2:
        print(__doc__)
        return 2
    a, b = Path(args[0]), Path(args[1])
    bad = compare_json(a, b, rtol) if a.is_file() else compare(a, b)
    for line in bad[:40]:
        print("  DIFF", line)
    print(f"\n  VERDICT: {'AGREE' if not bad else f'{len(bad)} DIFFERENCE(S)'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
