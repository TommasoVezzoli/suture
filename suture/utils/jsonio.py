"""
===============================================================================
File:               jsonio.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Strict JSON. Python's encoder emits bare `NaN`, `Infinity`
                    and `-Infinity`, which are not JSON: they round-trip within
                    Python and fail in every strict parser.

                    An undefined measurement is written as `null`, and a reader
                    must always be able to establish why, in one of two forms
                    that are not the same guarantee: a validity flag beside the
                    value (the propagation artefacts' `paired`), or the recorded
                    denominator it was derived from (the decomposition
                    artefacts' `mean_share`). Do not assume the first form
                    everywhere.

                    Never write a sentinel number (0.0, -1) in place of an
                    undefined value: it is indistinguishable from a
                    measurement. `tests/thesis/test_strict_json.py` parses every
                    committed JSON with a parser that refuses the three tokens.
===============================================================================
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

__all__ = ["sanitise_nonfinite", "dumps_strict", "write_json", "strict_load",
           "sha256", "plan_digest"]


def sanitise_nonfinite(obj: Any) -> Any:
    """Recursively replace every non-finite float with ``None``.

    Containers are rebuilt rather than mutated, so a caller's object is never
    changed underneath it; tuples come back as lists. Dict keys are left alone:
    JSON keys are strings.
    """
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, dict):
        return {k: sanitise_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitise_nonfinite(v) for v in obj]
    return obj


def dumps_strict(obj: Any, *, indent: int | None = 1) -> str:
    """Serialise with non-finite floats as ``null`` and no bare NaN token.

    ``allow_nan=False`` is a second line of defence: `sanitise_nonfinite` has
    already removed everything it would reject, so if it raises, something
    produced a non-finite value the sanitiser could not see (a numpy scalar that
    is not a `float` subclass, say), and that is worth a crash rather than a file.
    """
    return json.dumps(sanitise_nonfinite(obj), indent=indent, allow_nan=False)


def write_json(path: str | Path, obj: Any, *, indent: int | None = 1,
               newline: bool = True) -> Path:
    """Write ``obj`` to ``path`` as strict JSON, creating parent directories.

    Returns the path.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dumps_strict(obj, indent=indent) + ("\n" if newline else ""))
    return p


def _refuse(token: str) -> float:
    """The `parse_constant` hook: reject a non-finite token."""
    raise ValueError(
        f"non-finite token {token!r} is not valid JSON; write undefined "
        "measurements as null (suture.utils.jsonio.write_json)")


def strict_load(path: str | Path) -> Any:
    """Parse a file, refusing the three non-finite tokens with a `ValueError`.

    This is the parser the gate uses. `json.load` accepts `NaN` by default, so a
    file that only a reader outside Python would reject passes it unnoticed.
    """
    return json.loads(
        Path(path).read_text(),
        parse_constant=_refuse,
    )


def sha256(path: os.PathLike | str, *, short: int | None = None) -> str:
    """The file's SHA-256 hex digest, cut to its first `short` characters if given."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    d = h.hexdigest()
    return d[:short] if short else d


def plan_digest(plan_items) -> str:
    """Content digest of a plan's cut list, the `plan` key of a plan file.

    The cut, not the file: a plan file also carries a `cost` annotation that a
    recount can rewrite without the allocation moving, so hashing the bytes would
    report two identical cuts as different. Returns the first 12 hex characters.
    """
    return hashlib.sha256(json.dumps(plan_items, sort_keys=True).encode()).hexdigest()[:12]
