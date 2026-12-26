"""
===============================================================================
File:               vendored.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Where the side-installed packages live, resolved in one
                    place.

                    `rfdetr` and `ultralytics` are installed with
                    `pip --no-deps --target <dir>` rather than into the venv,
                    so they cannot upgrade anything in the Python 3.10 +
                    super_gradients environment. The folder is not in git, so
                    each machine creates its own (`docs/REPRODUCIBILITY.md`).

                    The resolver fails loudly with the command that recreates
                    the directory. A directory hard-coded per module would
                    surface an absent install as
                    `ModuleNotFoundError: No module named 'rfdetr'`, which
                    names the wrong problem, and a caller that skips on it
                    would skip silently.
===============================================================================
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

# In preference order. The first is the documented one; `e0_pkgs` is the name of
# the folder the thesis environment was built with.
_CANDIDATES = (
    _REPO / "outputs" / "detector_pkgs",
    _REPO / "outputs" / "e0_pkgs",
)

INSTALL_HINT = (
    "the `pip install --no-deps --target outputs/detector_pkgs` command of "
    "docs/REPRODUCIBILITY.md §2 (rfdetr, ultralytics and their dependencies)")


def extras_dir(*, required: bool = True) -> Path | None:
    """The vendored-packages directory: the first candidate that exists.

    With ``required=False`` a missing directory returns None; otherwise it raises
    a `RuntimeError` that lists where it looked and the install command.
    """
    for c in _CANDIDATES:
        if c.is_dir():
            return c
    if not required:
        return None
    raise RuntimeError(
        f"the vendored packages directory is missing. Looked in:\n"
        + "".join(f"  {c}\n" for c in _CANDIDATES)
        + f"It is gitignored, so it does NOT arrive with a pull and must exist "
          f"on every machine separately. Recreate it with:\n  {INSTALL_HINT}")


def add_extras_to_path(*, required: bool = True) -> Path | None:
    """`extras_dir`, appended to `sys.path`.

    Appends rather than inserts, so the venv's own packages always take
    precedence, which is the point of installing these with `--no-deps --target`.
    Returns the directory, or None if it is missing and not required.
    """
    d = extras_dir(required=required)
    if d is not None and str(d) not in sys.path:
        sys.path.append(str(d))
    return d
