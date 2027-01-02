"""
===============================================================================
File:               test_doc_references.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Every document a source file cites must exist, and every
                    section number it cites must be in that document.

                    A document without numbered sections is only checked for
                    existence.
===============================================================================
"""
from __future__ import annotations

import collections
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Files a test CREATES inside a `tmp_path`, so they are absent until it runs.
FIXTURES = {"planted.tex", "two.tex", "gone.md"}

SOURCES = ("suture/**/*.py", "networks/**/*.py", "thesis/*.py", "thesis/engine/*.py", "thesis/cli/*.py",
           "thesis/scripts/*.py", "tests/**/*.py")

_NAME = re.compile(r"\b([A-Za-z0-9_]+\.(?:md|tex))\b")
_CITE = re.compile(r"([A-Za-z0-9_]+\.md)`?\s+§([0-9]+(?:\.[0-9]+)*)")
_HEADING = re.compile(r"^#{1,4} (?:§)?([0-9]+(?:\.[0-9]+)*)[.)]?\s")


def _sources() -> list[Path]:
    return [f for pattern in SOURCES for f in sorted(ROOT.glob(pattern))
            if "__pycache__" not in str(f)]


#: Top-level directories `.gitignore` excludes. A document that exists only in one of
#: these is absent on a fresh clone.
UNTRACKED = {"outputs", "data", ".venv", ".git"}


def _documents() -> dict[str, set[str]]:
    """Every document a fresh clone holds, mapped to the section numbers it defines."""
    def tracked(p: Path) -> bool:
        return p.relative_to(ROOT).parts[0] not in UNTRACKED and "__pycache__" not in p.parts
    out: dict[str, set[str]] = {}
    for p in filter(tracked, ROOT.rglob("*.md")):
        out[p.name] = {m.group(1) for m in
                       (_HEADING.match(line) for line in p.read_text().splitlines()) if m}
    for p in filter(tracked, ROOT.rglob("*.tex")):
        out.setdefault(p.name, set())
    return out


def test_the_scan_actually_reaches_the_code():
    files = _sources()
    assert len(files) > 100, f"only {len(files)} source files found — wrong root?"


def test_every_cited_document_exists():
    docs = _documents()
    bad = collections.Counter()
    for f in _sources():
        for name in _NAME.findall(f.read_text()):
            if name not in docs and name not in FIXTURES:
                bad[f"{name}  cited by {f.relative_to(ROOT)}"] += 1
    assert not bad, "documents that do not exist:\n  " + "\n  ".join(sorted(bad))


def test_every_cited_section_exists():
    docs = _documents()
    bad = collections.Counter()
    for f in _sources():
        for doc, sec in _CITE.findall(f.read_text()):
            # An unnumbered document is not checked; a bare citation is fine.
            if doc not in docs or not docs[doc]:
                continue
            if sec not in docs[doc] and sec.split(".")[0] not in docs[doc]:
                bad[f"{doc} §{sec}  cited by {f.relative_to(ROOT)}"] += 1
    assert not bad, "sections that do not exist:\n  " + "\n  ".join(sorted(bad))
