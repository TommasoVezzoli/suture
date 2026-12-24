"""
===============================================================================
File:               test_tex_references.py
Project:            suture - thesis document, latex
Author:             Tommaso Vezzoli
Description:        Every \\ref, \\eqref and \\autoref in the thesis must have a
                    \\label to point at.

                    LaTeX does not fail on a reference without a label.
                    It typesets `??` and exits 0.

                    The scan covers the generated tables as well as the hand
                    written sections, because a generator can emit a reference
                    too.

                    Labels defined inside a generated file count as defined:
                    `\\input` is textual inclusion, so the reference resolves at
                    compile time exactly as if it were written in place.

                    It also refuses a table row carrying more cells than its
                    column spec declares, which LaTeX can compile without a
                    visible fault. Rules such as `\\midrule` are removed from a
                    row, never used to skip it.
===============================================================================
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "thesis"
TEX = ROOT / "latex"

# `\label` inside a comment is not a label, and `\ref` inside one is not a
# reference. Strip comments first, respecting the escaped percent sign.
_COMMENT = re.compile(r"(?<!\\)%.*$", re.MULTILINE)
_LABEL = re.compile(r"\\label\{([^}]+)\}")
_REF = re.compile(r"\\(?:ref|eqref|autoref|cref|Cref)\{([^}]+)\}")


def _sources() -> list[Path]:
    return sorted(
        [*(TEX / "sections").glob("*.tex"),
         *(TEX / "sections" / "generated").glob("*.tex"),
         TEX / "main.tex"])


def _strip(path: Path) -> str:
    return _COMMENT.sub("", path.read_text())


def test_the_scan_actually_finds_the_thesis():
    """A reference audit over zero files passes forever."""
    src = _sources()
    assert len(src) >= 10, f"only {len(src)} TeX sources found under {TEX}"
    labels = {m for p in src for m in _LABEL.findall(_strip(p))}
    refs = {m for p in src for m in _REF.findall(_strip(p))}
    assert len(labels) >= 100, f"only {len(labels)} labels; the scan is too narrow"
    assert len(refs) >= 100, f"only {len(refs)} references; the scan is too narrow"


def test_every_reference_resolves():
    src = _sources()
    labels = {m for p in src for m in _LABEL.findall(_strip(p))}
    bad: dict[str, set[str]] = {}
    for p in src:
        for m in _REF.findall(_strip(p)):
            if m not in labels:
                bad.setdefault(m, set()).add(p.name)
    assert not bad, "references with no label:\n" + "\n".join(
        f"  {k}  used in {sorted(v)}" for k, v in sorted(bad.items()))


def test_no_label_is_defined_twice():
    """A duplicate label makes every reference to it point at one of them."""
    seen: dict[str, list[str]] = {}
    for p in _sources():
        for m in _LABEL.findall(_strip(p)):
            seen.setdefault(m, []).append(p.name)
    dup = {k: v for k, v in seen.items() if len(v) > 1}
    assert not dup, f"labels defined more than once: {dup}"


@pytest.mark.parametrize("name", ["fig", "tab", "sec", "ch", "eq"])
def test_the_prefix_convention_holds(name: str):
    """A `fig:` label on a table makes a cross-reference read wrongly.

    This checks only that each prefix is USED, not that every label carries
    one: the faculty template defines labels of its own.
    """
    labels = {m for p in _sources() for m in _LABEL.findall(_strip(p))}
    assert any(l.startswith(name + ":") for l in labels), \
        f"no label uses the `{name}:` prefix; the convention has drifted"


def balanced(s, i):
    d = 0
    for j in range(i, len(s)):
        if s[j] == '{': d += 1
        elif s[j] == '}':
            d -= 1
            if d == 0: return s[i+1:j], j+1
    raise ValueError('unbalanced brace')

def ncols(spec):
    spec = re.sub(r'@\{(?:[^{}]|\{[^{}]*\})*\}', '', spec)
    spec = re.sub(r'p\{(?:[^{}]|\{[^{}]*\})*\}', 'P', spec)
    spec = re.sub(r'>\{(?:[^{}]|\{[^{}]*\})*\}', '', spec)
    spec = re.sub(r'\*\{(\d+)\}\{([^{}]*)\}', lambda m: m.group(2)*int(m.group(1)), spec)
    return len(re.findall(r'[lcrXYP]', spec))

RULE = re.compile(r'^\s*(?:\\(?:top|mid|bottom)rule|\\addlinespace(?:\[[^\]]*\])?'
                  r'|\\cmidrule(?:\([^)]*\))?(?:\{[^}]*\})?|\\hline)\s*')

def check_columns(paths):
    bad = []
    for f in paths:
        t = re.sub(r'(?m)^\s*%.*$', '', open(f, encoding='utf-8').read())
        for m in re.finditer(r'\\begin\{(tabular|tabularx)\}', t):
            i = m.end()
            if t[i:i+1] == '[': i = t.index(']', i) + 1
            if m.group(1) == 'tabularx':
                _, i = balanced(t, t.index('{', i))
            spec, i = balanced(t, t.index('{', i))
            n = ncols(spec)
            body = t[i:t.index('\\end{%s}' % m.group(1), i)]
            for row in body.split('\\\\'):
                r = row
                while True:                      # STRIP rules, do not skip
                    r2 = RULE.sub('', r.strip())
                    if r2 == r.strip(): break
                    r = r2
                r = r.strip()
                if not r: continue
                r = re.sub(r'\\multicolumn\{(\d+)\}\{[^{}]*\}\{(?:[^{}]|\{[^{}]*\})*\}',
                           lambda mm: 'X' + '&X' * (int(mm.group(1)) - 1), r)
                if r.count('&') + 1 > n:
                    bad.append((Path(f).name, n, r.count("&") + 1,
                                re.sub(r'\s+', ' ', r)[:90]))
    return bad


def test_no_table_row_exceeds_its_column_spec():
    files = sorted(TEX.glob("sections/**/*.tex"))
    assert files, "no sections found — the scan is looking in the wrong place"
    bad = check_columns(files)
    assert not bad, "\n".join(
        f"{f}: spec {n} cols, row {k}\n      {row}" for f, n, k, row in bad)


def test_the_column_check_catches_a_planted_overflow(tmp_path):
    """A gate must be PROVEN to fail."""
    f = tmp_path / "planted.tex"
    f.write_text("\\begin{tabular}{lcc}\n\\toprule\na & b & c & d \\\\\n"
                 "\\bottomrule\n\\end{tabular}\n")
    assert check_columns([f]), "the planted four-cell row was not caught"
