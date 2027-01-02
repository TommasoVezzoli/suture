"""
===============================================================================
File:               representative_points.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        One operating point per network, with every repair variant: the most
                    compressed allocated point whose repaired loss on the evaluation split is
                    under 5 points. The manifest records it under
                    `diagnostic_operating_points`.

                    The number in a cell's directory name is a penalty budget on the planning
                    split and says nothing about the evaluation loss, so the point is not
                    always `budget_5.0`. The four networks differ in task, measure and split,
                    so two rows of the table are never subtracted.

Usage (from thesis/):
    python scripts/representative_points.py
===============================================================================
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.jsonio import write_json  # noqa: E402
from thesis.results_layout import ORDER, cross_dir, manifest_path, spec  # noqa: E402


def _opv():
    """The existing variant reader, imported rather than reimplemented."""
    sp = importlib.util.spec_from_file_location(
        "opv", ROOT / "scripts" / "operating_point_variants.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


OPV = _opv()
RULE = "under_5pp"


def row(key: str) -> dict:
    man = json.loads(manifest_path(key).read_text())
    pt = (man.get("diagnostic_operating_points", {})
             .get("points", {}).get(RULE))
    if not pt:
        raise SystemExit(f"  ! {key}: no `{RULE}` point in its manifest")
    cell = pt["cell"]

    data = OPV._collect(key)
    macs = OPV._mac_by_cell(key)
    members = [(k, v) for k, v in data["rows"].items() if k[0] == cell]
    if not members:
        raise SystemExit(f"  ! {key}: manifest names cell {cell}, which has no "
                         "allocated rows")

    per_variant: dict[str, list] = {}
    recov: dict[str, list] = {}
    loss: dict[str, list] = {}
    for (_cell, seed), arms in members:
        base = data["dense"][seed]
        if "none" not in arms:
            raise SystemExit(
                f"  ! {key} {cell} seed {seed!r} has no `none` arm, so the "
                "recovery denominator is undefined. Recovery is the share of "
                "the UNREPAIRED loss the solve returns; it is not reported "
                "without the arm it is measured against.")
        none = arms["none"][0]
        lost = base - none
        for v, (m, _p) in arms.items():
            per_variant.setdefault(v, []).append(m)
            # DIFFERENCE WITHIN A TRAINED INSTANCE, THEN MEDIAN. Each seed
            # has its own dense reference, so `median(dense) - median(metric)`
            # is not the median loss on ResNet-20, because the median dense and
            # the median repaired score come from DIFFERENT checkpoints. This
            # module's own warning list already carried that lesson from a
            # crossover it once drew on this network.
            loss.setdefault(v, []).append(100.0 * (base - m))
            if lost > 0:
                recov.setdefault(v, []).append(100.0 * (m - none) / lost)

    # The compression printed is the PRIMARY (repaired) variant's, which is
    # the conservative one: the solve writes bias vectors onto consumers that
    # had none, so `none` always reads a shade more compressed at the same cut.
    prim = [v for (_c, _s), a in members if (v := a.get(OPV.PRIMARY))]
    if not prim:
        raise SystemExit(f"  ! {key} {cell}: no `{OPV.PRIMARY}` arm")
    dense = [data["dense"][s] for (_c, s), _a in members]

    return {
        "model": key,
        "display_name": spec(key)["display"],
        "measure": spec(key)["measure"],
        "cell": cell,
        "rule": RULE,
        "n_instances": len({s for (_c, s), _v in members}),
        "dense": float(np.median(dense)),
        # A network with several trained instances has several references,
        # not one. Printing only the median invites a reader to treat it as THE
        # baseline and to difference against it, which is exactly the mistake
        # the within-instance rule above exists to prevent.
        "dense_min": float(np.min(dense)),
        "dense_max": float(np.max(dense)),
        "param_red_pct": float(np.median([p for _m, p in prim])),
        "mac_red_pct": macs.get(cell),
        "metric": {v: float(np.median(x)) for v, x in per_variant.items()},
        "loss_pp": {v: float(np.median(x)) for v, x in loss.items()},
        "recovered_pct": {v: float(np.median(x)) for v, x in recov.items()},
        "missing": sorted(set(OPV.VARIANTS) - set(per_variant)),
    }


SHORT = {"top-1 accuracy": "top-1", "OKS average precision": "OKS AP",
         "box average precision": "box AP"}


def _dense_cell(r: dict) -> str:
    """The median reference; a several-instance network's range goes in the caption."""
    return rf"${r['dense']:.4f}$"


def _check_math(tex: str) -> str:
    for i, line in enumerate(tex.splitlines(), 1):
        if line.count("$") % 2:
            raise SystemExit(
                f"  ! unbalanced math mode on generated line {i}: {line[:90]}")
    return tex


def _multi_note(rows: list[dict]) -> str:
    multi = [r for r in rows if r["n_instances"] > 1]
    return "".join(
        f" {r['display_name']}'s entries are medians over its "
        f"{ {2: 'two', 3: 'three'}.get(r['n_instances'], r['n_instances'])} trained "
        f"instances (dense ${r['dense_min']:.4f}$ to ${r['dense_max']:.4f}$), the loss and "
        r"the recovered share formed within each instance before the median."
        for r in multi)


def to_tex(rows: list[dict]) -> str:
    """Section 6.1: dense, no repair, the solve, the loss that remains and the
    share recovered, then the compression."""
    P = OPV.PRIMARY
    lines = [
        r"\begin{table}[t]", r"\centering\small",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        (r"\textbf{Network} & \textbf{Measure} & \textbf{Dense} & "
         r"\textbf{\shortstack[r]{No\\repair}} & \textbf{Solve} & "
         r"\textbf{\shortstack[r]{Loss\\(pp)}} & \textbf{Recovered} & "
         r"\textbf{\shortstack[r]{Params\\removed}} & "
         r"\textbf{\shortstack[r]{MACs\\removed}} \\"),
        r"\midrule",
    ]
    for r in rows:
        mac = r["mac_red_pct"]
        lines.append(
            f"{r['display_name']} & {SHORT[r['measure']]} & {_dense_cell(r)} & "
            f"${r['metric']['none']:.4f}$ & ${r['metric'][P]:.4f}$ & "
            f"${r['loss_pp'][P]:.2f}$ & ${r['recovered_pct'][P]:.1f}\\,\\%$ & "
            f"${r['param_red_pct']:.1f}\\,\\%$ & "
            + (f"${mac:.1f}\\,\\%$" if mac is not None else "---") + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{One allocated operating point per network, on the evaluation split: "
        r"the dense score, the score with no repair and after the closed-form solve, the "
        r"loss that remains after the solve, in points of the network's own measure, and "
        r"the share of the unrepaired loss the solve recovers. The point shown is the most "
        r"compressed plan whose loss under the solve is below $5\pp$, a rule applied after "
        r"the evaluation scores were read; the plans themselves were chosen on the "
        r"planning split." + _multi_note(rows) +
        r" Compression is the repaired network's.}",
        r"\label{tab:res-representative}", r"\end{table}",
    ]
    return _check_math("\n".join(lines))


def to_variants_tex(rows: list[dict]) -> str:
    """Section 6.2: every repair variant at the same points."""
    variants = list(OPV.VARIANTS)
    hd = " & ".join(rf"\textbf{{\shortstack[r]{{{OPV.TEX_LABEL[v]}}}}}" for v in variants)
    lines = [
        r"\begin{table}[t]", r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{@{{}}llr{'r' * len(variants)}@{{}}}}",
        r"\toprule",
        r"\textbf{Network} & \textbf{Measure} & \textbf{Dense} & " + hd + r" \\",
        r"\midrule",
    ]
    for r in rows:
        # Bold: the highest score of the row at the printed precision (ties both).
        best = max(float(f"{m:.4f}") for m in r["metric"].values() if m is not None)
        cells = []
        for v in variants:
            m = r["metric"].get(v)
            cells.append("---" if m is None else
                         (rf"$\mathbf{{{m:.4f}}}$" if float(f"{m:.4f}") == best
                          else rf"${m:.4f}$"))
        lines.append(f"{r['display_name']} & {SHORT[r['measure']]} & {_dense_cell(r)} & "
                     + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{The five repair variants at the operating points of "
        r"Table~\ref{tab:res-representative}, on the evaluation split, each variant "
        r"applied to the same cut. Bold marks the highest score of each row; between "
        r"the two solves the order can change with the calibration draw "
        r"(Appendix~\ref{sec:app-draws})." + _multi_note(rows)
        .replace(r", the loss and the recovered share formed within each instance before "
                 r"the median.", ".") +
        r" The solve scores above the mean-shift and the mean-and-variance corrections "
        r"on every network.}",
        r"\label{tab:res-variants-point}", r"\end{table}",
    ]
    return _check_math("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(ORDER))
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--tex-out", type=Path, default=None)
    ap.add_argument("--variants-tex-out", type=Path, default=None)
    args = ap.parse_args()

    rows = [row(k) for k in args.models]
    out = args.json_out or (cross_dir("derived_tables") /
                            "representative_points.json")
    write_json(out, {
        "_produced_by": "scripts/representative_points.py",
        "_warning": "DERIVED. Regenerate, never edit.",
        "rule": "most compressed allocated point whose repaired loss is still "
                "under 5 pp; per network, from manifest.json",
        "note": "NOT the budget_5.0 cell on every network: that is a "
                "planning-split penalty budget and promises nothing about "
                "evaluation loss. Rows are four tasks measured four ways "
                "and are never differenced.",
        "rows": rows,
    }, indent=1)

    tex = args.tex_out or (ROOT / "latex" / "sections" /
                           "generated" / "res_representative_table.tex")
    tex.parent.mkdir(parents=True, exist_ok=True)
    tex.write_text(
        "% Generated from the experiment results; do not edit by hand.\n\n"
        + to_tex(rows) + "\n")
    vtex = args.variants_tex_out or (ROOT / "latex" / "sections" /
                                     "generated" / "res_representative_variants.tex")
    vtex.write_text(
        "% Generated from the experiment results; do not edit by hand.\n\n"
        + to_variants_tex(rows) + "\n")

    for r in rows:
        miss = f", absent: {', '.join(r['missing'])}" if r["missing"] else ""
        print(f"  {r['display_name']:<18} {r['cell']:<12} "
              f"-{r['param_red_pct']:5.1f}% params  "
              f"{OPV.PRIMARY} {r['metric'][OPV.PRIMARY]:.4f}  "
              f"loss {r['loss_pp'][OPV.PRIMARY]:.2f} pp  "
              f"recovered {r['recovered_pct'].get(OPV.PRIMARY, float('nan')):.1f}%"
              + miss)
    print(f"  wrote {out.relative_to(ROOT)}")
    print(f"  wrote {tex.relative_to(ROOT)}")
    print(f"  wrote {vtex.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
