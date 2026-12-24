"""
===============================================================================
File:               appendix_tables.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The full tables of the appendix, as LaTeX: every allocated operating
                    point where the results chapter shows four.

                    Points are keyed on the cell, and the compression printed is the
                    solve's: it writes a bias onto consumers that had none, so the repaired
                    network is slightly larger than the unrepaired one at the same plan.

                    Three files: every point of both objectives with its operation count
                    (`app_full_tables.tex`), the four dense networks (`app_cost_totals.tex`)
                    and the mechanism diagnostics on the retained producers
                    (`app_mechanism_tables.tex`).

Usage (from thesis/):
    python scripts/appendix_tables.py
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import (  # noqa: E402
    ORDER, VARIANTS, allocated_dir, cross_dir, ladder_csv_name, spec,
)

OBJECTIVES = {"params": "parameter objective", "macs": "multiply-accumulate objective"}
MECH_NETWORKS = ("resnet20", "yolo_nas_pose_n", "rfdetr_large")
SHORT = {"top-1 accuracy": "top-1", "OKS average precision": "OKS AP",
         "box average precision": "box AP"}
SECTION_NAME = {"backbone": "backbone", "neck": "neck",
                "transformer": "transformer decoder", "head": "head"}


def _mac_by_cell(key: str, objective: str) -> dict:
    """The multiply-accumulate reduction per cell name, from `mac_costs.json`,
    through the variant tables' reader (one reader of one artefact)."""
    import importlib.util
    sp = importlib.util.spec_from_file_location(
        "opv", ROOT / "scripts" / "operating_point_variants.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m._mac_by_cell(key, objective)

STACKED = {"none": r"No\\repair", "mean_shift": r"Mean\\shift",
           "mean_var": r"Mean and\\variance", "full": "Solve",
           "full_var": r"Solve with\\variance"}


def _cells(paths):
    """(cell, seed) -> {variant: (metric, param_red_pct)} plus the baselines."""
    rows, dense = {}, {}
    for p in paths:
        cell = Path(p).parent.name
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                key = (cell, r.get("point", ""), r.get("seed", ""))
                rows.setdefault(key, {})[r["arm"]] = (
                    float(r["metric"]), float(r["param_red_pct"]))
                dense[r.get("seed", "")] = float(r["baseline"])
    return rows, dense


def _body(rows, dense, digits, macs):
    """One line per operating point, medianed across instances, with the cell's
    multiply-accumulate reduction."""
    grouped: dict[str, dict] = {}
    for (cell, point, seed), arms in rows.items():
        g = grouped.setdefault((cell, point), {"variants": {}, "seeds": set(),
                                               "pr": None})
        g["seeds"].add(seed)
        for v, (m, pr) in arms.items():
            g["variants"].setdefault(v, []).append(m)
            if v == "full":
                g["pr"] = pr
    out = []
    for (cell, _point), g in grouped.items():
        if cell not in macs:
            raise SystemExit(f"  ! {cell}: no multiply-accumulate count for its plan")
        if g["pr"] is None:
            g["pr"] = max(pr for arms in rows.values() for _m, pr in arms.values())
        meds = {v: float(np.median(xs)) for v, xs in g["variants"].items() if xs}
        # Bold: the highest score of the row at the printed precision (ties both).
        best = max(float(f"{x:.{digits}f}") for x in meds.values())
        cells = []
        for v in VARIANTS:
            if v not in meds:
                cells.append("---")
            elif float(f"{meds[v]:.{digits}f}") == best:
                cells.append(rf"$\mathbf{{{meds[v]:.{digits}f}}}$")
            else:
                cells.append(rf"${meds[v]:.{digits}f}$")
        out.append((g["pr"], len(g["seeds"]),
                    rf"${g['pr']:.3f}\,\%$ & ${macs[cell]:.3f}\,\%$ & "
                    + " & ".join(cells) + r" \\"))
    return [line for _pr, _n, line in sorted(out)], \
           max((n for _p, n, _l in out), default=1)


def _table(key, rows, dense, caption, label, macs):
    digits = 4 if spec(key)["measure"].startswith("top-1") else 6
    body, n_inst = _body(rows, dense, digits, macs)
    head = " & ".join([r"\textbf{\shortstack[r]{Params\\removed}}",
                       r"\textbf{\shortstack[r]{MACs\\removed}}"] +
                      [r"\textbf{\shortstack[r]{" + STACKED[v] + "}}" for v in VARIANTS])
    return "\n".join([
        r"\begin{table}[!ht]", r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{@{{}}rr{'r' * len(VARIANTS)}@{{}}}}",
        r"\toprule", head + r" \\", r"\midrule", *body,
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{{caption}"
        + ("" if n_inst == 1 else
           f" Every entry is the median over {n_inst} separately trained "
           f"instances.")
        + (r" A dash is a measurement not yet run."
           if any("---" in ln for ln in body) else "") + r"}",
        rf"\label{{{label}}}", r"\end{table}"])


def _rho(m: dict, k: str) -> str:
    v = m.get(k)
    return "---" if v is None else rf"${v:+.2f}$"


def mechanism_tex() -> str:
    """The association on the retained producers, every fraction, the three
    networks; then the within-section coefficients where a network has them."""
    src = cross_dir("conditional_predictability")
    cols = [("retained_r2_y_exact_vs_recovery_incremental", r"$R^2_{y^*}$"),
            ("retained_r2_x_vs_recovery_incremental", r"$R^2_x$"),
            ("retained_r2_y_exact_vs_recovery_incremental_given_depth", r"\shortstack[r]{$R^2_{y^*}$,\\depth fixed}"),
            ("retained_depth_vs_recovery_incremental", "Depth"),
            ("retained_r2_y_exact_vs_gain_pp", r"$R^2_{y^*}$"),
            ("retained_r2_x_vs_gain_pp", r"$R^2_x$"),
            ("retained_r2_y_exact_vs_gain_pp_given_depth", r"\shortstack[r]{$R^2_{y^*}$,\\depth fixed}"),
            ("retained_r2_y_exact_vs_depth", r"\shortstack[r]{$R^2_{y^*}$\\vs depth}")]
    parts = ["% Generated from the experiment results; do not edit by hand.", "",
             r"\subsection{The association, fraction by fraction}", r"\label{app:mechanism}", "",
             r"Tables~\ref{tab:app-mech-resnet20} to~\ref{tab:app-mech-sections-rfdetrlarge} "
             r"give the Spearman coefficients behind Figure~\ref{fig:res-mechanism}, from the "
             r"single-layer measurement on the planning split, over the producers whose drop after the "
             r"mean-shift correction is at least $0.5\pp$. A dash marks a fraction with fewer "
             r"than five such producers. Depth is the producer's position "
             r"in execution order; the coefficient with depth held fixed is the partial rank "
             r"correlation.", ""]
    # The coefficient plot across fractions; its caption's ranges are read off the
    # same tables, never typed in.
    ranges = []
    for key in MECH_NETWORKS:
        d = json.loads((src / f"recovery_table_{key}.json").read_text())
        v = [d["median"][r]["retained_r2_y_exact_vs_recovery_incremental"] for r in d["ratios"]
             if d["median"][r].get("retained_r2_y_exact_vs_recovery_incremental") is not None]
        ranges.append(rf"${min(v):+.2f}$ to ${max(v):+.2f}$ on {spec(key)['display']}")
    parts += [r"\begin{figure}[!ht]", r"\centering",
              r"\includegraphics[width=\linewidth]{res_mechanism.pdf}",
              r"\caption{Single-layer measurement, planning split: Spearman coefficients "
              r"across the retained producers between $R^2_{y^*}$ or $R^2_x$ "
              r"and the incremental recovery (top row) or the gain in pp (bottom row), at "
              r"every fraction removed. The retained count is printed above each fraction; a "
              r"cross marks a fraction with fewer than five retained producers, where no "
              r"coefficient is given. Against the incremental recovery $R^2_{y^*}$ reads "
              + ", ".join(ranges[:-1]) + " and " + ranges[-1] + ".}",
              r"\label{fig:res-mechanism}", r"\end{figure}", ""]
    labels = {"retained_r2_y_exact_vs_recovery_incremental": r"\quad $R^2_{y^*}$",
              "retained_r2_x_vs_recovery_incremental": r"\quad $R^2_x$",
              "retained_r2_y_exact_vs_recovery_incremental_given_depth":
                  r"\quad $R^2_{y^*}$, depth held fixed",
              "retained_depth_vs_recovery_incremental": r"\quad depth",
              "retained_r2_y_exact_vs_gain_pp": r"\quad $R^2_{y^*}$",
              "retained_r2_x_vs_gain_pp": r"\quad $R^2_x$",
              "retained_r2_y_exact_vs_gain_pp_given_depth": r"\quad $R^2_{y^*}$, depth held fixed",
              "retained_r2_y_exact_vs_depth": r"$R^2_{y^*}$ against depth"}
    groups = [("against the incremental recovery", [k for k, _h in cols[:4]]),
              ("against the gain", [k for k, _h in cols[4:7]]),
              (None, [cols[7][0]])]
    for key in MECH_NETWORKS:
        d = json.loads((src / f"recovery_table_{key}.json").read_text())
        rs = d["ratios"]
        lines = [r"\begin{table}[!ht]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
                 r"\begin{tabular}{@{}l" + "r" * len(rs) + r"@{}}", r"\toprule",
                 r"\textbf{Fraction removed} & " + " & ".join(f"${float(r):g}$" for r in rs)
                 + r" \\", r"\midrule"]
        nr = []
        for r in rs:
            n = d["median"][r]["n_retained"]
            nr.append(f"{min(n)}" if min(n) == max(n) else f"{min(n)}--{max(n)}")
        lines.append(f"Retained, of {d['median'][rs[0]]['n_layers']} & " + " & ".join(nr) + r" \\")
        for title, keys in groups:
            lines.append(r"\addlinespace")
            if title:
                lines.append(r"\multicolumn{" + str(len(rs) + 1) + r"}{@{}l}{\emph{" + title + r"}} \\")
            for k in keys:
                lines.append(labels[k] + " & " + " & ".join(_rho(d["median"][r], k) for r in rs)
                             + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  rf"\caption{{{spec(key)['display']}: Spearman coefficients across the "
                  r"retained producers at each removed fraction"
                  + r".}",
                  rf"\label{{tab:app-mech-{key.replace('_', '')}}}", r"\end{table}", ""]
        parts += lines
        # Sections in the order the forward pass meets them, as the text reads them.
        secs = sorted({s for r in d["ratios"] for s in d["median"][r].get("retained_by_section", {})},
                      key=list(SECTION_NAME).index)
        if not secs:
            continue
        lines = [r"\begin{table}[!ht]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
                 r"\begin{tabular}{@{}l" + "rrr" * len(secs) + r"@{}}", r"\toprule",
                 " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{SECTION_NAME[x]}}}}}"
                                    for x in secs) + r" \\",
                 "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(secs))),
                 r"\textbf{Fraction} & " + " & ".join(
                     r"\textbf{n} & \textbf{\shortstack[r]{Incr.\\recovery}} & \textbf{Gain}"
                     for _x in secs) + r" \\", r"\midrule"]
        for r in d["ratios"]:
            by = d["median"][r].get("retained_by_section", {})
            cells = []
            for x in secs:
                if x in by:
                    nn = by[x]["n"]
                    nn = nn[0] if isinstance(nn, list) else nn
                    cells += [f"${nn}$", _rho(by[x], "r2_y_exact_vs_recovery_incremental"),
                              _rho(by[x], "r2_y_exact_vs_gain_pp")]
                else:
                    cells += ["---"] * 3
            lines.append(f"${float(r):g}$ & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  rf"\caption{{{spec(key)['display']}: $R^2_{{y^*}}$ against each target "
                  r"within each section holding at least five retained producers; a dash "
                  r"marks a section with fewer at that fraction.}",
                  rf"\label{{tab:app-mech-sections-{key.replace('_', '')}}}", r"\end{table}", ""]
        parts += lines
    tex = "\n".join(parts)
    for i, line in enumerate(tex.splitlines(), 1):
        if line.count("$") % 2:
            raise SystemExit(f"  ! unbalanced math mode on generated line {i}: {line[:90]}")
    return tex


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "latex" / "sections" /
                    "generated" / "app_full_tables.tex")
    ap.add_argument("--cost-out", type=Path,
                    default=ROOT / "latex" / "sections" /
                    "generated" / "app_cost_totals.tex")
    ap.add_argument("--mech-out", type=Path,
                    default=ROOT / "latex" / "sections" /
                    "generated" / "app_mechanism_tables.tex")
    args = ap.parse_args()

    # --- the operation totals, read from the committed count ---------------
    # The dense reference beside them is the one every allocated cell records.
    mac = json.loads((cross_dir("derived_tables") / "mac_costs.json").read_text())
    rows = []
    for k in ORDER:
        _rows, dense = _cells(sorted(glob.glob(
            str(allocated_dir(k) / "budget_*" / ladder_csv_name(k)))))
        refs = sorted(set(dense.values()))
        if len(refs) != 1:
            raise SystemExit(f"  ! {k}: the cells record {refs}; one dense reference expected")
        digits = 4 if spec(k)["measure"].startswith("top-1") else 6
        m = mac["models"][k]
        rows.append(f"{m['display_name']} & ${refs[0]:.{digits}f}$ {SHORT[spec(k)['measure']]} & "
                    f"${m['params_dense']:,}$ & ${m['macs_dense']:,}$ \\\\".replace(",", "{,}"))
    cost = ["% Generated from the experiment results; do not edit by hand.", "",
            r"\begin{center}\small\captionsetup{type=table}",
            r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
            r"\textbf{Network} & \textbf{Dense reference} & \textbf{Parameters} & "
            r"\textbf{Multiply-accumulates} \\", r"\midrule", *rows,
            r"\bottomrule", r"\end{tabular}",
            r"\caption{The dense reference of each network, its parameters and the "
            r"multiply-accumulates of one forward pass at its input size "
            r"(Table~\ref{tab:exp-models}).}", r"\end{center}"]
    args.cost_out.parent.mkdir(parents=True, exist_ok=True)
    args.cost_out.write_text("\n".join(cost) + "\n")
    print(f"  wrote {args.cost_out.relative_to(ROOT)}")

    parts = ["% Generated from the experiment results; do not edit by hand.",
             "", r"\subsection{The allocated operating points in full}",
             r"\label{app:allocated}", "",
             "Tables~\\ref{tab:app-alloc-params-simplecnn} to~\\ref{tab:app-alloc-macs-rfdetrlarge} "
             "list every allocated operating point of each network under both objectives, with "
             "the five repair variants applied to the same cut and scored on the evaluation "
             "split; Chapter~\\ref{ch:results} shows one point per network and the detectors' "
             "curves. The highest score of each row is in bold; between the two solves the "
             "order can change with the calibration draw (Appendix~\\ref{sec:app-draws}).", ""]
    for objective, oname in OBJECTIVES.items():
        for key in ORDER:
            rows, dense = _cells(sorted(glob.glob(
                str(allocated_dir(key, objective=objective) / "budget_*"
                    / ladder_csv_name(key)))))
            if not rows:
                continue
            sp = spec(key)
            d = sorted(set(dense.values()))
            ds = (f"{d[0]:.4f}" if len(d) == 1
                  else f"{np.median(d):.4f}, range {min(d):.4f} to {max(d):.4f}")
            parts.append(_table(
                key, rows, dense,
                rf"{sp['display']}, {oname}: every allocated operating point. "
                rf"Dense {ds} {sp['measure']}.",
                f"tab:app-alloc-{objective}-{key.replace('_', '')}",
                _mac_by_cell(key, objective)))
            parts.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(parts) + "\n")
    print(f"  wrote {args.out.relative_to(ROOT)}")
    args.mech_out.write_text(mechanism_tex() + "\n")
    print(f"  wrote {args.mech_out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
