"""
===============================================================================
File:               ch06_results.py
Project:            suture - thesis document, thesis/latex
Author:             Tommaso Vezzoli
Description:        Chapter 6's figures, drawn from the committed results.

                    Every figure is drawn at the size it is printed, 5.787 in
                    wide, so that a label keeps its size on the page. Titles
                    and interpretation belong to the LaTeX caption.

                    A colour stands for one kind of thing: the sections of a
                    network (blue backbone, green neck, purple transformer,
                    orange head) or a repair variant.

                    Two networks never share an axis: their tasks, measures and
                    dense scores differ. A margin between variants is a
                    difference within one trained instance, and the median is
                    taken over those differences. The floor of the CIFAR
                    networks is chance (0.1000), not zero.
===============================================================================
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, _save

sys.path.insert(0, os.path.dirname(ROOT))
from thesis.results_layout import (  # noqa: E402
    CLASSIFIERS, DETECTORS, FLOOR, ORDER, VARIANTS, allocated_dir, cross_dir,
    diagnostics_dir, ladder_csv_name, manifest_path, model_dir, plans_dir,
    spec,
)

# --- the printed size ------------------------------------------------------
# The drawing width, 418.25 pt. The text block, once the template sets its margins, is
# 455.24 pt, so a figure set at \linewidth prints 8.8 % larger than drawn.
TEXTWIDTH = 418.25 / 72.27

# --- palette 1: network sections (the architecture grammar) ----------------
SECTION = {"backbone": "#1f77b4", "neck": "#2ca02c", "transformer": "#7B5EA7",
           "head": "#ff7f0e", "other": "#8c8c8c"}
REMOVED = "#d9d9d9"

# --- palette 2: repair variants (deliberately NOT the section colours) -----
# A sequential ramp from "nothing done" to "everything done", so the ordering
# the ledger measures is visible before a legend is read.
VARIANT_COLOUR = {
    "none":       "#9E9E9E",
    "mean_shift": "#F2B880",
    "mean_var":   "#E08A3C",
    "full":       "#2C6FA8",
    "full_var":   "#14364F",
}
VARIANT_LABEL = {
    "none": "no repair", "mean_shift": "mean-shift", "mean_var": "mean and variance",
    "full": "solve", "full_var": "solve with variance",
}
VARIANT_MARK = {"none": "o", "mean_shift": "^", "mean_var": "v",
                "full": "s", "full_var": "D"}

# --- palette 3: the four networks ------------------------------------------
# Needed only where a quantity is DIMENSIONLESS and the four may therefore
# share one axis. Classifiers and detectors are NOT grouped, by colour or by
# anything else: the additivity measurement has SimpleCNN at ~1.0 and ResNet-20
# at ~4.0, so a visual grouping would assert a split the evidence denies.
# Colourblind-safe hues, with a distinct marker each so colour is never the
# only channel.
NETWORK = {
    "simplecnn":       ("#0072B2", "o"),
    "resnet20":        ("#D55E00", "s"),
    "yolo_nas_pose_n": ("#009E73", "^"),
    "rfdetr_large":    ("#CC79A7", "D"),
}

# The `kind` values a propagation artefact records for the layers that carry
# the computation, as `suture.utils.layer_profile` spells them: Conv2d becomes
# "conv" and Linear becomes "linear", everything else keeps its class name.
# Drawing the normalisation layers as well plots the same place in the
# network twice, once before and once after a per-channel affine rescaling.
OPERATOR_KINDS = {"conv", "linear", "ConvTranspose2d", "MultiheadAttention"}

ACCENT_CUT = "#B4423C"   # the cut itself: in NEITHER palette,
                         # because it is not a section and not a variant
GRID = "#E6E6E6"
AXIS = "#6E6E6E"
INK = "#222222"

NAME = {k: spec(k)["display"] for k in ORDER}
MEASURE = {k: spec(k)["measure"] for k in ORDER}
# Short forms for axis labels ONLY. The full measure still appears on
# every accuracy axis; "pp of precision" said neither which precision nor
# whose, which is the ambiguity this chapter exists to avoid.
MEASURE_SHORT = {"simplecnn": "top-1", "resnet20": "top-1",
                 "yolo_nas_pose_n": "OKS AP", "rfdetr_large": "box AP"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})


# --------------------------------------------------------------------------
# readers -- every number comes off a committed artefact at draw time
#
# Several of these are unreferenced while chapter 6 is rebuilt object by
# object. They are READERS and derived-quantity helpers, not drawing code, so
# they carry no design decision from the superseded chapter; O2 to O8 consume
# them as they land. Whatever is still unused when the eight are done gets
# deleted then, rather than left to rot as something that looks available.
# --------------------------------------------------------------------------

def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _dense(key):
    for path in sorted(glob.glob(str(allocated_dir(key) / "budget_*"
                                     / ladder_csv_name(key)))):
        for r in _rows(path):
            return float(r["baseline"])
    raise FileNotFoundError(key)


def _paired_margin(key, a="full_var", b="full"):
    """Median over trained instances of the PAIRED difference a - b, in pp.

    NOT median(a) - median(b).  On a network with several trained instances
    those differ, and the ledger takes the paired form: within an instance, same
    weights and same cut, then medianed.  The unpaired form manufactured a
    negative on ResNet-20 and drew a crossover the ledger says does not exist.
    """
    per = {}
    for path in sorted(glob.glob(str(allocated_dir(key) / "budget_*" /
                                     ladder_csv_name(key)))):
        for r in _rows(path):
            if r.get("point_kind") != "allocated":
                continue
            per.setdefault((round(float(r["param_red_pct"]), 6), r.get("seed", "")),
                           {})[r["arm"]] = float(r["metric"])
    out = {}
    for (pr, _s), arms in per.items():
        if a in arms and b in arms:
            out.setdefault(pr, []).append(100.0 * (arms[a] - arms[b]))
    return sorted((pr, float(np.median(v))) for pr, v in out.items())


def _sustained_crossover(xs, ys):
    """The point past which the margin never goes negative again.

    NOT the first sign change, which any shallow wobble triggers: SimpleCNN's
    margin oscillates around zero four times before settling.  None when nothing
    is negative, which is the ledger's own reading of ResNet-20.
    """
    last = None
    for i, y in enumerate(ys):
        if y < 0:
            last = i
    return None if last is None or last + 1 >= len(xs) else xs[last + 1]


def _sensitivity_rows(key):
    """The single-layer table, wherever the manifest says it is."""
    man = json.loads(manifest_path(key).read_text())
    p = (man.get("sensitivity") or {}).get("primary")
    return _rows(os.path.join(ROOT, p["path"])) if p else []


# --------------------------------------------------------------------------
# panel furniture
# --------------------------------------------------------------------------

def _diagnostic_cell(key, which="under_5pp"):
    """The budget a diagnostic ran at, read off the manifest -- never globbed.

    There are now TWO diagnostic points per network (the most compressed
    under a 5 pp solve drop, and under 10 pp), so `sorted(glob(...))[-1]`
    silently picks whichever sorts last: "budget_10.0" < "budget_5.0" as
    STRINGS, so it would take the milder point while appearing to take the
    deeper one. Ask the manifest which is which.
    """
    man = json.loads(manifest_path(key).read_text())
    pts = (man.get("diagnostic_operating_points") or {}).get("points") or {}
    hit = pts.get(which)
    return (hit["cell"].split("_", 1)[1], hit["param_red_pct"]) if hit else None


def _frame(ax, title=None, *, gridaxis="y"):
    if title:
        ax.set_title(title, color=INK, pad=4)
    ax.grid(axis=gridaxis, lw=0.5, color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)
        ax.spines[s].set_color(AXIS)
    ax.tick_params(width=0.6, color=AXIS, length=2.5, labelcolor=INK)


# --------------------------------------------------------------------------
# O1  the activation-deviation trace
# --------------------------------------------------------------------------

def _single_layer_trace(key="yolo_nas_pose_n"):
    """The single-layer trace on the evaluation split, for the experiment the
    probe-convergence record names (its probes are the training-image ones).

    Exactly one evaluation trace per experiment, or the figure would pick one.
    """
    rec_path = diagnostics_dir(key) / "single_layer_probe_convergence.json"
    if not rec_path.is_file():
        return None
    rec = json.loads(rec_path.read_text())["records"][0]
    stem = rec["canonical"]["file"].rsplit("_probe", 1)[0]
    found = sorted(diagnostics_dir(key).glob(f"{stem}_probe*{TRACE_SPLIT}.json"))
    if len(found) > 1:
        raise SystemExit(f"  ! {key}: {len(found)} evaluation traces for {stem}")
    if not found:
        return None
    return json.loads(found[0].read_text()), rec


TRACE_STYLE = {"none": (0, (3, 1.6)), "mean_shift": "-", "full": "-"}
#: The traces the figures draw: the evaluation split's 5,000 images, the images the
#: task score is read on (`activation_propagation.py --probe-split evaluation`).
TRACE_SPLIT = "_evaluation"
BAND = "#F1F3F5"         # alternate section bands
UNREACHED = "#9A9A9A"


def _trace_panel(ax, doc, variants, label, *, sections_above, top=1.2):
    """One activation-deviation trace on its axes.

    Only the OPERATOR subset is drawn (`OPERATOR_KINDS`). A normalisation
    layer's output is its own convolution's output after a per-channel affine
    rescaling, so drawing it is the same place in the network twice; on this
    detector it doubled the x-axis and laid a sawtooth over the trace.

    A module no cut reaches reads exactly 0.0 in every variant. Joining a
    line through those would plunge it to zero and back and read as "the
    repair is perfect here", which is the opposite of true. The curves are
    BROKEN across them and each is drawn as a grey dash under the axis. The
    modules upstream of the first cut are 0.0 by construction and stay on
    the line.
    """
    rows = [r for r in doc["series"]["none"] if r["kind"] in OPERATOR_KINDS]
    keep = {r["index"] for r in rows}
    pos = {r["index"]: i for i, r in enumerate(rows)}
    dev = {v: {r["index"]: r["deviation"] for r in doc["series"][v]
               if r["index"] in keep and r["paired"]} for v in variants}
    if any(set(dev[v]) != set(dev["none"]) for v in variants):
        raise SystemExit(f"  ! {doc['model']}: the variants pair different modules")
    cut = sorted(pos[r["index"]] for r in rows if not r["paired"])
    paired = sorted(dev["none"])
    unreached = {i for i in paired if pos[i] > cut[0]
                 and all(dev[v][i] == 0.0 for v in variants)}

    _frame(ax)
    bounds, prev = [], None
    for r in rows:
        if r["section"] != prev:
            bounds.append((pos[r["index"]], r["section"]))
            prev = r["section"]
    ends = [a for a, _ in bounds[1:]] + [len(rows)]
    for j, ((a, sec), b) in enumerate(zip(bounds, ends)):
        if j % 2 == 0:
            ax.axvspan(a - 0.5, b - 0.5, color=BAND, lw=0, zorder=0)
        if sections_above:
            ax.text((a + b - 1) / 2, 1.02, sec, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color=AXIS)
    for c in cut:
        ax.axvline(c, color=AXIS, lw=0.6, ls=(0, (1, 2)), zorder=1)
    for i in unreached:
        ax.plot([pos[i] - 0.45, pos[i] + 0.45], [-0.035, -0.035], color=UNREACHED,
                lw=2.2, solid_capstyle="butt", zorder=4, clip_on=False)
    last = {}
    for v in variants:
        xs = [pos[i] if i not in unreached else np.nan for i in paired]
        ys = [dev[v][i] if i not in unreached else np.nan for i in paired]
        ax.plot(xs, ys, lw=1.0, ls=TRACE_STYLE[v], color=VARIANT_COLOUR[v],
                marker=VARIANT_MARK[v], ms=1.8, mew=0, zorder=3)
        last[v] = ys[-1]
    # The lines are labelled at their right end and nudged
    # apart: the mean shift and no repair end within 0.2 of each other.
    floor = -1.0
    for v in sorted(variants, key=lambda u: last[u]):
        floor = max(last[v], floor + 0.13)
        ax.text(len(rows) + 0.8, floor, VARIANT_LABEL[v], ha="left", va="center",
                fontsize=8, color=INK, clip_on=False)
    if label:
        ax.text(0.0, 1.13 if sections_above else 1.0, label, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=8.5, color=INK, weight="bold")
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylim(-0.06, top)
    ax.set_yticks([t for t in (0.0, 0.5, 1.0, 1.5, 2.0) if t <= top])
    ax.set_xticks([])
    ax.set_ylabel("relative deviation\nfrom dense")
    return len(rows), len(cut), len(unreached)


def res_trace(key):
    """How far each operator's output moves from the dense network's, in
    execution order.

    YOLO-NAS-Pose-N, in the body: (a) one producer cut alone, no repair
    against the solve; (b) the plan Table 8 prints, no repair, the mean shift
    and the solve. RF-DETR-Large, in the appendix: its Table 8 plan alone,
    traced up to the decoder's data-dependent selection of proposals, past
    which the two networks' activations index different objects
    (`stopped_at`).

    The plan is the manifest's `under_5pp` cell, never globbed, so the
    trace follows Table 8 when a re-measurement moves it.
    A plot is a derived table: the unpaired operators must be exactly the
    plan's cut layers inside the traced span, or the dotted lines mark the
    wrong places. Checked here against the plan file the trace names.
    This shows module OUTPUTS on the evaluation images, not a task score.
    """
    b, _ = _diagnostic_cell(key, "under_5pp")
    plan = json.loads((diagnostics_dir(key)
                       / f"activation_propagation_budget_{b}{TRACE_SPLIT}.json").read_text())
    if plan["probe"].get("split") != "evaluation":
        raise SystemExit(f"  ! {key}: the plan trace is not on the evaluation split")
    cuts = {e["conv_name"] for e in json.loads(
        open(os.path.join(ROOT, plan["plan"])).read())["plan"]}
    traced = {r["layer"] for r in plan["series"]["none"]}
    if {r["layer"] for r in plan["series"]["none"] if not r["paired"]} != cuts & traced:
        raise SystemExit(f"  ! {key}: the trace's unpaired modules are not the plan's cuts")
    # A one-panel figure carries no title: what it shows, and where the
    # trace stops, is the caption's.
    panels = [(plan, ("none", "mean_shift", "full"), None)]
    if key == "yolo_nas_pose_n":
        got = _single_layer_trace(key)
        if got is None:
            print("  (res_trace skipped: the single-layer trace is not measured yet)")
            return
        panels = [(got[0], ("none", "full"), "(a) one layer cut alone"),
                  (plan, ("none", "mean_shift", "full"),
                   f"(b) the plan of Table 8: {len(cuts)} layers cut")]

    # One vertical range for every panel, fitted to the largest value drawn: a
    # fixed 1.2 once clipped no repair's 1.392 at `heads.head1.reg_pred`.
    top = max(1.2, 1.05 * max(r["deviation"] for doc, variants, _ in panels for v in variants
                              for r in doc["series"][v]
                              if r["paired"] and r["kind"] in OPERATOR_KINDS))
    fig, axes = plt.subplots(len(panels), 1, figsize=(TEXTWIDTH, 1.75 * len(panels)),
                             sharex=True, squeeze=False)
    unreached = 0
    for k, (ax, (doc, variants, lab)) in enumerate(zip(axes[:, 0], panels)):
        n, c, u = _trace_panel(ax, doc, variants, lab, sections_above=(k == 0), top=top)
        unreached += u
        print(f"      {NAME[key]:<18} {lab or 'plan'}: {n} operators, {c} cut, {u} not reached")
    print(f"      {NAME[key]:<18} plan cuts {len(cuts)}, {len(cuts & traced)} traced; "
          f"stopped at {plan['stopped_at']}")
    axes[-1, 0].set_xlabel("layer, in execution order (dotted: a cut layer"
                           + ("; grey dash: not reached by any cut)" if unreached else ")"))
    fig.tight_layout(h_pad=1.4, rect=(0, 0, 0.9, 1))
    _save(fig, f"res_trace_{key}.pdf", target_w=TEXTWIDTH)


# --------------------------------------------------------------------------
# O2  the single-layer sensitivity table, as a heatmap
# --------------------------------------------------------------------------

def _execution_index(key):
    """{layer: position in one traced forward pass}.

    The wiring's `admitted` list is NOT execution order: it is the order the
    admission test happened to accept candidates in, and checking showed it
    inverted at 5 places in the first 70. Ordering a figure by it would put
    layers that run late on the left. The propagation artefact records the real
    traced position, so that is the source, and it also makes O1 and O2 share
    one x-axis.
    """
    got = _single_layer_trace(key)
    if got is None:
        return None
    doc, _ = got
    return {r["layer"]: r["index"] for r in doc["series"]["none"]}


def res_sensitivity_map(key="yolo_nas_pose_n"):
    """Damage from cutting one layer, at each of the seven frozen fractions.

    One producer is cut and nothing else, on the planning split. It is not comparable with an allocated point.

    The colour scale is SYMMETRIC-LOG and the caption must say so. Damage
    runs from just below zero to tens of points (the ledger, *Planning*), with
    most cells within a few points, so a linear scale would show nothing below
    the few points where every allocator budget sits. The linear threshold is
    0.1 pp, below which the marginally negative cells live; those are cuts that
    left planning-split AP a few thousandths higher, which is noise and is
    drawn as such rather than clipped away.

    Cells are drawn flat. The grid is seven frozen fractions and 70 measured
    producers; nothing is interpolated between them.

    FOR THE CAPTION, because the eye gets this wrong: the head reads pale
    and it is NOT uniformly cheap. Its median damage is the lowest of the three
    sections at 0.125 (0.04 against 0.18 backbone and 0.29 neck pp) and at 0.875
    (4.44 against 5.33 and 10.66; ledger, *Planning*), but at 0.625 and 0.75 the
    backbone's median is below the head's. The pale look is driven by the bottom
    rows.
    """
    import matplotlib.colors as mcolors

    rows = _sensitivity_rows(key)
    if not rows:
        print("  (res_sensitivity_map skipped: no sensitivity table)")
        return
    order = _execution_index(key)
    if order is None:
        print("  (res_sensitivity_map skipped: no execution order available)")
        return

    layers = sorted({r["layer"] for r in rows})
    missing = [l for l in layers if l not in order]
    if missing:
        raise SystemExit(f"  ! {len(missing)} producer(s) have no traced "
                         f"position, so the x-axis would be a guess: {missing[:3]}")
    layers.sort(key=lambda l: order[l])
    ratios = sorted({float(r["ratio"]) for r in rows})

    grid = np.full((len(ratios), len(layers)), np.nan)
    col = {l: i for i, l in enumerate(layers)}
    row = {v: i for i, v in enumerate(ratios)}
    for r in rows:
        grid[row[float(r["ratio"])], col[r["layer"]]] = float(r["damage_pp"])
    if np.isnan(grid).any():
        raise SystemExit(f"  ! {int(np.isnan(grid).sum())} empty cell(s): the "
                         "table is not a full producer x fraction grid")

    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.0))
    norm = mcolors.SymLogNorm(linthresh=0.1, linscale=0.6,
                              vmin=-0.1, vmax=float(grid.max()), base=10)
    mesh = ax.pcolormesh(np.arange(len(layers) + 1),
                         np.arange(len(ratios) + 1), grid,
                         cmap="Reds", norm=norm, shading="flat",
                         # No cell edges. At 70 columns a 0.15 pt white rule
                         # between cells fragments the image into stripes and
                         # the eye reads the stripes, not the values. Flat
                         # shading already guarantees nothing is interpolated.
                         edgecolors="none")

    # A one-sided palette cannot show sign: the 14 marginally negative cells,
    # which the allocator counts as zero, take the palest colours, as near-zero
    # drops do. The caption says so.
    neg = np.argwhere(grid < 0.0)
    if len(neg):
        print(f"      {len(neg)} marginally negative cell(s), least {grid.min():.3f} pp")

    # section spans, in the same grammar as O1
    sec = [l.split(".")[0] for l in layers]
    sec = ["head" if x.startswith("head") else x for x in sec]
    bounds = [0] + [i for i in range(1, len(sec)) if sec[i] != sec[i - 1]]
    for b in bounds[1:]:
        ax.axvline(b, color=AXIS, lw=0.8)
    trans = ax.get_xaxis_transform()
    for a, b in zip(bounds, bounds[1:] + [len(sec)]):
        ax.text((a + b) / 2, 1.04, sec[a], transform=trans, ha="center",
                va="bottom", fontsize=7.5, color=SECTION.get(sec[a], INK),
                clip_on=False)

    ax.set_yticks(np.arange(len(ratios)) + 0.5)
    ax.set_yticklabels([f"{v:.3f}".rstrip("0") for v in ratios])
    ax.set_ylabel("fraction removed")
    ax.set_xlabel(f"admitted producer, in execution order ({len(layers)} producers)")
    ax.set_xticks([])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(width=0.6, color=AXIS, length=0, labelcolor=INK)

    cb = fig.colorbar(mesh, ax=ax, pad=0.012, fraction=0.030, aspect=12)
    cb.set_ticks([0, 0.1, 1, 10, 50])
    cb.set_ticklabels(["0", "0.1", "1", "10", "50"])
    cb.set_label(f"drop in {MEASURE_SHORT[key]}, one layer cut (pp)", fontsize=7.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=2, labelsize=7.5)

    _save(fig, "res_sensitivity_map.pdf", target_w=TEXTWIDTH)
    print(f"      {len(layers)} producers x {len(ratios)} fractions, "
          f"damage {grid.min():.3f} to {grid.max():.3f} pp")



# --------------------------------------------------------------------------
# O3  predicted against realised drop, in pp
# --------------------------------------------------------------------------

def res_allocation(key="yolo_nas_pose_n"):
    """Does the sum the allocator bounds equal the drop it gets?

    Every committed plan of both objectives on one network: the predicted drop
    (the sum of its cuts' single-layer drops, negatives counted as zero) against
    the realised drop of the cuts made together, both on the planning split under
    the solve, both from the plan files (`allocation_additivity.json`). One panel:
    the objectives are two marker styles, the colours and markers of O5.

    Drops in pp, not the ratio. The ratio divides by the prediction, so the
    plans predicted near zero dominate any ratio plot; in pp the reader sees an
    offset from the diagonal, not an explosion. The ratio is in the table.

    The detectors' figures are in the chapter, the classifiers' in the appendix.
    Square, equal axes, half the text width, so the diagonal is at 45 degrees.
    """
    doc = json.loads((cross_dir("derived_tables") / "allocation_additivity.json").read_text())
    series = {"params": doc["models"][key]["rows"], "macs": doc["models_macs"][key]["rows"]}
    allv = [v for rows in series.values() for r in rows
            for v in (r["predicted_damage_pp"], r["realised_damage_pp"])]
    hi = max(allv) * 1.06
    # 0.48 of the text width: chapter 6 sets the two detectors side by side.
    fig, ax = plt.subplots(figsize=(0.48 * TEXTWIDTH, 0.48 * TEXTWIDTH))
    _frame(ax, gridaxis="both")
    ax.plot([0, hi], [0, hi], color=AXIS, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(0.97 * hi, 0.75 * hi, "equal", ha="right", va="top", fontsize=8,
            color=AXIS)   # below the diagonal, so the line never crosses it
    for obj, rows in series.items():
        col, mark, lab = OBJECTIVE[obj]
        ax.plot([r["predicted_damage_pp"] for r in rows],
                [r["realised_damage_pp"] for r in rows], ls="none", marker=mark,
                ms=3.6, mew=0, color=col, label=lab, zorder=3)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    step = 5 if hi > 12 else (2 if hi > 5 else 1)
    ax.set_xticks(np.arange(0, hi, step))
    ax.set_yticks(np.arange(0, hi, step))
    ax.set_xlabel(f"predicted drop (pp of {MEASURE_SHORT[key]})")
    ax.set_ylabel(f"realised drop (pp of {MEASURE_SHORT[key]})")
    # Lower right: no plan lies far below the diagonal on any network.
    ax.legend(loc="lower right", frameon=False, handlelength=1.0, borderpad=0.1,
              handletextpad=0.4)
    _save(fig, f"res_allocation_{key}.pdf", target_w=0.48 * TEXTWIDTH)
    for obj, rows in series.items():
        pr = [r["predicted_damage_pp"] for r in rows]
        re = [r["realised_damage_pp"] for r in rows]
        print(f"      {NAME[key]:<18} {obj:<6} {len(rows):2d} plans, predicted "
              f"{min(pr):.2f}-{max(pr):.2f} pp, realised {min(re):.2f}-{max(re):.2f} pp")


# --------------------------------------------------------------------------
# O5  the allocated curves on the two detectors
# --------------------------------------------------------------------------

def _opv_module():
    """`operating_point_variants.py`, imported rather than reimplemented.

    Its `_collect` is keyed on the CELL, which is the property this figure
    depends on: the repaired arm can carry more parameters than `none` at the
    identical cut (on ResNet-20 and YOLO-NAS-Pose-N), so keying on compression
    would place the two
    series at slightly different x positions and the comparison would be drawn
    between points that are not the same point.
    """
    import importlib.util
    sp = importlib.util.spec_from_file_location(
        "opv", os.path.join(ROOT, "scripts", "operating_point_variants.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


# The multiply-accumulate objective is ink, not orange: orange already means
# the head and the two corrections, and these figures plot the solve's score.
OBJECTIVE = {"params": ("#2C6FA8", "o", "parameter objective"),
             "macs": (INK, "s", "multiply-accumulate objective")}
PLANE = {"params": ("param_red_pct", "dominated_on_params", "parameters removed (%)"),
         "macs": ("mac_red_pct", "dominated_on_macs", "multiply-accumulates removed (%)")}


def _objective_points(key):
    """Both objectives' allocated points on one detector, and the cell Table 8 rings.

    One source for both figures: `objective_points.json`, the gated table.
    Its compressions are the REPAIRED arm's at each cell, the conservative
    figure the thesis prints, for every variant's score; using each arm's own
    would offset the curves by the bias vectors the solve adds.
    """
    doc = json.loads((cross_dir("derived_tables") / "objective_points.json").read_text())
    man = json.loads(manifest_path(key).read_text())
    return doc["models"][key], man["diagnostic_operating_points"]["points"]["under_5pp"]["cell"]


def _smaller_sides(key):
    """The dense network at each input side below the native one, from the
    gated table `smaller_inputs.json`."""
    doc = json.loads((cross_dir("derived_tables") / "smaller_inputs.json").read_text())
    rec = doc["models"][key]
    return [s for s in rec["sides"] if s["input_px"] != rec["native_px"]]


def _dense_line(ax, dense):
    ax.axhline(dense, color=AXIS, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(0.99, dense, f"dense {dense:.4f}", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=8, color=AXIS)


def res_detector_curves(key):
    """No repair against the solve on one detector, each objective on the
    plane it maximises: the parameter objective against parameters removed,
    the multiply-accumulate objective against multiply-accumulates removed.

    One figure per detector; the two panels are its two objectives.
    Markers at every observation: a handful of measured operating points
    per objective, one per distinct plan, not a dense trace. The ringed point
    is the one Table 8 prints.
    """
    rec, ring = _objective_points(key)
    dense = _dense(key)
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4), sharey=True)
    for ax, obj in zip(axes, ("params", "macs")):
        xkey, _, xlabel = PLANE[obj]
        _frame(ax)
        _dense_line(ax, dense)
        pts = sorted((p[xkey], p["metric"]["none"], p["metric"]["full"], p["cell"])
                     for p in rec[obj])
        xs = [p[0] for p in pts]
        # The gap between the two curves IS what the repair buys, so it is
        # shaded. Both series sit at the same cells, so pairing by position
        # pairs the same plan.
        ax.fill_between(xs, [p[1] for p in pts], [p[2] for p in pts],
                        color=VARIANT_COLOUR["full"], alpha=0.10, lw=0, zorder=2)
        for v, j in (("none", 1), ("full", 2)):
            ax.plot(xs, [p[j] for p in pts], lw=1.1, color=VARIANT_COLOUR[v],
                    marker=VARIANT_MARK[v], ms=3.4, mew=0, label=VARIANT_LABEL[v], zorder=3)
        if obj == "params":
            for x, _, y, cell in pts:
                if cell == ring:
                    ax.plot(x, y, marker="o", ms=9, mfc="none", mew=0.9, color=INK, zorder=4)
        ax.set_title(OBJECTIVE[obj][2], color=INK, pad=4, fontsize=8.5)
        ax.set_xlabel(xlabel)
        ax.set_ylim(FLOOR[key] - 0.03, dense + 0.06)
    axes[0].set_ylabel(MEASURE_SHORT[key])
    axes[0].legend(loc="lower left", frameon=False, handlelength=1.6, borderpad=0.1,
                   labelspacing=0.3)
    fig.tight_layout(w_pad=1.0)
    _save(fig, f"res_detector_curves_{key}.pdf", target_w=TEXTWIDTH)
    print(f"      {NAME[key]:<18} ringed at {ring}")


# --------------------------------------------------------------------------
# the two allocation objectives, on both planes
# --------------------------------------------------------------------------

def res_objectives(key):
    """Both objectives' points on one detector, the solve's score, on the
    plane of parameters removed and on the plane of multiply-accumulates
    removed.

    Each objective's points are joined in order of x, so each reads as the
    curve that objective traces. A point another point of the same network
    (either objective) dominates on that plane is drawn hollow: the table's
    `dominated_on_params` and `dominated_on_macs`, never recomputed here.
    The objective is the colour and the marker; no repair is left off, as
    it falls to near zero and would squash the range where the two differ.
    """
    rec, ring = _objective_points(key)
    dense = _dense(key)
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4), sharey=True)
    for ax, plane in zip(axes, ("params", "macs")):
        xkey, domkey, xlabel = PLANE[plane]
        _frame(ax, gridaxis="both")
        _dense_line(ax, dense)
        for obj, (col, mark, _) in OBJECTIVE.items():
            pts = sorted((p[xkey], p["metric"]["full"], bool(p[domkey]), p["cell"])
                         for p in rec[obj])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=0.9, zorder=2)
            for x, y, dom, cell in pts:
                ax.plot(x, y, ls="none", marker=mark, ms=4.4, mew=0.9, color=col,
                        mfc="white" if dom else col, zorder=3)
                if obj == "params" and cell == ring:
                    ax.plot(x, y, marker="o", ms=9, mfc="none", mew=0.9, color=INK, zorder=4)
        ax.set_xlabel(xlabel)
    # The dense network at the smaller sides removes no parameter, so it is a
    # point on the multiply-accumulate plane only; not counted in the hollow markers.
    sides = _smaller_sides(key)
    for s in sides:
        axes[1].plot(s["mac_red_pct"], s["metric"], ls="none", marker="x", ms=5, mew=1.1,
                     color=AXIS, zorder=3)
        axes[1].annotate(f"{s['input_px']} px", (s["mac_red_pct"], s["metric"]),
                         xytext=(5, -3), textcoords="offset points", ha="left",
                         fontsize=8, color=AXIS)
    axes[1].set_xlim(right=1.24 * max(s["mac_red_pct"] for s in sides))
    axes[0].set_ylabel(f"{MEASURE_SHORT[key]}, solve")
    handles = [plt.Line2D([], [], color=c, marker=m, ms=4.4, lw=0.9, label=lab)
               for c, m, lab in OBJECTIVE.values()]
    handles.append(plt.Line2D([], [], ls="none", marker="o", ms=4.4, mew=0.9, color=AXIS,
                              mfc="white", label="dominated on this plane"))
    handles.append(plt.Line2D([], [], ls="none", marker="x", ms=5, mew=1.1, color=AXIS,
                              label="dense, smaller input"))
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.9))
    _save(fig, f"res_objectives_{key}.pdf", target_w=TEXTWIDTH)
    for plane in PLANE:
        _, domkey, _ = PLANE[plane]
        print(f"      {NAME[key]:<18} on the {plane} plane, undominated: "
              + ", ".join(f"{obj} {sum(not p[domkey] for p in rec[obj])} of {len(rec[obj])}"
                          for obj in OBJECTIVE))


# --------------------------------------------------------------------------
# O6  where the parameters and the arithmetic actually went
# --------------------------------------------------------------------------

SECTION_ORDER = ["backbone", "neck", "head"]


def _profile_sections(prof, which):
    """Per-section totals, dense and pruned, for `params` or `macs`.

    Reads `whole_model`, NOT the legacy hook-based `totals`/`layers`, which
    cover only traced Conv2d and Linear layers and miss BatchNorm, embeddings
    and every attention product.

    The MAC keys are SCOPE paths and they are NESTED, so a naive sum over
    them double-counts: doing that once read 126.9 G against a true 62.8 G on
    another network. What is stored here is already an exact PARTITION, which
    this function asserts against the recorded total rather than trusting.
    """
    out = {}
    for stage in ("dense", "pruned"):
        book = prof[f"per_module_{which}_{stage}"]
        agg = {k: 0.0 for k in SECTION_ORDER}
        outside = 0.0
        for name, v in book.items():
            # MAC scopes carry a class-name root; parameter names do not.
            path = name.split(".", 1)[1] if which == "macs" and "." in name else name
            head = path.split(".")[0] if path else ""
            head = "head" if head.startswith("head") else head
            if head in agg:
                agg[head] += v
            else:
                outside += v
        total = prof[f"{which}_{stage}"]
        if abs(sum(agg.values()) + outside - total) > 1:
            raise SystemExit(
                f"  ! {which}/{stage}: sections plus residual give "
                f"{sum(agg.values()) + outside:,.0f} against a recorded "
                f"{total:,.0f}; the stored values are not a partition")
        out[stage] = agg
        out[f"{stage}_outside"] = outside
    return out


def res_arch_profile(key="yolo_nas_pose_n"):
    """Where the plan took its parameters, and where it took its arithmetic.

    STRUCTURAL, so the bias vectors the solve writes onto consumers that
    had none are NOT here, and this profile's removed share is not the measured
    cell's (the ledger prints the repaired variant's, 28.340 % at `budget_5.0`).
    The cell's figure is the one the thesis prints and the caption must say
    which this is.

    RF-DETR-Large gets no stage-level chart. Its MAC partition carries a
    negative bucket from a module entered twice under nested scopes, and a
    negative bar is a lie about a stacked chart. Its verified whole-model
    totals are reported instead.
    """
    cell = _diagnostic_cell(key, "under_5pp")
    path = diagnostics_dir(key) / f"arch_profile_budget_{cell[0] if cell else None}.json"
    if not path.is_file():
        print("  (res_arch_profile skipped: no profile)")
        return
    doc = json.loads(path.read_text())
    prof = doc["whole_model"]
    cov = prof["coverage_dense"]
    if cov["params_coverage_pct"] < 99.999 or cov["negative_buckets"]:
        raise SystemExit(
            f"  ! {key}: coverage {cov['params_coverage_pct']} %, negative "
            f"buckets {cov['negative_buckets']}; this profile may not be drawn "
            "as a stacked chart")

    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.95))
    units = [("params", "parameters (millions)", 1e6),
             ("macs", "multiply-accumulates (G)", 1e9)]
    for ax, (which, label, scale) in zip(axes, units):
        agg = _profile_sections(prof, which)
        y = np.arange(len(SECTION_ORDER))[::-1]
        _frame(ax, gridaxis="x")
        for i, sec in zip(y, SECTION_ORDER):
            kept = agg["pruned"][sec] / scale
            dense = agg["dense"][sec] / scale
            ax.barh(i, dense, height=0.62, color=REMOVED, lw=0, zorder=2)
            ax.barh(i, kept, height=0.62, color=SECTION[sec], lw=0, zorder=3)
            cut = 100.0 * (1 - agg["pruned"][sec] / agg["dense"][sec])
            # No usetex in this module, so a LaTeX escape is LITERAL here:
            # "\\%" drew the backslash. A plain percent sign is correct.
            # A magnitude, not a signed value: the legend already says
            # "removed by the plan", and "-39%" beside it reads as a double
            # negative.
            ax.text(dense * 1.03, i, f"{cut:.0f}%", va="center",
                    ha="left", fontsize=7, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(SECTION_ORDER)
        ax.set_xlabel(label)
        # Headroom for the label at the end of each bar. At 1.20 the left
        # panel's "39%" ran into the right panel's tick labels.
        ax.set_xlim(0, max(agg["dense"].values()) / scale * 1.34)
    # A PROXY artist, not an empty barh: `ax.barh([], [], color=...)` makes a
    # container with no patches, and the legend then drew both entries in the
    # first real bar's colour, so "removed" showed as blue.
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor=REMOVED, label="removed by the plan")],
                   loc="upper center", bbox_to_anchor=(1.05, -0.30),
                   frameon=False, handlelength=1.4, borderpad=0.1)
    _save(fig, "res_arch_profile.pdf", target_w=TEXTWIDTH)
    print(f"      {NAME[key]} at {doc['cell'].rsplit('/', 1)[-1]}: "
          f"params -{prof['param_red_pct']:.3f} % (structural), "
          f"MACs -{prof['mac_red_pct']:.3f} %")



# --------------------------------------------------------------------------
# O7  which repair variant, and where the variance correction turns
# --------------------------------------------------------------------------

def _draw_margins(key, a="full_var", b="full"):
    """{cell: {draw: margin a - b in pp}} from the calibration-draw table.

    Draw "0" is the protocol cell; the others are its replicates, the plan and
    keep-sets held fixed. One trained instance only: on a network with several
    a margin is formed within each and then reduced, which this does not do.
    """
    doc = json.loads((cross_dir("derived_tables") / "calibration_draws.json").read_text())
    out = {}
    for c in doc["models"][key]["cells"]:
        if list(c["scores"]) != [""]:
            raise SystemExit(f"  ! {key}: several trained instances; the margins "
                             "would need pairing within each first")
        out[c["cell"]] = {d: 100.0 * (sc[a] - sc[b])
                          for d, sc in c["scores"][""].items() if a in sc and b in sc}
    return out


def _crossover_all_draws(xs, margins):
    """The first point after the last one at which ANY draw's margin is negative,
    or None when none is negative or the last point is."""
    last = None
    for i, ms in enumerate(margins):
        if any(m < 0 for m in ms):
            last = i
    return None if last is None or last + 1 >= len(xs) else xs[last + 1]


def res_variants(key="yolo_nas_pose_n"):
    """The five arms across one network's allocated range, and the
    variance-correction margin in every calibration draw.

    Both panels are one network. The margin is in percentage points of that
    network's own measure, so OKS average precision and box
    average precision may not share an axis any more than top-1 accuracy could.
    The second detector's variants are stated from the ledger in prose; they
    differ only in the fourth decimal at most of its points.

    These are allocated points, not single-layer cuts.

    The crossover drawn is the one across draws: the first point after the
    last at which any draw (the protocol one or a replicate) puts the
    variance-corrected solve below the plain solve. Under the protocol draw
    alone it is 21.233 %; both replicates reverse the order at 21.233 % and
    23.385 %, so across draws it holds from 28.340 % (ledger, *How far the
    calibration draw moves a point*). Not the first sign change.
    """
    opv = _opv_module()
    data = opv._collect(key)
    dense = float(np.median(list(data["dense"].values())))
    draws = _draw_margins(key)
    pts, cells = {}, {}
    for (cell, _seed), arms in data["rows"].items():
        if "full" not in arms:
            continue
        pts[arms["full"][1]] = {v: m for v, (m, _p) in arms.items()}
        cells[arms["full"][1]] = cell
    xs = sorted(pts)
    if sorted(cells.values()) != sorted(draws):
        raise SystemExit(f"  ! {key}: the allocated cells and the calibration-draw "
                         "table hold different points")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.25))

    # --- panel A: all five arms, protocol draw ------------------------------
    _frame(ax1, NAME[key])
    ax1.axhline(dense, color=AXIS, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax1.text(0.99, dense, "dense", transform=ax1.get_yaxis_transform(),
             ha="right", va="bottom", fontsize=7, color=AXIS)
    for v in opv.VARIANTS:
        ys = [pts[x].get(v) for x in xs]
        if any(y is None for y in ys):
            continue
        ax1.plot(xs, ys, lw=1.1, color=VARIANT_COLOUR[v],
                 marker=VARIANT_MARK[v], ms=3.0, mew=0,
                 label=VARIANT_LABEL[v], zorder=3)
    ax1.set_xlabel("parameters removed (%)")
    ax1.set_ylabel(MEASURE[key])
    ax1.set_ylim(FLOOR[key] - 0.03, dense + 0.06)
    ax1.legend(loc="lower left", frameon=False, handlelength=1.5,
               borderpad=0.1, labelspacing=0.25, fontsize=7)

    # --- panel B: the margin, every draw -------------------------------------
    by_draw = {}
    for x in xs:
        # the protocol margin from the cell must be the table's draw 0
        m0 = 100.0 * (pts[x]["full_var"] - pts[x]["full"])
        if abs(m0 - draws[cells[x]]["0"]) > 1e-9:
            raise SystemExit(f"  ! {key} {cells[x]}: the cell's margin {m0:.6f} pp "
                             f"is not the draw table's {draws[cells[x]]['0']:.6f}")
        for d, m in draws[cells[x]].items():
            by_draw.setdefault(d, []).append((x, m))
    _frame(ax2, "solve with variance minus solve")
    ax2.axhline(0.0, color=AXIS, lw=0.7, zorder=1)
    cross = _crossover_all_draws(xs, [list(draws[cells[x]].values()) for x in xs])
    if cross is not None:
        ax2.axvline(cross, color=ACCENT_CUT, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax2.annotate(f"positive in every\ndraw from {cross:.1f}%", (cross, 0.97),
                     xycoords=ax2.get_xaxis_transform(), xytext=(-4, 0),
                     textcoords="offset points", ha="right", va="top",
                     fontsize=7, color=ACCENT_CUT, linespacing=1.2)
    for d in sorted(by_draw):
        dx, dy = zip(*sorted(by_draw[d]))
        if d == "0":
            ax2.plot(dx, dy, lw=1.1, color=VARIANT_COLOUR["full_var"],
                     marker=VARIANT_MARK["full_var"], ms=3.0, mew=0, zorder=4,
                     label="main draw")
        else:
            ax2.plot(dx, dy, lw=0.7, ls=(0, (2, 1.5)), color=VARIANT_COLOUR["full_var"],
                     marker=VARIANT_MARK["full_var"], ms=3.0, mfc="white", mew=0.7,
                     zorder=3, alpha=0.85,
                     label="replicate draws" if d == "1" else None)
    ax2.set_xlabel("parameters removed (%)")
    ax2.set_ylabel(f"difference (pp of {MEASURE_SHORT[key]})")
    ax2.legend(loc="center left", bbox_to_anchor=(0.0, 0.55), frameon=False,
               handlelength=2.0, borderpad=0.1, labelspacing=0.3, fontsize=7)

    _save(fig, "res_variants.pdf", target_w=TEXTWIDTH)
    m0 = [m for _x, m in sorted(by_draw["0"])]
    print(f"      {NAME[key]}: protocol margin {min(m0):+.3f} to {max(m0):+.3f} pp, "
          f"{len(by_draw)} draws, crossover across draws at {cross}")



# --------------------------------------------------------------------------
# O8  conditional predictability against incremental task recovery
# --------------------------------------------------------------------------
#
# THE TWO QUANTITIES, and why they belong together. The reason is A PRIORI,
# from the algebra, not an empirical choice made after seeing coefficients.
#
# CORP's Eq. (12) splits the gain a perfect compensation could make into
#
#     J_uncomp - J*  =  tr(W_P S_PS S_SS^+ S_SP W_P^T)  +  ||W_P mu_P||^2
#                       \____ correlation term ____/      \__ mean term __/
#
# and its S are CENTRED covariances. So:
#
#   x  R^2_y*  is computed from the centred moments, and therefore measures the
#      CORRELATION term: how much of the removed channels' contribution the
#      SURVIVING channels can stand in for.
#   y  incremental recovery, 1 - damage_full/damage_mean_shift, is the share of
#      the damage STILL PRESENT AFTER mean-shift that the full solve removes.
#      Mean-shift is exactly what marginal statistics buy, i.e. the mean term,
#      so this is what the correlation term buys BEYOND it.
#
# Both isolate the same term of the same decomposition. Pairing R^2 against RAW
# recovery instead would put a centred quantity against one that still contains
# the mean term, and the ledger records that doing so inverted which regime
# carried the finding.
#
# SAY "ASSOCIATED WITH". Never "explains", never "determines". This is a rank
# correlation across layers at a fixed ratio; nothing here is an intervention.

MECH_NETWORKS = ("resnet20", "yolo_nas_pose_n", "rfdetr_large")
MECH_TARGET = {"recovery_incremental": "incremental recovery",
               "gain_pp": "gain (pp)"}
MECH_PREDICTOR = {"r2_y_exact": ("-", True, "$R^2_{y^*}$"),
                  "r2_x": ((0, (3, 1.5)), False, "$R^2_x$")}
MECH_COLOUR = "#2C6FA8"


def res_mechanism():
    """Conditional predictability against what the solve adds, retained producers.

    Rows are the two targets (the share of the post-mean-shift drop the solve
    removes, and the gain in pp, which has no denominator), columns the three
    networks (single-layer instrument, planning split): the Spearman
    coefficient across the RETAINED producers (mean-shift drop at least the
    floor, 0.5 pp) of each member of the statistic family (R2_y* solid, R2_x
    dashed). On ResNet-20 the median over its three trained instances, a
    coefficient only where every instance retains five. The retained count is
    printed at every fraction above the top row; a fraction with no coefficient
    is marked, never drawn.

    One canvas across three networks:
    one dimensionless coefficient on shared axes. Each trend is still read
    within its network; nothing is differenced.
    """
    src = cross_dir("conditional_predictability")
    fig, axes = plt.subplots(len(MECH_TARGET), len(MECH_NETWORKS),
                             figsize=(TEXTWIDTH, 3.9), sharex="col", sharey=True)
    for j, key in enumerate(MECH_NETWORKS):
        d = json.loads((src / f"recovery_table_{key}.json").read_text())
        fr = [float(r) for r in d["ratios"]]
        for i, tgt in enumerate(MECH_TARGET):
            ax = axes[i, j]
            _frame(ax)
            ax.axhline(0.0, color=AXIS, lw=0.6, zorder=1)
            for pred, (ls, filled, _pl) in MECH_PREDICTOR.items():
                k = f"retained_{pred}_vs_{tgt}"
                ys = [d["median"][r].get(k, np.nan) for r in d["ratios"]]
                ax.plot(fr, ys, ls=ls, lw=1.0, color=MECH_COLOUR, marker="o", ms=3.4,
                        mfc=MECH_COLOUR if filled else "white", mew=0.8, zorder=3)
            for x, r in zip(fr, d["ratios"]):
                if "retained_r2_y_exact_vs_recovery_incremental" not in d["median"][r]:
                    ax.plot(x, -0.1, marker="x", ms=3.8, mew=0.8, color=AXIS, zorder=3)
            ax.set_ylim(-0.2, 1.0)
            ax.set_xlim(0.05, 0.95)
            ax.set_xticks(fr)
            ax.set_xticklabels([f"{x:g}" if n % 2 == 0 else "" for n, x in enumerate(fr)])
        top = axes[0, j]
        top.set_title(NAME[key], color=INK, pad=14, fontsize=9)
        for x, r in zip(fr, d["ratios"]):
            n = d["median"][r]["n_retained"]
            lab = f"{min(n)}" if min(n) == max(n) else f"{min(n)}-{max(n)}"
            top.text(x, 1.02, lab, ha="center", va="bottom", fontsize=7.5, color=AXIS,
                     transform=top.get_xaxis_transform(), clip_on=False)
        axes[-1, j].set_xlabel("fraction removed")
    for i, tl in enumerate(MECH_TARGET.values()):
        axes[i, 0].set_ylabel(f"Spearman with\n{tl}")
    handles = [plt.Line2D([], [], ls=ls, lw=1.0, color=MECH_COLOUR, marker="o", ms=3.4,
                          mfc=MECH_COLOUR if filled else "white", mew=0.8, label=pl)
               for ls, filled, pl in MECH_PREDICTOR.values()]
    handles.append(plt.Line2D([], [], ls="none", marker="x", ms=3.8, mew=0.8, color=AXIS,
                              label="fewer than 5 retained: no coefficient"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3,
               frameon=False, handlelength=2.4, columnspacing=1.6)
    fig.tight_layout(w_pad=0.6, h_pad=0.8, rect=(0, 0.05, 1, 1))
    _save(fig, "res_mechanism.pdf", target_w=TEXTWIDTH)
    for key in MECH_NETWORKS:
        d = json.loads((src / f"recovery_table_{key}.json").read_text())
        ys = {r: d["median"][r].get("retained_r2_y_exact_vs_recovery_incremental")
              for r in d["ratios"]}
        got = {r: v for r, v in ys.items() if v is not None}
        print(f"      {NAME[key]:<18} R2_y* vs share: "
              + ", ".join(f"{r} {v:+.3f}" for r, v in got.items()))


SCATTER_FRACTION = "0.5"     # the middle of the seven-fraction grid, fixed before drawing
CLASSIFIER_INK = "#4D4D4D"   # a classifier has no sections: one colour, no names


def res_mechanism_scatter(ratio=SCATTER_FRACTION):
    """§6.4's display: every retained producer at one fraction, the statistic
    against the task-level share the solve removes beyond the mean shift, one
    panel per network.

    x is R2_y*, the share of the consumer's centred output error the solve
    removes; y is 1 - d_solve / d_ms, its task-level counterpart. Both are
    shares, so both axes run from 0 to 1. R2_x and the gain in pp are the
    appendix coefficient plot's (`res_mechanism`).
    The fraction is the middle of the grid, chosen before looking. Producers
    below the floor are not drawn (their share divides by a near-zero drop);
    the panel counts them.
    Each
    panel is read within its network, and nothing is differenced.
    Section colours are the architecture palette, so YOLO-NAS-Pose-N's head
    is visible, not averaged away.
    """
    src = cross_dir("conditional_predictability")
    fig, axes = plt.subplots(1, len(MECH_NETWORKS), figsize=(TEXTWIDTH, 2.35), sharey=True)
    seen = set()
    for ax, key in zip(axes, MECH_NETWORKS):
        d = json.loads((src / f"recovery_table_{key}.json").read_text())
        cells = d["per_seed"][ratio]
        if len(cells) != 1:
            raise SystemExit(f"  ! {key}: several trained instances; a scatter would pool them")
        cell = next(iter(cells.values()))
        rows = [r for r in cell["producers"]
                if r["damage_mean_shift"] is not None and r["damage_mean_shift"] >= d["floor_pp"]]
        if len(rows) != cell["n_retained"]:
            raise SystemExit(f"  ! {key} {ratio}: {len(rows)} retained producers drawn "
                             f"against the table's {cell['n_retained']}")
        _frame(ax, NAME[key], gridaxis="both")
        for sec in ("backbone", "neck", "transformer", "head"):
            pts = [(r["r2_y_exact"], r["recovery_incremental"]) for r in rows
                   if r["section"] == sec]
            if not pts:
                continue
            if key not in CLASSIFIERS:
                seen.add(sec)
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ls="none", marker="o", ms=3.6, mew=0, alpha=0.9, zorder=3,
                    color=CLASSIFIER_INK if key in CLASSIFIERS else SECTION[sec])
        rho = cell["retained_r2_y_exact_vs_recovery_incremental"]
        ax.text(0.04, 0.97, f"Spearman {rho:+.2f}\n{len(rows)} of {cell['n_layers']} layers",
                transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_aspect("equal")
        ax.set_xlabel("layer level, $R^2_{y^*}$")
        print(f"      {NAME[key]:<18} at {ratio}: {len(rows)} retained of {cell['n_layers']}, "
              f"Spearman {rho:+.3f}; R2_x {cell['retained_r2_x_vs_recovery_incremental']:+.3f}")
    axes[0].set_ylabel("task level, $1 - d_{\\mathrm{solve}}/d_{\\mathrm{ms}}$")
    # RF-DETR-Large's backbone is a transformer too, so its decoder is named in full.
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=4, mew=0, color=SECTION[s],
                          label="transformer decoder" if s == "transformer" else s)
               for s in ("backbone", "neck", "transformer", "head") if s in seen]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.02), handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.06, 1, 1))
    _save(fig, "res_mechanism_scatter.pdf", target_w=TEXTWIDTH)


# The eight agreed body objects, in chapter order. Objects that are TABLES
# (O3, O4) are not drawn here; they are generated beside the prose.
FIGURES = [*(lambda k=k: res_trace(k) for k in DETECTORS),
           res_sensitivity_map, *(lambda k=k: res_allocation(k) for k in ORDER),
           *(lambda k=k: res_detector_curves(k) for k in DETECTORS),
           *(lambda k=k: res_objectives(k) for k in DETECTORS),
           res_arch_profile, res_variants,
           res_mechanism, res_mechanism_scatter]


def main():
    for f in FIGURES:
        f()


if __name__ == "__main__":
    main()
