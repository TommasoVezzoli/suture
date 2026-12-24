"""
===============================================================================
File:               ch04_method.py
Project:            suture — thesis document, thesis/latex
Author:             Tommaso Vezzoli
Description:        Chapter-4 figures, drawn with common.py's schematic kit:
                        pipeline.pdf          the five steps
                        producer_consumer.pdf what a cut breaks, what compensation re-fits
                        sequential.pdf        the sequential protocol
                        graph.pdf             four wiring patterns and their status
                        shrinkage.pdf         why the repaired output is quiet
                        selection.pdf         the greedy elimination, schematically
                        allocation.pdf        the single-layer measurement and the knapsack

                    Every figure is schematic: no bar, curve or count is a measurement.
                    Each is drawn at its printed size, labels 8 pt or more.

                    Run:  python thesis/latex/figures/make_figures.py ch04
===============================================================================
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

from common import (CUT, CUT_FILL, FIX, FIX_FILL, INK, KEEP, KEEP_EDGE, LOCK, MUTED,
                    NAVY, PALE, TEXT_PT, TEXTW, _save, box3d, canvas, parrow, plt,
                    rbox, save_exact, schematic)

GAIN, GAIN_FILL = '#5E8C31', '#E2EED3'      # what a cut buys (parameters or MACs)


# ---------------------------------------------------------------------------
# pipeline.pdf
# ---------------------------------------------------------------------------
@schematic
def pipeline():
    W, H = TEXT_PT, 116
    fig, ax = canvas(W, H)
    steps = [('1  Select', 'which filters,\nby elimination', 'unlabelled data'),
             ('2  Measure', 'each layer alone:\nits sensitivity', 'labelled data'),
             ('3  Allocate', 'filters per layer,\nunder the budget $\\tau$', 'no data'),
             ('4  Prune +\ncompensate', 'layer by layer,\nforwards', 'unlabelled data'),
             ('5  Evaluate', 'task measure,\nparameters, MACs', 'labelled data')]
    bw, gap, top, bh = 79.0, 5.5, 34, 64
    x0 = (W - 5 * bw - 4 * gap) / 2
    for k, (title, sub, data) in enumerate(steps):
        x = x0 + k * (bw + gap)
        hot = k == 3
        rbox(ax, x, top, bw, bh, '', FIX_FILL if hot else KEEP, FIX if hot else KEEP_EDGE,
             lw=1.4 if hot else 0.8)
        two = '\n' in title
        ax.text(x + bw / 2, top + (16 if two else 13), title, ha='center', va='center',
                fontsize=8.5, weight='bold', color=FIX if hot else NAVY, linespacing=1.1)
        ax.text(x + bw / 2, top + (46 if two else 40), sub, ha='center', va='center',
                fontsize=8, color=INK, linespacing=1.15)
        ax.text(x + bw / 2, top + bh + 11, data, ha='center', va='center', fontsize=8,
                color=MUTED, style='italic')
        if k:
            parrow(ax, [(x - gap + 1, top + bh / 2), (x - 1, top + bh / 2)], ms=6)
    # step 4 runs once per planned layer, in the order the forward pass executes them
    x4 = x0 + 3 * (bw + gap)
    parrow(ax, [(x4 + bw - 10, top), (x4 + bw - 10, 17), (x4 + 10, 17), (x4 + 10, top - 1)],
           color=FIX, lw=1.1, ms=7)
    ax.text(x4 + bw / 2, 8, 'next layer', ha='center', va='center', fontsize=8,
            color=FIX, weight='bold')
    save_exact(fig, 'pipeline.pdf')


# ---------------------------------------------------------------------------
# producer_consumer.pdf
# ---------------------------------------------------------------------------
GONE, NCH = (1, 3), 5        # the removed filters, and the channels between the layers


def _plates(ax, x, base, w, n, step, style):
    """n feature-map plates stacked in depth, front plate at (x, base - w)."""
    for j in reversed(range(n)):
        ox, oy = 0.55 * step * j, -0.38 * step * j
        fc, ec, dashed = style(j)
        xx, yy = x + ox, base - w + oy
        if dashed:
            ax.add_patch(Polygon([(xx, yy), (xx + w, yy), (xx + w, yy + w), (xx, yy + w)],
                                 closed=True, fc=fc, ec=ec, lw=0.8, ls=(0, (2.5, 1.5)),
                                 alpha=0.9, zorder=1 + (n - j)))
        else:
            box3d(ax, xx, yy, w, w, 1.5, fc, edge=ec, lw=0.7, z=1 + (n - j))


def _arrow(ax, x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=7,
                                 color=NAVY, lw=0.9, shrinkA=0, shrinkB=0))


@schematic
def producer_consumer():
    W, H = TEXT_PT, 158
    fig, ax = canvas(W, H)
    base, lab = 106, 120

    def label(x, head, sub, col):
        ax.text(x, lab, head, ha='center', va='center', fontsize=8.5, color=NAVY,
                weight='bold')
        ax.text(x, lab + 20, sub, ha='center', va='center', fontsize=8, color=col,
                linespacing=1.1)

    # input feature maps
    _plates(ax, 8, base, 42, 4, 6, lambda j: (KEEP, KEEP_EDGE, False))
    label(36, 'input', '', MUTED)
    _arrow(ax, 64, 84, base - 24)

    # the producer: its filters, two removed
    fx, fk, fgap, depth = 94, 11, 6, 13
    y0 = base - NCH * (fk + fgap) + fgap
    for i in range(NCH):
        fy = y0 + i * (fk + fgap)
        cut = i in GONE
        box3d(ax, fx, fy, fk, fk, depth, CUT_FILL if cut else '#E4E8ED',
              edge=CUT if cut else MUTED, lw=0.9 if cut else 0.6, z=2 + i)
        if cut:
            ax.plot([fx + 1.5, fx + fk - 1.5], [fy + 1.5, fy + fk - 1.5], color=CUT, lw=1.1,
                    zorder=20)
            ax.plot([fx + 1.5, fx + fk - 1.5], [fy + fk - 1.5, fy + 1.5], color=CUT, lw=1.1,
                    zorder=20)
    label(108, 'producer', 'two filters\nremoved', CUT)
    _arrow(ax, 132, 152, base - 24)

    # its output: the removed channels are gone
    _plates(ax, 158, base, 40, NCH, 10.5,
            lambda j: (CUT_FILL, CUT, True) if j in GONE else (KEEP, KEEP_EDGE, False))
    label(196, 'feature maps', 'two channels\ngone', CUT)
    _arrow(ax, 234, 252, base - 24)

    # the consumer: every filter spans all channels and loses the same two slices
    dx0, dk, dstep = 260, 13, 5.0
    for k, fy in enumerate([base - 74, base - 49, base - 24]):
        for j in reversed(range(NCH)):
            ox, oy = 0.55 * dstep * j, -0.38 * dstep * j
            cut = j in GONE
            box3d(ax, dx0 + ox, fy + oy, dk, dk, dstep, CUT_FILL if cut else FIX_FILL,
                  edge=CUT if cut else FIX, lw=0.7, z=10 + k * 10 + (NCH - j))
    label(282, 'consumer', 'loses the\nsame inputs', CUT)
    _arrow(ax, 314, 332, base - 24)

    # the consumer's output, re-fitted to match the original
    _plates(ax, 340, base, 42, 4, 6, lambda j: (FIX_FILL, FIX, False))
    label(370, 'its output', '$\\approx$ the original\noutput', FIX)

    # what compensation does
    ax.plot([256, 292], [15, 15], color=FIX, lw=1.0)
    for xx in (256, 292):
        ax.plot([xx, xx], [15, 20], color=FIX, lw=1.0)
    ax.text(274, 7, 'compensation re-fits these weights', ha='center', va='center',
            fontsize=8.5, color=FIX, weight='bold')
    save_exact(fig, 'producer_consumer.pdf')


# ---------------------------------------------------------------------------
# sequential.pdf
# ---------------------------------------------------------------------------
@schematic
def sequential():
    W, H = TEXT_PT, 128
    fig, ax = canvas(W, H)
    top, low, bh = 20, 86, 34
    rbox(ax, 2, top, 66, bh, 'layer 1\npruned +\ncompensated', KEEP, KEEP_EDGE, fs=8)
    rbox(ax, 84, top, 66, bh, 'layer 2\npruned +\ncompensated', KEEP, KEEP_EDGE, fs=8)
    ax.text(76, top - 10, 'already done', ha='center', va='center', fontsize=8, color=MUTED)
    parrow(ax, [(68, top + bh / 2), (84, top + bh / 2)], ms=6)
    xs = 172
    parrow(ax, [(150, top + bh / 2), (196, top + bh / 2)], color=FIX, lw=1.1, ms=7)
    ax.text(xs, top + bh / 2 - 9, '$\\widehat{X}$', ha='center', va='center', fontsize=11,
            color=FIX)
    rbox(ax, 196, top, 84, bh, 'layer 3\nbeing\ncompensated', FIX_FILL, FIX, lw=1.4,
         bold=True, tc=NAVY, fs=8)
    rbox(ax, 196, low, 84, bh, 'layer 3\noriginal weights', PALE, MUTED, tc=INK, fs=8)
    parrow(ax, [(xs, top + bh / 2), (xs, low + bh / 2), (196, low + bh / 2)], color=FIX,
           lw=1.1, ms=7)
    ax.text(xs - 5, (top + low + bh) / 2, 'same\ninput', ha='right', va='center', fontsize=8,
            color=FIX, linespacing=1.1)
    fx = 330
    parrow(ax, [(280, top + bh / 2), (fx, top + bh / 2)], ms=6)
    parrow(ax, [(280, low + bh / 2), (fx, low + bh / 2)], color=MUTED, ms=6)
    ax.text(305, top + bh / 2 - 8, 'output', ha='center', va='center', fontsize=8, color=NAVY)
    ax.text(305, low + bh / 2 - 8, 'target', ha='center', va='center', fontsize=8, color=INK)
    rbox(ax, fx, top, W - fx - 2, low + bh - top, 'fit layer 3\nso that its\noutput\n'
         '$\\approx$ target', 'white', FIX, lw=1.2, tc=FIX, fs=8.5, bold=True)
    save_exact(fig, 'sequential.pdf')


# ---------------------------------------------------------------------------
# graph.pdf
# ---------------------------------------------------------------------------
CELL = 8.0


def _cells(ax, x, y, n, cut=(), fill=KEEP, edge=KEEP_EDGE):
    """A column of n channel cells, top at y; indices in `cut` are removed."""
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * CELL), 10, CELL, fc=CUT if i in cut else fill,
                               ec=CUT if i in cut else edge, lw=0.6))


def _layer(ax, x, y, w, text):
    rbox(ax, x, y, w, 20, text, 'white', NAVY, fs=8, lw=0.8)


@schematic
def graph():
    W, H = TEXT_PT, 186
    fig, ax = canvas(W, H)
    PW = (W - 14) / 2
    X, Y = (0, PW + 14), (0, 90)
    titles = ['(a) several consumers: reached', '(b) side-by-side join: reached',
              '(c) summation: excluded', '(d) prediction layer: out of scope']
    for k, t in enumerate(titles):
        ax.text(X[k % 2] + 2, Y[k // 2] + 7, t, ha='left', va='center', fontsize=8.5,
                color=NAVY, weight='bold')

    # (a) one producer read by two consumers: one cut, shared by both
    x, y = X[0], Y[0] + 16
    _layer(ax, x + 2, y + 24, 54, 'producer')
    parrow(ax, [(x + 56, y + 34), (x + 72, y + 34)], ms=6)
    _cells(ax, x + 74, y + 10, 6, cut=(1, 4))
    parrow(ax, [(x + 86, y + 22), (x + 108, y + 10)], ms=6)
    parrow(ax, [(x + 86, y + 46), (x + 108, y + 58)], ms=6)
    _layer(ax, x + 110, y + 0, 86, 'consumer 1')
    _layer(ax, x + 110, y + 48, 86, 'consumer 2')

    # (b) joined side by side with another branch: the cut stays in its window
    x, y = X[1], Y[0] + 16
    _layer(ax, x + 2, y + 2, 54, 'producer')
    _layer(ax, x + 2, y + 46, 54, 'other')
    parrow(ax, [(x + 56, y + 12), (x + 70, y + 12), (x + 70, y + 20), (x + 84, y + 20)],
           ms=6)
    parrow(ax, [(x + 56, y + 56), (x + 70, y + 56), (x + 70, y + 48), (x + 84, y + 48)],
           ms=6)
    _cells(ax, x + 86, y + 2, 4, cut=(2,))
    _cells(ax, x + 86, y + 34, 4)
    parrow(ax, [(x + 96, y + 34), (x + 112, y + 34)], ms=6)
    _layer(ax, x + 114, y + 24, 80, 'consumer')
    ax.text(x + 154, y + 58, 'one input,\ntwo windows', ha='center', va='center',
            fontsize=8, color=MUTED, linespacing=1.1)

    # (c) added to a skip: both sides of the sum must keep the same channels
    x, y = X[0], Y[1] + 16
    _cells(ax, x + 4, y + 14, 6)
    parrow(ax, [(x + 14, y + 38), (x + 30, y + 38)], ms=6)
    _layer(ax, x + 32, y + 28, 54, 'producer')
    parrow(ax, [(x + 86, y + 38), (x + 100, y + 38)], ms=6)
    _cells(ax, x + 102, y + 14, 6, fill=LOCK, edge=MUTED)
    parrow(ax, [(x + 9, y + 14), (x + 9, y + 4), (x + 136, y + 4), (x + 136, y + 29)],
           color=MUTED, lw=0.9, ms=6)
    parrow(ax, [(x + 112, y + 38), (x + 127, y + 38)], ms=6)
    ax.add_patch(Circle((x + 136, y + 38), 8, fc='white', ec=NAVY, lw=0.9))
    ax.text(x + 136, y + 38, '+', ha='center', va='center', fontsize=9, color=NAVY)
    parrow(ax, [(x + 144, y + 38), (x + 166, y + 38)], ms=6)
    ax.text(x + 166, y + 58, 'must match\nthe skip', ha='center', va='center',
            fontsize=8, color=MUTED, linespacing=1.1)

    # (d) a prediction layer: its output channels are the answer
    x, y = X[1], Y[1] + 16
    _layer(ax, x + 2, y + 28, 54, 'producer')
    parrow(ax, [(x + 56, y + 38), (x + 78, y + 38)], ms=6)
    yy = y + 6
    for lab, h in (('box', 18), ('confidence', 12), ('keypoints', 30)):
        ax.add_patch(Rectangle((x + 80, yy), 12, h, fc=LOCK, ec=MUTED, lw=0.6))
        ax.text(x + 98, yy + h / 2, lab, ha='left', va='center', fontsize=8, color=INK)
        yy += h + 3
    save_exact(fig, 'graph.pdf')


# ---------------------------------------------------------------------------
# shrinkage.pdf
# ---------------------------------------------------------------------------
def shrinkage():
    rng = np.random.default_rng(3)
    # Included at 0.5\linewidth, so the saved file must be half the text block.
    fig, ax = plt.subplots(figsize=(2.25, 2.2))
    # Least squares leaves the fitted value uncorrelated with the residual, so
    # the two are drawn independently and the original is their sum.  Then
    # sd(yh)/sd(y) = sqrt(1 - u) exactly, which is what the figure illustrates,
    # and the regression slope of yh on y is 1 - u, a different number.
    ratio = 0.72                       # sd(yh) / sd(y) = sqrt(1 - u)
    u = 1.0 - ratio ** 2
    yh = rng.normal(0, ratio, 260)
    r = rng.normal(0, u ** 0.5, 260)
    y = yh + r
    ax.scatter(y, yh, s=4, color=KEEP_EDGE, alpha=0.55, linewidths=0)
    g = np.array([-3, 3])
    ax.plot(g, g, color='#999999', lw=1.2, ls=(0, (5, 3)))
    ax.plot(g, (1.0 - u) * g, color=FIX, lw=1.6)
    ax.text(2.55, 2.85, 'ideal', color='#777777', fontsize=8, rotation=45,
            ha='center', va='center')
    ax.text(2.7, 1.2, 'fitted', color=FIX, fontsize=8, rotation=27,
            ha='center', va='center')
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_xlabel('original output  $y$', fontsize=8, fontweight='bold')
    ax.set_ylabel('repaired output  $\\hat y$', fontsize=8, fontweight='bold')
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3]); ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.tick_params(labelsize=8)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    _save(fig, 'shrinkage.pdf', target_w=TEXTW / 2)


# ---------------------------------------------------------------------------
# selection.pdf
# ---------------------------------------------------------------------------
# Illustrative saliencies of eight filters over three elimination steps.  At
# step t+1 filter 6 is next in line; removing filter 1 re-solves the others
# and raises it, so at step t+2 filter 5 goes instead.
_FILTERS = [1, 2, 3, 4, 5, 6, 7, 8]
_RUNNER = 6
_STEPS = [[0.26, 0.18, 0.47, 0.90, 0.41, 0.37, 0.50, 0.63],
          [0.24, None, 0.52, 0.96, 0.37, 0.33, 0.49, 0.67],
          [None, None, 0.55, 0.98, 0.35, 0.86, 0.47, 0.66]]
_REMOVED = [2, 1, 5]


@schematic
def selection():
    W, H = TEXT_PT, 150
    fig, ax = canvas(W, H)
    pw, gap = 118.0, (W - 3 * 118.0) / 2
    base, scale = 112.0, 70.0
    bw, bg = 10.0, 4.6
    for k, (vals, gone) in enumerate(zip(_STEPS, _REMOVED)):
        x0 = k * (pw + gap)
        ax.text(x0 + pw / 2, 7, ('step $t$', 'step $t+1$', 'step $t+2$')[k], ha='center',
                va='center', fontsize=8.5, color=NAVY, weight='bold')
        ax.plot([x0, x0 + pw], [base, base], color=INK, lw=0.7)
        for i, (flt, v) in enumerate(zip(_FILTERS, vals)):
            x = x0 + 3 + i * (bw + bg)
            if v is None:
                ax.add_patch(Rectangle((x, base - 8), bw, 8, fc='none', ec=MUTED, lw=0.6,
                                       ls=(0, (2, 1.5))))
                continue
            hot = flt == gone
            risen = k == 2 and flt == _RUNNER
            ax.add_patch(Rectangle((x, base - v * scale), bw, v * scale,
                                   fc=CUT_FILL if hot else KEEP,
                                   ec=CUT if hot else (FIX if risen else KEEP_EDGE),
                                   lw=1.2 if (hot or risen) else 0.6))
            role = CUT if hot else (FIX if flt == _RUNNER and k else MUTED)
            ax.text(x + bw / 2, base + 8, str(flt), ha='center', va='center', fontsize=8,
                    color=role, weight='normal' if role == MUTED else 'bold')
            if hot:
                ax.text(x + bw / 2, base + 21, 'remove', ha='center', va='center',
                        fontsize=8, color=CUT, weight='bold')
            if k == 1 and flt == _RUNNER:
                ax.text(x + bw / 2, 56, 'next', ha='center', va='center', fontsize=8,
                        color=FIX, weight='bold')
                parrow(ax, [(x + bw / 2, 61), (x + bw / 2, base - v * scale - 2)],
                       color=FIX, lw=0.9, ms=6)
        if k < 2:
            parrow(ax, [(x0 + pw + 4, 86), (x0 + pw + gap - 4, 86)], ms=7)
            ax.text(x0 + pw + gap / 2, 76, 'update', ha='center', va='center', fontsize=8,
                    color=NAVY)
    x0 = 2 * (pw + gap)
    xb = x0 + 3 + 5 * (bw + bg) + bw / 2
    ax.text(xb, 24, 'rises once\n1 is gone', ha='center', va='center', fontsize=8,
            color=FIX, linespacing=1.1)
    parrow(ax, [(xb, 34), (xb, base - 0.86 * scale - 2)], color=FIX, lw=0.9, ms=6)
    ax.text(2, 30, 'saliency', ha='left', va='center', fontsize=8, color=MUTED)
    save_exact(fig, 'selection.pdf')


# ---------------------------------------------------------------------------
# allocation.pdf
# ---------------------------------------------------------------------------
@schematic
def allocation():
    W, H = TEXT_PT, 186
    fig, ax = canvas(W, H)

    # (a) the single-layer measurement: one layer cut alone, at seven fractions
    ax.text(2, 7, '(a) the single-layer measurement', ha='left', va='center', fontsize=8.5,
            color=NAVY, weight='bold')
    n, bw, gap, y0 = 7, 22.0, 5.0, 17
    for i in range(n):
        x = 4 + i * (bw + gap)
        hot = i == 2
        rbox(ax, x, y0, bw, 15, 'L%d' % (i + 1), CUT_FILL if hot else KEEP,
             CUT if hot else KEEP_EDGE, lw=1.1 if hot else 0.6, fs=8, bold=True,
             tc=CUT if hot else NAVY, r=3)
    ax.text(100, 46, 'L3 cut alone at seven fractions,\ncompensated, then scored',
            ha='center', va='center', fontsize=8, color=INK, linespacing=1.15)
    px, py, pw, ph = 18.0, 64.0, 128.0, 96.0
    ax.annotate('', xy=(px + pw + 6, py + ph), xytext=(px, py + ph),
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.7, mutation_scale=6))
    ax.annotate('', xy=(px, py - 4), xytext=(px, py + ph),
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.7, mutation_scale=6))
    ax.text(px + pw / 2, py + ph + 11, 'fraction of filters removed', ha='center',
            va='center', fontsize=8, color=INK)
    ax.text(px - 9, py + ph / 2, 'accuracy drop', ha='center', va='center', fontsize=8,
            color=INK, rotation=90)
    r = np.linspace(0, 1, 60)
    for a, p in ((0.10, 3.0), (0.22, 2.2), (0.55, 2.6), (0.95, 1.8)):
        ax.plot(px + r * pw, py + ph - a * r ** p * ph, color=KEEP_EDGE, lw=0.9, alpha=0.5)
    a, p = 0.62, 2.1
    rr = np.arange(1, 8) / 8
    ax.plot(px + r * pw, py + ph - a * r ** p * ph, color=CUT, lw=1.4)
    ax.plot(px + rr * pw, py + ph - a * rr ** p * ph, 'o', ms=3.2, color=CUT, mec='white',
            mew=0.6, zorder=5)
    ax.text(px + pw + 4, py + ph - 0.95 * ph, 'sensitive', ha='left', va='center',
            fontsize=8, color=KEEP_EDGE)
    ax.text(px + pw + 4, py + ph - 0.62 * ph, 'L3', ha='left', va='center', fontsize=8,
            color=CUT, weight='bold')
    ax.text(px + pw + 4, py + ph - 0.13 * ph, 'robust', ha='left', va='center', fontsize=8,
            color=KEEP_EDGE)

    # (b) the allocation: one option per layer, the summed drop under the budget
    X0 = 214.0
    ax.text(X0, 7, '(b) the allocation', ha='left', va='center', fontsize=8.5, color=NAVY,
            weight='bold')
    choice = [2, 0, 1, 3, 1]
    drop = [[0, .10, .30, .80], [0, .40, .90, 1.0], [0, .08, .25, .60], [0, .02, .05, .12],
            [0, .15, .45, .95]]
    gain = [0, .3, .55, .8]
    cw, ch, gx, gy = 28.0, 18.0, 3.0, 4.0
    x0, y0 = X0 + 16, 38.0
    for j, o in enumerate(('100 %', '75 %', '50 %', '25 %')):
        ax.text(x0 + j * (cw + gx) + cw / 2, y0 - 12, 'keep\n' + o, ha='center',
                va='center', fontsize=8, color=MUTED, linespacing=1.05)
    xd, xg = x0 + 4 * (cw + gx) + 5, x0 + 4 * (cw + gx) + 33
    ax.text(xd + 12, y0 - 7, 'drop', ha='center', va='center', fontsize=8, color=CUT)
    ax.text(xg + 12, y0 - 7, 'saving', ha='center', va='center', fontsize=8, color=GAIN)
    for i in range(5):
        y = y0 + i * (ch + gy)
        ax.text(x0 - 4, y + ch / 2, 'L%d' % (i + 1), ha='right', va='center', fontsize=8,
                color=NAVY, weight='bold')
        for j in range(4):
            on = j == choice[i]
            rbox(ax, x0 + j * (cw + gx), y, cw, ch, '', FIX_FILL if on else '#F3F4F6',
                 FIX if on else '#C9CED6', lw=1.2 if on else 0.5, r=3)
            if drop[i][j]:
                ax.add_patch(Rectangle((x0 + j * (cw + gx) + 3, y + ch - 5),
                                       (cw - 6) * drop[i][j], 2.4,
                                       fc=CUT if on else '#E8B4AF', ec='none'))
        dv, gv = drop[i][choice[i]], gain[choice[i]]
        ax.add_patch(Rectangle((xd, y + 5), 24 * dv, ch - 10, fc=CUT_FILL, ec=CUT, lw=0.6))
        ax.add_patch(Rectangle((xg, y + 5), 24 * gv, ch - 10, fc=GAIN_FILL, ec=GAIN, lw=0.6))
    # the chosen drops, stacked against the budget
    by, scale = y0 + 5 * (ch + gy) + 12, 120.0
    ax.text(x0, by - 7, 'summed drop', ha='left', va='center', fontsize=8, color=CUT,
            weight='bold')
    xs = x0
    for i in range(5):
        dv = drop[i][choice[i]]
        if dv:
            w = scale * dv / 1.6
            ax.add_patch(Rectangle((xs, by), w, 13, fc=CUT_FILL, ec=CUT, lw=0.6))
            if w > 12:
                ax.text(xs + w / 2, by + 6.5, 'L%d' % (i + 1), ha='center', va='center',
                        fontsize=8, color=CUT)
            xs += w
    tx = x0 + scale * 0.74 / 1.6
    ax.plot([tx, tx], [by - 1, by + 17], color=NAVY, lw=1.4)
    ax.text(tx + 4, by + 6.5, 'budget $\\tau$', ha='left', va='center', fontsize=8.5,
            color=NAVY, weight='bold')
    save_exact(fig, 'allocation.pdf')


FIGURES = [pipeline, producer_consumer, sequential, graph, shrinkage, selection,
           allocation]


def main():
    for f in FIGURES:
        f()


if __name__ == '__main__':
    main()
