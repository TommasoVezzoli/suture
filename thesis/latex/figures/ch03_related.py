"""
===============================================================================
File:               ch03_related.py
Project:            suture — thesis document, thesis/latex
Author:             Tommaso Vezzoli
Description:        Chapter-3 figure:
                        rw_lineage.pdf   the two routes around forming the
                                         inverse Hessian, and where this thesis
                                         sits on the second

                    Positioning only — nothing here derives anything.  The
                    method names and the branch each sits on follow the chapter's
                    own text.  Drawn in points at its printed size (schematic kit).

                    Run:  python thesis/latex/figures/make_figures.py ch03
===============================================================================
"""

from __future__ import annotations

from common import (INK, KEEP, KEEP_EDGE, MUTED, NAVY, PALE, TEXT_PT, canvas,
                    parrow, rbox, save_exact, schematic)


@schematic
def rw_lineage():
    W, H = TEXT_PT, 168
    fig, ax = canvas(W, H)

    def box(x, y, w, h, title, sub, here):
        rbox(ax, x, y, w, h, None, KEEP if here else PALE,
             KEEP_EDGE if here else MUTED, lw=1.1 if here else 0.7)
        ax.text(x + w / 2, y + h / 2 - (6 if sub else 0), title, ha='center',
                va='center', fontsize=8.5, color=NAVY)
        if sub:
            ax.text(x + w / 2, y + h / 2 + 6.5, sub, ha='center', va='center',
                    fontsize=8, color=MUTED)

    def names(x, y, text):
        ax.text(x, y, text, ha='center', va='top', fontsize=8, color=INK,
                linespacing=1.2)

    def link(pts, here):
        parrow(ax, pts, color=KEEP_EDGE if here else MUTED,
               lw=1.1 if here else 0.7)

    # the problem
    tx, tw = W / 2 - 110, 220
    box(tx, 2, tw, 32, 'Optimal Brain Surgeon',
        r'the cost and the update both need $H^{-1}$', False)

    # two routes around it
    rw, ry, rh = 196, 52, 32
    lx, rx = 2, W - 2 - rw
    box(lx, ry, rw, rh, 'approximate the matrix',
        'keep the loss of the whole network', False)
    box(rx, ry, rw, rh, 'replace the loss',
        'an objective for one layer at a time', True)
    link([(tx + 40, 34), (tx + 40, 43), (lx + rw / 2, 43), (lx + rw / 2, ry)], False)
    link([(tx + tw - 40, 34), (tx + tw - 40, 43), (rx + rw / 2, 43),
          (rx + rw / 2, ry)], True)
    names(lx + rw / 2, ry + rh + 5, 'Fisher pruning, WoodFisher, CHITA')

    # the second route, three ways of minimising its objective
    bw, by, bh, gap = 132, 122, 22, (W - 4 - 3 * 132) / 2
    branches = [('closed form (this thesis)', 'OSSCAR, GRAIL, CORP, DVBP', True),
                ('one weight at a time', 'Optimal Brain Compression,\nSparseGPT', False),
                ('iterative', 'AdaPrune, ICP, SNOWS', False)]
    bus = 110
    ax.plot([2 + bw / 2, 2 + 2 * (bw + gap) + bw / 2], [bus, bus], color=MUTED,
            lw=0.7, solid_capstyle='butt')
    ax.plot([rx + rw / 2] * 2, [ry + rh, bus], color=KEEP_EDGE, lw=1.1,
            solid_capstyle='butt', zorder=3)
    for i, (lab, who, here) in enumerate(branches):
        x = 2 + i * (bw + gap)
        if here:
            ax.plot([x + bw / 2, rx + rw / 2], [bus, bus], color=KEEP_EDGE, lw=1.1,
                    solid_capstyle='butt', zorder=3)
        link([(x + bw / 2, bus), (x + bw / 2, by)], here)
        box(x, by, bw, bh, lab, None, here)
        names(x + bw / 2, by + bh + 5, who)
    save_exact(fig, 'rw_lineage.pdf')


FIGURES = [rw_lineage]


def main():
    for f in FIGURES:
        f()


if __name__ == '__main__':
    main()
