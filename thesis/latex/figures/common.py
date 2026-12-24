"""
===============================================================================
File:               common.py
Project:            suture — thesis document, thesis/latex
Author:             Tommaso Vezzoli
Description:        Shared style, palette, output path and drawing helpers for every
                    chapter figure module.  Nothing here draws a figure.

                    Run:  python thesis/latex/figures/make_figures.py 
===============================================================================
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, FancyArrowPatch, Rectangle

# thesis/latex/images — where \graphicspath points.
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images')

# The one figure that needs image data reads COCO from here.  The dataset is an
# external prerequisite, like a pretrained network: it is not in the repository
# and never will be.  Override with COCO_ROOT; a figure that cannot find it
# fails, because skipping it would leave the committed PDF in place.  Pass --skip-data-dependent to the driver to allow a skip.
COCO = os.path.expanduser(os.environ.get('COCO_ROOT', '~/data/coco'))
SKIP_DATA_DEPENDENT = os.environ.get('SKIP_DATA_DEPENDENT') == '1'


class MissingData(RuntimeError):
    """Raised when a figure's input data is absent and skipping is not allowed."""


def _require(paths, what):
    """Return True to draw, False to skip; raise if a skip is not permitted."""
    missing = [p for p in paths if not os.path.exists(p)]
    if not missing:
        return True
    msg = ('%s needs data that is not present:\n  %s\nSet COCO_ROOT to the '
           'dataset root, or pass --skip-data-dependent to leave the committed '
           'figure untouched.' % (what, '\n  '.join(missing)))
    if SKIP_DATA_DEPENDENT:
        print('SKIPPED ' + msg)
        return False
    raise MissingData(msg)

# Repository root, for the result CSVs the chapter-6 figures read.
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))

# Palette of the figures already in images/: a light blue fill on a grey edge,
# with one warm accent reserved for whatever is being removed.
BLUE = '#CFE0EE'
EDGE = '#8A8A8A'
DARK = '#2C6FA8'
ACCENT = '#B4423C'
LW = 0.6

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 7.5,
    'axes.linewidth': LW,
    'pdf.fonttype': 42,
})


# The drawing width, in inches.  The template's text block is 455.24 pt = 6.30 in,
# and a figure included with width=\linewidth is STRETCHED to it, so one saved at
# this width prints 8.8 % larger than drawn.  Passing target_w makes the SAVED file
# this wide, so the printed point size is never below the drawn one.
TEXTW = 5.787


def _save(fig, name, target_w=None):
    path = os.path.abspath(os.path.join(OUT, name))
    pad = 0.02
    if target_w:
        # bbox_inches='tight' crops to the ink, and text does not scale with the
        # figure, so the cropped width is not linear in figsize.  Iterate.
        for _ in range(6):
            fig.canvas.draw()
            bb = fig.get_tightbbox(fig.canvas.get_renderer())
            w = bb.width + 2 * pad
            if abs(w - target_w) < 0.004:
                break
            fw, fh = fig.get_size_inches()
            fig.set_size_inches(fw * (target_w / w), fh * (target_w / w))
    fig.savefig(path, bbox_inches='tight', pad_inches=pad)
    plt.close(fig)
    print('wrote', path)


def _block(ax, x, y, w, h, label, sub=None, fc=BLUE, fs=6.5):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=EDGE, lw=LW))
    # Offsets are a FRACTION of the block height: absolute ones overlapped the
    # two lines in every figure whose blocks are shorter than ResNet-20's.
    ax.text(x + w / 2, y + h / 2 + (0.20 * h if sub else 0), label,
            ha='center', va='center', fontsize=fs)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.25 * h, sub, ha='center', va='center',
                fontsize=5.5, color='#555555')
    return x + w


def _arrow(ax, x0, x1, y, style='-|>', color=EDGE, ls='-'):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle=style,
                                 mutation_scale=6, lw=LW, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))



def _grid(ax, keep, x0=0.0, y0=0.0, cell=1.0):
    rows, cols = len(keep), len(keep[0])
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle((x0 + c * cell, y0 + (rows - 1 - r) * cell),
                                   cell, cell, fc=BLUE if keep[r][c] else 'white',
                                   ec=EDGE, lw=0.4))
    return rows, cols



GREY = '#E2E2E2'


def _b(ax, x, y, w, h, label, fc=GREY, ec='black', tc='black', fs=8, lw=1.0):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, label, ha='center', va='center',
            fontsize=fs, color=tc)


def _a(ax, x0, y0, x1, y1, color='black', ls='-', lw=1.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>',
                                 mutation_scale=8, lw=lw, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))




# -----------------------------------------------------------------------------
# Schematic kit of the method figures.  Colours are roles, not hues: KEEP is what survives, CUT what
# a cut removes (the thesis accent), FIX what compensation re-solves.  A canvas
# is drawn in points at its PRINTED size (1 data unit = 1 pt, y downwards), so a
# font size here is the font size on the page; nothing is rescaled by LaTeX.
# -----------------------------------------------------------------------------
import functools
import matplotlib.colors as _mc
from matplotlib.patches import FancyBboxPatch, Polygon

KEEP, KEEP_EDGE = '#CFE0EE', '#2C6FA8'
CUT, CUT_FILL = ACCENT, '#F2D6D4'
FIX, FIX_FILL = '#17807B', '#D3ECEA'
NAVY, INK, MUTED = '#1F3550', '#222222', '#6F7A84'
PALE, LOCK = '#EEF1F4', '#DADFE4'
TEXT_PT = TEXTW * 72            # 416.7 pt, the text block


def schematic(fn):
    """Draw with Computer Modern maths, the body's, and restore the rcParams after."""
    @functools.wraps(fn)
    def wrapped(*a, **k):
        with plt.rc_context({'mathtext.fontset': 'cm', 'font.size': 8.5}):
            return fn(*a, **k)
    return wrapped


def canvas(w_pt, h_pt):
    """A figure exactly w x h points, axes filling it, origin top-left."""
    fig = plt.figure(figsize=(w_pt / 72, h_pt / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_pt)
    ax.set_ylim(h_pt, 0)
    ax.axis('off')
    return fig, ax


def save_exact(fig, name):
    """Save at the canvas size, so the printed size is the drawn size."""
    path = os.path.abspath(os.path.join(OUT, name))
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


DX, DY = 0.55, -0.38            # how far one unit of depth moves a point on the page


def box3d(ax, x, y, w, h, d, face, edge=KEEP_EDGE, lw=0.7, z=1, ls='-'):
    """An oblique box: front face w x h with its top-left corner at (x, y), depth d.

    The depth recedes up and to the right; the side and top faces are the front
    colour darkened.
    """
    back = lambda px, py: (px + DX * d, py + DY * d)
    rgb = _mc.to_rgb(face)
    nw, ne, se, sw = (x, y), (x + w, y), (x + w, y + h), (x, y + h)
    faces = [([ne, back(*ne), back(*se), se], 0.84),      # right side
             ([nw, ne, back(*ne), back(*nw)], 0.93),      # top
             ([nw, ne, se, sw], 1.0)]                     # front, drawn last
    for corners, brightness in faces:
        ax.add_patch(Polygon(corners, closed=True, ec=edge, lw=lw, ls=ls, zorder=z,
                             fc=tuple(brightness * v for v in rgb), joinstyle='round'))


def rbox(ax, x, y, w, h, text, fc, ec, lw=0.8, tc=NAVY, fs=8.5, bold=False, ls='-',
         r=4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=%g' % r,
                                fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
                color=tc, linespacing=1.15, weight='bold' if bold else 'normal')


def parrow(ax, pts, color=NAVY, lw=0.9, ms=7, z=3):
    """A polyline arrow through pts, its head at the last point."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle='butt',
                zorder=z)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=ms,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=z))
