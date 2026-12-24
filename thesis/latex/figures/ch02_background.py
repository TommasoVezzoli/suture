"""
===============================================================================
File:               ch02_background.py
Project:            suture — thesis document, thesis/latex
Author:             Tommaso Vezzoli
Description:        Chapter-2 figures:
                        conv_layer.pdf   a convolutional layer
                        im2col.pdf       convolution as a matrix product
                        tasks.pdf        classification / detection / pose
                        arch_*.pdf       one per compressed network
                        ap.pdf           matching and the PR curve
                        granularity.pdf  the three pruning granularities

                    tasks.pdf needs COCO val2017 and its two annotation files,
                    fetched by scripts/download_coco_pose.sh into ~/data/coco/.
                    If they are absent the panel is skipped and the existing
                    tasks.pdf is left in place.

                    Run:  python thesis/latex/figures/make_figures.py ch02
===============================================================================
"""

from __future__ import annotations

from common import (ACCENT, BLUE, COCO, DARK, EDGE, GREY, LW, OUT, Rectangle,
                    FancyArrow, FancyArrowPatch, _a, _arrow, _b, _block, _grid,
                    _require, _save, json, os, plt)
from common import (CUT, CUT_FILL, INK, KEEP, KEEP_EDGE, MUTED, NAVY, TEXT_PT, box3d,
                    canvas, parrow, save_exact, schematic)

# ---------------------------------------------------------------------------
# tasks.pdf — one COCO image under the three tasks
# ---------------------------------------------------------------------------
IMAGE_ID = 309964          # two seated people, and four other object categories

SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12),
            (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2),
            (1, 3), (2, 4), (3, 5), (4, 6)]


def tasks():
    ann_i = os.path.join(COCO, 'annotations', 'instances_val2017.json')
    ann_k = os.path.join(COCO, 'annotations', 'person_keypoints_val2017.json')
    if not _require((ann_i, ann_k), 'tasks.pdf'):
        return

    inst = json.load(open(ann_i))
    kp = json.load(open(ann_k))
    cats = {c['id']: c['name'] for c in inst['categories']}
    meta = next(im for im in inst['images'] if im['id'] == IMAGE_ID)
    boxes = [a for a in inst['annotations']
             if a['image_id'] == IMAGE_ID and not a['iscrowd'] and a['area'] > 2500]
    poses = [a for a in kp['annotations']
             if a['image_id'] == IMAGE_ID and a['num_keypoints'] >= 10]

    img = plt.imread(os.path.join(COCO, 'val2017', meta['file_name']))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 6.6 * meta['height'] / (3 * meta['width']) + 0.3))
    titles = ['classification', 'detection', 'pose estimation']
    for ax, title in zip(axes, titles):
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(EDGE); sp.set_linewidth(LW)
        ax.set_title(title, fontsize=8, pad=4)

    # one label for the whole image
    axes[0].text(0.03, 0.95, 'person', transform=axes[0].transAxes,
                 fontsize=8, va='top', color='black',
                 bbox=dict(boxstyle='square,pad=0.25', fc='white', ec=EDGE, lw=LW))

    for a in boxes:
        x, y, w, h = a['bbox']
        axes[1].add_patch(Rectangle((x, y), w, h, fill=False, ec=DARK, lw=1.0))
        right = x + w > 0.72 * meta['width']
        axes[1].text(x + w - 1 if right else x + 1, max(y - 4, 26),
                     cats[a['category_id']], fontsize=7, color=DARK,
                     ha='right' if right else 'left', va='bottom',
                     bbox=dict(boxstyle='square,pad=0.1', fc='white',
                               ec='none', alpha=0.8))

    for a in poses:
        x, y, w, h = a['bbox']
        axes[2].add_patch(Rectangle((x, y), w, h, fill=False, ec=DARK, lw=0.7, alpha=0.5))
        k = a['keypoints']
        pts = [(k[3 * i], k[3 * i + 1], k[3 * i + 2]) for i in range(17)]
        for i, j in SKELETON:
            if pts[i][2] > 0 and pts[j][2] > 0:
                xs, ys = [pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]]
                axes[2].plot(xs, ys, color='white', lw=2.0, alpha=0.7,
                             solid_capstyle='round')
                axes[2].plot(xs, ys, color=ACCENT, lw=1.1)
        for u, v, vis in pts:
            if vis > 0:
                axes[2].plot(u, v, 'o', ms=2.2, color=ACCENT, mec='white', mew=0.4)

    for ax in axes:
        ax.set_xlim(0, meta['width']); ax.set_ylim(meta['height'], 0)
    fig.subplots_adjust(wspace=0.04)
    _save(fig, 'tasks.pdf')



# Which cells of the 6 x 8 weight matrix each granularity removes ('x'). The 2:4
# pattern removes two cells of every group of four along a row.
UNSTRUCTURED = ('xx..xxxx', '.xx.x...', 'x..xx.xx', '..x.x.xx', '..x.x..x', '....x..x')
TWO_OF_FOUR = ('.x.x.x.x', 'xx....xx', '.x.xx.x.', '.x.x.x.x', 'x.x.x.x.', 'x.x..xx.')
WHOLE_FILTERS = ('........', 'xxxxxxxx', '........', 'xxxxxxxx', 'xxxxxxxx', '........')


@schematic
def granularity():
    """The three granularities on one weight matrix whose rows are filters: what
    is removed in red, what survives in blue."""
    side, top, height = 8.0, 20, 98
    fig, ax = canvas(TEXT_PT, height)
    wide, tall = 8 * side, 6 * side
    left = {'free': 10, 'grouped': 135, 'filters': 255}
    left['dense'] = left['filters'] + wide + 30

    def draw(x, y, pattern):
        for i, row in enumerate(pattern):
            for j, mark in enumerate(row):
                look = (dict(fc=CUT_FILL, ec=CUT, zorder=3) if mark == 'x'
                        else dict(fc=KEEP, ec=KEEP_EDGE, zorder=2))
                ax.add_patch(Rectangle((x + j * side, y + i * side), side, side,
                                       lw=0.5, **look))

    def words(x, y, text, **style):
        ax.text(x, y, text, ha='center', va='center', **style)

    head = dict(fontsize=8.5, color=NAVY, weight='bold')
    words(left['free'] + wide / 2, 8, 'Unstructured', **head)
    words(left['grouped'] + wide / 2, 8, 'Semi-structured (2:4)', **head)
    words((left['filters'] + left['dense'] + wide) / 2, 8, 'Structured', **head)

    draw(left['free'], top, UNSTRUCTURED)
    draw(left['grouped'], top, TWO_OF_FOUR)
    middle = left['grouped'] + wide / 2      # the border between two groups of four
    ax.plot([middle, middle], [top - 2, top + tall + 2], color=NAVY, lw=1.1, zorder=5)
    draw(left['filters'], top, WHOLE_FILTERS)
    for i, row in enumerate(WHOLE_FILTERS):
        if row[0] == 'x':                    # strike the removed filter through
            centre = top + side * (i + 0.5)
            ax.plot([left['filters'] - 2, left['filters'] + wide + 2],
                    [centre, centre], color=CUT, lw=1.1, zorder=6)
    parrow(ax, [(left['filters'] + wide + 6, top + tall / 2),
                (left['dense'] - 6, top + tall / 2)], ms=7)
    draw(left['dense'], top + 1.5 * side, ('........',) * 3)

    foot = dict(fontsize=8, linespacing=1.1)
    words(left['filters'] + wide / 2, top + tall + 15, 'remove\nwhole filters',
          color=CUT, **foot)
    words(left['dense'] + wide / 2, top + tall + 15, 'a smaller\ndense layer',
          color=NAVY, **foot)
    save_exact(fig, 'granularity.pdf')


# ---------------------------------------------------------------------------
# conv_layer.pdf
# ---------------------------------------------------------------------------
@schematic
def conv_layer():
    """Input, filters, output: one filter makes one output channel.
    Included at 0.7\\linewidth, so drawn 0.7 of the text block."""
    W, H = 0.7 * TEXT_PT, 158
    fig, ax = canvas(W, H)
    base, lab1, lab2 = 116, 129, 143
    iw, cin = 50, 34
    box3d(ax, 6, base - iw, iw, iw, cin, KEEP)
    ax.text(6 + iw / 2 + 9, lab1, 'input', ha='center', va='center', fontsize=8.5,
            color=NAVY, weight='bold')
    ax.text(6 + iw / 2 + 9, lab2, '$c_{\\mathrm{in}} \\times H \\times W$', ha='center',
            va='center', fontsize=9, color=INK)
    ax.text(90, base - iw / 2, '$\\ast$', ha='center', va='center', fontsize=14, color=NAVY)
    fx, fk = 104, 14
    ys = [base - 86, base - 68]
    for i, fy in enumerate(ys):
        hi = i == 0
        box3d(ax, fx, fy, fk, fk, cin, KEEP_EDGE if hi else '#E4E8ED',
              edge=KEEP_EDGE if hi else MUTED, lw=0.8 if hi else 0.6, z=2 + i)
    ax.text(fx + fk / 2, base - 36, '$\\vdots$', ha='center', va='center', fontsize=10,
            color=MUTED)
    box3d(ax, fx, base - fk, fk, fk, cin, '#E4E8ED', edge=MUTED, lw=0.6, z=6)
    ax.text(fx + fk / 2 + 9, lab1, '$c_{\\mathrm{out}}$ filters', ha='center',
            va='center', fontsize=8.5, color=NAVY, weight='bold')
    ax.text(fx + fk / 2 + 9, lab2, 'each $c_{\\mathrm{in}} \\times K_h \\times K_w$',
            ha='center', va='center', fontsize=9, color=INK)
    parrow(ax, [(158, base - 24), (186, base - 24)], ms=7)
    ox, ow, n, step = 194, 44, 6, 7.0
    for j in reversed(range(n)):
        hi = j == 0
        box3d(ax, ox + 0.55 * step * j, base - ow - 0.38 * step * j, ow, ow, 1.5,
              KEEP_EDGE if hi else KEEP, edge=KEEP_EDGE, lw=0.6, z=1 + (n - j))
    ax.text(ox + ow / 2 + 11, lab1, 'output', ha='center', va='center', fontsize=8.5,
            color=NAVY, weight='bold')
    ax.text(ox + ow / 2 + 11, lab2, "$c_{\\mathrm{out}} \\times H' \\times W'$",
            ha='center', va='center', fontsize=9, color=INK)
    src = (fx + fk + 0.55 * cin * 0.6, ys[0] - 0.38 * cin * 0.6)
    ax.add_patch(FancyArrowPatch(src, (ox + ow * 0.45, base - ow - 2),
                                 connectionstyle='arc3,rad=-0.3', arrowstyle='-|>',
                                 mutation_scale=7, color=KEEP_EDGE, lw=1.0, zorder=20))
    ax.text(186, 8, 'one filter $\\rightarrow$ one output channel', ha='center',
            va='center', fontsize=8.5, color=KEEP_EDGE, weight='bold')
    save_exact(fig, 'conv_layer.pdf')


# ---------------------------------------------------------------------------
# im2col.pdf
# ---------------------------------------------------------------------------
@schematic
def im2col():
    """A convolution as one matrix product, and where one input channel's block sits
    in X and in W.  Full text width."""
    W, H = TEXT_PT, 118
    fig, ax = canvas(W, H)

    def cells(x, y, n_r, n_c, s, fc, ec, lw=0.4, z=2):
        for r in range(n_r):
            for c in range(n_c):
                ax.add_patch(Rectangle((x + c * s, y + r * s), s, s, fc=fc, ec=ec, lw=lw,
                                       zorder=z))

    def mat(x, y, w, h, label, sub, rows_hi=None, cols_hi=None):
        ax.add_patch(Rectangle((x, y), w, h, fc=KEEP, ec=KEEP_EDGE, lw=0.7, zorder=2))
        if rows_hi:
            ax.add_patch(Rectangle((x, y), w, rows_hi, fc=CUT_FILL, ec=CUT, lw=0.7, zorder=3))
        if cols_hi:
            ax.add_patch(Rectangle((x, y), cols_hi, h, fc=CUT_FILL, ec=CUT, lw=0.7, zorder=3))
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=11,
                color=NAVY, zorder=5)
        ax.text(x + w / 2, y + h + 10, sub, ha='center', va='center', fontsize=8.5,
                color=MUTED)

    def arrow(x1, x2, y, label, dy):
        parrow(ax, [(x1, y), (x2, y)], ms=7)
        ax.text((x1 + x2) / 2, y + dy, label, ha='center', va='center', fontsize=8,
                color=NAVY)

    s = 7.0
    for ch, (dx, dy, fc) in enumerate([(12, 0, '#EEF3F8'), (4, 8, '#FFFFFF')]):
        x0, y0 = 10 + dx, 12 + dy
        cells(x0, y0, 6, 6, s, fc, '#9FB4C9', z=2 + ch)
        col, ec = (KEEP, KEEP_EDGE) if ch == 1 else (CUT_FILL, CUT)
        cells(x0 + s, y0 + s, 3, 3, s, col, ec, lw=0.8, z=4 + ch)
    ax.text(38, 82, 'input,\n$c_{\\mathrm{in}}$ channels', ha='center', va='center',
            fontsize=8.5, color=NAVY, weight='bold', linespacing=1.1)
    ax.text(38, 103, 'one patch,\nevery channel', ha='center', va='center', fontsize=8,
            color=MUTED, linespacing=1.1)
    arrow(70, 90, 46, 'gather', 9)
    cx, cy, cs = 94, 16, 3.4
    for i in range(18):
        blk = i >= 9
        ax.add_patch(Rectangle((cx, cy + i * cs), 8, cs, fc=KEEP if blk else CUT_FILL,
                               ec=KEEP_EDGE if blk else CUT, lw=0.4))
    ax.text(cx + 12, cy + 4.5 * cs, 'channel 1\n$K$ rows', ha='left', va='center',
            fontsize=8, color=CUT, linespacing=1.1)
    ax.text(cx + 12, cy + 13.5 * cs, 'channel 2\n$K$ rows', ha='left', va='center',
            fontsize=8, color=KEEP_EDGE, linespacing=1.1)
    ax.text(cx + 4, 103, 'one column,\n$d = c_{\\mathrm{in}} K$', ha='center',
            va='center', fontsize=8, color=MUTED, linespacing=1.15)
    arrow(148, 168, 46, 'stack', -8)
    xx, xy, xw, xh = 174, 16, 66, 61.2
    mat(xx, xy, xw, xh, '$X$', '$d \\times N$', rows_hi=xh / 2)
    ax.add_patch(Rectangle((xx + 9, xy), 5, xh, fc='none', ec=NAVY, lw=1.0, zorder=4))
    wx, wy, ww, wh = 256, 31, 50, 31
    mat(wx, wy, ww, wh, '$W$', '$c_{\\mathrm{out}} \\times d$', cols_hi=ww / 2)
    ax.text(wx + ww + 22, wy + wh / 2, '$\\cdot\\; X \\;=$', ha='center',
            va='center', fontsize=11)
    mat(352, wy, 58, wh, '$Y$', '$c_{\\mathrm{out}} \\times N$')
    save_exact(fig, 'im2col.pdf')


# ---------------------------------------------------------------------------
# arch_simplecnn.pdf / arch_resnet20.pdf — the two classifiers
# ---------------------------------------------------------------------------
def arch_simplecnn():
    fig, ax = plt.subplots(figsize=(6.6, 0.82))
    ax.set_xlim(0, 10); ax.set_ylim(-0.30, 0.72); ax.axis('off')
    y, h, gap = 0.08, 0.55, 0.22
    items = [('input', '3 x 32 x 32', 1.05), ('conv1', '3 -> 32', 0.95),
             ('relu, pool', '16 x 16', 0.95), ('conv2', '32 -> 64', 0.95),
             ('relu, pool', '8 x 8', 0.95), ('flatten', '4096', 0.85),
             ('fc1', '128', 0.70), ('fc2', '64', 0.70), ('fc3', '10', 0.70)]
    x = 0.05
    for i, (lab, sub, w) in enumerate(items):
        if i:
            _arrow(ax, x, x + gap, y + h / 2); x += gap
        x = _block(ax, x, y, w, h, lab, sub)
    ax.text(0.05, -0.08, 'every layer feeds exactly one successor',
            fontsize=6, color='#555555', va='top')
    _save(fig, 'arch_simplecnn.pdf')


def arch_resnet20():
    fig, ax = plt.subplots(figsize=(6.6, 1.85))
    ax.set_xlim(0, 10); ax.set_ylim(-0.58, 1.35); ax.axis('off')
    y, h, gap = 0.90, 0.42, 0.22
    x = 0.05
    x = _block(ax, x, y, 0.95, h, 'conv', '3 -> 16')
    stage_x = []
    for name, ch in (('stage 1', '16'), ('stage 2', '32'), ('stage 3', '64')):
        _arrow(ax, x, x + gap, y + h / 2); x += gap
        stage_x.append((x, x + 1.35))
        x = _block(ax, x, y, 1.35, h, name, '3 blocks, %s ch' % ch)
    _arrow(ax, x, x + gap, y + h / 2); x += gap
    x = _block(ax, x, y, 0.85, h, 'pool', 'global')
    _arrow(ax, x, x + gap, y + h / 2); x += gap
    x = _block(ax, x, y, 0.60, h, 'fc', '10')

    bx, by, bh, bw, bg = 2.90, 0.22, 0.36, 0.55, 0.12          # one basic block
    xx = bx
    for lab in ('conv', 'bn', 'relu', 'conv', 'bn'):
        if xx > bx:
            _arrow(ax, xx, xx + bg, by + bh / 2); xx += bg
        xx = _block(ax, xx, by, bw, bh, lab, fs=6)
    _arrow(ax, xx, xx + bg, by + bh / 2)
    ax.add_patch(Rectangle((xx + bg, by + bh / 2 - 0.15), 0.30, 0.30,
                           fc='white', ec=EDGE, lw=LW))
    ax.text(xx + bg + 0.15, by + bh / 2, '+', ha='center', va='center', fontsize=8)
    ylow = by - 0.16                                            # the bypass
    ax.plot([bx - 0.16, bx - 0.16], [by + bh / 2, ylow], color=ACCENT, lw=LW)
    ax.plot([bx - 0.16, xx + bg + 0.15], [ylow, ylow], color=ACCENT, lw=LW)
    ax.add_patch(FancyArrowPatch((xx + bg + 0.15, ylow),
                                 (xx + bg + 0.15, by + bh / 2 - 0.15),
                                 arrowstyle='-|>', mutation_scale=6, lw=LW,
                                 color=ACCENT))
    ax.plot([bx - 0.16], [by + bh / 2], marker='o', ms=1.8, color=ACCENT)
    _arrow(ax, bx - 0.55, bx, by + bh / 2)
    ax.plot([stage_x[1][0], bx - 0.55], [y, by + bh + 0.06], color=EDGE, lw=LW, ls=':')
    ax.plot([stage_x[1][1], xx + bg + 0.32], [y, by + bh + 0.06], color=EDGE, lw=LW, ls=':')
    ax.text(bx + bw / 2, by + bh + 0.06, 'independently narrowable',
            ha='center', va='bottom', fontsize=6, color=DARK)
    ax.text(xx + bg + 0.15, ylow - 0.06, 'second convolution: width coupled to the bypass',
            ha='right', va='top', fontsize=6, color=ACCENT)
    _save(fig, 'arch_resnet20.pdf')


# ---------------------------------------------------------------------------
# arch_yolo.pdf / arch_rfdetr.pdf — the two detectors
# ---------------------------------------------------------------------------
def arch_yolo():
    """Structurally faithful, not layer-exact: the stage, block and head counts
    and the stage widths follow pipeline/rung3_yolo_nas_pose/prunable_*.json."""
    fig, ax = plt.subplots(figsize=(6.6, 2.55))
    ax.set_xlim(0, 10.4); ax.set_ylim(-0.95, 3.02); ax.axis('off')
    for x, lab in ((0.95, 'backbone'), (4.55, 'neck'), (7.35, 'heads')):
        ax.text(x, 2.99, lab, ha='center', fontsize=7, va='top', color='#555555')

    bw, bh, bx = 1.35, 0.38, 0.05
    ys = [2.28, 1.74, 1.20, 0.66, 0.12]
    for (lab, sub), yy in zip((('stem', '32 channels'), ('stage 1', '64'),
                               ('stage 2', '128'), ('stage 3', '256'),
                               ('stage 4', '512')), ys):
        _block(ax, bx, yy, bw, bh, lab, sub, fs=6.5)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        ax.add_patch(FancyArrowPatch((bx + bw / 2, y0), (bx + bw / 2, y1 + bh),
                                     arrowstyle='-|>', mutation_scale=6, lw=LW,
                                     color=EDGE, shrinkA=0, shrinkB=0))
    _block(ax, bx + bw + 0.28, ys[-1], 1.12, bh, 'context', 'pooling', fs=6.5)
    ax.add_patch(FancyArrowPatch((bx + bw, ys[-1] + bh / 2),
                                 (bx + bw + 0.28, ys[-1] + bh / 2),
                                 arrowstyle='-|>', mutation_scale=6, lw=LW,
                                 color=EDGE, shrinkA=0, shrinkB=0))
    ax.text(bx, -0.14, 'resolution falls and channels grow;\n'
                       'one stage feeds several consumers',
            fontsize=6, color='#555555', va='top')

    nx, nw = 3.95, 1.25
    ny = [2.28, 1.20, 0.12]
    for sub, yy in (('fine', ny[0]), ('middle', ny[1]), ('coarse', ny[2])):
        _block(ax, nx, yy, nw, bh, 'fuse', sub, fc=BLUE, fs=6.5)
    for src, yy in zip((ys[2], ys[3], ys[-1]), ny):
        ax.add_patch(FancyArrowPatch((bx + bw, src + bh / 2), (nx, yy + bh / 2),
                                     arrowstyle='-|>', mutation_scale=6, lw=LW,
                                     color=DARK, shrinkA=0, shrinkB=0))
    for y0, y1 in zip(ny[:-1], ny[1:]):
        ax.add_patch(FancyArrowPatch((nx + 0.30, y0), (nx + 0.30, y1 + bh),
                                     arrowstyle='-|>', mutation_scale=6, lw=LW,
                                     color=ACCENT, shrinkA=0, shrinkB=0))
    for y0, y1 in zip(ny[1:], ny[:-1]):
        ax.add_patch(FancyArrowPatch((nx + nw - 0.30, y0 + bh), (nx + nw - 0.30, y1),
                                     arrowstyle='-|>', mutation_scale=6, lw=LW,
                                     color=ACCENT, shrinkA=0, shrinkB=0))
    ax.text(nx, -0.14, 'coarse to fine, then back; every fusion joins\n'
                       'its inputs side by side along the channel axis',
            fontsize=6, color=ACCENT, va='top')

    hx, hw, sh = 6.55, 1.55, 0.25
    for yy in ny:
        for j, br in enumerate(('box', 'class', 'keypoints')):
            _block(ax, hx, yy + bh - (j + 1) * sh + 0.11, hw, sh - 0.05, br, fs=5.8)
        ax.add_patch(FancyArrowPatch((nx + nw, yy + bh / 2), (hx, yy + bh / 2),
                                     arrowstyle='-|>', mutation_scale=6, lw=LW,
                                     color=EDGE, shrinkA=0, shrinkB=0))
    ax.text(hx + hw + 0.16, ny[1] + bh / 2 - 0.10,
            'a prediction at every\nposition; each branch\nends in channels the\n'
            'task fixes', fontsize=6, color='#555555', va='center')
    _save(fig, 'arch_yolo.pdf')


def arch_rfdetr():
    """Structurally faithful, not layer-exact: the encoder, decoder and pyramid
    counts follow pipeline/rung4_rfdetr_large/prunable_*.json."""
    fig, ax = plt.subplots(figsize=(6.6, 2.35))
    ax.set_xlim(0, 10.6); ax.set_ylim(-1.05, 3.12); ax.axis('off')
    for x, lab in ((2.60, 'vision-transformer backbone'),
                   (8.30, 'decoder and heads')):
        ax.text(x, 3.09, lab, ha='center', fontsize=7, va='top', color='#555555')

    y, h = 2.10, 0.44
    x = 0.05
    x = _block(ax, x, y, 0.92, h, 'input', '704 x 704', fs=6.5)
    _arrow(ax, x, x + 0.18, y + h / 2); x += 0.18
    x = _block(ax, x, y, 1.28, h, 'patches', '16 px, 44 x 44', fs=6.5)
    _arrow(ax, x, x + 0.18, y + h / 2); x += 0.18
    for k in range(3):
        ax.add_patch(Rectangle((x + 0.06 * (2 - k), y - 0.06 * (2 - k)), 1.62, h,
                               fc=BLUE if k == 2 else 'white', ec=EDGE, lw=LW))
    ax.text(x + 0.87, y + h / 2, 'encoder $\\times\\,12$', ha='center',
            va='center', fontsize=6.5)
    x += 1.74
    _arrow(ax, x, x + 0.22, y + h / 2); x += 0.22
    xend = _block(ax, x, y, 1.25, h, 'projector', 'convolutions', fs=6.5)

    # The Large configuration's projector builds one level (P4), the 44 x 44 grid.
    px, pw = 5.98, 1.10
    _block(ax, px, y, pw, h, 'feature map', '44 x 44', fs=6.5)
    _arrow(ax, xend, px, y + h / 2)

    dx, dw = 7.80, 1.25
    _block(ax, dx, 2.00, dw, 0.62, 'decoder', '4 layers', fc=BLUE, fs=6.5)
    ax.add_patch(FancyArrowPatch((px + pw, y + h / 2), (dx, 2.31),
                                 arrowstyle='-|>', mutation_scale=6, lw=LW,
                                 color=DARK, shrinkA=0, shrinkB=0))
    _block(ax, dx, 1.20, dw, 0.44, 'queries', 'a learned set', fs=6.5)
    ax.add_patch(FancyArrowPatch((dx + dw / 2, 1.64), (dx + dw / 2, 2.00),
                                 arrowstyle='-|>', mutation_scale=6, lw=LW,
                                 color=ACCENT, shrinkA=0, shrinkB=0))
    _block(ax, dx + dw + 0.28, 2.32, 0.92, 0.36, 'class', fs=6.5)
    _block(ax, dx + dw + 0.28, 1.88, 0.92, 0.36, 'box', fs=6.5)
    for yy in (2.50, 2.06):
        ax.add_patch(FancyArrowPatch((dx + dw, 2.31), (dx + dw + 0.28, yy),
                                     arrowstyle='-|>', mutation_scale=6, lw=LW,
                                     color=EDGE, shrinkA=0, shrinkB=0))
    ax.text(dx, 0.98, 'one candidate per query;\nno suppression stage',
            fontsize=6, color=ACCENT, va='top')

    ex, ey, ebh, eg = 1.55, 0.30, 0.38, 0.20          # one encoder layer
    xx = ex
    for lab, sub, wdt in (('norm', None, 0.85), ('attention', 'value width', 1.15),
                          ('norm', None, 0.85), ('feed-forward', 'hidden width', 1.45)):
        if xx > ex:
            _arrow(ax, xx, xx + eg, ey + ebh / 2); xx += eg
        xx = _block(ax, xx, ey, wdt, ebh, lab, sub, fs=6)
    ax.plot([2.35, ex], [y - 0.14, ey + ebh + 0.10], color=EDGE, lw=LW, ls=':')
    ax.plot([4.05, xx], [y - 0.14, ey + ebh + 0.10], color=EDGE, lw=LW, ls=':')
    ax.text(ex, -0.02, 'layer normalisation stores no running statistics; the '
                       'attention value width\nand the feed-forward hidden width '
                       'are the channel axes a filter can be removed from',
            fontsize=6, color='#555555', va='top')
    _save(fig, 'arch_rfdetr.pdf')


# ---------------------------------------------------------------------------
# ap.pdf
# ---------------------------------------------------------------------------
def ap():
    import numpy as np
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(5.0, 2.1),
                                   gridspec_kw={'width_ratios': [1, 1], 'wspace': 0.45})
    ax0.set_xlim(0, 10); ax0.set_ylim(-3.4, 6.8); ax0.axis('off'); ax0.set_aspect('equal')
    ax0.add_patch(Rectangle((0.2, 0.9), 9.4, 5.7, fill=False, ec=EDGE, lw=1.0))
    gts = [(1.0, 2.6, 3.0, 2.6), (5.4, 2.2, 2.6, 2.2)]
    for x, y, w, h in gts:
        ax0.add_patch(Rectangle((x, y), w, h, fill=False, ec='black', lw=1.6))
    preds = [(1.35, 2.35, 3.0, 2.6, DARK, '0.93'), (5.7, 1.95, 2.6, 2.2, DARK, '0.60'),
             (0.55, 3.0, 3.0, 2.6, ACCENT, '0.71')]
    # Matched scores sit below their boxes, the false positive's above, so no
    # label crosses another box.
    for x, y, w, h, c, s in preds:
        ax0.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=1.2, ls=(0, (3, 2))))
        if c == ACCENT:
            ax0.text(x + 0.1, y + h + 0.12, s, fontsize=6.5, color=c, va='bottom')
        else:
            ax0.text(x + w, y - 0.12, s, fontsize=6.5, color=c, ha='right', va='top')
    for k, (c, ls, lab) in enumerate([('black', '-', 'ground truth'),
                                      (DARK, (0, (3, 2)), 'matched prediction'),
                                      (ACCENT, (0, (3, 2)), 'unmatched: a false positive')]):
        y = -1.4 - 0.75 * k
        ax0.plot([0.3, 1.5], [y, y], color=c, ls=ls, lw=1.5)
        ax0.text(1.8, y, lab, fontsize=7, va='center')

    r = np.linspace(0, 1, 200)
    pr = np.clip(1.0 - 0.9 * np.clip((r - 0.28) / 0.72, 0, 1) ** 2.1, 0.1, 1.0)
    ax1.plot(r, pr, color=DARK, lw=1.6)
    ax1.fill_between(r, 0, pr, color=BLUE, alpha=0.55)
    ax1.set_xlabel('recall', fontsize=8, fontweight='bold')
    ax1.set_ylabel('precision', fontsize=8, fontweight='bold')
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.05)
    ax1.set_xticks([0, .5, 1]); ax1.set_yticks([0, .5, 1])
    ax1.tick_params(labelsize=7.5)
    for sp in ('top', 'right'):
        ax1.spines[sp].set_visible(False)
    rs = np.linspace(0, 1, 21)
    ax1.plot(rs, np.interp(rs, r, pr), ls='none', marker='o', ms=2.6,
             color=ACCENT, mec='white', mew=0.5, zorder=3)
    ax1.text(0.46, 0.40, 'average precision =\nmean precision at the\n'
             'sampled recall levels',
             ha='center', fontsize=7.0, color='#444444')
    _save(fig, 'ap.pdf')



FIGURES = [conv_layer, im2col, tasks, ap, granularity,
           arch_simplecnn, arch_resnet20, arch_yolo, arch_rfdetr]


def main():
    for f in FIGURES:
        f()


if __name__ == '__main__':
    main()
