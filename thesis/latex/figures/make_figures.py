"""
===============================================================================
File:               make_figures.py
Project:            suture — thesis document, thesis/latex
Author:             Tommaso Vezzoli
Description:        Driver.  Regenerates the thesis figures, one module per chapter, so
                    that a change to one chapter does not cost a rebuild of the
                    others.  With no argument it rebuilds everything.

                        common.py           style, palette, drawing helpers
                        ch02_background.py  9 explanatory diagrams
                        ch03_related.py     1 positioning diagram
                        ch04_method.py      7 explanatory diagrams
                        ch06_results.py     12 result figures, from results_final/

                    Every figure is written to thesis/latex/images/ as a PDF,
                    which is where \\graphicspath points.

                    Run:  python thesis/latex/figures/make_figures.py [ch02 ch03 ch04 ch06]

                    tasks.pdf needs the COCO validation split, an external
                    prerequisite.  Point COCO_ROOT at it, or pass
                    --skip-data-dependent to leave that one figure alone.
===============================================================================
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CHAPTERS = ('ch02', 'ch03', 'ch04', 'ch06')


def main(argv):
    if '--skip-data-dependent' in argv[1:]:
        os.environ['SKIP_DATA_DEPENDENT'] = '1'
    wanted = [a for a in argv[1:] if not a.startswith('-')] or list(CHAPTERS)
    unknown = [w for w in wanted if w not in CHAPTERS]
    if unknown:
        raise SystemExit('unknown chapter(s): %s — expected any of %s'
                         % (', '.join(unknown), ', '.join(CHAPTERS)))
    for name in wanted:
        module = {'ch02': 'ch02_background',
                  'ch03': 'ch03_related',
                  'ch04': 'ch04_method',
                  'ch06': 'ch06_results'}[name]
        print('=== %s (%s.py)' % (name, module))
        __import__(module).main()


if __name__ == '__main__':
    main(sys.argv)
