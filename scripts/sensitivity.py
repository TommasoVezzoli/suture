"""
===============================================================================
File:               sensitivity.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Measure how much each layer costs to prune. Every prunable layer is cut
                    alone at each probe ratio, repaired and evaluated, and the drop is
                    written as one row of a table, `(layer, ratio, damage_pp)`. The
                    allocator (`build_plan.py`) chooses the cuts from this table.

                    This is the expensive step: one evaluation per layer and ratio, each in
                    its own process.

                    The table is measured on a planning split, held out from both the
                    calibration images and the evaluation split, because a plan chosen on
                    the images it is later scored on would report its own selection. The
                    planning split comes from the pool the checkpoint was trained on, so
                    its scores are higher than the evaluation split's. Only the ranking of
                    the layers is used. Measuring the table reads labels; the repair does
                    not.

                    The dense network is evaluated first in the same process set-up, and
                    every damage is a difference against that row. The rejected layers are
                    written out with their reasons.

Usage:
    python scripts/sensitivity.py --model resnet20 --seeds 0 \
        --ratios 0.25 0.5 0.75 --ridge-form relative \
        --metric obc_greedy --scores filter_scores_resnet20.json \
        --device cuda --out-dir outputs/sensitivity_resnet20
===============================================================================
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from suture.engine.compensation import RIDGE_FORMS      # noqa: E402
from suture.engine.decomposition import REPAIR_ARMS      # noqa: E402
from suture.engine.selection import PANEL_METRICS        # noqa: E402
from suture.engine.sensitivity import add_coupling_arguments, run  # noqa: E402


def main() -> int:
    from suture.adapters import registry as R

    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--model", required=True, choices=R.available())
    ap.add_argument("--seeds", nargs="*", type=int, default=[],
                    help="checkpoints to sweep (resnet20 has 0). Each is a "
                         "replicate of the WHOLE table.")
    _grid = ap.add_mutually_exclusive_group()
    _grid.add_argument("--ratios", nargs="+", type=float, default=None,
                    help="probe PRUNE ratios (default: 0.25 0.5 0.75) — the allocator's per-layer options. "
                         "The allocator picks one measured option per layer, so "
                         "this grid is the resolution of every plan built on it.")
    _grid.add_argument("--keep-points", type=int, default=None,
                    help="alternative to --ratios: this many evenly spaced keep "
                         "counts in [1, c_out-1] per producer, so the grid follows "
                         "each layer's own width")
    ap.add_argument("--arm", default="full", choices=list(REPAIR_ARMS),
                    help="the repair the damage is measured after. Written into "
                         "every row: tables measured under two repairs are two "
                         "tables.")
    ap.add_argument("--layers-from-scores", action="store_true",
                    help="measure only the producers the --scores file covers, "
                         "instead of stopping at the first one it does not")
    ap.add_argument("--layers", nargs="*", default=None,
                    help="restrict to these producers (default: the whole admitted set)")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="evaluate on a fixed prefix of the split, for a quick "
                         "ranking. Refused with --split planning, whose size is "
                         "part of the protocol.")
    ap.add_argument("--split", default="planning",
                    choices=("planning", "evaluation"),
                    help="the images the damage is measured on. 'planning' "
                         "(default) is held out from the training pool "
                         "(networks/splits.py); 'evaluation' is the split results "
                         "are reported on, and build_plan.py refuses a table "
                         "measured there (docs/PROTOCOL.md §2.6).")
    ap.add_argument("--calib-batches", type=int, default=None)
    ap.add_argument("--calib-batch", type=int, default=None)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--l2", type=float, default=1e-3,
                    help="ridge coefficient (docs/METHOD.md §9)")
    ap.add_argument("--ridge-form", required=True, choices=list(RIDGE_FORMS),
                    help="how --l2 sets the ridge (engine.compensation.RIDGE_FORMS); "
                         "stamped into cell.json, and a mismatch is refused")
    ap.add_argument("--metric", required=True, choices=list(PANEL_METRICS),
                    help="the criterion that decides which filters are kept. "
                         "'l2' and 'wvr' are scored from the weights during the "
                         "cut; every other one needs --scores.")
    ap.add_argument("--scores", default=None,
                    help="a score file from scripts/filter_scores.py, required "
                         "for any criterion but 'l2' and 'wvr'")
    ap.add_argument("--probe-ratio", type=float, default=0.5,
                    help="ratio the prune-then-forward admission test cuts at")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--out-dir", required=True,
                    help="a separate directory per cell — the table is keyed on "
                         "(layer, ratio) alone and cannot express an arm, a split "
                         "or a selection metric")
    ap.add_argument("--force", action="store_true",
                    help="re-measure rows already present in the CSV")
    add_coupling_arguments(ap)
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
