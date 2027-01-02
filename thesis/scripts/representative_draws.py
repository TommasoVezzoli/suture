"""
===============================================================================
File:               representative_draws.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        YOLO-NAS-Pose-N's calibration images, chosen by a rule on their content
                    so that the repair is fitted on images like the pool.

                    The rule reads annotations alone:
                      1. the planning split is fixed first, by its digest;
                      2. the candidates are consecutive blocks of 256 images of
                         `torch.randperm` (seed 0) over the rest of the pool;
                      3. the band of each content statistic is its 20th to 80th percentile
                         over 1,000 random draws of 256 from the same images;
                      4. a block is accepted when every statistic lies in its band. The
                         protocol's draw and its two replicates are the first three accepted
                         blocks.
                    Every block examined is recorded, the rejected ones included.

                    Writes the file `networks/splits.py` reads for the `listed` kind
                    (`pipeline/.../calibration_draws_<model>.json`). Needs the `train2017`
                    keypoint annotations.

Usage (from thesis/):
    python scripts/representative_draws.py
===============================================================================
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.jsonio import write_json  # noqa: E402

KEY = "yolo_nas_pose_n"
SEED = 0
N_RANDOM = 1000
BAND = (20.0, 80.0)              # the middle 60 %
N_DRAWS = 3                      # the protocol draw and two replicates
PLANNING_DIGEST = "4b3476cc7dd9"  # the slice every committed plan was chosen on


def _composition():
    sp = importlib.util.spec_from_file_location("dc", ROOT / "scripts" / "draw_composition.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def frozen_planning(n_pool: int, n_calib: int, n_plan: int) -> list[int]:
    """The planning slice as the `prefix` kind drew it: a seeded draw from the pool
    minus the first `n_calib` images. Recomputed here, independent of the row's
    current kind, and checked against the committed digest by the caller."""
    import torch
    from networks.splits import SPLIT_SEED
    remaining = list(range(n_calib, n_pool))
    g = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(len(remaining), generator=g)[:n_plan]
    return sorted(remaining[int(i)] for i in perm)


def main() -> int:
    from networks import splits as S
    from thesis.results_layout import inputs_dir

    row = S.get(KEY)
    n = int(row.n_calib)
    dc = _composition()
    _split, stats = dc._pose_pool()
    n_pool = len(stats)
    names = list(stats[0])
    table = {k: np.array([s[k] for s in stats]) for k in names}

    planning = frozen_planning(n_pool, n, int(row.n_plan))
    payload = f"{KEY}|{n_pool}|{S.SPLIT_SEED}|" + ",".join(str(i) for i in planning)
    import hashlib
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    if digest != PLANNING_DIGEST:
        raise SystemExit(f"  ! the recomputed planning slice has digest {digest}, not the "
                         f"committed {PLANNING_DIGEST}; refusing to draw against another slice")

    # Evaluation is another split; check the image ids anyway.
    root = os.path.expanduser("~/data/coco/annotations")
    ids = {}
    for split in ("train2017", "val2017"):
        with open(os.path.join(root, f"person_keypoints_{split}.json")) as fh:
            ids[split] = {im["id"] for im in json.load(fh)["images"]}
    if ids["train2017"] & ids["val2017"]:
        raise SystemExit("  ! train2017 and val2017 share image ids")

    order = S.listed_candidates(n_pool, planning, SEED)   # the order splits.py rebuilds
    rest = np.array(order)
    rng = np.random.default_rng(0)
    rand = {k: [] for k in names}
    for _ in range(N_RANDOM):
        idx = rng.choice(rest, size=n, replace=False)
        for k in names:
            rand[k].append(float(table[k][idx].mean()))
    band = {k: [float(np.percentile(rand[k], BAND[0])), float(np.percentile(rand[k], BAND[1]))]
            for k in names}

    examined, accepted = [], []
    for b in range(len(order) // n):
        idx = np.array(order[b * n:(b + 1) * n])
        mean = {k: float(table[k][idx].mean()) for k in names}
        out_of_band = [k for k in names if not band[k][0] <= mean[k] <= band[k][1]]
        examined.append({"block": b, "mean": mean, "out_of_band": out_of_band,
                         "accepted": not out_of_band})
        if not out_of_band:
            accepted.append(b)
        if len(accepted) == N_DRAWS:
            break
    if len(accepted) < N_DRAWS:
        raise SystemExit("  ! fewer accepted blocks than draws; the rule cannot be met")

    draws = {str(r): order[b * n:(b + 1) * n] for r, b in enumerate(accepted)}
    pool_mean = {k: float(table[k].mean()) for k in names}
    doc = {"model": KEY, "_produced_by": "scripts/representative_draws.py",
           "_warning": "PROTOCOL INPUT. Regenerated only by this script; never edited.",
           "rule": "consecutive blocks of n_calib from torch.randperm(seed) of the pool minus "
                   "the frozen planning slice; a block is accepted when every content "
                   f"statistic lies within the {BAND[0]:g}th to {BAND[1]:g}th percentile of "
                   "1,000 random draws of n_calib from the same images (numpy seed 0); "
                   "draws 0, 1, 2 are the first three accepted blocks",
           "band_percentiles": list(BAND),
           "n_pool": n_pool, "n_calib": n, "seed": SEED,
           "planning_sha256": digest, "planning": planning,
           "accepted_blocks": accepted, "draws": draws,
           "band": band, "pool_mean": pool_mean, "examined": examined,
           "eval_ids_disjoint": True}
    out = inputs_dir(KEY) / f"calibration_draws_{KEY}.json"
    write_json(out, doc)
    lines = [f"  pool {n_pool}; planning {len(planning)} (digest {digest}); draws of {n}",
             f"  {'':<14}" + "".join(f"{k:>20}" for k in names),
             f"  {f'band {BAND[0]:g}-{BAND[1]:g} %':<14}" + "".join(f"{band[k][0]:>9.3f}-{band[k][1]:<10.3f}" for k in names),
             f"  {'pool mean':<14}" + "".join(f"{pool_mean[k]:>20.3f}" for k in names)]
    for e in examined:
        tag = f"block {e['block']}" + (" ACCEPT" if e["accepted"] else "")
        lines.append(f"  {tag:<14}" + "".join(
            f"{e['mean'][k]:>19.3f}{'*' if k in e['out_of_band'] else ' '}" for k in names))
    lines.append(f"  accepted blocks {accepted} -> draws 0, 1, 2 (* = outside the band)")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
