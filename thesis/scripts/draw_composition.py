"""
===============================================================================
File:               draw_composition.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        What a detector's calibration images contain, read from the
                    annotations alone. Each calibration draw is a block of the pool's own
                    order, so its content can differ from a random sample's; this sets it
                    against 1,000 random draws of the same size and gives its percentile.

                    Needs the `train2017` annotation files. Writes
                    outputs/draw_composition/<model>.json and .txt.

Usage (from thesis/):
    python scripts/draw_composition.py --model yolo_nas_pose_n
    python scripts/draw_composition.py --model rfdetr_large
===============================================================================
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.jsonio import write_json  # noqa: E402

N_RANDOM = 1000


def _per_image(ann) -> dict:
    kp = np.asarray(ann.ann_keypoints)                   # (persons, 17, 3)
    crowd = np.asarray(ann.ann_is_crowd).astype(bool)
    people = kp[~crowd] if kp.size else kp
    visible = int((people[..., 2] > 0).sum()) if people.size else 0
    with_kp = int(((people[..., 2] > 0).sum(axis=-1) > 0).sum()) if people.size else 0
    img_area = float(ann.image_height * ann.image_width)
    areas = np.asarray(ann.ann_areas)[~crowd] if len(crowd) else np.asarray([])
    return {"has_person": float(with_kp > 0), "persons": float(with_kp),
            "visible_keypoints": float(visible),
            "crowd_regions": float(crowd.sum()),
            "person_area_share": float(areas.sum() / img_area) if areas.size else 0.0,
            "megapixels": img_area / 1e6}


def _pose_pool() -> tuple[str, list[dict]]:
    """YOLO-NAS-Pose-N's pool in the adapter's own order, one record per image."""
    from networks.yolo_nas_pose_n.adapter import CALIB_SPLIT, INPUT_PX
    from networks.yolo_nas_pose_n.runner import build_pose_loader
    ds = build_pose_loader(CALIB_SPLIT, input_size=INPUT_PX, batch_size=1).dataset
    return CALIB_SPLIT, [_per_image(a) for a in ds.annotations]


def _detection_pool() -> tuple[str, list[dict]]:
    """RF-DETR-Large's pool in the adapter's own order (`coco_image_list`, sorted ids)."""
    from networks.rfdetr_large.adapter import CALIB_SPLIT, DEFAULT_COCO_DIR
    from networks.coco_boxes import coco_image_list
    coco, ids, _files, _ann = coco_image_list(
        coco_dir=DEFAULT_COCO_DIR, limit=None,
        ann_file=os.path.join(DEFAULT_COCO_DIR, f"annotations/instances_{CALIB_SPLIT}.json"),
        images_dir=os.path.join(DEFAULT_COCO_DIR, CALIB_SPLIT))
    out = []
    for i in ids:
        img = coco.loadImgs(i)[0]
        anns = coco.imgToAnns.get(i, [])
        kept = [a for a in anns if not a.get("iscrowd", 0)]
        img_area = float(img["height"] * img["width"])
        counts = {}
        for a in kept:
            counts[a["category_id"]] = counts.get(a["category_id"], 0) + 1
        out.append({"_category_counts": counts,
                    "has_object": float(bool(kept)), "objects": float(len(kept)),
                    "categories": float(len({a["category_id"] for a in kept})),
                    "has_person": float(any(a["category_id"] == 1 for a in kept)),
                    "crowd_regions": float(len(anns) - len(kept)),
                    "object_area_share": float(min(1.0, sum(a["area"] for a in kept) / img_area)),
                    "megapixels": img_area / 1e6})
    return CALIB_SPLIT, out


def main() -> int:
    from networks.splits import calibration_order, get, planning_indices

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("yolo_nas_pose_n", "rfdetr_large"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    KEY = args.model
    OUT = Path(args.out) if args.out else ROOT / "outputs" / "draw_composition" / f"{KEY}.json"
    CALIB_SPLIT, stats = (_pose_pool() if KEY == "yolo_nas_pose_n" else _detection_pool())
    n_pool, n = len(stats), int(get(KEY).n_calib)
    blocks = {"draw 0 (protocol)": calibration_order(KEY, n_pool, draw=0)[:n],
              "draw 1": calibration_order(KEY, n_pool, draw=1),
              "draw 2": calibration_order(KEY, n_pool, draw=2)}
    plan = planning_indices(KEY, n_pool)
    used = set(plan).union(*map(set, blocks.values()))
    rest = np.array([i for i in range(n_pool) if i not in used])

    cat_counts = [st.pop("_category_counts", None) for st in stats]
    names = list(stats[0])
    table = {k: np.array([s[k] for s in stats]) for k in names}

    def mean_of(idx) -> dict:
        idx = np.asarray(idx)
        return {k: float(table[k][idx].mean()) for k in names}

    rng = np.random.default_rng(0)
    random_means = [mean_of(rng.choice(rest, size=n, replace=False)) for _ in range(N_RANDOM)]
    dist = {k: np.array([m[k] for m in random_means]) for k in names}

    out = {"model": KEY, "pool": CALIB_SPLIT, "pool_images": n_pool, "draw_size": n,
           "random_draws": N_RANDOM, "random_from": "pool images in no draw and not planning",
           "random_seed": 0,
           "quantity": "per-image means over each draw; percentile = share of the random "
                       "draws whose mean is below the block's",
           "pool_mean": mean_of(np.arange(n_pool)),
           "random_draw_mean_range": {k: [float(dist[k].min()), float(np.median(dist[k])),
                                          float(dist[k].max())] for k in names},
           "blocks": {}}
    for label, idx in blocks.items():
        m = mean_of(idx)
        out["blocks"][label] = {
            "pool_positions": [int(min(idx)), int(max(idx))],
            "mean": m,
            "percentile_among_random": {k: float((dist[k] < m[k]).mean() * 100) for k in names}}
    if cat_counts[0] is not None:
        # Detection only: how far a draw's mix of the 80 categories is from the pool's
        # (total-variation distance), against the same 1,000 random draws.
        cats = sorted({c for cc in cat_counts for c in cc})
        M = np.zeros((n_pool, len(cats)))
        col = {c: j for j, c in enumerate(cats)}
        for r, cc in enumerate(cat_counts):
            for c, v in cc.items():
                M[r, col[c]] = v
        pool_mix = M.sum(0) / M.sum()

        def tv(idx):
            m = M[np.asarray(idx)].sum(0)
            return float(0.5 * np.abs(m / m.sum() - pool_mix).sum())

        rng2 = np.random.default_rng(0)
        rand_tv = np.array([tv(rng2.choice(rest, size=n, replace=False)) for _ in range(N_RANDOM)])
        out["category_mix_tv_distance"] = {
            "random_min_median_max": [float(rand_tv.min()), float(np.median(rand_tv)),
                                      float(rand_tv.max())],
            "blocks": {label: {"distance": tv(idx),
                               "percentile_among_random": float((rand_tv < tv(idx)).mean() * 100)}
                       for label, idx in blocks.items()}}
    write_json(OUT, out)
    # `super_gradients` swallows stdout once imported, so the table also goes to a file.
    lines = [f"  pool {n_pool} images; {N_RANDOM} random draws of {n}",
             f"  {'':<20}" + "".join(f"{k:>20}" for k in names)]
    for label, b in out["blocks"].items():
        lines.append(f"  {label:<20}" + "".join(
            f"{b['mean'][k]:>12.3f} ({b['percentile_among_random'][k]:>4.0f}%)" for k in names))
    lines.append(f"  {'random median':<20}" + "".join(
        f"{out['random_draw_mean_range'][k][1]:>20.3f}" for k in names))
    if "category_mix_tv_distance" in out:
        cm = out["category_mix_tv_distance"]
        lines.append("  category mix, distance to the pool's: " + ", ".join(
            f"{l} {b['distance']:.3f} ({b['percentile_among_random']:.0f}%)"
            for l, b in cm["blocks"].items())
            + f"; random median {cm['random_min_median_max'][1]:.3f}")
    OUT.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"  wrote {OUT} and its .txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
