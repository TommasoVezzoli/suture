"""
===============================================================================
File:               repair_thesis_plans.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The cuts of the thesis, repaired by `suture.repair` in place
                    of the thesis repair. The calibration images, the filters
                    removed and the scoring are those of the thesis, so a score
                    here can be read beside the one of the same plan in
                    `thesis/results_final/RESULTS.md`.

                    The detectors need a GPU, COCO and the environment of
                    `docs/REPRODUCIBILITY.md`. RF-DETR-Large needs `--low-memory`
                    on a GPU of 40 GB.

                      python benchmarks/repair_thesis_plans.py resnet20 --out FILE
===============================================================================
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import suture  # noqa: E402
from suture.adapters import registry  # noqa: E402
from suture.algo.pruning import apply_plan_surgery  # noqa: E402
from suture.engine.selection import apply_panel, load_panel, panel_for_seed  # noqa: E402

#: The plan in the first table of the README, and the ranking of the filters.
PLANS = {
    "resnet20": ("plan_tau5.json", "rung2_resnet20/filter_scores_resnet20.json"),
    "yolo_nas_pose_n": ("plan_tau7.5.json", "rung3_yolo_nas_pose/filter_scores_yolo.json"),
    "rfdetr_large": ("plan_tau5.json", "rung4_rfdetr_large/filter_scores_rfdetr_large.json"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="suture.repair on the cuts of the thesis.")
    parser.add_argument("network", choices=PLANS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--low-memory", action="store_true")
    args = parser.parse_args()
    warnings.simplefilter("ignore")

    spec = registry.get(args.network)
    seed = spec.seeds[0]
    model = spec.build(seed=seed, device=args.device).eval()
    images = spec.calibrate(n_batches=spec.default_calib_batches,
                            batch_size=spec.default_calib_batch, seed=0, device=args.device)
    plan_file, ranking = PLANS[args.network]
    folder = ROOT / "thesis" / "results_final" / args.network / "plans"
    plan = json.loads((folder / plan_file).read_text())["plan"]
    panel = load_panel(str(ROOT / "thesis" / "pipeline" / ranking))
    plan = apply_panel(plan, panel_for_seed(panel, seed), "obc_greedy")
    pruned = copy.deepcopy(model)
    apply_plan_surgery(pruned, plan, device=args.device)

    def score(network):
        return spec.evaluate(network, device=args.device, split="evaluation")["metric"]

    start = time.time()
    result = suture.repair(model, pruned, images, low_memory=args.low_memory)
    if args.device == "cuda":
        torch.cuda.synchronize()
    seconds = round(time.time() - start, 1)
    sizes = [sum(p.numel() for p in m.parameters()) for m in (model, result.model)]
    row = {"network": args.network, "plan": plan_file, "metric": spec.metric_name,
           "images": sum(len(x) for x in images), "params_removed": 1 - sizes[1] / sizes[0],
           "cut": score(pruned), "repaired": score(result.model), "seconds": seconds,
           "low_memory": args.low_memory, "skipped": result.skipped, "device": args.device,
           "torch": torch.__version__, "suture": suture.__version__}
    args.out.write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
