"""
===============================================================================
File:               compare_grail.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        `suture.repair` against GRAIL (Tang et al., arXiv
                    2602.23795) on the cuts, images and scores of
                    `repair_imagenetv2.py`.

                    GRAIL's statistics, solver and BatchNorm step are its own
                    code, imported from a copy of its repository and not
                    changed. It is told the channels that each layer kept,
                    which are read from the weights. Its solver has no grouped
                    layers, so those stay as they were cut.

                    GRAIL is scored in three ways: the solver alone; followed by
                    its own BatchNorm step, over the calibration images until
                    100 batches have passed, since it averages over the last
                    batches only; and followed by the plain average over the
                    calibration images.

                      git clone https://github.com/TWWinde/GRAIL_Compensation
                      python benchmarks/compare_grail.py IMAGES \
                          --grail GRAIL_Compensation/grail-vision --out FILE
===============================================================================
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import warnings
from itertools import cycle, islice
from pathlib import Path
from unittest.mock import MagicMock

import torch
import torch.nn as nn
import torch_pruning as tp

import suture
from repair_imagenetv2 import DRAWS, NETWORKS, build, cut, load_images, reestimate_batchnorm
from suture.engine.dense_target import find_kept

#: What GRAIL's modules import for its other methods (clustering, CLIP).
_NOT_NEEDED = ("hkmeans", "open_clip", "sklearn", "sklearn.cluster", "sklearn.decomposition",
               "sklearn.linear_model", "sklearn.linear_model._cd_fast", "matplotlib",
               "matplotlib.pyplot", "seaborn", "pandas")


def load_grail(folder: Path):
    """GRAIL's statistics, solver and BatchNorm step."""
    sys.path.insert(0, str(folder))
    for name in _NOT_NEEDED:
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = MagicMock()
    from compensation.prune_compensation import ResNet18_PruneCompensation
    from compression.mag_prune import ResNet18_MagnitudePruning
    from utils.tune_utils import repair_bn
    return ResNet18_MagnitudePruning, ResNet18_PruneCompensation, repair_bn


def kept_inputs(small: torch.Tensor, large: torch.Tensor, candidates) -> torch.Tensor:
    """The input channels of ``large`` that ``small``, with the same outputs, still has.

    They are the filters some layer before it kept, so the lists of ``candidates`` are
    tried first; a channel whose weights are all zero cannot be told from another.
    """
    small, large = small.transpose(0, 1).flatten(1), large.transpose(0, 1).flatten(1)
    if len(small) == len(large):
        return torch.arange(len(large))
    for rows, width in candidates:
        if len(rows) == len(small) and width == len(large) and torch.equal(small, large[rows]):
            return torch.tensor(rows)
    probe = torch.randn(large.shape[1], generator=torch.Generator().manual_seed(0)).to(large)
    found = ((small @ probe)[:, None] - (large @ probe)[None]).abs().argmin(1)
    assert torch.equal(small, large[found]) and len(found.unique()) == len(found)
    return found.cpu()


def run_grail(grail, model, pruned, images):
    """``pruned`` after GRAIL's solver, with its default ridge."""
    statistics, solver, _ = grail
    collector = statistics(copy.deepcopy(model))
    collector.run_calibration(images, "cuda", num_batches=len(images))
    kept, before = find_kept(model, pruned), dict(model.named_modules())
    candidates = [(rows, len(before[name].weight)) for name, rows in kept.items()]
    entries = []
    for name, layer in pruned.named_modules():
        if not isinstance(layer, (nn.Conv2d, nn.Linear)) or getattr(layer, "groups", 1) > 1:
            continue
        full = before[name]
        rows = torch.tensor(kept.get(name, range(len(full.weight))))
        entries.append({"layer_name": name, "weight_full": full.weight, "bias_full": full.bias,
                        "original_shape": full.weight.shape, "out_keep": rows,
                        "in_keep": kept_inputs(layer.weight.detach(),
                                               full.weight.detach()[rows.cuda()], candidates)})
    fitted = solver(copy.deepcopy(pruned))
    fitted.load_compression_state(entries)
    fitted.load_gram_stats(collector.get_gram_stats())
    return fitted.apply().eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="suture.repair against GRAIL.")
    parser.add_argument("images", type=Path)
    parser.add_argument("--grail", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--networks", nargs="+", default=list(NETWORKS))
    parser.add_argument("--counts", nargs="+", type=int, default=[256, 1024])
    parser.add_argument("--ratio", type=float, help="instead of the ratio of each network")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    grail = load_grail(args.grail)
    aside, (test, labels) = load_images(args.images)
    rows = []
    for name in args.networks:
        torch.manual_seed(0)
        model, prepare = build(name)
        ratio = args.ratio or NETWORKS[name]
        pruned = cut(model, ratio)

        @torch.inference_mode()
        def score(network):
            right = sum(int((network(prepare(x)).argmax(1) == y.cuda()).sum())
                        for x, y in zip(test.split(200), labels.split(200)))
            return right / len(labels)

        sizes = [sum(p.numel() for p in m.parameters()) for m in (model, pruned)]
        row = {"network": name, "ratio": ratio, "params_removed": 1 - sizes[1] / sizes[0],
               "original": score(model), "cut": score(pruned), "runs": []}
        for n in args.counts:
            for draw in range(DRAWS):
                order = torch.randperm(len(aside), generator=torch.Generator().manual_seed(draw))
                images = [prepare(x) for x in aside[order[:n]].split(64)]
                run = {"images": n, "draw": draw}
                start = time.time()
                theirs = run_grail(grail, model, pruned, images)
                torch.cuda.synchronize()
                run["grail_seconds"] = round(time.time() - start, 1)
                run["grail"] = score(theirs)
                averaged = reestimate_batchnorm(theirs, images)
                run["grail_average"] = averaged and score(averaged)
                run["grail_batchnorm"] = None
                if averaged:
                    grail[2](theirs, [(x, None) for x in islice(cycle(images), 100)])
                    run["grail_batchnorm"] = score(theirs.eval())
                start = time.time()
                ours = suture.repair(model, pruned, images).model
                torch.cuda.synchronize()
                run["suture_seconds"] = round(time.time() - start, 1)
                run["suture"] = score(ours)
                row["runs"].append(run)
                print(name, f"{row['original']:.4f} {row['cut']:.4f}", run, flush=True)
        rows.append(row)
        args.out.write_text(json.dumps(
            {"torch": torch.__version__, "torch_pruning": tp.__version__,
             "gpu": torch.cuda.get_device_name(), "suture": suture.__version__,
             "scored_images": len(labels), "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
