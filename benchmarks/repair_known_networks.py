"""
===============================================================================
File:               repair_known_networks.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The networks of `tests/networks/test_known_networks.py` with
                    their published weights, cut and repaired in two ways:

                      torch_pruning  cut by Torch-Pruning, then `suture.repair`
                      compress       cut and repaired by `suture.compress`

                    Every network gets the same fractions and the same 1,024
                    calibration images. Nothing is chosen per network, and a
                    step that fails is recorded with its error. Images, scores
                    and the BatchNorm baseline are those of
                    `repair_imagenetv2.py`.

                    `compress` runs with its default options. When it finds no
                    layer to cut, the options that its warning names are tried:
                    `linear=True`, then also `streams=True`.

                      python benchmarks/repair_known_networks.py IMAGES --out FILE
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import timm
import torch
import torch_pruning as tp
import torchvision

import suture
from repair_imagenetv2 import build, cut, load_images, reestimate_batchnorm

NETWORKS = (
    "alexnet", "vgg11_bn", "resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_small",
    "efficientnet_b0", "shufflenet_v2_x1_0", "squeezenet1_1", "mnasnet1_0", "regnet_y_400mf",
    "googlenet", "convnext_tiny",
    "timm/resnet18", "timm/mobilenetv3_small_100", "timm/mobilenetv4_conv_small",
    "timm/efficientnet_b0", "timm/efficientnet_lite0", "timm/ghostnet_100", "timm/mixnet_s",
    "timm/regnety_004", "timm/convnext_atto", "timm/repvgg_a0", "timm/vit_tiny_patch16_224")
#: Fractions of the filters of each layer that are removed, the same for every network.
RATIOS = {"torch_pruning": (0.1, 0.2), "compress": (0.2, 0.4)}
OPTIONS = ({}, {"linear": True}, {"linear": True, "streams": True})
IMAGES = 1024


def by_torch_pruning(model, images, ratio):
    """``(cut network, repaired network, details)``."""
    pruned = cut(model, ratio)
    start = time.time()
    result = suture.repair(model, pruned, images)
    return pruned, result.model, {"seconds": round(time.time() - start, 1),
                                  "repaired_layers": len(result.repairs),
                                  "skipped": result.skipped}


def by_compress(model, images, ratio):
    for options in OPTIONS:
        start = time.time()
        result = suture.compress(model, images, ratio=ratio, **options)
        seconds = round(time.time() - start, 1)
        if result.plan:
            break
    else:
        return None, None, {"cut_layers": 0}
    pruned = suture.compress(model, images, ratio=ratio, repair="none", **options).model
    return pruned, result.model, {"seconds": seconds, "options": options,
                                  "cut_layers": len(result.plan),
                                  "repaired_layers": len(result.repairs),
                                  "skipped": result.skipped}


TESTS = {"torch_pruning": by_torch_pruning, "compress": by_compress}


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair 24 networks with published weights.")
    parser.add_argument("images", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--networks", nargs="+", default=list(NETWORKS))
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    aside, (test, labels) = load_images(args.images)
    order = torch.randperm(len(aside), generator=torch.Generator().manual_seed(0))[:IMAGES]
    rows = []
    for name in args.networks:
        torch.manual_seed(0)
        model, prepare = build(name)
        images = [prepare(x) for x in aside[order].split(64)]

        @torch.inference_mode()
        def score(network):
            right = sum(int((network(prepare(x)).argmax(1) == y.cuda()).sum())
                        for x, y in zip(test.split(200), labels.split(200)))
            return right / len(labels)

        size = sum(p.numel() for p in model.parameters())
        row = {"network": name, "parameters": size, "original": score(model), "runs": []}
        rows.append(row)
        for test_name, ratio in ((t, r) for t, ratios in RATIOS.items() for r in ratios):
            run = {"test": test_name, "ratio": ratio}
            torch.cuda.reset_peak_memory_stats()
            try:
                pruned, repaired, details = TESTS[test_name](model, images, ratio)
                run |= details
                if pruned is not None:
                    baseline = reestimate_batchnorm(pruned, images)
                    left = sum(p.numel() for p in pruned.parameters())
                    run |= {"params_removed": 1 - left / size, "cut": score(pruned),
                            "batchnorm": baseline and score(baseline),
                            "repaired": score(repaired)}
            except Exception as error:  # noqa: BLE001  (a failure is a result here)
                run["error"] = f"{type(error).__name__}: {error}"[:400]
            run["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            pruned = repaired = baseline = None
            torch.cuda.empty_cache()
            row["runs"].append(run)
            print(name, f"{row['original']:.4f}", run, flush=True)
        args.out.write_text(json.dumps(
            {"torch": torch.__version__, "torchvision": torchvision.__version__,
             "timm": timm.__version__, "torch_pruning": tp.__version__,
             "gpu": torch.cuda.get_device_name(), "suture": suture.__version__,
             "scored_images": len(labels), "calibration_images": IMAGES,
             "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
