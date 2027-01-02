"""
===============================================================================
File:               repair_imagenetv2.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Networks cut by Torch-Pruning and repaired by `suture`, scored
                    on ImageNetV2 (10,000 images, ten per ImageNet class). Two
                    images of each class are set aside to draw the calibration
                    images from; the other 8,000 give every score. The baseline
                    re-estimates the BatchNorm statistics on the same images.

                    Needs a GPU, torchvision, timm and torch-pruning, and the
                    unpacked "matched-frequency" images from
                    https://huggingface.co/datasets/vaishaal/ImageNetV2

                      python benchmarks/repair_imagenetv2.py IMAGES --out FILE
===============================================================================
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch_pruning as tp
import torchvision
import torchvision.transforms.functional as F
from PIL import Image

import suture

#: Network, and the fraction of each layer's filters that Torch-Pruning removes.
NETWORKS = {
    "resnet18": 0.15, "resnet50": 0.15, "mobilenet_v2": 0.10, "mobilenet_v3_small": 0.10,
    "efficientnet_b0": 0.10, "regnet_y_400mf": 0.10,
    "timm/mobilenetv4_conv_small.e2400_r224_in1k": 0.10,
    "timm/deit_small_patch16_224": 0.30,        # its feed-forward blocks only
}
DRAWS = 3


def _pixels(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.array(F.center_crop(F.resize(image, 256, antialias=True), 224))


def load_images(root: Path):
    """``(images, labels)`` for calibration and for scoring; the folders are the classes."""
    files = sorted(root.glob("*/*.jpeg"), key=lambda p: (int(p.parent.name), p.name))
    with Pool(8) as pool:
        x = torch.from_numpy(np.stack(pool.map(_pixels, files, chunksize=50))).permute(0, 3, 1, 2)
    x = x.contiguous()
    y = torch.tensor([int(p.parent.name) for p in files])
    aside = torch.arange(len(y)) % 10 < 2
    return x[aside], (x[~aside], y[~aside])


def build(name: str):
    """The network with its published weights, and its input normalisation."""
    if name.startswith("timm/"):
        model = timm.create_model(name[5:], pretrained=True)
        config = timm.data.resolve_model_data_config(model)
        mean, std = config["mean"], config["std"]
    else:
        model = torchvision.models.get_model(name, weights="IMAGENET1K_V1")
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    mean, std = (torch.tensor(v)[:, None, None].cuda() for v in (mean, std))
    return model.cuda().eval(), lambda x: (x.cuda().float() / 255 - mean) / std


def cut(model: nn.Module, ratio: float) -> nn.Module:
    """A copy without the filters of smallest L2 norm, the same fraction in every layer."""
    pruned = copy.deepcopy(model)
    left_alone = [[m for m in pruned.modules() if isinstance(m, (nn.Conv2d, nn.Linear))][-1]]
    heads = {m.qkv: m.num_heads for m in pruned.modules() if hasattr(m, "qkv")}
    if heads:
        left_alone.append(pruned.patch_embed.proj)
    tp.pruner.BasePruner(
        pruned, torch.randn(1, 3, 224, 224).cuda(), num_heads=heads, pruning_ratio=ratio,
        importance=tp.importance.GroupMagnitudeImportance(p=2),
        prune_head_dims=False, ignored_layers=left_alone).step()
    return pruned


@torch.no_grad()
def reestimate_batchnorm(model: nn.Module, images) -> nn.Module | None:
    model = copy.deepcopy(model)
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not norms:
        return None
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None
        norm.train()
    for x in images:
        model(x)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[5])
    parser.add_argument("images", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--networks", nargs="+", default=list(NETWORKS))
    parser.add_argument("--counts", nargs="+", type=int, default=[256, 1024])
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    aside, (test, labels) = load_images(args.images)
    rows = []
    for name in args.networks:
        torch.manual_seed(0)
        model, prepare = build(name)
        pruned = cut(model, NETWORKS[name])

        @torch.inference_mode()
        def score(network):
            right = sum(int((network(prepare(x)).argmax(1) == y.cuda()).sum())
                        for x, y in zip(test.split(200), labels.split(200)))
            return right / len(labels)

        sizes = [sum(p.numel() for p in m.parameters()) for m in (model, pruned)]
        row = {"network": name, "ratio": NETWORKS[name],
               "params_removed": 1 - sizes[1] / sizes[0],
               "original": score(model), "cut": score(pruned), "runs": []}
        for n in args.counts:
            for draw in range(DRAWS):
                order = torch.randperm(len(aside), generator=torch.Generator().manual_seed(draw))
                images = [prepare(x) for x in aside[order[:n]].split(64)]
                baseline = reestimate_batchnorm(pruned, images)
                start = time.time()
                repaired = suture.repair(model, pruned, images)
                torch.cuda.synchronize()
                run = {"images": n, "draw": draw, "seconds": round(time.time() - start, 1),
                       "batchnorm": baseline and score(baseline), "repaired": score(repaired.model),
                       "skipped": repaired.skipped}
                row["runs"].append(run)
                print(name, f"{row['original']:.4f} {row['cut']:.4f}", run, flush=True)
        rows.append(row)
        args.out.write_text(json.dumps(
            {"torch": torch.__version__, "torch_pruning": tp.__version__,
             "gpu": torch.cuda.get_device_name(), "suture": suture.__version__,
             "scored_images": len(labels), "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
