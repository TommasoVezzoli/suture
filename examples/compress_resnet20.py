#!/usr/bin/env python3
"""Compress ResNet-20 on CIFAR-10 with one call, and compare it with no repair.

    python examples/compress_resnet20.py [--ratio 0.3]

It needs CIFAR-10 in `data/` (`docs/REPRODUCIBILITY.md`, section 4), and runs on a CPU in about a
minute. Every prunable layer loses the same fraction of its filters. The thesis chooses
the fraction layer by layer instead, so its results are not the ones printed here.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import suture  # noqa: E402
from suture.adapters import registry  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ratio", type=float, default=0.3)
    ratio = parser.parse_args().ratio

    spec = registry.get("resnet20")
    dense = spec.build(seed=0, device="cpu")
    images = spec.calibrate(n_batches=8, batch_size=32, seed=0, device="cpu")   # no labels

    print(f"original     accuracy {spec.evaluate(dense, device='cpu')['metric']:.4f}")
    for repair, label in (("none", "cut only"), ("full", "cut + repair")):
        result = suture.compress(dense, images, ratio=ratio, repair=repair)
        accuracy = spec.evaluate(result.model, device="cpu")["metric"]
        print(f"{label:<12} accuracy {accuracy:.4f}, "
              f"{100 * result.params_removed:.1f} % of the parameters removed")


if __name__ == "__main__":
    main()
