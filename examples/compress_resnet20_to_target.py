#!/usr/bin/env python3
"""Find the most compressed ResNet-20 that loses at most a given accuracy.

    python examples/compress_resnet20_to_target.py [--max-loss 0.05]

It needs CIFAR-10 in `data/` (`docs/REPRODUCIBILITY.md`, section 4). The cuts are chosen on 10,000
training images kept apart for that purpose, and the result is scored on the test set. It takes a few
minutes on a GPU (`--device cuda`) and about half an hour on a laptop CPU.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import suture  # noqa: E402
from suture.adapters import registry  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-loss", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    spec = registry.get("resnet20")
    dense = spec.build(seed=0, device=args.device)
    images = spec.calibrate(n_batches=16, batch_size=32, seed=0, device=args.device)

    def score(network, split="planning"):
        return spec.evaluate(network, device=args.device, split=split)["metric"]

    result = suture.compress_to_target(dense, images, score, max_loss=args.max_loss,
                                       verbose=True)
    print(f"\nremoved {100 * result.params_removed:.3f} % of the parameters")
    print(f"test accuracy {score(dense, 'evaluation'):.4f} -> "
          f"{score(result.model, 'evaluation'):.4f}")
    print("filters kept:", {cut["conv_name"]: len(cut["keep"]) for cut in result.plan})


if __name__ == "__main__":
    main()
