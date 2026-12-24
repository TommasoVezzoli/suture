"""
===============================================================================
File:               train.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Trains the dense SimpleCNN: SGD with Nesterov momentum under
                    a cosine schedule, on random crops and flips, keeping the
                    epoch with the best test accuracy. The committed results
                    were measured on one such run (80 epochs, seed 0, 0.8588),
                    whose log is `results/train_history.json`; a new run gives a
                    slightly different network, so `--out` has no default.

                    Usage, from the repository root:
                      python networks/simplecnn/train.py --out my_simplecnn.pt
===============================================================================
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from networks.cifar import DATA_DIR, NORM            # noqa: E402
from networks.simplecnn.model import SimpleCNN       # noqa: E402


def cifar_batches(train: bool, batch_size: int, workers: int):
    """CIFAR-10 batches: augmented and shuffled for training, plain for testing."""
    from torchvision import datasets, transforms as T

    steps = [T.ToTensor(), T.Normalize(*NORM["simplecnn"])]
    if train:
        steps = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), *steps]
    images = datasets.CIFAR10(str(DATA_DIR), train=train, download=True,
                              transform=T.Compose(steps))
    return torch.utils.data.DataLoader(images, batch_size, shuffle=train,
                                       num_workers=workers)


@torch.inference_mode()
def top1(model, batches, device) -> float:
    """Share of images whose highest logit is the right class."""
    model.eval()
    hits = [(model(x.to(device)).argmax(1).cpu() == y) for x, y in batches]
    return torch.cat(hits).float().mean().item()


def main() -> None:
    cli = argparse.ArgumentParser(description="Train the dense SimpleCNN on CIFAR-10.")
    cli.add_argument("--out", type=Path, required=True, help="where to write the state dict")
    cli.add_argument("--epochs", type=int, default=80)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    opts = cli.parse_args()

    torch.manual_seed(opts.seed)
    train_set = cifar_batches(True, 128, opts.workers)
    test_set = cifar_batches(False, 512, opts.workers)
    model = SimpleCNN().to(opts.device)
    sgd = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, nesterov=True,
                          weight_decay=5e-4)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(sgd, opts.epochs)

    best = 0.0
    for epoch in range(opts.epochs):
        model.train()
        for x, y in train_set:
            sgd.zero_grad()
            cross_entropy(model(x.to(opts.device)), y.to(opts.device)).backward()
            sgd.step()
        cosine.step()
        score = top1(model, test_set, opts.device)
        if score > best:
            best = score
            torch.save(model.state_dict(), opts.out)
        print(f"epoch {epoch + 1}/{opts.epochs}: top-1 {score:.4f}, best {best:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
