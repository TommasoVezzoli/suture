"""Puts the repository root on `sys.path`, so `suture`, `networks` and `thesis`
import in the tests without an install, and skips the tests whose files are absent.

`@pytest.mark.needs("resnet20")` names the checkpoints or datasets a test reads;
`docs/REPRODUCIBILITY.md` says where to get them.
"""
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent
_FILES = {
    "simplecnn": _ROOT / "networks/simplecnn/checkpoints/simple_cnn_cifar10.pt",
    "resnet20": _ROOT / "networks/resnet20/checkpoints/resnet20_cifar10_seed0.pt",
    "cifar10": _ROOT / "data/cifar-10-batches-py",
}


def pytest_configure(config):
    config.addinivalue_line("markers", "needs(*names): files the test reads")


def pytest_collection_modifyitems(items):
    for item in items:
        for mark in item.iter_markers("needs"):
            missing = [name for name in mark.args if not _FILES[name].exists()]
            if missing:
                item.add_marker(pytest.mark.skip(reason=f"not here: {', '.join(missing)}"))
