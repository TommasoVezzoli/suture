"""
===============================================================================
File:               __init__.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The registry: it maps a name to a `ModelSpec` and runs one
                    evaluation per fresh process. The networks themselves are
                    in `networks/`, and `registry.get` imports one only when it
                    is asked for, so using a CIFAR classifier never imports
                    `super_gradients`.
===============================================================================
"""

from suture.adapters.registry import (  # noqa: F401
    ModelSpec,
    available,
    get,
    register,
    run_cell_in_fresh_process,
)

__all__ = [
    "ModelSpec", "available", "get", "register", "run_cell_in_fresh_process",
]
