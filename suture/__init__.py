"""
===============================================================================
File:               __init__.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Structured pruning with a closed-form, training-free repair.

                      api        `compress`, `compress_to_target`, `repair` and
                                 `find_prunable`, for any network
                      algo/      filter scores, the prunable layers, surgery,
                                 budget allocation, attention made cuttable
                      engine/    calibration statistics, the closed-form solve,
                                 the repair variants, sensitivity, latency
                      utils/     batches, parameter and operation counts, the
                                 fresh-process runner, normalisation guards
                      adapters/  the registry through which the drivers in
                                 `scripts/` reach a network
===============================================================================
"""
__version__ = "0.2.0"
__all__ = ["Compressed", "Repaired", "Searched", "compress", "compress_to_target",
           "find_prunable", "repair", "__version__"]


def __getattr__(name):
    """Load `suture.api` on first use, so `import suture` alone never loads torch."""
    if name != "__version__" and name in __all__:
        from suture import api
        return getattr(api, name)
    raise AttributeError(f"module 'suture' has no attribute {name!r}")
