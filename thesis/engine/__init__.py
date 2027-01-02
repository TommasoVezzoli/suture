"""
===============================================================================
File:               __init__.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The measured pipeline of the thesis, on top of `suture`: the
                    networks by name (`registry`), the filter scores (`selection`,
                    `importance`), the single-layer sweep (`sensitivity`), the
                    thesis's own repair and its variants (`compensation`,
                    `decomposition`), and the measurements: counts (`flops`,
                    `accounting`, `module_costs`, `layer_profile`), running time
                    (`latency`, `timing`, `phase_timer`), one evaluation per
                    process (`isolated_runner`) and strict JSON (`jsonio`).

                    `suture` never imports it. It imports no torch by itself,
                    because the ONNX Runtime process must not load torch.
===============================================================================
"""
