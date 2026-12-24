"""
===============================================================================
File:               __init__.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Package marker for the thesis command line, invoked as
                    `python -m thesis.cli <command>`.

                    Every command is read-only and is defined in `main.py`:
                      models    the networks the registry knows
                      config    one network's frozen protocol constants
                      status    which pipeline stages exist on disk for it
                      cost      its parameters, buffers and MACs
===============================================================================
"""
