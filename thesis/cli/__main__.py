"""
===============================================================================
File:               __main__.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Makes `python -m thesis.cli` work: without this file, `-m`
                    on a package fails with "cannot be directly executed".

                    The `__name__` guard is needed. A checker that walks the
                    package and imports every module imports this one by name,
                    and without the guard that import would run `main()`,
                    find no arguments and exit the interpreter. Under
                    `python -m thesis.cli` the guard passes and the CLI runs;
                    imported as `thesis.cli.__main__` the module is inert
                    (`tests/thesis/test_cli_workflow.py` checks
                    this).
===============================================================================
"""
from thesis.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
