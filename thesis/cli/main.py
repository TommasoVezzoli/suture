"""
===============================================================================
File:               main.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        `python -m thesis.cli <command>`: what a model is, what has
                    been run for it, and what it costs.

                    The command line does not run the pipeline. The runbook,
                    `docs/PIPELINE.md`, names `scripts/sensitivity.py`,
                    `scripts/build_plan.py` and `scripts/ladder.py` directly.
                    Wrapping them in subcommands would give a second way to
                    run everything, and a thin wrapper tends to default exactly
                    the flags that matter (`--metric`, `--scores`, `--out-dir`).

                    So every command only reads, and none can put a wrong
                    number into `results_final/` because none of them writes.
                    `models`, `config` and `status` report what is registered
                    and committed. `cost` does compute: it builds one model
                    and reports its parameters, buffers and MACs, gated
                    against torch's own counter by `thesis.engine.accounting.verify`.

                    Usage:
                      python -m thesis.cli models
                      python -m thesis.cli config --model yolo_nas_pose_n
                      python -m thesis.cli status --model rfdetr_large
                      python -m thesis.cli cost   --model resnet20
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _say(msg: str = "") -> None:
    """Print to stderr, flushed. `super_gradients` reconfigures logging on import
    and swallows stdout, so a tee'd stdout log of a detector run would be blank."""
    print(msg, file=sys.stderr, flush=True)


def _cmd_models(_args) -> int:
    from thesis.results_layout import ORDER, spec

    for m in ORDER:
        sp = spec(m)
        _say(f"  {m:18s} {sp['display']:18s} {sp['measure']}")
    return 0


def _cmd_config(args) -> int:
    from thesis.workflow import load_config

    c = load_config(args.model)
    _say(f"  {c}")
    _say(f"  read from: {c.source.get('cell')}")
    for k in ("selection", "l2", "keep_points", "calib_seed", "calib_batches",
              "calib_batch", "split", "scores_sha256"):
        v = getattr(c, k)
        _say(f"      {k:14s} {v if v is not None else '-- not in this cell --'}")
    if args.json:
        print(json.dumps(c.__dict__, indent=2, default=str))
    return 0


def _cmd_status(args) -> int:
    from thesis.workflow import STAGES, load_config, stages

    c = load_config(args.model)
    st = stages(args.model)
    _say(f"  {c.display} [{c.model}]")
    for name in STAGES:
        v = st[name]
        mark = "y" if v["present"] else "-"
        extra = f" ({v['n']})" if "n" in v else ""
        where = v.get("path") or ""
        _say(f"      [{mark}] {name:12s}{extra:6s} {where}")
    if st["allocated"]["cells"]:
        _say(f"      cells: {', '.join(st['allocated']['cells'])}")
    if args.json:
        print(json.dumps(st, indent=2))
    return 0


def _cmd_cost(args) -> int:
    """Print the authoritative size report for one model.

    It builds exactly one model, so the operation counter's one-model-per-process
    rule holds by construction. Nothing is written.
    """
    from thesis.engine import registry as R
    from thesis.engine.accounting import verify
    from thesis.results_layout import wiring_path

    sp = R.get(args.model)
    model = sp.build(device=args.device)
    model.eval()
    wp = wiring_path(args.model)
    wiring = json.loads(wp.read_text()) if wp.is_file() else None
    rep = verify(model, sp.input_size, device=args.device, wiring=wiring)
    t = rep["totals"]
    _say(f"  {args.model}")
    _say(f"      parameters {t['parameters']:>12,}")
    _say(f"      buffers    {t['buffers']:>12,}   (not parameters; surgery resizes them)")
    _say(f"      MACs       {t['macs']:>12,}   ({t['macs_source']})")
    if "coverage" in rep:
        cov = rep["coverage"]
        _say(f"      modified by surgery {cov['modified_share_pct']:.2f} %, "
             f"never modified {cov['never_modified_share_pct']:.2f} %")
    if args.json:
        rep.pop("macs_by_module", None)
        print(json.dumps(rep, indent=2))
    return 0


def main(argv=None) -> int:
    """Parse `argv` (the process arguments when None), run the command, return its exit code."""
    from thesis.results_layout import ORDER

    p = argparse.ArgumentParser(prog="thesis", description=__doc__.split("Usage")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="the registered networks")

    for name, helptext in (("config", "the frozen protocol constants, as committed"),
                           ("status", "which stages exist on disk"),
                           ("cost", "parameters, buffers and MACs, gated")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--model", required=True, choices=ORDER)
        sp.add_argument("--json", action="store_true", help="the record on stdout")
        if name == "cost":
            sp.add_argument("--device", default="cpu")

    args = p.parse_args(argv)
    return {"models": _cmd_models, "config": _cmd_config,
            "status": _cmd_status, "cost": _cmd_cost}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
