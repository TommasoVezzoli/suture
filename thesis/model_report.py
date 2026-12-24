"""
===============================================================================
File:               model_report.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        The size-and-coverage report for a network: parameters,
                    buffers, MACs, and the share of parameters surgery modifies.

                    A thin wrapper: the arithmetic is in
                    `suture/utils/accounting.py`.

                    The report states the form it measured. A
                    reparameterisable network has two forms that are not the
                    same model: fusing changes both the parameter and the
                    buffer count. The registry builds the fused form, which is
                    the one deployed and pruned.

                    One model per process: the ATen counter runs with autograd
                    on, so `--all` fans out into fresh interpreters rather than
                    building four networks in one.

                    Usage:
                      python scripts/model_report.py --model yolo_nas_pose_n
                      python scripts/model_report.py --all --markdown
===============================================================================
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# `results_layout` is the only thing that knows where a model's live wiring is;
# SimpleCNN's lives apart from the other three, so a hard-coded path gets it
# wrong.
from thesis.results_layout import ORDER, wiring_path   # noqa: E402


def _say(msg: str) -> None:
    """Human-readable output, on stderr and flushed.

    `super_gradients` reconfigures logging on import and swallows stdout, so a
    tee'd log of stdout would come back empty while the JSON is complete.
    """
    print(msg, file=sys.stderr, flush=True)


def _one(key: str, device: str) -> dict:
    """Build one registry model in this process and return its verified report."""
    from suture.adapters import registry as R
    from suture.utils.accounting import verify

    spec = R.get(key)
    model = spec.build(device=device)
    model.eval()
    wp = wiring_path(key)
    wiring = json.loads(wp.read_text()) if wp.is_file() else None
    rep = verify(model, spec.input_size, device=device, wiring=wiring)
    rep["model"] = key
    rep["wiring"] = wp.relative_to(ROOT).as_posix() if wiring else None
    # The form is part of the measurement, so it goes into the record.
    rep["form"] = "as the registry builds it (fused where the architecture "
    rep["form"] += "is reparameterisable)"
    rep.pop("macs_by_module", None)      # per-module MACs are a separate table
    del model
    return rep


def _in_fresh_process(key: str, device: str) -> dict:
    """One model, one interpreter, JSON back over a temporary file.

    Not an optimisation: the ATen counter runs with autograd enabled, and the
    rule is a fresh process per model. Exits with `SystemExit` carrying the
    child's stderr tail if the child fails or writes nothing.
    """
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / f"{key}.json"
        cmd = [sys.executable, "-m", "thesis.model_report",
               "--model", key, "--device", device, "--out", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not out.is_file():
            raise SystemExit(
                f"  ! {key} failed in its own process (exit {proc.returncode}).\n"
                + proc.stderr[-2000:])
        return json.loads(out.read_text())["networks"][key]


def _markdown(reports: list[dict]) -> str:
    """The reports as one Markdown table, with a note on what each column counts."""
    out = ["| network | parameters | buffers | MACs | modified by surgery | never modified |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in reports:
        t = r["totals"]
        cov = r.get("coverage")
        mod = f'{cov["modified_share_pct"]:.2f} %' if cov else "n/a"
        nev = f'{cov["never_modified_share_pct"]:.2f} %' if cov else "n/a"
        out.append(f'| {r["model"]} | {t["parameters"]:,} | {t["buffers"]:,} | '
                   f'{t["macs"]:,} | {mod} | {nev} |')
    out.append("")
    out.append("Parameters are counted by ownership and cover 100 % by construction. "
               "Buffers are the running statistics and fixed projections a parameter "
               "count excludes; they are in the checkpoint and surgery resizes them. "
               "MACs come from torch's own ATen-level counter with the mathematical "
               "attention backend forced, FLOPs halved.")
    return "\n".join(out)


def main() -> int:
    """Command-line entry point; see the module's Usage."""
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--model", choices=ORDER)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None,
                    help="write the JSON here; default is stdout only")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    keys = ORDER if args.all else ([args.model] if args.model else [])
    if not keys:
        raise SystemExit("  ! pass --model <name> or --all")

    # One model per process, because the ATen counter runs with autograd on. A
    # single `--model` run does the work in-process; `--all` fans out.
    if len(keys) > 1:
        reports = [_in_fresh_process(k, args.device) for k in keys]
    else:
        reports = [_one(keys[0], args.device)]
    for rep in reports:
        t = rep["totals"]
        cov = rep.get("coverage", {})
        # Human-readable output goes to stderr (see `_say`); only the JSON is
        # ever written to a file.
        _say(f'{rep["model"]:18s} params {t["parameters"]:>11,}  '
             f'buffers {t["buffers"]:>9,}  MACs {t["macs"]:>15,}  modified '
             f'{cov.get("modified_share_pct", float("nan")):>6.2f} %')

    doc = {
        "_produced_by": "suture/utils/model_report.py",
        "_produced": str(datetime.date.today()),
        "_shared_core": "suture/utils/accounting.py, byte-identical in both checkouts",
        "networks": {r["model"]: r for r in reports},
    }
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
        _say(f"  wrote {args.out}")
    if args.markdown:
        _say("")
        _say(_markdown(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
