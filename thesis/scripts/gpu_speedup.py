"""
===============================================================================
File:               gpu_speedup.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The speed-up of every pruned detector over the dense one, in PyTorch on
                    the GPU: at batch 1, at a large batch, and at batch 1 counting the GPU's
                    kernel time alone.

                    At batch 1 a small network leaves the GPU underused, and most of a call
                    is the cost of launching kernels, which narrowing a layer does not
                    reduce. A large batch makes the arithmetic most of the time (as HALP
                    does, Shen et al. 2022), and the profiler's kernel durations leave the
                    launch cost out.

                    Per network, one process builds it and the dense network and times the
                    two in alternating rounds; the speed-up is the median over the rounds,
                    so a drift of the device enters both sides. The network named `dense` is
                    a second dense build, whose speed-up is the noise of the measurement.
                    Nothing is evaluated; strict fp32.

                    A relaunch skips what is recorded, unless `--force` with `--only`.

Usage (from thesis/):
    python scripts/gpu_speedup.py --device cuda
    python scripts/gpu_speedup.py --device cuda --only dense --out /tmp/noise.json
===============================================================================
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from suture.utils.jsonio import write_json  # noqa: E402
from thesis.results_layout import DETECTORS, gpu_speedup_path  # noqa: E402

def _module(name: str):
    sp = importlib.util.spec_from_file_location(f"_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _modes(specs: list[str]) -> list[tuple[str, int]]:
    """"eager:32" -> ("eager", 32)."""
    out = []
    for s in specs:
        kind, _, batch = s.partition(":")
        if kind not in ("eager", "kernels") or not batch.isdigit() or int(batch) < 1:
            raise SystemExit(f"  ! mode {s!r}: expected eager:<batch> or kernels:<batch>")
        out.append((kind, int(batch)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=list(DETECTORS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--modes", nargs="+", default=["eager:1", "eager:32", "kernels:1"])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--images-per-block", type=int, default=64,
                    help="images per timed block on each network: 64 calls at batch 1, "
                         "2 at batch 32")
    ap.add_argument("--kernel-calls", type=int, default=4,
                    help="forward passes per profiled block in the kernels mode: a kernel's "
                         "duration barely varies, and the profiler's read-back is the cost")
    ap.add_argument("--warmup", type=int, default=10, help="untimed calls per network and mode")
    ap.add_argument("--only", nargs="*", default=None, help="network names, e.g. dense")
    ap.add_argument("--out", default=None, help="a scratch file instead of the committed readout")
    ap.add_argument("--random-inputs", action="store_true",
                    help="smoke test only, on a machine without the training pool")
    ap.add_argument("--force", action="store_true",
                    help="re-measure the selected networks (--only) even if recorded")
    args = ap.parse_args()
    modes = _modes(args.modes)
    if args.random_inputs and not args.out:
        raise SystemExit("  ! --random-inputs is a smoke test: give --out, never the readout.")

    from suture.adapters.registry import get
    from suture.engine.latency import time_paired
    from suture.utils.isolated_runner import _run_in_fresh_process

    lat = _module("latency")                # the network list and the host record
    fv = lat._fill_module()
    host = lat._host()
    failures = 0
    for key in args.model:
        # One file per network family: two detectors in one `--out` file would
        # share the name `dense`, and the second would be skipped as done.
        path = (gpu_speedup_path(key) if not args.out else Path(args.out)
                if len(args.model) == 1 else
                Path(args.out).with_name(f"{Path(args.out).stem}_{key}{Path(args.out).suffix}"))
        doc = json.loads(path.read_text()) if path.is_file() else {}
        doc.update({
            "_produced_by": "scripts/gpu_speedup.py",
            "_warning": "MEASURED on the device named per network; re-run to regenerate, "
                        "never edit",
            "protocol": {
                "modes": [f"{k}:{b}" for k, b in modes],
                "rounds": args.rounds, "images_per_block": args.images_per_block,
                "warmup_calls": args.warmup,
                "precision": "fp32, TensorFloat-32 off; cudnn.benchmark on",
                "network": "the evaluated module in its deployed form (ModelSpec.deploy), "
                           "rebuilt and repaired as its cell measured it; the dense network "
                           "built beside it in the same process",
                "timing": "a block of calls back to back between two CUDA events, one "
                          "synchronisation at its end; per round one block on each network, "
                          "the order alternating",
                "reported": "per mode the median over rounds of each network's time per "
                            "image, and the median over rounds of the dense time over the "
                            "network's (the speed-up), with its 10th and 90th percentiles",
                "images": "the first images of the protocol calibration draw (training "
                          "pool); no score is read",
                "kernels": f"the eager forward under the profiler (GPU activity only), "
                           f"{args.kernel_calls} calls per block: the summed durations of its "
                           f"GPU kernels per call, no launch cost and no idle gap",
                "control": "`dense` is a second dense build timed against the first"},
            "networks": doc.get("networks", {})})
        nets = [n for n in lat.networks(key, fv) if n["name"] != "dense_repeat"]
        if args.only is not None:
            nets = [n for n in nets if n["name"] in args.only]
        rs = get(key)
        for net in nets:
            if net["name"] in doc["networks"] and not args.force:
                print(f"  {key} {net['name']}: done", flush=True)
                continue
            s = net["settings"]
            job = {"model": key, "name": net["name"], "device": args.device,
                   "seed": net["seed"], "plan": net["plan"],
                   "expect_params": net["expect_params"],
                   "metric": s.get("metric"), "l2": s.get("l2"),
                   "ridge_form": s.get("ridge_form"),
                   "varcorr_sigma": s.get("varcorr_sigma", "captured"),
                   "target": s.get("target", "propagated"),
                   "calib_seed": s.get("calib_seed", 0),
                   "calib_batches": s.get("calib_batches") or rs.default_calib_batches,
                   "calib_batch": s.get("calib_batch") or rs.default_calib_batch,
                   "modes": modes, "rounds": args.rounds,
                   "images_per_block": args.images_per_block, "warmup": args.warmup,
                   "kernel_calls": args.kernel_calls,
                   "random_inputs": args.random_inputs}
            res = _run_in_fresh_process(time_paired, (job,), rs.default_timeout,
                                        f"{key} {net['name']} paired timing failed")
            rec = {k: net[k] for k in ("objective", "cell", "plan_sha256",
                                       "param_red_pct", "mac_red_pct")}
            rec.update(params=res["params"], t_repair_s=res["t_repair_s"],
                       modes=res["modes"], gpu_state=res["gpu_state"],
                       environment={**host, **res["environment"]})
            doc["networks"][net["name"]] = rec
            write_json(path, doc)
            parts = []
            for m, r in rec["modes"].items():
                if "error" in r:
                    failures += 1
                    parts.append(f"{m} ERROR")
                    print(f"  ! {net['name']} {m}: {r['error']}", flush=True)
                else:
                    parts.append(f"{m} {r['net_ms_per_image']:.2f} ms/img x{r['speedup']:.3f}")
            print(f"  {key} {net['name']}: MACs -{net['mac_red_pct']:.1f} %  "
                  + "  ".join(parts), flush=True)
        print(f"  wrote {path}", flush=True)
    if failures:
        print(f"  ! {failures} mode(s) failed; see the records.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
