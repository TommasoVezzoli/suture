"""
===============================================================================
File:               latency.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The latency of every committed detector, dense and pruned, exported to
                    ONNX and timed in PyTorch and in ONNX Runtime. Nothing is evaluated.

                    Per network:
                      1. a fresh process rebuilds it with its cell's settings, checks the
                         parameter count, times the PyTorch forward, the preprocessing and
                         the decoding apart, and exports the graph with reference outputs on
                         real images;
                      2. `ort_latency.py` times the graph on the GPU and on the CPU, each in
                         a process without torch, after checking its outputs against the
                         reference.
                    The dense network is measured first and last, which shows any drift.

                    Batch 1, strict fp32, warm and synchronised; the median is reported. A
                    network whose graph does not reproduce its outputs is flagged
                    (`graph_matches`) and the exit status is non-zero. The numbers belong to
                    one device and one runtime.

                    The graphs stay in `outputs/onnx/`. ONNX Runtime for the GPU goes in a
                    folder of its own:
                      pip install --target outputs/ort_gpu "onnxruntime-gpu[cuda,cudnn]"

Usage (from thesis/):
    python scripts/latency.py --device cuda
===============================================================================
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from suture.utils.jsonio import write_json  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    DETECTORS, cross_dir, ladder_csv_name, latency_path, manifest_path, plan_digest,
    plan_of_cell,
)

ONNX_DIR = ROOT / "outputs" / "onnx"
ORT_GPU = ROOT / "outputs" / "ort_gpu"
RUNTIMES = ("eager_gpu", "ort_gpu", "ort_cpu")
TOLERANCE = 1e-3     # relative: the deployed form against the evaluated forward, and
                     # ONNX Runtime (CPU and GPU) against PyTorch on the CPU


def _fill_module():
    """`fill_variant_matrix` owns the panel lookup by content digest."""
    sp = importlib.util.spec_from_file_location(
        "_fill", ROOT / "scripts" / "fill_variant_matrix.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _mac_reduction() -> dict:
    """(objective, cell path) -> (plan digest, MACs removed %) from the MAC table."""
    doc = json.loads((cross_dir("derived_tables") / "mac_costs.json").read_text())
    out = {}
    for key, rec in doc["models"].items():
        for objective, pkey in (("params", "points"), ("macs", "points_macs")):
            for p in rec.get(pkey, []):
                out[(key, objective, p["cell"])] = (p.get("plan_sha256"), p["mac_red_pct"])
    return out


def networks(key: str, fv) -> list[dict]:
    """Dense, every allocated cell (parameter objective, then the MAC objective,
    each by compression), dense again; each with the job that rebuilds it."""
    from suture.adapters.registry import get
    from suture.engine.selection import apply_panel, load_panel, panel_for_seed

    man = json.loads(manifest_path(key).read_text())
    macs = _mac_reduction()
    out = [{"name": "dense", "objective": None, "cell": None, "plan": [],
            "plan_sha256": None, "expect_params": None, "param_red_pct": 0.0,
            "mac_red_pct": 0.0, "seed": get(key).seeds[0], "settings": {}}]
    for objective, family in (("params", "allocated"), ("macs", "allocated_macs")):
        cells = []
        for entry in man["measurements"].get(family, []):
            cdir = ROOT / entry["cell"]
            stamp = json.loads((cdir / "cell.json").read_text())
            rows = list(csv.DictReader((cdir / ladder_csv_name(key)).open()))
            seed = next((int(r["seed"]) for r in rows if r["seed"]), None)
            full = next(r for r in rows if r["arm"] == "full"
                        and (r["seed"] or None) == (None if seed is None else str(seed)))
            red = round(float(full["param_red_pct"]), 6)
            plan_doc = json.loads(plan_of_cell(key, cdir, red).read_text())
            if plan_digest(plan_doc["plan"]) != stamp["plan_sha256"]:
                raise SystemExit(f"  ! {cdir}: the plan found is not the plan the cell ran.")
            panel = stamp.get("scores_sha256")
            plan = plan_doc["plan"] if not panel else apply_panel(
                plan_doc["plan"], panel_for_seed(load_panel(fv._find_panel(panel)), seed),
                stamp["metric"])
            digest, mac_red = macs.get((key, objective, entry["cell"]), (None, None))
            if digest != stamp["plan_sha256"]:
                raise SystemExit(f"  ! {cdir}: the MAC table was counted on another plan; "
                                 f"rebuild it (scripts/mac_table.py) first.")
            cells.append({
                "name": f"{objective}/{cdir.name}", "objective": objective,
                "cell": entry["cell"], "plan": plan, "plan_sha256": stamp["plan_sha256"],
                "expect_params": int(full["params"]), "param_red_pct": red,
                "mac_red_pct": mac_red, "seed": seed,
                # With a panel the keep-sets are explicit and the cell passed
                # `l2` as the metric (`ladder.py`); the same here, or the repair
                # would not be the cell's.
                "settings": {"metric": "l2" if panel else stamp["metric"],
                             "l2": stamp["l2"], "ridge_form": stamp["ridge_form"],
                             "varcorr_sigma": stamp["varcorr_sigma"],
                             "target": stamp["target"], "calib_seed": stamp["calib_seed"],
                             "calib_batches": stamp.get("calib_batches"),
                             "calib_batch": stamp.get("calib_batch")}})
        out += sorted(cells, key=lambda c: c["param_red_pct"])
    out.append({**out[0], "name": "dense_repeat"})
    return out


def _ld_path(ort_path: Path | None) -> dict:
    """The environment for an ONNX Runtime process: the pip-installed CUDA and
    cuDNN libraries beside the runtime, ahead of anything else."""
    env = dict(os.environ)
    if ort_path:
        libs = sorted(glob.glob(str(ort_path / "nvidia" / "*" / "lib")))
        if libs:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [env.get("LD_LIBRARY_PATH", "")])
    return env


def _ort(onnx_path: Path, ref_path: Path, provider: str, ort_path: Path | None,
         warmup: int, timed: int, selection: bool) -> dict:
    """One `ort_latency.py` process; its record, or SystemExit with its output."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ort.json"
        cmd = [sys.executable, str(ROOT / "scripts" / "ort_latency.py"),
               "--onnx", str(onnx_path), "--ref", str(ref_path), "--provider", provider,
               "--warmup", str(warmup), "--timed", str(timed), "--out", str(out),
               "--tolerance", str(TOLERANCE)] + (["--selection"] if selection else [])
        if ort_path:
            cmd += ["--ort-path", str(ort_path)]
        p = subprocess.run(cmd, capture_output=True, text=True, env=_ld_path(ort_path))
        if p.returncode != 0 or not out.is_file():
            raise SystemExit(f"  ! ONNX Runtime ({provider}) failed on {onnx_path.name}:\n"
                             f"{p.stdout[-3000:]}{p.stderr[-3000:]}")
        return json.loads(out.read_text())


def _host() -> dict:
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                if ln.startswith("model name")), platform.processor())
    gpu = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "gpu_and_driver": gpu,
            "python": platform.python_version()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=list(DETECTORS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runtimes", nargs="+", default=list(RUNTIMES), choices=RUNTIMES)
    ap.add_argument("--ort-path", default=str(ORT_GPU) if ORT_GPU.is_dir() else None,
                    help="a separately installed onnxruntime-gpu (pip install --target)")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--timed", type=int, default=300)
    ap.add_argument("--cpu-warmup", type=int, default=5)
    ap.add_argument("--cpu-timed", type=int, default=30)
    ap.add_argument("--n-images", type=int, default=8)
    ap.add_argument("--n-pre", type=int, default=32)
    ap.add_argument("--post-reps", type=int, default=20)
    ap.add_argument("--only", nargs="*", default=None, help="network names, e.g. dense")
    ap.add_argument("--out", default=None, help="a scratch file instead of the committed readout")
    ap.add_argument("--random-inputs", action="store_true",
                    help="smoke test only, on a machine without the training pool")
    ap.add_argument("--force", action="store_true",
                    help="re-measure the selected networks (--only) even if recorded; "
                         "the others are kept")
    args = ap.parse_args()

    from suture.adapters.registry import get
    from suture.engine.latency import export_and_time
    from suture.utils.isolated_runner import _run_in_fresh_process

    if args.random_inputs and not args.out:
        raise SystemExit("  ! --random-inputs is a smoke test: give --out, never the readout.")
    ort_path = Path(args.ort_path).resolve() if args.ort_path else None
    fv = _fill_module()
    host = _host()
    failures = 0
    for key in args.model:
        path = Path(args.out) if args.out else latency_path(key)
        # Never discarded: `--force` re-measures the networks selected (`--only`),
        # and every other record stays as it was measured.
        doc = json.loads(path.read_text()) if path.is_file() else {}
        doc.update({
            "_produced_by": "scripts/latency.py",
            "_warning": "MEASURED on the device named per network; re-run to regenerate, "
                        "never edit",
            "protocol": {
                "batch": 1, "precision": "fp32, TensorFloat-32 off in every runtime",
                "gpu_warmup_timed": [args.warmup, args.timed],
                "cpu_warmup_timed": [args.cpu_warmup, args.cpu_timed],
                "reported": "median of single-call latencies, synchronised",
                "eager": "PyTorch, cudnn.benchmark on, the deployed form "
                         "(ModelSpec.deploy), input on the device",
                "onnx": "opset 17, TorchScript exporter, constant folding; ONNX Runtime "
                        "with all graph optimisations; on the GPU the CUDA provider "
                        "with input and outputs bound on the device",
                "images": f"the first {args.n_images} images of the protocol calibration "
                          f"draw (training pool); no score is read",
                "preprocess": f"read, decode, resize and normalise one image on the CPU, "
                              f"{args.n_pre} images",
                "postprocess": f"the evaluation's decoding on the network's outputs on the "
                               f"device, {args.n_images} images x {args.post_reps}",
                "tolerance_rel": TOLERANCE,
                "gate": "graph_matches: the deployed form matches the evaluated forward, and "
                        "each ONNX Runtime provider matches PyTorch on the CPU, positionally "
                        "or after a one-to-one matching of query rows, on every image; on a "
                        "network that selects its queries by a top-k "
                        "(ModelSpec.selection_boundary) on at least a quarter, and at least two, "
                        "of the images after the traced one, the others counted as selection "
                        "changes; a network failing it is read by no table"},
            "networks": doc.get("networks", {})})
        nets = networks(key, fv)
        if args.only is not None:
            nets = [n for n in nets if n["name"] in args.only]
        rs = get(key)
        odir = ONNX_DIR / key
        for net in nets:
            done = doc["networks"].get(net["name"], {})
            if all(r in done for r in args.runtimes) and not args.force:
                print(f"  {key} {net['name']}: done", flush=True)
                continue
            stem = net["name"].replace("/", "__")
            onnx_path, ref_path = odir / f"{stem}.onnx", odir / f"{stem}.npz"
            odir.mkdir(parents=True, exist_ok=True)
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
                   "n_images": args.n_images, "n_pre": args.n_pre,
                   "post_reps": args.post_reps, "n_warmup": args.warmup,
                   "n_timed": args.timed, "cpu_warmup": args.cpu_warmup,
                   "cpu_timed": args.cpu_timed, "random_inputs": args.random_inputs,
                   "tolerance": TOLERANCE,
                   "onnx_path": str(onnx_path), "ref_path": str(ref_path)}
            rec = {k: net[k] for k in ("objective", "cell", "plan_sha256",
                                       "param_red_pct", "mac_red_pct")}
            res = _run_in_fresh_process(export_and_time, (job,), rs.default_timeout,
                                        f"{key} {net['name']} latency job failed")
            rec.update(params=res["params"], t_repair_s=res["t_repair_s"],
                       deploy=res["deploy"],
                       preprocess=res["preprocess"], postprocess=res["postprocess"],
                       onnx={"bytes": onnx_path.stat().st_size,
                             "outputs": res["onnx_outputs"]},
                       environment={**host, **res["environment"]})
            if "eager_gpu" in args.runtimes:
                rec["eager_gpu"] = res["eager"]
            for runtime, provider, warm, timed in (
                    ("ort_gpu", "cuda", args.warmup, args.timed),
                    ("ort_cpu", "cpu", args.cpu_warmup, args.cpu_timed)):
                if runtime in args.runtimes:
                    rec[runtime] = _ort(onnx_path, ref_path, provider, ort_path, warm, timed,
                                        rs.selection_boundary is not None)
            # A re-measurement keeps the runtimes it did not ask for, and says what
            # it replaced, so the record never hides an earlier figure.
            if done:
                for runtime in RUNTIMES:
                    if runtime not in args.runtimes and runtime in done:
                        rec[runtime] = done[runtime]
                rec["remeasured"] = done.get("remeasured", []) + [{
                    "runtimes": list(args.runtimes),
                    "replaced_median_ms": {r: done[r]["median_ms"] for r in args.runtimes
                                           if r in done}}]
            checks = {"deploy": rec["deploy"]["matches"]}
            checks.update({r: rec[r]["validation"]["matches"]
                           for r in ("ort_gpu", "ort_cpu") if r in rec})
            rec["graph_matches"] = all(checks.values())
            doc["networks"][net["name"]] = rec
            write_json(path, doc)
            line = "  ".join(f"{r} {rec[r]['median_ms']:.2f} ms" for r in RUNTIMES if r in rec)
            print(f"  {key} {net['name']}: {res['params']:,} params, "
                  f"MACs -{net['mac_red_pct']:.1f} %  {line}", flush=True)
            changes = {k: v for k, v in (
                [("deploy", rec["deploy"].get("selection_changes", 0))]
                + [(r, rec[r]["validation"]["selection_changes"])
                   for r in ("ort_gpu", "ort_cpu") if r in rec]) if v}
            if changes:
                print(f"    images with a selection change, of {args.n_images}: {changes}",
                      flush=True)
            if not rec["graph_matches"]:
                # Recorded and flagged rather than stopping a long run; the exit
                # status says so, and no table may read a network marked false.
                failures += 1
                bad = [k for k, ok in checks.items() if not ok]
                print(f"  ! {net['name']}: {bad} differ beyond {TOLERANCE} (relative) "
                      f"even after matching query rows; see the record.", flush=True)
        print(f"  wrote {path}", flush=True)
    if failures:
        print(f"  ! {failures} network(s) failed the graph check (`graph_matches`).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
