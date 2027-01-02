r"""
===============================================================================
File:               ort_latency.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Time one exported network in ONNX Runtime, on one execution provider, in
                    a process of its own. `latency.py` calls it.

                    The graph's outputs on the reference images are first compared with the
                    PyTorch ones. The forward pass is then timed warm at batch 1; on the GPU
                    the input and outputs stay on the device, as in the PyTorch timing.
                    Strict fp32.

                    torch is never imported here: the runtime brings its own CUDA and cuDNN
                    libraries, and two builds of one library would share the process.
                    `--ort-path` puts a separately installed runtime first on the path. ONNX
                    Runtime falls back to the CPU without an error when a provider cannot
                    load, so the active provider is checked before anything is timed.

Usage (from thesis/):
    python scripts/ort_latency.py --onnx m.onnx --ref m.npz --provider cuda \
        --ort-path outputs/ort_gpu --out m.cuda.json
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--ref", required=True, help="the .npz written beside the graph")
    ap.add_argument("--provider", choices=("cuda", "cpu"), required=True)
    ap.add_argument("--ort-path", default=None)
    ap.add_argument("--warmup", type=int, required=True)
    ap.add_argument("--timed", type=int, required=True)
    ap.add_argument("--tolerance", type=float, default=1e-3,
                    help="relative difference to the reference the graph must meet")
    ap.add_argument("--selection", action="store_true",
                    help="the network selects its outputs by a data-dependent top-k "
                         "(`ModelSpec.selection_boundary`); see `thesis.engine.timing.aggregate`")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.ort_path:
        sys.path.insert(0, str(Path(args.ort_path).resolve()))
    import numpy as np
    import onnxruntime as ort
    sys.path.insert(1, str(ROOT.parent))
    from thesis.engine.timing import aggregate, time_calls, validate
    if "torch" in sys.modules:
        raise SystemExit("  ! torch was imported into the ONNX Runtime process.")

    cuda = args.provider == "cuda"
    if cuda and hasattr(ort, "preload_dlls"):
        ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
    providers = ([("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0})] if cuda
                 else ["CPUExecutionProvider"])
    placement = _placement(ort, args.onnx, providers) if cuda else None
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.onnx, so, providers=providers)
    want = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
    active = sess.get_providers()
    if not active or active[0] != want:
        raise SystemExit(f"  ! asked for {want}; the session runs on {active}. "
                         f"The CUDA provider did not load (libraries, driver), "
                         f"so nothing is timed.")

    # What the provider applied, read back rather than assumed: a runtime that
    # does not know `use_tf32` does not report it, and the record says so.
    tf32 = sess.get_provider_options().get(want, {}).get("use_tf32") if cuda else None

    ref = np.load(args.ref)
    name = sess.get_inputs()[0].name
    n_img, n_out = int(ref["n_images"]), int(ref["n_outputs"])
    checks = []
    for i in range(n_img):
        got = sess.run(None, {name: ref[f"x{i}"]})[:n_out]
        checks.append(validate([ref[f"y{i}_{j}"] for j in range(n_out)], got,
                               args.tolerance))
    worst = aggregate(checks, args.tolerance, args.selection)

    x = np.ascontiguousarray(ref["x0"])
    if cuda:
        xv = ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0)
        io = sess.io_binding()
        io.bind_ortvalue_input(name, xv)
        for o in sess.get_outputs():
            io.bind_output(o.name, "cuda")

        def run():
            sess.run_with_iobinding(io)   # returns once the provider's stream is done
    else:
        feed = {name: x}

        def run():
            sess.run(None, feed)

    timing = time_calls(run, n_warmup=args.warmup, n_timed=args.timed)
    out = {"provider": active[0], "ort_version": ort.__version__,
           "graph_optimization": "ORT_ENABLE_ALL",
           "io_binding": cuda, "tf32": tf32,
           "intra_op_threads": so.intra_op_num_threads or "default (one per physical core)",
           "node_placement": placement, "validation": worst, **timing}
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


def _placement(ort, path: str, providers) -> dict | None:
    """Where the runtime put each node: a throwaway session with verbose logging,
    its log read back from the process's own stderr.

    An active CUDA provider can still leave nodes to the CPU (shape arithmetic by
    design, or an operator it lacks), so the GPU figure is the runtime with its
    CUDA provider, and this says how much ran elsewhere. None if the runtime did
    not log the placement.
    """
    import collections
    import os
    import re
    import tempfile

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 0
    with tempfile.TemporaryFile() as tmp:
        sys.stderr.flush()
        saved = os.dup(2)
        os.dup2(tmp.fileno(), 2)
        try:
            ort.InferenceSession(path, so, providers=providers)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        text = tmp.read().decode(errors="replace")
    counts = {ep: int(n) for ep, n in
              re.findall(r"placed on \[(\w+)\]\. Number of nodes: (\d+)", text)}
    if not counts:
        return None
    cpu_ops: collections.Counter = collections.Counter()
    on_cpu = False
    for line in text.splitlines():
        if "VerifyEachNodeIsAssignedToAnEp]" not in line:
            continue                     # the placement log is this one entry
        if "placed on [" in line:
            on_cpu = "placed on [CPUExecutionProvider]" in line
        elif on_cpu and (m := re.search(r"\]\s+(\w+) \(", line)):
            cpu_ops[m.group(1)] += 1
    return {"nodes": counts, "cpu_op_types": dict(cpu_ops.most_common())}


if __name__ == "__main__":
    raise SystemExit(main())
