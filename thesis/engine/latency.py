"""
===============================================================================
File:               latency.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The PyTorch half of the latency readout, one network per
                    fresh process (`export_and_time`, run by
                    `scripts/latency.py` through `isolated_runner`).

                    It rebuilds the network a cell measured: dense, or cut and
                    repaired under the solve with the cell's own settings, so the
                    exported file is the compressed model whose score the thesis
                    reports. Then, with nothing evaluated:
                      * the forward pass of the deployed form (`ModelSpec.deploy`)
                        is timed on the device, warm, synchronised, batch 1;
                      * the evaluation's decoding (`ModelSpec.postprocess`) is
                        timed apart on the network's own outputs, and the
                        preprocessing (read, decode, resize, normalise) apart on
                        the CPU;
                      * the deployed form is exported to ONNX, and its outputs
                        on real images are saved as the reference the ONNX
                        Runtime half (`scripts/ort_latency.py`) is checked
                        against.

                    THE REPAIR RUNS UNDER THE DEFAULT MATH MODES, as in the
                    cell, so the weights are the cell's; only the TIMING switches
                    TensorFloat-32 off, so both runtimes compute in strict fp32.
                    The parameter count must equal the cell's solve row exactly,
                    or the job fails: a rebuilt network that differs from the
                    measured one has no score.
                    The images are the first of the protocol calibration draw,
                    from the training pool. No metric is read.

                    `time_paired` is the paired GPU readout (`scripts/
                    gpu_speedup.py`): the same rebuilt network timed against
                    the dense one in one process, in alternating rounds, at
                    batch 1, at a large batch, and by its GPU kernels alone.
===============================================================================
"""
from __future__ import annotations

import copy
import time


def _flat(out) -> list:
    """Every tensor in a nested forward result, in order."""
    import torch
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, dict):
        out = list(out.values())
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in _flat(o)]
    return []


def _counterparts(evaluated: list, deployed: list) -> list | None:
    """For each deployed output, the FIRST evaluated output of its shape: the
    final prediction, ahead of the auxiliary ones a detector also returns.
    None if a deployed output has no counterpart."""
    out = []
    for d in deployed:
        hit = next((e for e in evaluated if tuple(e.shape) == tuple(d.shape)), None)
        if hit is None:
            return None
        out.append(hit)
    return out


def _onnx_export(net, x, path: str) -> None:
    import inspect
    import torch
    kw = dict(opset_version=17, input_names=["images"], do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False                     # the TorchScript exporter on every torch
    torch.onnx.export(net, (x,), path, **kw)


def _rebuild(spec, job: dict, device):
    """The network the cell measured: dense, or cut and repaired under the solve
    with the cell's own settings. Refused unless its parameter count equals the
    cell's solve row. Returns (model, parameters, repair seconds or None)."""
    model = spec.build(seed=job["seed"], device=device).eval()
    t_repair = None
    if job["plan"]:
        from thesis.engine.decomposition import repair_plan_sequential
        t0 = time.perf_counter()
        calib = spec.calibrate(n_batches=job["calib_batches"],
                               batch_size=job["calib_batch"],
                               seed=job["calib_seed"], device=device)
        repair_plan_sequential(
            model, job["plan"], calib, arm="full", target=job["target"],
            selection=job["metric"], l2=job["l2"], ridge_form=job["ridge_form"],
            fit_bias=True, varcorr_sigma=job["varcorr_sigma"], device=device,
            decompose=False, post_bn_fn=spec.post_bn_fn, progress=False)
        del calib
        t_repair = time.perf_counter() - t0
    params = int(sum(p.numel() for p in model.parameters()))
    if job.get("expect_params") is not None and params != int(job["expect_params"]):
        raise RuntimeError(
            f"{job['name']}: the rebuilt network has {params:,} parameters and the "
            f"cell's solve row records {int(job['expect_params']):,}. It is not the "
            f"network the cell measured; refusing to time or export it.")
    return model, params, t_repair


def export_and_time(job: dict, queue) -> None:
    """Build, repair, time and export one network; put one result dict on `queue`."""
    import traceback
    try:
        from thesis.engine.registry import _bootstrap
        _bootstrap()
        import numpy as np
        import onnx
        import torch
        from thesis.engine.registry import get
        from thesis.engine.timing import aggregate, summarise, time_calls, validate

        spec = get(job["model"])
        device = job["device"]
        cuda = str(device).startswith("cuda")
        sync = torch.cuda.synchronize if cuda else None

        model, params, t_repair = _rebuild(spec, job, device)
        if cuda:
            torch.cuda.empty_cache()

        # --- real images, and the preprocessing timed on the CPU -----------
        if job.get("random_inputs"):
            imgs = [torch.rand(tuple(spec.input_size)) for _ in range(job["n_images"])]
            pre = None
        else:
            imgs = [b[:1].cpu() for b in spec.calibrate(
                n_batches=job["n_images"], batch_size=1, seed=job["calib_seed"],
                device="cpu")]
            pre = None
            if spec.calibration_stream is not None:
                stream = spec.calibration_stream(
                    first_batch=0, n_batches=job["n_pre"] + 1, batch_size=1,
                    seed=job["calib_seed"], device="cpu")
                next(stream)                    # the first item carries the set-up
                samples, t0 = [], time.perf_counter()
                for _ in stream:
                    t1 = time.perf_counter()
                    samples.append(t1 - t0)
                    t0 = t1
                pre = summarise(samples)

        # --- the deployed form against the evaluated forward, every image ---
        # Same device, same math modes; rows matched where a top-k orders
        # near-tied queries differently (`thesis.engine.timing.validate`).
        cpu_net = copy.deepcopy(model).cpu().eval()
        x0 = imgs[0].to(device)
        with torch.inference_mode():
            evaluated = [[t.detach().cpu() for t in _flat(model(x.to(device)))]
                         for x in imgs]
        net = spec.deploy(model) if spec.deploy else model
        if spec.deploy:
            cpu_net = spec.deploy(cpu_net)
        deploy = {"matches": True, "how": "the network is exported as evaluated"}
        if spec.deploy:
            checks = []
            with torch.inference_mode():
                for x, ev in zip(imgs, evaluated):
                    dep = [t.detach().cpu() for t in _flat(net(x.to(device)))]
                    ref = _counterparts(ev, dep)
                    if ref is None:
                        raise RuntimeError(f"{job['name']}: a deployed output has no "
                                           f"evaluated output of its shape.")
                    checks.append(validate([r.numpy() for r in ref],
                                           [d.numpy() for d in dep], job["tolerance"]))
            deploy = aggregate(checks, job["tolerance"], spec.selection_boundary is not None)
        del evaluated

        # --- eager timing, strict fp32 --------------------------------------
        flags = {"cudnn_benchmark": True, "cudnn_allow_tf32": False,
                 "matmul_allow_tf32": False}
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        n_warm, n_timed = ((job["n_warmup"], job["n_timed"]) if cuda
                           else (job["cpu_warmup"], job["cpu_timed"]))
        with torch.inference_mode():
            eager = time_calls(lambda: net(x0), n_warmup=n_warm, n_timed=n_timed, sync=sync)

            post = None
            if spec.postprocess is not None:
                outs = [net(x.to(device)) for x in imgs]
                samples = []
                for _ in range(job["post_reps"]):
                    for o in outs:
                        if sync:
                            sync()
                        t0 = time.perf_counter()
                        spec.postprocess(o)
                        if sync:
                            sync()
                        samples.append(time.perf_counter() - t0)
                post = summarise(samples)
                del outs

        # --- ONNX, and the reference outputs on the CPU ---------------------
        _onnx_export(cpu_net, imgs[0], job["onnx_path"])
        graph = onnx.load(job["onnx_path"])
        n_out = len(graph.graph.output)
        ref = {"n_images": np.int64(len(imgs)), "n_outputs": np.int64(n_out)}
        with torch.inference_mode():
            for i, x in enumerate(imgs):
                ys = _flat(cpu_net(x))[:n_out]
                ref[f"x{i}"] = x.numpy().astype(np.float32)
                for j, y in enumerate(ys):
                    ref[f"y{i}_{j}"] = y.numpy().astype(np.float32)
        np.savez(job["ref_path"], **ref)

        env = {"torch_version": torch.__version__, "device": str(device)}
        if cuda:
            env.update(gpu=torch.cuda.get_device_name(0),
                       cuda_version=torch.version.cuda,
                       cudnn_version=torch.backends.cudnn.version())
        queue.put({"ok": True, "params": params, "t_repair_s": t_repair,
                   "eager": {**eager, "device": str(device), **flags},
                   "preprocess": pre, "postprocess": post,
                   "deploy": deploy,
                   "onnx_outputs": n_out, "environment": env})
    except Exception:
        queue.put({"ok": False, "tb": traceback.format_exc()})


# --- the paired GPU readout (`scripts/gpu_speedup.py`) -------------------------

def _block_seconds(fn, n_calls: int, cuda: bool) -> float:
    """`n_calls` calls back to back, timed as one block; seconds per call. On the
    GPU by CUDA events around the block, so the figure is the device's time for
    the whole block, idle gaps included, with one synchronisation at its end."""
    if cuda:
        import torch
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(n_calls):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / 1000.0 / n_calls
    t0 = time.perf_counter()
    for _ in range(n_calls):
        fn()
    return (time.perf_counter() - t0) / n_calls


def _kernel_seconds(fn, n_calls: int) -> tuple[float, float]:
    """`n_calls` calls under the profiler; the summed durations of the CUDA
    kernels (and copies) they ran, per call, with the number of kernels per call.
    The time is the device's work alone: no launch cost, no idle gap between
    kernels. Refused if nothing was recorded or the sum exceeds the block's own
    time, which no correct reading can."""
    import torch
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # GPU activity only: the operator events of a CPU trace would multiply what the
    # profiler parses on exit, on the CPU, while the device idles.
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n_calls):
            fn()
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    kernels = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    busy = sum(e.time_range.elapsed_us() for e in kernels) / 1e6
    if not kernels or busy <= 0 or busy > wall:
        raise RuntimeError(f"profiler read {len(kernels)} kernels, {busy:.4f} s, "
                           f"in a block of {wall:.4f} s")
    return busy / n_calls, len(kernels) / n_calls


def _gpu_state() -> dict | None:
    """Clocks, temperature and power as nvidia-smi reports them, or None."""
    import subprocess
    q = "clocks.sm,clocks.mem,temperature.gpu,power.draw"
    try:
        line = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    return dict(zip(q.split(","), (v.strip() for v in line.split(","))))


def time_paired(job: dict, queue) -> None:
    """Time one network against the dense network, both in this process; put one
    result dict on `queue`.

    The network is rebuilt as its cell measured it (`_rebuild`), the dense one
    beside it, both in their deployed form, strict fp32. For each mode
    (`job["modes"]`, pairs of "eager" or "kernels" and a batch size; "kernels"
    times the same forward by its GPU kernels alone) both are
    warmed, then timed in `job["rounds"]` rounds; a round times a block of
    `job["images_per_block"]` images on each network, the order alternating, so
    a drift of the device enters both sides of every ratio. A mode a network
    cannot run (memory, the profiler) is recorded with its error, never dropped. With an empty plan the network is a second dense
    build: the pair then measures the instrument's own noise.
    """
    import traceback
    try:
        from thesis.engine.registry import _bootstrap
        _bootstrap()
        import torch
        from thesis.engine.registry import get
        from thesis.engine.timing import paired_summary

        spec = get(job["model"])
        device = job["device"]
        cuda = str(device).startswith("cuda")
        model, params, t_repair = _rebuild(spec, job, device)
        dense = spec.build(seed=job["seed"], device=device).eval()
        nets = {"dense": spec.deploy(dense) if spec.deploy else dense,
                "net": spec.deploy(model) if spec.deploy else model}
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

        n_max = max(batch for _, batch in job["modes"])
        if job.get("random_inputs"):
            images = torch.rand((n_max,) + tuple(spec.input_size[1:]))
        else:
            images = torch.cat([b.cpu() for b in spec.calibrate(
                n_batches=1, batch_size=n_max, seed=job["calib_seed"], device="cpu")])
        if images.shape[0] < n_max:
            raise RuntimeError(f"{images.shape[0]} images for a batch of {n_max}")
        if cuda:
            torch.cuda.empty_cache()

        env = {"torch_version": torch.__version__, "device": str(device),
               "cudnn_benchmark": True, "cudnn_allow_tf32": False, "matmul_allow_tf32": False}
        if cuda:
            env.update(gpu=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                       cudnn_version=torch.backends.cudnn.version())
        state = {"start": _gpu_state() if cuda else None}
        modes = {}
        with torch.inference_mode():
            for kind, batch in job["modes"]:
                x = images[:batch].to(device)
                calls = (job["kernel_calls"] if kind == "kernels"
                         else max(1, round(job["images_per_block"] / batch)))
                rec = {"calls_per_block": calls}
                try:
                    if kind in ("eager", "kernels"):
                        if kind == "kernels" and not cuda:
                            raise RuntimeError("kernel times need the GPU")
                        fns = {name: (lambda n=net: n(x)) for name, net in nets.items()}
                    else:
                        raise ValueError(f"unknown mode {kind!r}")
                    for fn in fns.values():
                        for _ in range(job["warmup"]):
                            fn()
                    rounds, count = {"dense": [], "net": []}, {"dense": [], "net": []}
                    for r in range(job["rounds"]):
                        for name in (("dense", "net") if r % 2 == 0 else ("net", "dense")):
                            if kind == "kernels":
                                t, k = _kernel_seconds(fns[name], calls)
                                count[name].append(k)
                            else:
                                t = _block_seconds(fns[name], calls, cuda)
                            rounds[name].append(t)
                    rec.update(paired_summary(rounds["dense"], rounds["net"], batch))
                    if kind == "kernels":
                        rec["kernels_per_call"] = {n: max(c) for n, c in count.items()}
                except Exception as e:  # recorded with the mode; the driver flags it
                    rec["error"] = f"{type(e).__name__}: {e}"
                modes[f"{kind}:{batch}"] = rec
                del x
                fns = None
                if cuda:
                    # A mode that failed on the device can leave it in an error
                    # state; the modes already timed must still come back.
                    try:
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                    except Exception as e:
                        rec.setdefault("error", f"after the mode: {type(e).__name__}: {e}")
        state["end"] = _gpu_state() if cuda else None
        queue.put({"ok": True, "params": params, "t_repair_s": t_repair, "modes": modes,
                   "gpu_state": state, "environment": env})
    except Exception:
        queue.put({"ok": False, "tb": traceback.format_exc()})
