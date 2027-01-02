"""
===============================================================================
File:               dense_matched_correction.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The network-wide statistics correction of Optimal Brain Compression
                    (Frantar et al. 2022, App. A.4) beside the repair, on YOLO-NAS-Pose-N.
                    After the cut, with and without the solve, the output of every BatchNorm
                    is matched channel by channel to the dense network's mean and standard
                    deviation on one calibration batch, and the match is folded into the
                    norm's scale and shift.

                    The layers are corrected in order, so each later one sees the corrected
                    output. A producer's own norm uses the statistics of the kept channels,
                    and a channel with a standard deviation of zero keeps a unit scale. No
                    label is read. The batch is the first CORRECTION_BATCH calibration
                    images.

                    The cell worker runs unchanged and only its evaluation is wrapped. In
                    this order, one process each:
                      control   the representative operating point under the solve, with the
                                correction off: it must reproduce the committed score.
                      identity  the dense network, corrected: it must reproduce the dense
                                score, since the correction is then the identity.
                      points    every allocated cell of both objectives, with no repair and
                                with the solve, corrected.
                    If a check fails, nothing else runs. `summary` gathers the results into
                    `results_final/<model>/diagnostics/dense_matched_correction.json`.

Usage (from thesis/):
    python scripts/dense_matched_correction.py run --device cuda --smoke
    python scripts/dense_matched_correction.py run --device cuda
    python scripts/dense_matched_correction.py summary
===============================================================================
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "scripts"))

from thesis.engine.jsonio import strict_load, write_json  # noqa: E402
from thesis.results_layout import diagnostics_dir  # noqa: E402

KEY = "yolo_nas_pose_n"
ARMS = ("none", "full")
#: The representative operating point, per network. ResNet-20 is here only so the
#: code path can be tested on a CPU (`--model resnet20 --smoke`).
CONTROL = {"yolo_nas_pose_n": "params/budget_5.0", "resnet20": "params/budget_1.0"}
CORRECTION_BATCH = 128
REPRO_TOL = 1e-3
OUT_ROOT = ROOT / "outputs" / "dense_matched_correction"
SMOKE_OUT = ROOT / "outputs" / "smoke" / "dense_matched_correction"
SMOKE_SAMPLES = 64


class _One:
    item = None

    def put(self, x):
        self.item = x


def _channel_stats(t):
    """Per-channel mean and standard deviation of an (N, C, ...) tensor, by a fused
    reduction (no copy of the activation), returned in float64."""
    dims = (0,) + tuple(range(2, t.dim()))
    var, mean = __import__("torch").var_mean(t.detach(), dim=dims, correction=1)
    return mean.double(), var.double().sqrt()


def _correct(model, spec, job) -> dict:
    """App. A.4 of Optimal Brain Compression on `model`, against a fresh dense build."""
    import torch
    from suture.utils import bn_stats

    device = job["device"]
    calib = spec.calibrate(n_batches=job["calib_batches"], batch_size=job["calib_batch"],
                           seed=job["calib_seed"], device=device)
    x = torch.cat(calib)[:job["_batch"]]
    del calib
    keep = {it["post_bn_name"]: list(it["keep"]) for it in job["plan"] if it.get("post_bn_name")}

    dense = spec.build(seed=job["seed"], device=device).eval()
    dense_norms = {n: m for n, m in dense.named_modules() if bn_stats.is_running_stats_norm(m)}
    norms = {n: m for n, m in model.named_modules() if bn_stats.is_running_stats_norm(m)}
    if set(dense_norms) != set(norms):
        raise RuntimeError("the cut network's normalisations are not the dense network's")
    if not all(getattr(m, "affine", False) for m in norms.values()):
        raise RuntimeError("a normalisation without affine parameters cannot take the fold")

    ref = {}

    def record(name):
        def hook(mod, inp, out):
            if name in ref:
                raise RuntimeError(f"{name} runs twice in one forward")
            ref[name] = _channel_stats(out)
        return hook

    hs = [m.register_forward_hook(record(n)) for n, m in dense_norms.items()]
    with torch.no_grad():
        dense(x)
    for h in hs:
        h.remove()
    del dense
    if set(ref) != set(norms):
        raise RuntimeError(f"{len(set(norms) - set(ref))} normalisations never ran")

    fold, seen = {}, set()

    def correct(name):
        def hook(mod, inp, out):
            if name in seen:
                raise RuntimeError(f"{name} runs twice in one forward")
            seen.add(name)
            mu_c, sd_c = _channel_stats(out)
            mu_d, sd_d = ref[name]
            if name in keep:
                idx = torch.as_tensor(keep[name], device=mu_d.device)
                mu_d, sd_d = mu_d[idx], sd_d[idx]
            if mu_d.numel() != mu_c.numel():
                raise RuntimeError(f"{name}: {mu_c.numel()} channels against {mu_d.numel()}")
            tiny = sd_c <= 1e-12 * sd_c.abs().max().clamp_min(1e-30)
            s = torch.where(tiny, torch.ones_like(sd_c), sd_d / sd_c)
            fold[name] = (s, mu_c, mu_d)
            shape = (1, -1) + (1,) * (out.dim() - 2)
            a = s.to(out.dtype).view(shape)
            c = (mu_d - s * mu_c).to(out.dtype).view(shape)
            return out * a + c
        return hook

    hs = [m.register_forward_hook(correct(n)) for n, m in norms.items()]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    scales = []
    with torch.no_grad():
        for name, (s, mu_c, mu_d) in fold.items():
            m = norms[name]
            w, b = m.weight.double(), m.bias.double()
            m.weight.copy_((s * w).to(m.weight.dtype))
            m.bias.copy_((s * (b - mu_c) + mu_d).to(m.bias.dtype))
            scales.append(s)
    bn_stats.assert_all_eval(model)
    n_images = int(x.shape[0])
    del x
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    allsc = torch.cat(scales)
    return {"n_norms": len(fold), "n_images": n_images,
            "scale_min": float(allsc.min()), "scale_median": float(allsc.median()),
            "scale_max": float(allsc.max())}


def _worker(job: dict, queue) -> None:
    """The registry's cell worker, its one evaluation preceded by the correction
    when `job['_correct']` is set."""
    from thesis.engine import registry
    registry._bootstrap()
    try:
        import dataclasses
        spec = registry.get(job["model"])
        real, info = spec.evaluate, {}

        def evaluate(model, **kw):
            if job["_correct"]:
                info.update(_correct(model, spec, job))
            return real(model, **kw)

        registry.register(dataclasses.replace(spec, evaluate=evaluate))
        box = _One()
        registry._worker_main(job, box)
        res = box.item
        if res["ok"]:
            res.pop("consumers", None)
            res["correction"] = info or None
        queue.put(res)
    except Exception:  # noqa: BLE001 — reported through the queue
        queue.put({"ok": False, "tb": traceback.format_exc()})


def _run_one(C, key, net, arm, correct, device, out_dir, smoke) -> dict:
    from thesis.engine.isolated_runner import _run_in_fresh_process
    name = f"{C.tag(net)}_{arm}{'' if correct else '_control'}"
    path = out_dir / f"{name}.json"
    if path.is_file():
        print(f"  {name:<34} kept", flush=True)
        return strict_load(path)
    kw = C.cell_kwargs(net, device)
    if net["cell"] is not None:
        kw["arm"] = arm
    if smoke:
        kw["max_samples"] = SMOKE_SAMPLES
    job, timeout = C.capture_job(key, **kw)
    job.update(_correct=correct, _batch=CORRECTION_BATCH)
    t0 = time.time()
    res = _run_in_fresh_process(_worker, (job,), timeout, f"{key} {name}")
    committed, params = C.committed(key, net, arm)
    if params is not None and res["params"] != params:
        raise SystemExit(f"  ! {name}: {res['params']} parameters, the cell measured {params}")
    doc = {"network": net["name"], "cell": net["cell"], "plan_sha256": net["plan_sha256"],
           "arm": arm if net["cell"] else "dense", "corrected": correct,
           "metric": res["metric"], "committed": committed, "params": res["params"],
           "param_red_pct": net["param_red_pct"], "mac_red_pct": net["mac_red_pct"],
           "n_images": res["n_images"], "eval_split": res["eval_split"],
           "correction": res.get("correction"), "timings": res["timings"],
           "seconds": round(time.time() - t0, 1), "device": device, "smoke": smoke}
    write_json(path, doc)
    print(f"  {name:<34} {res['metric']:.6f}  (committed {committed:.6f}, "
          f"{doc['seconds']:.0f} s)", flush=True)
    return doc


def run(key: str, device: str, smoke: bool) -> int:
    import cell_jobs as C
    nets = C.networks(key)
    by = {n["name"]: n for n in nets}
    out_dir = SMOKE_OUT / key if smoke else OUT_ROOT / key
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== {key}: dense-matched statistics correction, {len(nets) - 1} allocated cells "
          f"x {ARMS}{' (SMOKE: 64 images, scratch, no gate)' if smoke else ''}", flush=True)
    ctl = _run_one(C, key, by[CONTROL[key]], "full", False, device, out_dir, smoke)
    ident = _run_one(C, key, nets[0], "none", True, device, out_dir, smoke)
    if not smoke:
        for what, d in (("control", ctl), ("identity", ident)):
            if abs(d["metric"] - d["committed"]) > REPRO_TOL:
                print(f"  ! the {what} does not reproduce ({d['metric']:.6f} against "
                      f"{d['committed']:.6f}); nothing else is measured", flush=True)
                return 1
    todo = [(n, a) for n in nets[1:] for a in ARMS]
    if smoke:
        todo = [(by[CONTROL[key]], "full"), (by[CONTROL[key]], "none")]
    for net, arm in todo:
        _run_one(C, key, net, arm, True, device, out_dir, smoke)
    print("  done", flush=True)
    return 0


def summary(key: str) -> int:
    import cell_jobs as C
    out_dir = OUT_ROOT / key
    rows = []
    for net in C.networks(key):
        for arm in (("none",) if net["cell"] is None else ARMS):
            d = strict_load(out_dir / f"{C.tag(net)}_{arm}.json")
            rows.append({k: d[k] for k in ("network", "cell", "plan_sha256", "arm", "param_red_pct",
                                           "mac_red_pct", "metric", "committed", "params",
                                           "correction")})
    ctl = strict_load(out_dir / f"{CONTROL[key].replace('/', '_')}_full_control.json")
    doc = {"_produced_by": "scripts/dense_matched_correction.py summary",
           "_warning": "MEASURED; re-run to regenerate, never edit", "model": key,
           "quantity": "evaluation-split score of each committed network after Optimal Brain "
                       "Compression's statistics correction (App. A.4): every normalisation's "
                       "output matched per channel to the dense network's mean and standard "
                       "deviation on one calibration batch, sequentially, folded into its affine "
                       "parameters; beside the committed score of the same arm uncorrected",
           "correction_batch": CORRECTION_BATCH, "reproduction_tolerance": REPRO_TOL,
           "control": {k: ctl[k] for k in ("network", "arm", "metric", "committed")},
           "rows": rows}
    out = diagnostics_dir(key) / "dense_matched_correction.json"
    write_json(out, doc)
    print(f"  wrote {out.relative_to(ROOT)} ({len(rows)} rows)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "summary"))
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--model", default=KEY, choices=sorted(CONTROL))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.model != KEY and not args.smoke:
        raise SystemExit("  ! only YOLO-NAS-Pose-N is measured; another network is a smoke test")
    return run(args.model, args.device, args.smoke) if args.step == "run" else summary(args.model)


if __name__ == "__main__":
    raise SystemExit(main())
