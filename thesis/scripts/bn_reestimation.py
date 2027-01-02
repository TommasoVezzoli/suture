"""
===============================================================================
File:               bn_reestimation.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        A network-wide statistics correction beside the repair, on
                    YOLO-NAS-Pose-N, the one detector with batch normalisation. After the
                    cut, with and without the solve, the running mean and variance of every
                    BatchNorm are estimated again on the calibration images, in one forward
                    pass of the cut network. No label is read.

                    The cell worker runs unchanged and only its evaluation is wrapped, so
                    the re-estimation comes after the cut and the repair. Each running
                    estimate is reset and accumulated as a cumulative average over the same
                    calibration batches (`momentum=None`).

                    In this order, one process each:
                      control   the representative operating point under the solve, with the
                                re-estimation off. It must reproduce the committed score
                                within REPRO_TOL, or nothing else runs.
                      dense     the dense network, re-estimated.
                      points    every allocated cell of both objectives, with no repair and
                                with the solve, re-estimated.
                    Results are written to `outputs/bn_reestimation/<model>/` as they land,
                    so a relaunch measures only what is absent; `summary` gathers them into
                    `results_final/<model>/diagnostics/bn_reestimation.json`. `--smoke`
                    checks the code path on 64 images.

Usage (from thesis/):
    python scripts/bn_reestimation.py run --device cuda
    python scripts/bn_reestimation.py summary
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

from thesis.engine.jsonio import strict_load, write_json  # noqa: E402
from thesis.results_layout import diagnostics_dir  # noqa: E402

KEY = "yolo_nas_pose_n"
ARMS = ("none", "full")
#: The operating point of the representative table, per network. ResNet-20 is
#: here only so the code path can be tested on a CPU (`--model resnet20`).
CONTROL = {"yolo_nas_pose_n": "params/budget_5.0", "resnet20": "params/budget_1.0"}
REPRO_TOL = 1e-3
OUT_ROOT = ROOT / "outputs" / "bn_reestimation"
SMOKE_OUT = ROOT / "outputs" / "smoke" / "bn_reestimation"
SMOKE_SAMPLES = 64


class _One:
    """A queue that keeps the one item the cell worker puts."""
    item = None

    def put(self, x):
        self.item = x


def _reestimate(model, spec, job) -> dict:
    """Re-estimate every running-statistics norm of `model` on the cell's
    calibration draw: reset, cumulative average over the batches, eval again."""
    import torch
    from suture.utils import bn_stats

    calib = spec.calibrate(n_batches=job["calib_batches"], batch_size=job["calib_batch"],
                           seed=job["calib_seed"], device=job["device"])
    norms = [m for m in model.modules() if bn_stats.is_running_stats_norm(m)]
    if not norms:
        raise RuntimeError("no running-statistics normalisation to re-estimate")
    before = [(m.running_mean.clone(), m.running_var.clone()) for m in norms]
    saved = [m.momentum for m in norms]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    with torch.no_grad():
        for x in calib:
            model(x)
    for m, mom in zip(norms, saved):
        m.momentum = mom
        m.eval()
    bn_stats.assert_all_eval(model)
    shift = max(float(((m.running_mean - b[0]).abs() / (b[1].sqrt() + 1e-12)).max())
                for m, b in zip(norms, before))
    return {"n_norms": len(norms), "n_images": sum(int(x.shape[0]) for x in calib),
            "n_batches": len(calib),
            "max_mean_shift_in_old_std": shift}


def _worker(job: dict, queue) -> None:
    """The registry's cell worker, with its one evaluation preceded by the
    re-estimation when `job['_reestimate']` is set."""
    from thesis.engine import registry
    registry._bootstrap()
    try:
        import dataclasses
        spec = registry.get(job["model"])
        real, info = spec.evaluate, {}

        def evaluate(model, **kw):
            if job["_reestimate"]:
                info.update(_reestimate(model, spec, job))
            return real(model, **kw)

        registry.register(dataclasses.replace(spec, evaluate=evaluate))
        box = _One()
        registry._worker_main(job, box)
        res = box.item
        if res["ok"]:
            res.pop("consumers", None)
            res["reestimation"] = info or None
        queue.put(res)
    except Exception:  # noqa: BLE001 — reported through the queue
        queue.put({"ok": False, "tb": traceback.format_exc()})


def _run_one(C, key, net, arm: str, reestimate: bool, device: str, out_dir: Path,
             smoke: bool) -> dict:
    from thesis.engine.isolated_runner import _run_in_fresh_process
    name = f"{C.tag(net)}_{arm}{'' if reestimate else '_control'}"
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
    job["_reestimate"] = reestimate
    t0 = time.time()
    res = _run_in_fresh_process(_worker, (job,), timeout, f"{key} {name}")
    committed, params = C.committed(key, net, arm)
    doc = {"network": net["name"], "cell": net["cell"], "plan_sha256": net["plan_sha256"],
           "arm": arm if net["cell"] else "dense", "reestimated": reestimate,
           "metric": res["metric"], "committed": committed,
           "params": res["params"], "committed_params": params,
           "param_red_pct": net["param_red_pct"], "mac_red_pct": net["mac_red_pct"],
           "n_images": res["n_images"], "eval_split": res["eval_split"],
           "reestimation": res.get("reestimation"), "timings": res["timings"],
           "seconds": round(time.time() - t0, 1), "device": device, "smoke": smoke}
    if params is not None and res["params"] != params:
        raise SystemExit(f"  ! {name}: {res['params']} parameters, the cell measured {params}; "
                         "not the cell's network")
    write_json(path, doc)
    print(f"  {name:<34} {res['metric']:.6f}  (committed {committed:.6f}, "
          f"{doc['seconds']:.0f} s)", flush=True)
    return doc


def run(key: str, device: str, smoke: bool) -> int:
    C = _cell_jobs()
    nets = C.networks(key)
    by = {n["name"]: n for n in nets}
    out_dir = SMOKE_OUT / key if smoke else OUT_ROOT / key
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== {key}: BatchNorm re-estimation, {len(nets) - 1} allocated cells x {ARMS}"
          f"{' (SMOKE: 64 images, scratch, no gate)' if smoke else ''}", flush=True)
    ctl = _run_one(C, key, by[CONTROL[key]], "full", False, device, out_dir, smoke)
    if not smoke and abs(ctl["metric"] - ctl["committed"]) > REPRO_TOL:
        print(f"  ! the control does not reproduce its cell ({ctl['metric']:.6f} against "
              f"{ctl['committed']:.6f}); nothing else is measured", flush=True)
        return 1
    todo = [(nets[0], "none")] + [(n, a) for n in nets[1:] for a in ARMS]
    if smoke:
        todo = [(by[CONTROL[key]], "full")]
    for net, arm in todo:
        _run_one(C, key, net, arm, True, device, out_dir, smoke)
    print("  done", flush=True)
    return 0


def summary(key: str) -> int:
    C = _cell_jobs()
    out_dir = OUT_ROOT / key
    rows = []
    for net in C.networks(key):
        arms = ("none",) if net["cell"] is None else ARMS
        for arm in arms:
            d = strict_load(out_dir / f"{C.tag(net)}_{arm}.json")
            rows.append({k: d[k] for k in ("network", "cell", "plan_sha256", "arm",
                                           "param_red_pct", "mac_red_pct", "metric",
                                           "committed", "params", "reestimation")})
    ctl = strict_load(out_dir / f"{CONTROL[key].replace('/', '_')}_full_control.json")
    doc = {"_produced_by": "scripts/bn_reestimation.py summary",
           "_warning": "MEASURED; re-run to regenerate, never edit",
           "quantity": "evaluation-split OKS AP of each committed network after every "
                       "BatchNorm's running statistics are re-estimated on the cell's "
                       "calibration draw (cumulative average, one pass), beside the "
                       "committed score of the same arm without re-estimation",
           "model": key,
           "control": {k: ctl[k] for k in ("network", "arm", "metric", "committed")},
           "reproduction_tolerance": REPRO_TOL, "rows": rows}
    out = diagnostics_dir(key) / "bn_reestimation.json"
    write_json(out, doc)
    print(f"  wrote {out.relative_to(ROOT)} ({len(rows)} rows)")
    return 0


def _cell_jobs():
    sys.path.insert(0, str(ROOT / "scripts"))
    import cell_jobs
    return cell_jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "summary"))
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--model", default=KEY, choices=sorted(CONTROL))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.model != KEY and not args.smoke:
        raise SystemExit("  ! only YOLO-NAS-Pose-N is measured; another network is a smoke test")
    return (run(args.model, args.device, args.smoke) if args.step == "run"
            else summary(args.model))


if __name__ == "__main__":
    raise SystemExit(main())
