"""
===============================================================================
File:               smaller_inputs.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The dense detectors on a smaller input, the alternative to pruning that
                    needs no training: RF-DETR-Large at 576 and 512 px against its 704,
                    YOLO-NAS-Pose-N at 576 and 512 against its 640. Written under
                    `outputs/smaller_inputs/<model>/`.

                    Three steps, one configuration per process:
                      check     RF-DETR-Large's attention conversion at each smaller side,
                                and YOLO-NAS-Pose-N's preparation, which must not depend on
                                the side;
                      count     parameters and multiply-accumulates; the native count must
                                equal `mac_costs.json`'s;
                      evaluate  one evaluation per side, the native one first, which must
                                reproduce the dense score of the committed cells.

Usage (from thesis/):
    python scripts/smaller_inputs.py check
    python scripts/smaller_inputs.py count
    python scripts/smaller_inputs.py evaluate --device cuda
    python scripts/smaller_inputs.py table
===============================================================================
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from networks.smaller_inputs import SIDES, name_of  # noqa: E402
from suture.utils.jsonio import strict_load, write_json  # noqa: E402
from thesis.results_layout import (allocated_dir, cross_dir,  # noqa: E402
                                        ladder_csv_name)

OUT = ROOT / "outputs" / "smaller_inputs"
LOG = ROOT / "logs" / "smaller_inputs.log"
MODULE = "networks.smaller_inputs"


def _native(key: str) -> int:
    from suture.adapters import registry as R
    return int(R.get(key).input_size[-1])


def _sides(key: str) -> list[int]:
    return [_native(key), *SIDES[key]]


def _spec_name(key: str, px: int) -> str:
    return key if px == _native(key) else name_of(key, px)


def _log(line: str) -> None:
    line = f"{time.strftime('%F %T')}  {line}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------------------
# check: one configuration per process
# ---------------------------------------------------------------------------
def _check_one(key: str, px: int) -> dict:
    import torch
    if key == "rfdetr_large":
        from networks.rfdetr_large import adapter as rfdetr
        from networks.rfdetr_large.boxes import build_rfdetr
        from suture.algo.attention import convert_attention
        model = build_rfdetr(rfdetr.CONFIG, weights=rfdetr.WEIGHTS, device="cpu").eval()
        probe = torch.randn(1, 3, px, px, generator=torch.Generator().manual_seed(0))
        rep = convert_attention(model, probe)          # raises above its tolerance
        return {"model": key, "input_px": px, "check": "attention conversion on a "
                f"{px} px probe, the build's own gate (rtol 1e-2)",
                "converted": rep["converted"], "rel_diff": rep["rel_diff"], "ok": True}
    from networks.yolo_nas_pose_n import adapter as yolo_nas
    from networks.yolo_nas_pose_n.runner import load_yolo_pose_n
    ref = yolo_nas.build(device="cpu")
    at = load_yolo_pose_n(device="cpu", input_size=px, verbose=False).eval()
    sa, sb = ref.state_dict(), at.state_dict()
    same = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    def flat(o):
        if torch.is_tensor(o):
            return [o]
        if isinstance(o, (list, tuple)):
            return [t for item in o for t in flat(item)]
        if isinstance(o, dict):
            return [t for item in o.values() for t in flat(item)]
        return []

    with torch.inference_mode():
        x = torch.randn(1, 3, px, px, generator=torch.Generator().manual_seed(0))
        a, b = flat(ref(x)), flat(at(x))
    if not a or len(a) != len(b):
        raise SystemExit(f"  ! the two builds returned {len(a)} and {len(b)} tensors")
    outs = list(zip(a, b))
    diff = max(float((a - b).abs().max()) for a, b in outs) if outs else None
    return {"model": key, "input_px": px,
            "check": "the 640 px build against one prepared at this side: state and output",
            "state_identical": bool(same), "max_abs_output_diff": diff,
            "ok": bool(same) and diff == 0.0}


# ---------------------------------------------------------------------------
# count: exactly mac_table's dense pass, at a given side
# ---------------------------------------------------------------------------
def _mac_table():
    sp = importlib.util.spec_from_file_location("mac_table", ROOT / "scripts" / "mac_table.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _count_one(key: str, px: int) -> dict:
    import gc
    from suture.adapters import registry as R
    from suture.utils.flops import aten_macs, count_params
    rspec = R.get(key)                       # the native build, as mac_table builds it
    model = rspec.build(device="cpu")
    model.eval()
    got = aten_macs(model, (1, 3, px, px), "cpu")
    _mac_table()._check_composition(key, got)
    out = {"model": key, "input_px": px, "input_size": [1, 3, px, px],
           "macs": got["total"], "macs_by_op": {k: v for k, v in got.items() if k != "total"},
           "params": int(count_params(model))}
    del model
    gc.collect()
    return out


def _child(step: str, key: str, px: int) -> None:
    """Run one configuration of `step` in a fresh interpreter, durable on disk."""
    path = OUT / key / f"{step}_{px}.json"
    if path.is_file():
        if not strict_load(path).get("ok", True):
            _log(f"{step:<8} {key}@{px}: FAILED earlier and kept as evidence "
                 f"({path.relative_to(ROOT)}); not re-run")
            raise SystemExit(1)
        _log(f"{step:<8} {key}@{px}: already measured, kept ({path.relative_to(ROOT)})")
        return
    p = subprocess.run([sys.executable, "-u", __file__, f"_{step}", key, str(px)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        _log(f"{step:<8} {key}@{px}: FAILED\n{p.stdout}{p.stderr}")
        raise SystemExit(1)
    _log(f"{step:<8} {key}@{px}: ok -> {path.relative_to(ROOT)}")


def _gate_count() -> int:
    dense = strict_load(cross_dir("derived_tables") / "mac_costs.json")["models"]
    bad = 0
    for key in SIDES:
        n = _native(key)
        got = strict_load(OUT / key / f"count_{n}.json")
        want_m, want_p = dense[key]["macs_dense"], dense[key]["params_dense"]
        ok = got["macs"] == want_m and got["params"] == want_p
        bad += not ok
        _log(f"gate     {key} native {n} px: macs {got['macs']:,} vs {want_m:,}, params "
             f"{got['params']:,} vs {want_p:,} -> {'REPRODUCES' if ok else 'MISMATCH'}")
        for px in SIDES[key]:
            c = strict_load(OUT / key / f"count_{px}.json")
            _log(f"         {key} {px} px: macs {c['macs']:,} "
                 f"({100 * (1 - c['macs'] / got['macs']):.3f} % below native), "
                 f"params {c['params']:,}")
    return bad


# ---------------------------------------------------------------------------
# evaluate: one fresh-process cell per side, the native control first
# ---------------------------------------------------------------------------
def _committed_dense(key: str) -> float:
    vals = set()
    for path in glob.glob(str(allocated_dir(key) / "budget_*" / ladder_csv_name(key))):
        with open(path, newline="") as fh:
            vals |= {float(r["baseline"]) for r in csv.DictReader(fh)}
    if len(vals) != 1:
        raise SystemExit(f"  ! {key}: the committed cells hold {sorted(vals)} as the dense "
                         "reference, not one value")
    return vals.pop()


def _evaluate(device: str) -> int:
    from suture.adapters import registry as R
    mismatches = 0
    for key in SIDES:
        ref = _committed_dense(key)
        for px in _sides(key):
            path = OUT / key / f"evaluate_{px}.json"
            if path.is_file():
                _log(f"evaluate {key}@{px}: already measured, kept")
                continue
            t0 = time.time()
            res = R.run_cell_in_fresh_process(
                _spec_name(key, px), plan=None, metric="obc_greedy",
                ridge_form="relative", device=device, cost=False,
                adapter_module=MODULE)
            doc = {"model": key, "input_px": px, "native_px": _native(key),
                   "spec": _spec_name(key, px), "device": device,
                   "seconds": round(time.time() - t0, 1),
                   **{k: res[k] for k in ("metric_name", "metric", "n_images", "eval_split",
                                          "eval_split_name", "params", "timings", "extra")}}
            if px == _native(key):
                doc["committed_dense_reference"] = ref
                doc["reproduces_committed_dense"] = round(res["metric"], 6) == ref
                mismatches += not doc["reproduces_committed_dense"]
            write_json(path, doc)
            _log(f"evaluate {key}@{px}: {res['metric_name']} {res['metric']:.6f} on "
                 f"{res['n_images']} images, params {res['params']:,}, {doc['seconds']:.0f} s"
                 + (f"; committed dense {ref} -> "
                    f"{'REPRODUCES' if doc['reproduces_committed_dense'] else 'MISMATCH'}"
                    if px == _native(key) else ""))
    return mismatches


# ---------------------------------------------------------------------------
# table: the measurements beside the pruned operating points, on the MAC plane
# ---------------------------------------------------------------------------
TABLE = cross_dir("derived_tables") / "smaller_inputs.json"


def _table(out: Path) -> int:
    """Every side's totals and score, and which pruned points (both objectives,
    the solve's score, `objective_points.json`) a smaller input dominates on the
    plane of multiply-accumulates removed. Measured points only: nothing is
    interpolated, and a smaller input removes no parameter, so the parameter
    plane is not compared."""
    op = strict_load(cross_dir("derived_tables") / "objective_points.json")["models"]
    doc = {"_produced_by": "scripts/smaller_inputs.py table",
           "_warning": "DERIVED. Regenerate, never edit.",
           "quantity": "each detector's dense checkpoint at its native and two smaller input "
                       "sides: parameters, multiply-accumulates (flops.aten_macs), evaluation-"
                       "split score; and the pruned operating points it dominates on the plane "
                       "of multiply-accumulates removed against the solve's score",
           "models": {}}
    for key in SIDES:
        n = _native(key)
        base_m = strict_load(OUT / key / f"count_{n}.json")["macs"]
        base_s = strict_load(OUT / key / f"evaluate_{n}.json")["metric"]
        sides = []
        for px in _sides(key):
            c, e = strict_load(OUT / key / f"count_{px}.json"), strict_load(OUT / key / f"evaluate_{px}.json")
            if c["params"] != e["params"]:
                raise SystemExit(f"  ! {key}@{px}: the count and the evaluation hold different "
                                 "parameter counts; not one network")
            sides.append({"input_px": px, "params": c["params"], "macs": c["macs"],
                          "mac_red_pct": round(100.0 * (1 - c["macs"] / base_m), 3),
                          "metric": round(e["metric"], 6),
                          "loss_pp": round(100.0 * (base_s - e["metric"]), 4),
                          "n_images": e["n_images"]})
        small = [s for s in sides if s["input_px"] != n]
        pruned, summary = [], {}
        for obj in ("params", "macs"):
            pts = op[key].get(obj, [])
            for p in pts:
                x, y = p["mac_red_pct"], p["metric"]["full"]
                by = [s["input_px"] for s in small if s["mac_red_pct"] >= x and s["metric"] >= y
                      and (s["mac_red_pct"] > x or s["metric"] > y)]
                pruned.append({"objective": obj, "cell": p["cell"], "plan_sha256": p["plan_sha256"],
                               "param_red_pct": p["param_red_pct"], "mac_red_pct": x,
                               "solve_metric": y, "dominated_by_input_px": by})
            mine = [q for q in pruned if q["objective"] == obj]
            summary[obj] = {"n_points": len(mine),
                            "n_dominated": sum(bool(q["dominated_by_input_px"]) for q in mine),
                            "not_dominated": [[q["cell"], q["mac_red_pct"], q["solve_metric"]]
                                              for q in mine if not q["dominated_by_input_px"]]}
        doc["models"][key] = {"display_name": op[key]["display_name"], "measure": op[key]["measure"],
                              "native_px": n, "sides": sides, "pruned": pruned,
                              "dominance_on_mac_plane": summary}
    write_json(out, doc)
    L = ["# The same checkpoints at a smaller input", "",
         "DERIVED by `scripts/smaller_inputs.py table`; regenerate, never edit. Dense networks, "
         "evaluation split; multiply-accumulates by `flops.aten_macs`; pruned points are the "
         "solve's score at every allocated point of both objectives (`objective_points.json`).", ""]
    for key, rec in doc["models"].items():
        L += [f"## {rec['display_name']} ({rec['measure']})", "",
              "| input (px) | parameters | multiply-accumulates | removed | score | loss (pp) |",
              "|---|---|---|---|---|---|"]
        for s in rec["sides"]:
            L.append(f"| {s['input_px']} | {s['params']:,} | {s['macs']:,} | {s['mac_red_pct']:.3f} % "
                     f"| {s['metric']:.6f} | {s['loss_pp']:.2f} |")
        L.append("")
        for obj, sm in rec["dominance_on_mac_plane"].items():
            L.append(f"- {obj} objective: {sm['n_dominated']} of {sm['n_points']} pruned points "
                     f"dominated by a smaller input; not dominated: "
                     + (", ".join(f"`{c}` ({x:.3f} %, {y:.6f})" for c, x, y in sm["not_dominated"])
                        or "none"))
        L.append("")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print(f"  wrote {out} and its .md")
    return 0


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] in ("_check", "_count"):
        _, step, key, px = sys.argv
        import networks.smaller_inputs  # noqa: F401  registers the specs
        out = (_check_one if step == "_check" else _count_one)(key, int(px))
        write_json(OUT / key / f"{step[1:]}_{px}.json", out)
        return 0 if out.get("ok", True) else 1
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("check", "count", "evaluate", "table"))
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--out", default=str(TABLE), help="table: where to write")
    args = ap.parse_args()
    if args.step == "table":
        return _table(Path(args.out))
    if args.step == "evaluate":
        return 1 if _evaluate(args.device) else 0
    for key in SIDES:
        for px in (SIDES[key] if args.step == "check" else _sides(key)):
            _child(args.step, key, px)
    return 1 if args.step == "count" and _gate_count() else 0


if __name__ == "__main__":
    raise SystemExit(main())
