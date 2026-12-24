"""
===============================================================================
File:               pruned_smaller_inputs.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The pruned detectors run at a smaller input, against feeding the dense
                    network fewer pixels (`smaller_inputs.py`).

                    Each network is the committed cell's, cut and repaired by the solve at
                    the native size; only its evaluation runs at another side. The plan is
                    neither chosen nor repaired again.

                    Three steps, one configuration per process:
                      evaluate  a control at the native side first, which must reproduce the
                                committed score within REPRO_TOL; then every allocated cell
                                of both objectives at each smaller side.
                      count     the multiply-accumulates at each side. The native count must
                                equal `mac_costs.json`'s.
                      table     the two joined, with the dense network at each side, into
                                `results_final/cross_model/derived_tables/
                                pruned_smaller_inputs.json` and the appendix table.
                    A relaunch measures only what is absent from
                    `outputs/pruned_smaller_inputs/`.

Usage (from thesis/):
    python scripts/pruned_smaller_inputs.py evaluate --device cuda
    python scripts/pruned_smaller_inputs.py count
    python scripts/pruned_smaller_inputs.py table
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "scripts"))

from networks.smaller_inputs import SIDES  # noqa: E402
from suture.utils.jsonio import strict_load, write_json  # noqa: E402
from thesis.results_layout import cross_dir  # noqa: E402

CONTROL = {"yolo_nas_pose_n": "params/budget_5.0", "rfdetr_large": "params/budget_1.5"}
NATIVE = {"yolo_nas_pose_n": 640, "rfdetr_large": 704}
REPRO_TOL = 1e-3
OUT = ROOT / "outputs" / "pruned_smaller_inputs"
SMOKE_OUT = ROOT / "outputs" / "smoke" / "pruned_smaller_inputs"
SMOKE_SAMPLES = 32
TABLE = cross_dir("derived_tables") / "pruned_smaller_inputs.json"
TEX = ROOT / "latex" / "sections" / "generated" / "app_smaller_inputs.tex"


class _One:
    item = None

    def put(self, x):
        self.item = x


def _worker(job: dict, queue) -> None:
    """The registry's cell worker, its one evaluation run at `job['_input_px']`."""
    from suture.adapters import registry
    registry._bootstrap()
    try:
        import dataclasses
        import functools
        spec = registry.get(job["model"])
        registry.register(dataclasses.replace(
            spec, evaluate=functools.partial(spec.evaluate, input_px=job["_input_px"])))
        box = _One()
        registry._worker_main(job, box)
        res = box.item
        if res["ok"]:
            res.pop("consumers", None)
        queue.put(res)
    except Exception:  # noqa: BLE001 — reported through the queue
        queue.put({"ok": False, "tb": traceback.format_exc()})


def _evaluate_one(C, key, net, px, device, out_dir, smoke) -> dict:
    from suture.utils.isolated_runner import _run_in_fresh_process
    name = f"{C.tag(net)}_{px}"
    path = out_dir / key / f"{name}.json"
    if path.is_file():
        print(f"  {key} {name:<28} kept", flush=True)
        return strict_load(path)
    kw = dict(C.cell_kwargs(net, device), arm="full", cost=False)
    if smoke:
        kw["max_samples"] = SMOKE_SAMPLES
    job, timeout = C.capture_job(key, **kw)
    job["_input_px"] = px
    t0 = time.time()
    res = _run_in_fresh_process(_worker, (job,), timeout, f"{key} {name}")
    committed, params = C.committed(key, net, "full")
    if res["params"] != params:
        raise SystemExit(f"  ! {key} {name}: {res['params']} parameters, the cell measured "
                         f"{params}; not the cell's network")
    if res["extra"].get("input_px") != px:
        raise SystemExit(f"  ! {key} {name}: the adapter reports input_px "
                         f"{res['extra'].get('input_px')}, not {px}")
    doc = {"model": key, "network": net["name"], "cell": net["cell"],
           "plan_sha256": net["plan_sha256"], "arm": "full", "input_px": px,
           "metric": res["metric"], "committed_native": committed, "params": res["params"],
           "param_red_pct": net["param_red_pct"], "mac_red_pct_native": net["mac_red_pct"],
           "n_images": res["n_images"], "eval_split": res["eval_split"],
           "timings": res["timings"], "seconds": round(time.time() - t0, 1),
           "device": device, "smoke": smoke}
    write_json(path, doc)
    print(f"  {key} {name:<28} {res['metric']:.6f}  (native {committed:.6f}, "
          f"{doc['seconds']:.0f} s)", flush=True)
    return doc


def evaluate(device: str, smoke: bool, models: list[str]) -> int:
    import cell_jobs as C
    out_dir = SMOKE_OUT if smoke else OUT
    bad = 0
    for key in models:
        nets = {n["name"]: n for n in C.networks(key)}
        print(f"=== {key}: {len(nets) - 1} allocated cells at {SIDES[key]} px"
              f"{' (SMOKE)' if smoke else ''}", flush=True)
        ctl = _evaluate_one(C, key, nets[CONTROL[key]], NATIVE[key], device, out_dir, smoke)
        if not smoke and abs(ctl["metric"] - ctl["committed_native"]) > REPRO_TOL:
            print(f"  ! {key}: the native control does not reproduce its cell; "
                  "this detector is not measured", flush=True)
            bad += 1
            continue
        todo = [(n, px) for n in nets.values() if n["cell"] for px in SIDES[key]]
        if smoke:
            todo = [(nets[CONTROL[key]], SIDES[key][-1])]
        for net, px in todo:
            _evaluate_one(C, key, net, px, device, out_dir, smoke)
    print("  done" if not bad else f"  {bad} detector(s) not measured", flush=True)
    return 1 if bad else 0


# ---------------------------------------------------------------------------
# count: one network at one side per process, as mac_table counts the native side
# ---------------------------------------------------------------------------
def _count_child(key: str, objective: str, cell: str, px: int) -> int:
    import gc
    import cell_jobs as C
    from suture.adapters import registry as R
    from suture.utils.flops import aten_macs
    mt, fv = C.script("mac_table"), C.script("fill_variant_matrix")
    family = "allocated" if objective == "params" else "allocated_macs"
    entry = next(e for e in mt._points(key, family) if str(e["cell"].relative_to(ROOT)) == cell)
    model, plan_path, seed, red = mt._pruned_model(key, R.get(key), entry, fv, "cpu")
    got = aten_macs(model, (1, 3, px, px), "cpu")
    mt._check_composition(key, got)
    stamp = json.loads((entry["cell"] / "cell.json").read_text())
    write_json(OUT / key / f"count_{objective}_{entry['cell'].name}_{px}.json",
               {"model": key, "objective": objective, "cell": cell,
                "plan_sha256": stamp["plan_sha256"], "input_px": px,
                "input_size": [1, 3, px, px], "macs": got["total"],
                "params": int(sum(p.numel() for p in model.parameters())),
                "param_red_pct": red})
    del model
    gc.collect()
    return 0


def count(models: list[str]) -> int:
    import cell_jobs as C
    dense = strict_load(cross_dir("derived_tables") / "mac_costs.json")["models"]
    bad = 0
    for key in models:
        nets = [n for n in C.networks(key) if n["cell"]]
        firsts = {next(n["name"] for n in nets if n["objective"] == o) for o in ("params", "macs")}
        todo = [(n, px) for n in nets for px in SIDES[key]]
        todo += [(n, NATIVE[key]) for n in nets if n["name"] in firsts]
        for net, px in todo:
            path = OUT / key / f"count_{net['objective']}_{Path(net['cell']).name}_{px}.json"
            if not path.is_file():
                p = subprocess.run([sys.executable, "-u", __file__, "_count", key,
                                    net["objective"], net["cell"], str(px)],
                                   capture_output=True, text=True)
                if p.returncode != 0:
                    print(f"  ! {key} {net['name']} @{px}: FAILED\n{p.stdout}{p.stderr}")
                    return 1
            got = strict_load(path)
            print(f"  {key} {net['name']:<22} @{px}: {got['macs'] / 1e9:8.4f} G", flush=True)
            if px == NATIVE[key]:
                pkey = "points" if net["objective"] == "params" else "points_macs"
                want = next(p for p in dense[key][pkey] if p["cell"] == net["cell"])
                ok = want["macs"] == got["macs"] and want["plan_sha256"] == got["plan_sha256"]
                bad += not ok
                print(f"    gate: native count {got['macs']:,} against mac_costs.json "
                      f"{want['macs']:,} -> {'REPRODUCES' if ok else 'MISMATCH'}", flush=True)
    return 1 if bad else 0


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------
def table(models: list[str]) -> int:
    """Every allocated network at every side: its multiply-accumulates removed
    against the dense network at the native side, and its score; beside the
    dense network at the same sides. A point is dominated when another measured
    point of the same detector, at any side, removes at least as many
    multiply-accumulates at a score at least as high, strictly better in one."""
    import cell_jobs as C
    dense_doc = strict_load(cross_dir("derived_tables") / "smaller_inputs.json")["models"]
    mac = strict_load(cross_dir("derived_tables") / "mac_costs.json")["models"]
    doc = {"_produced_by": "scripts/pruned_smaller_inputs.py table",
           "_warning": "DERIVED. Regenerate, never edit.",
           "quantity": "each allocated network repaired by the solve at the native side and "
                       "evaluated at each side; multiply-accumulates (flops.aten_macs) "
                       "removed against the dense network at the native side",
           "models": {}}
    for key in models:
        base = mac[key]["macs_dense"]
        pts = []
        for s in dense_doc[key]["sides"]:
            pts.append({"kind": "dense", "objective": None, "cell": None,
                        "input_px": s["input_px"], "param_red_pct": 0.0,
                        "mac_red_pct": s["mac_red_pct"], "metric": s["metric"]})
        for net in (n for n in C.networks(key) if n["cell"]):
            native = next(p for p in mac[key]["points" if net["objective"] == "params"
                                              else "points_macs"] if p["cell"] == net["cell"])
            pts.append({"kind": "pruned", "objective": net["objective"], "cell": net["cell"],
                        "input_px": NATIVE[key], "param_red_pct": net["param_red_pct"],
                        "mac_red_pct": native["mac_red_pct"],
                        "metric": C.committed(key, net, "full")[0]})
            for px in SIDES[key]:
                e = strict_load(OUT / key / f"{C.tag(net)}_{px}.json")
                c = strict_load(OUT / key / f"count_{net['objective']}_{Path(net['cell']).name}_{px}.json")
                if e["plan_sha256"] != c["plan_sha256"] or e["plan_sha256"] != net["plan_sha256"]:
                    raise SystemExit(f"  ! {key} {net['name']} @{px}: evaluation and count "
                                     "name different plans")
                pts.append({"kind": "pruned", "objective": net["objective"], "cell": net["cell"],
                            "input_px": px, "param_red_pct": net["param_red_pct"],
                            "mac_red_pct": round(100.0 * (1 - c["macs"] / base), 3),
                            "metric": round(e["metric"], 6)})
        for p in pts:
            p["dominated"] = any(q is not p and q["mac_red_pct"] >= p["mac_red_pct"]
                                 and q["metric"] >= p["metric"]
                                 and (q["mac_red_pct"] > p["mac_red_pct"] or q["metric"] > p["metric"])
                                 for q in pts)
        doc["models"][key] = {"native_px": NATIVE[key], "macs_dense_native": base, "points": pts}
    write_json(TABLE, doc)
    L = ["# Allocated operating points at a smaller input", "",
         "DERIVED by `scripts/pruned_smaller_inputs.py table`; regenerate, never edit. The solve's "
         "network of each allocated cell at each side, and the dense network; multiply-accumulates "
         "removed against the dense network at the native side. `*` marks a point another point "
         "of the same detector dominates.", ""]
    for key, rec in doc["models"].items():
        L += [f"## {key}", "", "| kind | objective | cell | input | params removed | MACs removed | score |",
              "|---|---|---|---|---|---|---|"]
        for p in sorted(rec["points"], key=lambda p: (p["kind"], p["objective"] or "", p["cell"] or "",
                                                     -p["input_px"])):
            L.append(f"| {p['kind']} | {p['objective'] or ''} | {Path(p['cell']).name if p['cell'] else ''} "
                     f"| {p['input_px']} | {p['param_red_pct']:.3f} % | {p['mac_red_pct']:.3f} % "
                     f"| {p['metric']:.6f}{' *' if p['dominated'] else ''} |")
        L.append("")
    TABLE.with_suffix(".md").write_text("\n".join(L) + "\n")
    TEX.write_text(_tex(doc, dense_doc))
    print(f"  wrote {TABLE.relative_to(ROOT)}, its .md and {TEX.relative_to(ROOT)}")
    return 0


def _tex(doc: dict, dense_doc: dict) -> str:
    """The appendix table: one row per network (the dense one, then each plan
    of each objective), its score and multiply-accumulates removed at each side."""
    pct = lambda x: f"${x:.3f}\\,\\%$"
    L = ["% Generated from the experiment results; do not edit by hand.", "",
         "\\subsection{Plans at a smaller input}", "\\label{app:smaller-inputs}", "",
         "Tables~\\ref{tab:app-smaller-yolonasposen} and~\\ref{tab:app-smaller-rfdetrlarge} "
         "list every allocated plan of both objectives on the two detectors, cut and repaired by "
         "the solve at the native input and run at the native side and at two smaller sides, beside the dense network at the same sides, on the evaluation "
         "split. Multiply-accumulates removed are counted against the dense network at the native "
         "side; the parameters removed do not depend on the side. A dagger marks a point that "
         "another point of the same detector, at any side and under either objective, dominates "
         "on the plane of multiply-accumulates removed and score.", ""]
    for key, rec in doc["models"].items():
        sides = sorted({p["input_px"] for p in rec["points"]}, reverse=True)
        by = {}
        for p in rec["points"]:
            by.setdefault((p["kind"], p["objective"], p["cell"]), {})[p["input_px"]] = p
        order = sorted(by, key=lambda k: (k[0] != "dense", k[1] != "params",
                                          by[k][sides[0]]["param_red_pct"]))
        head = " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{px} px}}}}" for px in sides)
        rules = "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(sides)))
        L += ["\\begin{table}[!ht]", "\\centering\\small", "\\setlength{\\tabcolsep}{4pt}",
              "\\begin{tabular}{@{}lr" + "rr" * len(sides) + "@{}}", "\\toprule",
              f" & & {head} \\\\", rules,
              "\\textbf{Objective} & \\textbf{\\shortstack[r]{Params\\\\removed}}"
              + " & \\textbf{\\shortstack[r]{MACs\\\\removed}} & \\textbf{Score}" * len(sides)
              + " \\\\", "\\midrule"]
        last = None
        for k in order:
            kind, obj = k[0], k[1]
            group = "dense" if kind == "dense" else obj
            if last is not None and group != last:
                L.append("\\addlinespace")
            label = {"dense": "dense network", "params": "parameters",
                     "macs": "multiply-accumulates"}[group] if group != last else ""
            last = group
            row = [label, pct(by[k][sides[0]]["param_red_pct"])]
            for px in sides:
                p = by[k][px]
                row += [pct(p["mac_red_pct"]),
                        f"${p['metric']:.4f}" + ("^\\dagger" if p["dominated"] else "") + "$"]
            L.append(" & ".join(row) + " \\\\")
        name = dense_doc[key]["display_name"]
        L += ["\\bottomrule", "\\end{tabular}",
              f"\\caption{{{name}: every allocated plan and the dense network at the native "
              f"side and at two smaller sides, {dense_doc[key]['measure']} after the solve.}}",
              f"\\label{{tab:app-smaller-{key.replace('_', '')}}}", "\\end{table}", ""]
    return "\n".join(L)


def main() -> int:
    if len(sys.argv) == 6 and sys.argv[1] == "_count":
        _, _, key, objective, cell, px = sys.argv
        return _count_child(key, objective, cell, int(px))
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("evaluate", "count", "table"))
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--model", action="append", choices=sorted(SIDES))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    models = args.model or sorted(SIDES, key=lambda k: k != "yolo_nas_pose_n")
    if args.step == "evaluate":
        return evaluate(args.device, args.smoke, models)
    return count(models) if args.step == "count" else table(models)


if __name__ == "__main__":
    raise SystemExit(main())
