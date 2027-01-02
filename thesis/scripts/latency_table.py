"""
===============================================================================
File:               latency_table.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The latency table: each detector, dense and at every allocated point,
                    on the GPU and on the CPU, with its speed-up over the dense network.
                    Writes results_final/cross_model/derived_tables/latency.json and .md.
                    Nothing is timed here.

                    GPU: `gpu_speedup.py`, PyTorch, each network against a dense one in the
                    same process, at batch 32; batch 1 and the kernel time go to the
                    appendix. CPU: `latency.py`, ONNX Runtime at batch 1, against the mean of
                    the first and last dense timings.

                    The table is refused if a graph does not reproduce its network, if the
                    dense time drifts by more than 2 % on the CPU, if a dense network against
                    itself is more than 1 % from 1 on the GPU, or if the two readouts
                    disagree on a plan, a parameter count or an operation count.

                    "Time saved per share of MACs removed" is (1 - 1/speed-up) over the
                    share of MACs removed, as a median over the points. The Spearman
                    coefficients are descriptive.

Usage (from thesis/):
    python scripts/latency_table.py
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from scipy.stats import spearmanr  # noqa: E402

from thesis.engine.jsonio import write_json  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    DETECTORS, cross_dir, gpu_speedup_path, latency_path, spec,
)

OUT = cross_dir("derived_tables") / "latency.json"
GENERATED = ROOT / "latex" / "sections" / "generated"
TEX, APP_TEX = GENERATED / "res_latency_table.tex", GENERATED / "app_latency_tables.tex"
OBJECTIVE = {"params": "parameters", "macs": "MACs"}
# setting -> (label, the readout's mode); the first is the body's GPU figure
GPU = {"gpu_b32": ("GPU, batch 32", "eager:32"), "gpu_b1": ("GPU, batch 1", "eager:1"),
       "gpu_kernels_b1": ("GPU kernels alone, batch 1", "kernels:1")}
SETTINGS = {**{k: v[0] for k, v in GPU.items()}, "cpu_b1": "CPU, batch 1"}
MAX_DRIFT_PCT = 2.0
MAX_NOISE = 0.01


def table(key: str) -> dict:
    lat = json.loads(latency_path(key).read_text())["networks"]
    gs = json.loads(gpu_speedup_path(key).read_text())["networks"]
    failing = sorted(n for n, r in lat.items() if not r.get("graph_matches"))
    if failing:
        raise SystemExit(f"  ! {key}: graph_matches is false for {failing}; refusing.")
    a, b = lat["dense"]["ort_cpu"]["median_ms"], lat["dense_repeat"]["ort_cpu"]["median_ms"]
    cpu_ref, drift = (a + b) / 2, 100.0 * (b - a) / a
    if abs(drift) > MAX_DRIFT_PCT:
        raise SystemExit(f"  ! {key}: the CPU dense time drifted {drift:+.2f} % over the run, "
                         f"above {MAX_DRIFT_PCT} %; the speed-ups are not comparable.")
    for n, g in gs.items():
        for _, mode in GPU.values():
            if "error" in g["modes"].get(mode, {"error": "missing"}):
                raise SystemExit(f"  ! {key} {n}: GPU mode {mode} "
                                 f"{g['modes'].get(mode, {}).get('error', 'missing')}")
    noise = {mode: gs["dense"]["modes"][mode]["speedup"] for _, mode in GPU.values()}
    if any(abs(v - 1.0) > MAX_NOISE for v in noise.values()):
        raise SystemExit(f"  ! {key}: dense against dense reads {noise}, further than "
                         f"{MAX_NOISE:.0%} from 1; the GPU instrument is not quiet enough.")
    names = sorted(n for n in lat if n not in ("dense", "dense_repeat"))
    if names != sorted(n for n in gs if n != "dense"):
        raise SystemExit(f"  ! {key}: the two readouts time different networks.")

    points = []
    for n in names:
        r, g = lat[n], gs[n]
        for k in ("plan_sha256", "mac_red_pct", "param_red_pct", "params"):
            if r[k] != g[k]:
                raise SystemExit(f"  ! {key} {n}: {k} is {r[k]} on the CPU and {g[k]} on the "
                                 f"GPU; not the same network.")
        row = {"network": n, "objective": r["objective"], "cell": r["cell"],
               "plan_sha256": r["plan_sha256"], "param_red_pct": r["param_red_pct"],
               "mac_red_pct": r["mac_red_pct"], "cpu_retimed": bool(r.get("remeasured")),
               "cpu_b1": {"ms_per_image": r["ort_cpu"]["median_ms"],
                          "speedup": cpu_ref / r["ort_cpu"]["median_ms"]}}
        for setting, (_, mode) in GPU.items():
            m = g["modes"][mode]
            row[setting] = {"ms_per_image": m["net_ms_per_image"], "speedup": m["speedup"],
                            "speedup_p10": m["speedup_p10"], "speedup_p90": m["speedup_p90"]}
        points.append(row)
    points.sort(key=lambda p: (p["objective"], p["mac_red_pct"]))

    dense_ms = {"cpu_b1": cpu_ref, **{s: gs["dense"]["modes"][mode]["dense_ms_per_image"]
                                      for s, (_, mode) in GPU.items()}}
    macs = [p["mac_red_pct"] for p in points]
    params = [p["param_red_pct"] for p in points]
    summary = {}
    for s, label in SETTINGS.items():
        sp = [p[s]["speedup"] for p in points]
        summary[s] = {
            "label": label, "dense_ms_per_image": dense_ms[s],
            "speedup_min": min(sp), "speedup_max": max(sp),
            "time_saved_per_mac_share_median": statistics.median(
                (1.0 - 1.0 / v) / (m / 100.0) for v, m in zip(sp, macs)),
            "spearman_speedup_vs_macs": float(spearmanr(macs, sp).statistic),
            "spearman_speedup_vs_params": float(spearmanr(params, sp).statistic)}
    kernels = gs["dense"]["modes"]["kernels:1"]["kernels_per_call"]["dense"]
    genv, cenv = gs["dense"]["environment"], lat["dense"]["environment"]
    gp = json.loads(gpu_speedup_path(key).read_text())["protocol"]
    cpu_warmup, cpu_timed = json.loads(latency_path(key).read_text())["protocol"][
        "cpu_warmup_timed"]
    return {"display_name": spec(key)["display"], "n_points": len(points),
            "environment": {"gpu": genv.get("gpu"), "torch": genv.get("torch_version"),
                            "cpu": cenv.get("cpu"), "logical_cpus": cenv.get("logical_cpus"),
                            "onnxruntime": lat["dense"]["ort_cpu"]["ort_version"]},
            "protocol": {"gpu_warmup_calls": gp["warmup_calls"], "gpu_rounds": gp["rounds"],
                         "cpu_warmup_calls": cpu_warmup, "cpu_timed_calls": cpu_timed},
            "cpu_drift_pct": drift, "gpu_dense_against_dense": noise,
            "gpu_kernels_per_call_dense": kernels,
            "summary": summary, "points": points}


def markdown(doc: dict) -> str:
    L = ["# Latency, dense and at every allocated point", "",
         "Generated by `scripts/latency_table.py`; never edited by hand. GPU: PyTorch, strict "
         "fp32, each network against a dense one in the same process (`scripts/gpu_speedup.py`). "
         "CPU: ONNX Runtime, batch 1 (`scripts/latency.py`). Speed-up = dense / network.", ""]
    for t in doc["models"].values():
        e = t["environment"]
        L += [f"## {t['display_name']}", "",
              f"{e['gpu']}, torch {e['torch']}; {e['cpu']} ({e['logical_cpus']} logical CPUs), "
              f"ONNX Runtime {e['onnxruntime']}. CPU dense drift {t['cpu_drift_pct']:+.2f} %; GPU "
              f"dense against dense " + ", ".join(f"{m} x{v:.3f}" for m, v in
                                                   t["gpu_dense_against_dense"].items())
              + f"; {t['gpu_kernels_per_call_dense']:.0f} GPU kernels per dense forward.", ""]
        for s in t["summary"].values():
            L.append(f"- **{s['label']}**: dense {s['dense_ms_per_image']:.2f} ms per image; "
                     f"speed-up {s['speedup_min']:.3f} to {s['speedup_max']:.3f}; time saved per "
                     f"share of MACs removed, median {s['time_saved_per_mac_share_median']:.2f}; "
                     f"Spearman with MACs removed {s['spearman_speedup_vs_macs']:+.2f}, with "
                     f"parameters removed {s['spearman_speedup_vs_params']:+.2f}.")
        L += ["", "| network | MACs removed | parameters removed | "
              + " | ".join(f"{label}, ms per image / speed-up" for label in SETTINGS.values())
              + " |", "|---|---:|---:|" + "---:|" * len(SETTINGS)]
        for p in t["points"]:
            mark = " (re-timed on the CPU)" if p["cpu_retimed"] else ""
            L.append(f"| `{p['network']}`{mark} | {p['mac_red_pct']:.3f} % | "
                     f"{p['param_red_pct']:.3f} % | "
                     + " | ".join(f"{p[s]['ms_per_image']:.2f} / {p[s]['speedup']:.3f}"
                                  for s in SETTINGS) + " |")
        L.append("")
    return "\n".join(L)


def _check_math(tex: str) -> str:
    for i, line in enumerate(tex.splitlines(), 1):
        if line.count("$") % 2:
            raise SystemExit(f"  ! unbalanced math mode on generated line {i}: {line[:90]}")
    return tex


def to_tex(doc: dict) -> str:
    """The body table: per detector, the GPU at batch 32 and the CPU at batch 1."""
    lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"\textbf{Device} & "
             r"\textbf{\shortstack[r]{Dense, ms\\per image}} & "
             r"\textbf{\shortstack[r]{Speed-up over\\the plans}} & "
             r"\textbf{\shortstack[r]{Time saved per share\\of MACs removed}} \\"]
    for t in doc["models"].values():
        lines += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{" + t["display_name"] + r"}} \\"]
        for s in ("gpu_b32", "cpu_b1"):
            sm = t["summary"][s]
            # The CPU's times at one decimal, as the appendix prints every one of them.
            d = 1 if s == "cpu_b1" else 2
            lines.append(f"\\quad {sm['label']} & ${sm['dense_ms_per_image']:.{d}f}$ & "
                         f"${sm['speedup_min']:.3f}$ to ${sm['speedup_max']:.3f}$ & "
                         f"${sm['time_saved_per_mac_share_median']:.2f}$ \\\\")
    env = next(iter(doc["models"].values()))["environment"]
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Time per image of every allocated network of both objectives against "
              r"the dense one, single precision: on one " + env["gpu"] + r" in PyTorch at "
              r"batch 32, and on a CPU with " + str(env["logical_cpus"]) + r" logical cores in "
              r"ONNX Runtime at batch 1. No score is read. The speed-up is the dense time over "
              r"the network's; the last column is the median, over the plans, of the share of "
              r"time saved over the share of multiply-accumulates removed.}",
              r"\label{tab:res-latency}", r"\end{table}"]
    return _check_math("\n".join(lines))


def to_app_tex(doc: dict) -> str:
    """The appendix tables: every network of each detector in every setting."""
    protocols = {json.dumps(t["protocol"], sort_keys=True) for t in doc["models"].values()}
    if len(protocols) != 1:
        raise SystemExit(f"  ! the detectors were timed under different protocols: {protocols}")
    pr = next(iter(doc["models"].values()))["protocol"]
    envs = {json.dumps(t["environment"], sort_keys=True) for t in doc["models"].values()}
    if len(envs) != 1:
        raise SystemExit(f"  ! the detectors were timed in different environments: {envs}")
    e = next(iter(doc["models"].values()))["environment"]
    labels = [f"tab:app-latency-{k.replace('_', '')}" for k in doc["models"]]
    parts = [r"\subsection{Latency of every allocated network}", r"\label{app:latency}", "",
             r"Tables~\ref{" + labels[0] + r"} and~\ref{" + labels[-1] + r"} list every "
             r"allocated network of both objectives, timed as in Table~\ref{tab:res-latency} "
             r"and on the GPU also at batch 1, by the whole call and by the GPU's kernels "
             r"alone, which leave out the time the GPU waits between kernels. "
             # The release, not the local build tag (2.5.1, not 2.5.1+cu121).
             rf"The GPU is an {e['gpu']} running PyTorch {e['torch'].split('+')[0]}, the CPU "
             rf"an {e['cpu']} with {e['logical_cpus']} logical cores running ONNX Runtime "
             rf"{e['onnxruntime']}, both in single precision. "
             r"On the GPU each network is timed against a dense network built beside "
             rf"it, after {pr['gpu_warmup_calls']} untimed calls, in {pr['gpu_rounds']} rounds "
             r"of alternating order, and its speed-up is the median over the rounds. On the CPU "
             rf"each time is the median of {pr['cpu_timed_calls']} calls after "
             rf"{pr['cpu_warmup_calls']} untimed ones, and the speed-up is taken over the mean "
             r"of the dense network timed first and last.", ""]
    for key, t in doc["models"].items():
        lines = [r"\begin{table}[!ht]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
                 r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
                 r" & & & \multicolumn{3}{c}{\textbf{GPU}} & \textbf{CPU} \\",
                 r"\cmidrule(lr){4-6}\cmidrule(l){7-7}",
                 r"\textbf{Objective} & \textbf{\shortstack[r]{Params\\removed}} & "
                 r"\textbf{\shortstack[r]{MACs\\removed}} & "
                 r"\textbf{\shortstack[r]{Batch 32, ms\\(speed-up)}} & "
                 r"\textbf{\shortstack[r]{Batch 1,\\speed-up}} & "
                 r"\textbf{\shortstack[r]{Kernels,\\batch 1,\\speed-up}} & "
                 r"\textbf{\shortstack[r]{Batch 1, ms\\(speed-up)}} \\", r"\midrule",
                 rf"dense & & & ${t['summary']['gpu_b32']['dense_ms_per_image']:.2f}$ & & & "
                 rf"${t['summary']['cpu_b1']['dense_ms_per_image']:.1f}$ \\"]
        for p in sorted(t["points"], key=lambda p: (p["objective"] != "params",
                                                    p["mac_red_pct"])):
            mark = r"$^\dagger$" if p["cpu_retimed"] else ""
            lines.append(f"{OBJECTIVE[p['objective']]} & ${p['param_red_pct']:.3f}\\,\\%$ & "
                         f"${p['mac_red_pct']:.3f}\\,\\%$ & "
                         f"${p['gpu_b32']['ms_per_image']:.2f}$ (${p['gpu_b32']['speedup']:.3f}$) & "
                         f"${p['gpu_b1']['speedup']:.3f}$ & "
                         f"${p['gpu_kernels_b1']['speedup']:.3f}$ & "
                         f"${p['cpu_b1']['ms_per_image']:.1f}$ (${p['cpu_b1']['speedup']:.3f}$)"
                         f"{mark} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  rf"\caption{{{t['display_name']}: every allocated network. Objective is the "
                  rf"allocation objective the plan was built under. A time is per image, and a "
                  rf"speed-up is the dense time over the network's."
                  + (r" A dagger marks a network timed again on the CPU because its first "
                     r"median sat well above its fastest tenth."
                     if any(p["cpu_retimed"] for p in t["points"]) else "") + "}",
                  rf"\label{{tab:app-latency-{key.replace('_', '')}}}", r"\end{table}", ""]
        parts += lines
    return _check_math("\n".join(parts))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tex", dest="tex_out", default=str(TEX))
    ap.add_argument("--app-tex", default=str(APP_TEX))
    args = ap.parse_args()
    models = {k: table(k) for k in DETECTORS
              if latency_path(k).is_file() and gpu_speedup_path(k).is_file()}
    doc = {"_produced_by": "scripts/latency_table.py",
           "_warning": "DERIVED. Regenerate, never edit.",
           "quantity": "time per image and the speed-up over the dense network, dense and at "
                       "every allocated point: GPU (PyTorch, fp32, paired with a dense network "
                       "in the same process) at batch 32, at batch 1 and by its kernels at "
                       "batch 1; CPU (ONNX Runtime, fp32) at batch 1; the device and runtime "
                       "are the readouts', not a deployment speed",
           "models": models}
    write_json(args.out, doc)
    Path(args.out).with_suffix(".md").write_text(markdown(doc) + "\n")
    head = "% Generated from the experiment results; do not edit by hand.\n\n"
    Path(args.tex_out).write_text(head
                                  + to_tex(doc) + "\n")
    Path(args.app_tex).write_text(head
                                  + to_app_tex(doc) + "\n")
    for t in models.values():
        s = ", ".join(f"{v['label']} x{v['speedup_min']:.3f}-{v['speedup_max']:.3f} "
                      f"({v['time_saved_per_mac_share_median']:.2f})"
                      for v in t["summary"].values())
        print(f"  {t['display_name']:<16} {t['n_points']} points; {s}")
    print(f"  wrote {args.out}, {args.tex_out}, {args.app_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
