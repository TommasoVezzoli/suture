"""
===============================================================================
File:               eval_bootstrap.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        How far the choice of evaluation images moves the small margins
                    between repair variants: a paired bootstrap over the images of each
                    network's evaluation split.

                    The margins, at every allocated point of both objectives: the solve
                    against the solve with the variance correction; every pair where all five
                    variants lie within 1 point; and the mean shift against no repair where
                    it scores lower by less than 1 point.

                    record     runs each selected (cell, variant) again through the cell
                               worker and records what the metric reads image by image. The
                               score computed from the records must equal the run's own
                               (1e-9), and the run must reproduce the committed score.
                    bootstrap  resamples the images with replacement, the same resamples for
                               every variant, computes each score by the metric's own
                               aggregation and writes the intervals to
                               `results_final/<model>/diagnostics/eval_bootstrap.json`. On
                               RF-DETR-Large the vectorised aggregation is checked against
                               pycocotools.

Usage (from thesis/):
    python scripts/eval_bootstrap.py record --model yolo_nas_pose_n --device cuda
    python scripts/eval_bootstrap.py bootstrap --model yolo_nas_pose_n
===============================================================================
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "scripts"))

from suture.utils.jsonio import strict_load, write_json  # noqa: E402
from thesis.results_layout import VARIANTS, diagnostics_dir  # noqa: E402

KIND = {"simplecnn": "cifar", "resnet20": "cifar", "yolo_nas_pose_n": "pose",
        "rfdetr_large": "boxes"}
DEVICE = {"simplecnn": "cpu", "resnet20": "cpu", "yolo_nas_pose_n": "cuda",
          "rfdetr_large": "cuda"}
REPRO_TOL = 1e-3
CLOSE = 0.01                  # 1 pp in the measure's own units, all four networks
RESAMPLES = 1000
SEED = 0
OUT = ROOT / "outputs" / "eval_bootstrap"                  # tracked: one JSON per cell
RECORDS = ROOT / "outputs" / "eval_bootstrap_records"      # git-ignored: the arrays
SMOKE_OUT = ROOT / "outputs" / "smoke" / "eval_bootstrap"
SMOKE_SAMPLES = 64


class _One:
    item = None

    def put(self, x):
        self.item = x


# ---------------------------------------------------------------------------
# Aggregation: each metric's own, from per-image records
# ---------------------------------------------------------------------------
def _rows(offsets, counts, idx):
    """Row indices of the records of images `idx`, in that order."""
    import numpy as np
    lens = counts[idx]
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    starts = offsets[idx]
    shift = np.repeat(starts - np.concatenate(([0], np.cumsum(lens)[:-1])), lens)
    return shift + np.arange(total)


def pose_score(rec, idx) -> float:
    """OKS AP of images `idx` by super-gradients' own per-class aggregation,
    exactly as `PoseEstimationMetrics.compute` calls it."""
    import numpy as np
    import torch
    from super_gradients.training.utils.detection_utils import compute_detection_metrics_per_cls
    r = _rows(rec["offsets"], rec["counts"], idx)
    ap, _, _, _, _ = compute_detection_metrics_per_cls(
        preds_matched=torch.from_numpy(rec["matched"][r]),
        preds_to_ignore=torch.from_numpy(rec["ignored"][r]),
        preds_scores=torch.from_numpy(rec["scores"][r]),
        n_targets=int(rec["targets"][idx].sum()),
        recall_thresholds=torch.from_numpy(rec["recall_thresholds"]),
        score_threshold=0, device="cpu")
    s = ap.cpu().numpy().astype(np.float64)      # the package averages in float64
    return float(np.mean(s[s > -1])) if (s > -1).any() else -1.0


def box_score(rec, idx) -> float:
    """COCO box AP (area all, 100 detections) of images `idx`: pycocotools'
    `accumulate`, vectorised, with its mergesort, its precision envelope and its
    recall-threshold lookup."""
    import numpy as np
    K = rec["counts"].shape[0]
    rthr = rec["recall_thresholds"]
    precs = []
    for k in range(K):
        npig = int(rec["npig"][k][idx].sum())
        if npig == 0:
            continue
        r = _rows(rec["offsets"][k], rec["counts"][k], idx)
        sc = rec["scores"][r]
        order = np.argsort(-sc, kind="mergesort")
        dtm, dtig = rec["matched"][r][order], rec["ignored"][r][order]
        tps = (dtm & ~dtig).cumsum(axis=0, dtype=float)
        fps = (~dtm & ~dtig).cumsum(axis=0, dtype=float)
        nd = len(sc)
        q = np.zeros((tps.shape[1], len(rthr)))
        for t in range(tps.shape[1]):
            if nd == 0:
                continue
            rc = tps[:, t] / npig
            pr = tps[:, t] / (fps[:, t] + tps[:, t] + np.spacing(1))
            pr = np.maximum.accumulate(pr[::-1])[::-1]
            ii = np.searchsorted(rc, rthr, side="left")
            ok = ii < nd
            q[t, ok] = pr[ii[ok]]
        precs.append(q)
    if not precs:
        return -1.0
    return float(np.mean(np.stack(precs)))


def cifar_score(rec, idx) -> float:
    return float(rec["correct"][idx].mean())


SCORE = {"pose": pose_score, "boxes": box_score, "cifar": cifar_score}


def _load(path: Path) -> dict:
    import numpy as np
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# record: the cell worker with the metric's per-image inputs kept
# ---------------------------------------------------------------------------
def _pack_pose(recs, metric) -> dict:
    import numpy as np
    T = len(metric.iou_thresholds)
    m = [r[0].numpy() if r else np.zeros((0, T), bool) for r in recs]
    g = [r[1].numpy() if r else np.zeros((0, T), bool) for r in recs]
    s = [r[2].numpy() if r else np.zeros(0, np.float32) for r in recs]
    counts = np.array([len(x) for x in s], np.int64)
    return {"matched": np.concatenate(m).astype(bool), "ignored": np.concatenate(g).astype(bool),
            "scores": np.concatenate(s), "counts": counts,
            "offsets": np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64),
            "targets": np.array([int(r[3]) if r else 0 for r in recs], np.int64),
            "recall_thresholds": metric.recall_thresholds.cpu().numpy()}


def _pack_boxes(ev) -> dict:
    import numpy as np
    p = ev.params
    K, A, I = len(p.catIds), len(p.areaRng), len(p.imgIds)
    if p.areaRngLbl[0] != "all" or p.maxDets[-1] != 100 or not p.useCats:
        raise RuntimeError(f"unexpected COCOeval params: {p.areaRngLbl}, {p.maxDets}")
    T = len(p.iouThrs)
    counts = np.zeros((K, I), np.int64)
    npig = np.zeros((K, I), np.int64)
    sc, mt, ig = [], [], []
    for k in range(K):
        for i in range(I):
            e = ev.evalImgs[k * A * I + i]
            if e is None:
                continue
            d = np.asarray(e["dtScores"][:100], np.float64)
            counts[k, i] = len(d)
            npig[k, i] = int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))
            sc.append(d)
            mt.append(np.asarray(e["dtMatches"])[:, :100].T.reshape(-1, T) > 0)
            ig.append(np.asarray(e["dtIgnore"])[:, :100].T.reshape(-1, T).astype(bool))
    flat = counts.reshape(-1)
    offsets = np.concatenate(([0], np.cumsum(flat)[:-1])).reshape(K, I)
    return {"scores": np.concatenate(sc), "matched": np.concatenate(mt),
            "ignored": np.concatenate(ig), "counts": counts, "offsets": offsets,
            "npig": npig, "recall_thresholds": np.asarray(p.recThrs, np.float64),
            "img_ids": np.asarray(p.imgIds), "cat_ids": np.asarray(p.catIds)}


def _worker(job: dict, queue) -> None:
    """The registry's cell worker with the metric's per-image inputs recorded."""
    from suture.adapters import registry
    registry._bootstrap()
    try:
        import dataclasses
        import numpy as np
        kind, restore = job["_kind"], []
        if kind == "pose":
            from super_gradients.training.metrics import PoseEstimationMetrics
            recs, seen = [], {}
            real = PoseEstimationMetrics.update_single_image

            def recording(self, *a, **kw):
                n0 = len(self.predictions)
                out = real(self, *a, **kw)
                recs.append(self.predictions[-1] if len(self.predictions) > n0 else None)
                seen["metric"] = self
                return out
            PoseEstimationMetrics.update_single_image = recording
            restore.append(lambda: setattr(PoseEstimationMetrics, "update_single_image", real))
        elif kind == "boxes":
            from pycocotools.cocoeval import COCOeval
            stash = []
            real = COCOeval.accumulate

            def accumulate(self, p=None):
                stash.append(self)
                return real(self, p)
            COCOeval.accumulate = accumulate
            restore.append(lambda: setattr(COCOeval, "accumulate", real))
        else:
            import torch
            spec = registry.get(job["model"])
            real_eval, preds = spec.evaluate, []

            def evaluate(model, **kw):
                h = model.register_forward_hook(
                    lambda m, i, o: preds.append(o.argmax(1).cpu()))
                try:
                    return real_eval(model, **kw)
                finally:
                    h.remove()
            registry.register(dataclasses.replace(spec, evaluate=evaluate))
        box = _One()
        try:
            registry._worker_main(job, box)
        finally:
            for f in restore:
                f()
        res = box.item
        if res["ok"]:
            res.pop("consumers", None)
            if kind == "pose":
                if len(recs) != res["n_images"]:
                    raise RuntimeError(f"{len(recs)} images recorded, {res['n_images']} scored")
                rec = _pack_pose(recs, seen["metric"])
            elif kind == "boxes":
                if len(stash) != 1:
                    raise RuntimeError(f"{len(stash)} COCO accumulations in one cell")
                rec = _pack_boxes(stash[0])
                if len(rec["img_ids"]) != res["n_images"]:
                    raise RuntimeError(f"{len(rec['img_ids'])} images in COCOeval, "
                                       f"{res['n_images']} scored")
            else:
                from networks.cifar import _dataset
                y = torch.as_tensor(_dataset(job["model"], train=False).targets)[:res["n_images"]]
                pred = torch.cat(preds)
                if len(pred) != len(y):
                    raise RuntimeError(f"{len(pred)} predictions for {len(y)} images")
                rec = {"correct": (pred == y).numpy()}
                if int(rec["correct"].sum()) != int(res["extra"]["n_correct"]):
                    raise RuntimeError("recorded correct count differs from the evaluation's")
            n = res["n_images"]
            res["recomputed"] = SCORE[kind](rec, np.arange(n))
            Path(job["_npz"]).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(job["_npz"], **rec)
        queue.put(res)
    except Exception:  # noqa: BLE001 — reported through the queue
        queue.put({"ok": False, "tb": traceback.format_exc()})


def selection(C, key: str) -> list[tuple[dict, list[str], list[tuple[str, str]]]]:
    """(network, variants to record, margins to bootstrap) at every allocated cell."""
    out = []
    for net in (n for n in C.networks(key) if n["cell"]):
        s = {a: C.committed(key, net, a)[0] for a in VARIANTS}
        arms, pairs = {"full", "full_var"}, [("full_var", "full")]
        if max(s.values()) - min(s.values()) < CLOSE:
            arms |= set(VARIANTS)
            pairs = list(itertools.combinations(VARIANTS[::-1], 2))
        elif s["mean_shift"] < s["none"] and s["none"] - s["mean_shift"] < CLOSE:
            arms |= {"none", "mean_shift"}
            pairs.append(("mean_shift", "none"))
        out.append((net, [a for a in VARIANTS if a in arms], pairs))
    return out


def record(key: str, device: str, smoke: bool) -> int:
    import cell_jobs as C
    from suture.utils.isolated_runner import _run_in_fresh_process
    sel = selection(C, key)
    if smoke:
        sel = [(sel[0][0], ["full"], [])]
    out_dir, rec_dir = (SMOKE_OUT / key, SMOKE_OUT / key) if smoke else (OUT / key, RECORDS / key)
    print(f"=== {key}: {sum(len(a) for _, a, _ in sel)} cells to record"
          f"{' (SMOKE)' if smoke else ''}", flush=True)
    bad = 0
    for net, arms, _ in sel:
        for arm in arms:
            name = f"{C.tag(net)}_{arm}"
            path, npz = out_dir / f"{name}.json", rec_dir / f"{name}.npz"
            if path.is_file() and npz.is_file():
                print(f"  {name:<34} kept", flush=True)
                continue
            kw = dict(C.cell_kwargs(net, device), arm=arm, cost=False)
            if smoke:
                kw["max_samples"] = SMOKE_SAMPLES
            job, timeout = C.capture_job(key, **kw)
            job.update(_kind=KIND[key], _npz=str(npz))
            t0 = time.time()
            res = _run_in_fresh_process(_worker, (job,), timeout, f"{key} {name}")
            committed, params = C.committed(key, net, arm)
            ok_rec = abs(res["recomputed"] - res["metric"]) <= 1e-9
            ok_rep = smoke or abs(res["metric"] - committed) <= REPRO_TOL
            ok_par = res["params"] == params
            doc = {"model": key, "network": net["name"], "cell": net["cell"],
                   "plan_sha256": net["plan_sha256"], "arm": arm, "metric": res["metric"],
                   "recomputed_from_records": res["recomputed"], "committed": committed,
                   "params": res["params"], "n_images": res["n_images"],
                   "gates": {"records_reproduce_metric": ok_rec,
                             "metric_reproduces_committed": ok_rep, "params_match": ok_par},
                   "seconds": round(time.time() - t0, 1), "device": device, "smoke": smoke}
            write_json(path, doc)
            ok = ok_rec and ok_rep and ok_par
            bad += not ok
            print(f"  {name:<34} {res['metric']:.6f}  records {res['recomputed']:.6f}  "
                  f"committed {committed:.6f}  {'ok' if ok else 'GATE FAILED'}  "
                  f"({doc['seconds']:.0f} s)", flush=True)
    print("  done" if not bad else f"  {bad} cell(s) failed a gate", flush=True)
    return 1 if bad else 0


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------
def _resamples(n: int, b: int):
    import numpy as np
    return np.random.default_rng(SEED).integers(0, n, size=(b, n))


def _unit(args) -> tuple[str, list[float], float]:
    key, name, n, b = args
    import numpy as np
    rec = _load(RECORDS / key / f"{name}.npz")
    score = SCORE[KIND[key]]
    return name, [score(rec, ix) for ix in _resamples(n, b)], score(rec, np.arange(n))


def _gate_boxes(key: str, name: str, n: int) -> None:
    """The vectorised aggregation against pycocotools' own `accumulate`, on the
    full set and on the first resample, rebuilt from the same records."""
    import copy
    import numpy as np
    from pycocotools.cocoeval import COCOeval
    rec = _load(RECORDS / key / f"{name}.npz")
    K, T = rec["counts"].shape[0], rec["matched"].shape[1]
    for idx in (np.arange(n), _resamples(n, 1)[0]):
        ev = COCOeval(iouType="bbox")
        p = copy.deepcopy(ev.params)
        p.imgIds, p.catIds = list(range(len(idx))), [int(c) for c in rec["cat_ids"]]
        p.areaRng, p.areaRngLbl, p.maxDets = [p.areaRng[0]], ["all"], [100]
        ev.params, ev._paramsEval = p, copy.deepcopy(p)
        ev.evalImgs = []
        for k in range(K):
            for i in idx:
                c, o = int(rec["counts"][k][i]), int(rec["offsets"][k][i])
                if c == 0 and rec["npig"][k][i] == 0:
                    ev.evalImgs.append(None)
                    continue
                ev.evalImgs.append({
                    "dtScores": rec["scores"][o:o + c].tolist(),
                    "dtMatches": rec["matched"][o:o + c].T.astype(float),
                    "dtIgnore": rec["ignored"][o:o + c].T,
                    "gtIgnore": np.array([0] * int(rec["npig"][k][i]))})
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            ev.accumulate()
        prec = ev.eval["precision"][:, :, :, 0, 0]
        ref = float(np.mean(prec[prec > -1]))
        got = box_score(rec, idx)
        if abs(ref - got) > 1e-12:
            raise SystemExit(f"  ! {key} {name}: vectorised COCO aggregation {got!r} against "
                             f"pycocotools {ref!r}")
        print(f"  gate: {name} {'full set' if len(set(idx)) == n else 'resample 0'} "
              f"{got:.9f} = pycocotools {ref:.9f}", flush=True)
    del T


def bootstrap(key: str, b: int, workers: int) -> int:
    import numpy as np
    import cell_jobs as C
    sel = selection(C, key)
    units, meta = [], {}
    for net, arms, _ in sel:
        for arm in arms:
            name = f"{C.tag(net)}_{arm}"
            d = strict_load(OUT / key / f"{name}.json")
            if not all(d["gates"].values()):
                raise SystemExit(f"  ! {name}: its recording failed a gate")
            meta[name] = d
            units.append((key, name, d["n_images"], b))
    ns = {u[2] for u in units}
    if len(ns) != 1:
        raise SystemExit(f"  ! {key}: the recorded cells scored {sorted(ns)} images")
    n = ns.pop()
    if KIND[key] == "boxes":
        _gate_boxes(key, units[0][1], n)
    t0 = time.time()
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            got = pool.map(_unit, units)
    else:
        got = [_unit(u) for u in units]
    draws = {name: (np.array(v), full) for name, v, full in got}
    for name, (_, full) in draws.items():
        if abs(full - meta[name]["metric"]) > 1e-9:
            raise SystemExit(f"  ! {name}: full-set score {full} against the cell's "
                             f"{meta[name]['metric']}")
    points = []
    for net, arms, pairs in sel:
        tag = C.tag(net)
        rows = []
        for a, z in pairs:
            va, vz = draws[f"{tag}_{a}"], draws[f"{tag}_{z}"]
            m = va[0] - vz[0]
            full = va[1] - vz[1]
            committed = meta[f"{tag}_{a}"]["committed"] - meta[f"{tag}_{z}"]["committed"]
            lo, hi = np.percentile(m, [2.5, 97.5])
            rows.append({"variant": a, "against": z,
                         "margin_pp": round(100 * committed, 4),
                         "margin_rerun_pp": round(100 * full, 4),
                         "se_pp": round(100 * float(np.std(m, ddof=1)), 4),
                         # resampling duplicates images, which moves AP itself;
                         # the paired margin mostly cancels it, and this says how much
                         "bias_pp": round(100 * float(np.mean(m) - full), 4),
                         "ci95_pp": [round(100 * float(lo), 4), round(100 * float(hi), 4)],
                         "share_same_sign": round(float(np.mean(np.sign(m) == np.sign(full))), 4),
                         "ci95_excludes_zero": bool(lo > 0 or hi < 0)})
        points.append({"network": net["name"], "cell": net["cell"],
                       "plan_sha256": net["plan_sha256"], "objective": net["objective"],
                       "param_red_pct": net["param_red_pct"], "mac_red_pct": net["mac_red_pct"],
                       "scores": {a: {"committed": meta[f"{tag}_{a}"]["committed"],
                                      "se_pp": round(100 * float(np.std(draws[f'{tag}_{a}'][0], ddof=1)), 4)}
                                  for a in arms},
                       "margins": rows})
    doc = {"_produced_by": "scripts/eval_bootstrap.py bootstrap",
           "_warning": "MEASURED; re-run to regenerate, never edit",
           "quantity": "paired bootstrap over the evaluation images: each margin between two "
                       "repair variants at a point, recomputed on resamples of the evaluation "
                       "split drawn with replacement, the same resamples for every variant",
           "model": key, "n_images": n, "resamples": b, "seed": SEED,
           "interval": "2.5th and 97.5th percentiles of the resampled margin",
           "aggregation": {"pose": "super_gradients compute_detection_metrics_per_cls on the "
                                   "package metric's own per-image matching",
                           "boxes": "pycocotools accumulate (area all, 100 detections), "
                                    "vectorised and gated against pycocotools",
                           "cifar": "mean per-image correctness"}[KIND[key]],
           "seconds": round(time.time() - t0, 1), "points": points}
    out = diagnostics_dir(key) / "eval_bootstrap.json"
    write_json(out, doc)
    n_pairs = sum(len(p["margins"]) for p in points)
    n_res = sum(r["ci95_excludes_zero"] for p in points for r in p["margins"])
    print(f"  wrote {out.relative_to(ROOT)}: {n_pairs} margins, {n_res} with an interval "
          f"that excludes zero ({doc['seconds']:.0f} s)", flush=True)
    return 0


TABLE = "eval_bootstrap"     # results_final/cross_model/derived_tables/eval_bootstrap.{json,md}


def table(out=None) -> int:
    """The orders the thesis reads: a margin between two variants at a point is
    read only where it keeps its sign in every calibration draw
    (`calibration_draws.json`) and its 95 % interval over the evaluation images
    excludes zero (each model's `eval_bootstrap.json`). Per model, objective and
    pair: the points read ahead and behind, and the largest margin read."""
    from thesis.results_layout import cross_dir
    draws = strict_load(cross_dir("derived_tables") / "calibration_draws.json")
    doc = {"_produced_by": "scripts/eval_bootstrap.py table",
           "_warning": "DERIVED. Regenerate, never edit.",
           "rule": "an order is read where the margin keeps its sign in every calibration "
                   "draw and its 95 % paired-bootstrap interval over the evaluation images "
                   "excludes zero", "models": {}}
    L = ["# Orders under both rules: calibration draws and evaluation images", "",
         "DERIVED by `scripts/eval_bootstrap.py table`; regenerate, never edit. " + doc["rule"] + ".", ""]
    for key in KIND:
        boot = strict_load(diagnostics_dir(key) / "eval_bootstrap.json")
        rows, summary = [], {}
        for p in boot["points"]:
            fam = draws["models" if p["objective"] == "params" else "models_macs"][key]
            cell = next(c for c in fam["cells"] if c["cell"] == Path(p["cell"]).name)
            if cell["plan_sha256"] != p["plan_sha256"]:
                raise SystemExit(f"  ! {key} {p['cell']}: the draw table names another plan")
            per = [v for inst in cell["scores"].values() for v in inst.values()]
            for r in p["margins"]:
                a, z = r["variant"], r["against"]
                ms = [d[a] - d[z] for d in per if a in d and z in d]
                held = len(ms) > 1 and (all(m > 0 for m in ms) or all(m < 0 for m in ms))
                read = held and r["ci95_excludes_zero"]
                rows.append({"objective": p["objective"], "cell": p["cell"],
                             "param_red_pct": p["param_red_pct"], "mac_red_pct": p["mac_red_pct"],
                             "variant": a, "against": z, "margin_pp": r["margin_pp"],
                             "ci95_pp": r["ci95_pp"], "n_draws": len(ms),
                             "holds_in_every_draw": held,
                             "ci_excludes_zero": r["ci95_excludes_zero"], "read": read})
                sk = f"{p['objective']} {a}-{z}"
                sm = summary.setdefault(sk, {"n_points": 0, "ahead": [], "behind": [],
                                             "draws_only": 0, "max_read_pp": None})
                sm["n_points"] += 1
                sm["draws_only"] += held and not read
                if read:
                    (sm["ahead"] if r["margin_pp"] > 0 else sm["behind"]).append(p["param_red_pct"])
                    if sm["max_read_pp"] is None or abs(r["margin_pp"]) > abs(sm["max_read_pp"]):
                        sm["max_read_pp"] = r["margin_pp"]
        doc["models"][key] = {"rows": rows, "summary": summary}
        L += [f"## {key}", "", "| objective, pair | points | read ahead (params removed %) "
              "| read behind | held in every draw only | largest margin read (pp) |",
              "|---|---|---|---|---|---|"]
        for sk, sm in summary.items():
            L.append(f"| {sk} | {sm['n_points']} | {len(sm['ahead'])}: {', '.join(f'{x:.3f}' for x in sm['ahead'])} "
                     f"| {len(sm['behind'])}: {', '.join(f'{x:.3f}' for x in sm['behind'])} "
                     f"| {sm['draws_only']} | {sm['max_read_pp']} |")
        L.append("")
    path = Path(out) if out else cross_dir("derived_tables") / f"{TABLE}.json"
    write_json(path, doc)
    path.with_suffix(".md").write_text("\n".join(L) + "\n")
    print(f"  wrote {path.relative_to(ROOT)} and its .md")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("record", "bootstrap", "table"))
    ap.add_argument("--model", choices=sorted(KIND))
    ap.add_argument("--device", default=None, choices=("cpu", "cuda"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.step == "table":
        return table()
    if args.model is None:
        raise SystemExit("  ! --model is required for record and bootstrap")
    if args.step == "record":
        device = args.device or DEVICE[args.model]
        if device != DEVICE[args.model]:
            raise SystemExit(f"  ! {args.model}'s cells were measured on {DEVICE[args.model]}; "
                             "another device cannot reproduce them")
        return record(args.model, device, args.smoke)
    return bootstrap(args.model, args.resamples, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
