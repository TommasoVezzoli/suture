"""
===============================================================================
File:               pose_rescore.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        YOLO-NAS-Pose-N scored by the standard COCO keypoint evaluation.

                    The evaluation of the package keeps 30 detections per image, the COCO one
                    keeps 20. For the dense network and the five variants of one cell, the
                    cell worker runs unchanged and what reaches the metric is recorded; the
                    same predictions are then scored three ways:
                      * the package metric at 30, which must equal the run's own score;
                      * the package metric at 20;
                      * pycocotools `COCOeval` on keypoints, in original image coordinates.
                    The parameter count and the score must be the committed cell's.

Usage (from thesis/):
    python scripts/pose_rescore.py --device cuda
===============================================================================
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from suture.utils.jsonio import write_json  # noqa: E402
from thesis.results_layout import (  # noqa: E402
    VARIANTS, allocated_dir, diagnostics_dir, ladder_csv_name,
)

KEY = "yolo_nas_pose_n"
CAPS = (30, 20)
REPRO_TOL = 1e-3     # a rebuilt network further than this from its cell's score
                     # is not the network the cell measured
COCO_STATS = ("ap", "ap50", "ap75", "ap_medium", "ap_large",
              "ar", "ar50", "ar75", "ar_medium", "ar_large")


def _script(name: str):
    sp = importlib.util.spec_from_file_location(f"_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _job(**kw) -> tuple[dict, float]:
    """The job `run_cell_in_fresh_process` builds for these arguments, and its
    timeout, captured instead of run, so every setting is the production one."""
    from suture.adapters import registry
    from suture.utils import isolated_runner
    got = {}
    real = isolated_runner._run_in_fresh_process
    isolated_runner._run_in_fresh_process = (
        lambda target, args, timeout, label: got.update(job=args[0], timeout=timeout))
    try:
        registry.run_cell_in_fresh_process(KEY, **kw)
    finally:
        isolated_runner._run_in_fresh_process = real
    return got["job"], got["timeout"]


class _One:
    """A queue that keeps the one item the cell worker puts."""
    item = None

    def put(self, x):
        self.item = x


def _score(records: list, ann_path: str, input_px: int) -> dict:
    """The recorded predictions under the package metric at each cap, and
    under pycocotools in original image coordinates."""
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from super_gradients.training.metrics import PoseEstimationMetrics
    from networks.yolo_nas_pose_n.runner import COCO_OKS_SIGMAS

    out = {}
    for cap in CAPS:
        m = PoseEstimationMetrics(post_prediction_callback=None, num_joints=17,
                                  oks_sigmas=COCO_OKS_SIGMAS, max_objects_per_image=cap)
        for r in records:
            m.update_single_image(**r)
        s = m.compute()
        out[f"package_cap{cap}"] = {"ap": float(s["AP"]), "ar": float(s["AR"])}

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(ann_path)
    images = gt.dataset["images"]
    if len(images) != len(records):
        raise RuntimeError(f"{len(records)} images reached the metric; the annotation "
                           f"file lists {len(images)}.")
    # The dataset keeps the file's image order and a letterbox padded at the
    # bottom and right, so record k is image k, scaled by `s` and not shifted.
    # The recorded annotations, mapped back, must be that image's own.
    dets, worst = [], 0.0
    for img, r in zip(images, records):
        s = min(input_px / img["height"], input_px / img["width"])
        anns = gt.imgToAnns[img["id"]]
        ref = np.array([a["keypoints"] for a in anns], np.float32).reshape(len(anns), 17, 3)
        got = np.asarray(r["gt_joints"], np.float32).reshape(-1, 17, 3)
        if got.shape != ref.shape or not np.array_equal(got[..., 2], ref[..., 2]):
            raise RuntimeError(f"image {img['id']}: the metric's annotations are not "
                               f"this image's.")
        if len(ref):
            worst = max(worst, float(np.abs(got[..., :2] / s - ref[..., :2]).max()))
        for pose, score in zip(np.asarray(r["predicted_poses"], np.float64),
                               np.asarray(r["predicted_scores"], np.float64)):
            kp = pose.copy()
            kp[:, :2] /= s
            dets.append({"image_id": img["id"], "category_id": 1,
                         "keypoints": kp.reshape(-1).tolist(), "score": float(score)})
    if worst > 1e-2:
        raise RuntimeError(f"annotations mapped back to original coordinates are off by "
                           f"{worst:.4f} px; the frame is not the one assumed.")
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(dets), "keypoints")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    out["cocoeval_maxdets20"] = dict(zip(COCO_STATS, map(float, ev.stats)))
    out["frame_check_max_px"] = worst
    out["n_detections_stored"] = len(dets)
    return out


def _record_and_score(job: dict, queue) -> None:
    """The registry's cell worker with the metric's inputs recorded, then scored."""
    import traceback
    from suture.adapters.registry import _bootstrap, _worker_main
    _bootstrap()
    try:
        import torch
        from super_gradients.training.metrics import PoseEstimationMetrics
        from networks.yolo_nas_pose_n import adapter as yolo_nas, runner as yolo_runner

        records, real = [], PoseEstimationMetrics.update_single_image

        def recording(self, **kw):
            records.append({k: v.detach().cpu() if torch.is_tensor(v) else v
                            for k, v in kw.items()})
            return real(self, **kw)

        PoseEstimationMetrics.update_single_image = recording
        box = _One()
        try:
            _worker_main(job, box)
        finally:
            PoseEstimationMetrics.update_single_image = real
        res = box.item
        if res["ok"]:
            ann = str(Path(yolo_runner.DEFAULT_DATA_DIR) / "annotations"
                      / "person_keypoints_val2017.json")
            res["rescored"] = _score(records, ann, yolo_nas.INPUT_PX)
            res.pop("consumers", None)
        queue.put(res)
    except Exception:  # noqa: BLE001 — reported through the queue
        queue.put({"ok": False, "tb": traceback.format_exc()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", default="5.0", help="a parameter-objective cell's budget")
    ap.add_argument("--out", default=None, help="a scratch file instead of diagnostics")
    ap.add_argument("--only", nargs="*", default=None,
                    help="networks to run, e.g. dense (with --out: a partial run)")
    args = ap.parse_args()
    if args.only is not None and not args.out:
        raise SystemExit("  ! --only is a partial run: give --out, never the diagnostics file.")

    from suture.utils.isolated_runner import _run_in_fresh_process

    cdir = allocated_dir(KEY, args.budget)
    stamp = json.loads((cdir / "cell.json").read_text())
    rows = {r["arm"]: r for r in csv.DictReader((cdir / ladder_csv_name(KEY)).open())}
    net = next(n for n in _script("latency").networks(KEY, _script("fill_variant_matrix"))
               if n["name"] == f"params/{cdir.name}")
    s = net["settings"]
    common = dict(seed=net["seed"], metric=s["metric"], l2=s["l2"],
                  ridge_form=s["ridge_form"], varcorr_sigma=s["varcorr_sigma"],
                  target=s["target"], calib_seed=s["calib_seed"],
                  calib_batches=s["calib_batches"], calib_batch=s["calib_batch"],
                  decompose=stamp["decompose"], device=args.device)
    dense_row = rows["none"]
    todo = [("dense", dict(common), float(dense_row["baseline"]), None)]
    todo += [(arm, dict(common, plan=net["plan"], arm=arm), float(rows[arm]["metric"]),
              int(rows[arm]["params"])) for arm in VARIANTS]
    if args.only is not None:
        todo = [t for t in todo if t[0] in args.only]

    doc = {"_produced_by": "scripts/pose_rescore.py",
           "_warning": "MEASURED; re-run to regenerate, never edit",
           "cell": str(cdir.relative_to(ROOT)), "plan_sha256": stamp["plan_sha256"],
           "protocol": {
               "package": "PoseEstimationMetrics on the letterboxed frame, the "
                          "evaluation's own decoding (300 before suppression, 30 after)",
               "cocoeval": "pycocotools COCOeval, iouType keypoints, maxDets 20, "
                           "predictions divided by the letterbox scale",
               "reproduction_tolerance": REPRO_TOL},
           "networks": {}}
    failed = 0
    for name, kw, committed, params in todo:
        job, timeout = _job(**kw)
        res = _run_in_fresh_process(_record_and_score, (job,), timeout,
                                    f"{KEY} {cdir.name} {name}")
        r = res["rescored"]
        ok = (abs(res["metric"] - committed) <= REPRO_TOL
              and abs(r["package_cap30"]["ap"] - res["metric"]) <= 1e-6
              and (params is None or res["params"] == params))
        failed += not ok
        doc["networks"][name] = {"committed": committed, "rerun": res["metric"],
                                 "params": res["params"], "reproduced": ok, **r}
        c = r["cocoeval_maxdets20"]
        print(f"  {name:10s} committed {committed:.6f}  rerun {res['metric']:.6f}  "
              f"cap20 {r['package_cap20']['ap']:.6f}  cocoeval {c['ap']:.6f} "
              f"(AP50 {c['ap50']:.3f} AP75 {c['ap75']:.3f} APm {c['ap_medium']:.3f} "
              f"APl {c['ap_large']:.3f})  {'ok' if ok else 'NOT REPRODUCED'}", flush=True)
    out = Path(args.out) if args.out else diagnostics_dir(KEY) / f"coco_rescore_{cdir.name}.json"
    write_json(out, doc)
    print(f"  wrote {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
