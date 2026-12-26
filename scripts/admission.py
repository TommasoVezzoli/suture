"""
===============================================================================
File:               admission.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Which layers of a network can be pruned, and how much of the network
                    they cover. No evaluation is run.

                      1. Admission. Every candidate is cut on a copy of the network and
                         the copy is run forward; a layer that fails either is rejected
                         with its reason.
                      2. Reach. The parameters of every admitted producer and of its
                         consumers, each module counted once.
                      3. Repair variants. Which of them the network supports, read from
                         its normalisation layers.

                    Admission depends on the architecture, not on the trained weights. The
                    checkpoint is loaded all the same, and checked against the adapter's
                    pinned md5 where it declares one, so that the record describes the
                    network that is cut later.

Usage:
    python scripts/admission.py --model rfdetr_large --out-dir <dir>
===============================================================================
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def P(*a):
    print(*a, file=sys.stderr, flush=True)


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pair_mass(model, items) -> tuple[int, dict]:
    """Parameters of every pair's producer and consumer, and of the layers cut with them.

    Counted over a set of module paths, so a consumer read by two producers is
    counted once.
    """
    mods = dict(model.named_modules())
    touched: set[str] = set()
    for it in items:
        touched.add(it["conv_name"])
        for e in it["next_layer_names"]:
            touched.add(e["name"] if isinstance(e, dict) else e)
        touched.update(e["name"] for e in it.get("coupled", ()))
    per = {}
    for name in sorted(touched):
        per[name] = int(sum(p.numel() for p in mods[name].parameters(recurse=False)))
    return sum(per.values()), per


def main() -> int:
    import torch.nn as nn

    from suture.adapters import registry as R
    from suture.engine.sensitivity import add_coupling_arguments, coupling

    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--model", required=True, choices=R.available())
    ap.add_argument("--weights", default=None,
                    help="default: the adapter's own checkpoint, in torch's hub cache")
    ap.add_argument("--probe-ratio", type=float, default=0.25,
                    help="ratio the prune-then-forward admission test cuts at")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", required=True)
    add_coupling_arguments(ap)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = R.get(args.model)

    build_kw = {"device": args.device}
    digest = None
    # An adapter that pins its checkpoint (`WEIGHTS`, `CHECKPOINT_MD5`) is
    # held to it: an admitted set for an unidentified checkpoint is not reported.
    import importlib
    adapter = importlib.import_module(spec.build.__module__)
    pinned = getattr(adapter, "CHECKPOINT_MD5", None)
    weights = args.weights or getattr(adapter, "WEIGHTS", None)
    if pinned and weights:
        digest = _md5(weights)
        P(f"--- checkpoint {weights}\n    md5 {digest} "
          f"({'MATCHES' if digest == pinned else '!! DOES NOT MATCH'} the pinned {pinned})")
        if digest != pinned:
            P("    refusing to report an admitted set for an unidentified checkpoint")
            return 2
    if weights:
        build_kw["weights_path"] = weights

    t0 = time.time()
    model = spec.build(**build_kw)
    total = int(sum(p.numel() for p in model.parameters()))
    P(f"--- built {args.model} in {time.time() - t0:.1f}s ({total:,} parameters)")

    # --- (3) which arms are defined ------------------------------------------
    n_bn = sum(1 for m in model.modules()
               if getattr(m, "running_mean", None) is not None)
    n_ln = sum(1 for m in model.modules() if isinstance(m, nn.LayerNorm))
    P(f"--- normalisation: {n_bn} module(s) carry running_mean, "
      f"{n_ln} LayerNorm(s); post_bn_fn is "
      f"{'None' if spec.post_bn_fn is None else 'set'}")
    if spec.post_bn_fn is None and n_bn:
        P(f"    ! registered without BatchNorm statistics, yet {n_bn} module(s) carry "
          f"running_mean: the registration is wrong, not the model")
        return 2

    # All five variants read their moments from the calibration images
    # (`docs/METHOD.md` §5.1), so every network supports them. What a network
    # without BatchNorm loses is the `--varcorr-sigma bn` option, the weighted
    # residual column and the check of `running_var` against the measured variance.
    arms = {
        "none": True, "mean_shift": True, "mean_var": True,
        "full": True, "full_var": True,
    }
    undefined = {
        "varcorr_sigma=bn": n_bn > 0,
        "alpha_weighted_residual (rel_*_w)": spec.post_bn_fn is not None,
        "running_var vs measured sigma diagnostic": spec.post_bn_fn is not None,
    }

    # --- (1) admission, by prune-then-forward --------------------------------
    P(f"--- prune-then-forward over every candidate at ratio {args.probe_ratio} "
      f"(this is the expensive part; one deep copy, one surgery and one "
      f"{spec.input_size[-1]} px forward each)")
    t0 = time.time()
    admitted, rejected = spec.prunable_set(
        model, probe_ratio=args.probe_ratio, device=args.device,
        with_rejects=True, **coupling(args))
    admit_s = time.time() - t0

    conv_names = {n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    n_conv = sum(1 for it in admitted if it["conv_name"] in conv_names)
    n_lin = len(admitted) - n_conv

    # --- (2) mass --------------------------------------------------------------
    mass, per_module = _pair_mass(model, admitted)
    share = 100.0 * mass / total

    hist: dict[str, int] = {}
    for r in rejected:
        hist[r["reason"]] = hist.get(r["reason"], 0) + 1

    record = {
        "model": args.model, "weights_md5": digest,
        "params_total": total, "probe_ratio": args.probe_ratio,
        "device": args.device, "admit_seconds": round(admit_s, 1),
        "n_admitted": len(admitted), "n_admitted_conv": n_conv,
        "n_admitted_linear": n_lin, "n_rejected": len(rejected),
        "reachable_mass_params": mass,
        "reachable_share_pct": round(share, 2),
        "normalisation": {"n_running_mean": n_bn, "n_layernorm": n_ln,
                          "post_bn_fn": spec.post_bn_fn is not None},
        "arms_defined": arms,
        "arms_not_defined_here": [k for k, v in undefined.items() if not v],
        "per_module_params": per_module,
        "admitted": admitted, "rejected": rejected,
        "blocker_histogram": dict(sorted(hist.items(), key=lambda kv: -kv[1])),
    }
    (out / f"admission_{args.model}.json").write_text(json.dumps(record, indent=1))
    (out / f"prunable_{args.model}.json").write_text(json.dumps(
        {"model": args.model, "probe_ratio": args.probe_ratio,
         "input_size": list(spec.input_size), "admitted": admitted,
         "rejected": rejected}, indent=1))

    P(f"\n=== admitted {len(admitted)} producer(s) in {admit_s:.0f}s "
      f"— {n_conv} Conv2d + {n_lin} nn.Linear "
      f"(rejected {len(rejected)})")
    P(f"=== reachable mass {mass:,} parameters = {share:.2f} % of "
      f"{total:,}")
    P("\n  blockers:")
    for reason, count in sorted(hist.items(), key=lambda kv: -kv[1]):
        P(f"    {count:4d}  {reason[:110]}")
    P(f"\n  arms defined on this network: {', '.join(k for k, v in arms.items() if v)}")
    P(f"  not defined here ({n_bn} modules carry running_mean): "
      f"{', '.join(record['arms_not_defined_here'])}")
    P(f"\n  wrote {out / f'admission_{args.model}.json'} and "
      f"{out / f'prunable_{args.model}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
