#!/usr/bin/env python3
"""
===============================================================================
File:               reachable_mass.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The share of each network's parameters the method reaches, over all its
                    parameters. Writes
                    results_final/cross_model/derived_tables/reachable_mass.json.

                      narrowable  the admitted producers, whose width the method can reduce;
                      touched     those producers with the consumers they feed, each module
                                  counted once. It counts a consumer whole while the surgery
                                  deletes part of it, so it is an upper bound.

                    Computed from the wiring and the checkpoints, with nothing evaluated. The
                    RF-DETR-Large row must equal the record `scripts/admission.py` wrote.

Usage (from thesis/):
    python scripts/reachable_mass.py
===============================================================================
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thesis.results_layout import ROOT as _ROOT, inputs_dir, wiring_path  # noqa: E402

# (model, wiring artefact, build seed). The wiring comes from the one resolver.
MODELS = [(m, wiring_path(m).relative_to(_ROOT).as_posix(), seed)
          for m, seed in (("simplecnn", None), ("resnet20", 0),
                          ("yolo_nas_pose_n", None), ("rfdetr_large", None))]

# The committed RF-DETR-Large figures this script is gated against.
ADMISSION = (inputs_dir("rfdetr_large") / "admission_rfdetr_large.json").relative_to(_ROOT).as_posix()


def _own(module) -> int:
    """Parameters belonging to this module itself, not to its children."""
    return int(sum(p.numel() for p in module.parameters(recurse=False)))


def _masses(model, admitted) -> tuple[int, int, int, int, int]:
    """(narrowable, rewritten, resized_norms, reachable, modified) in parameters.

    The three relationships differ.  A producer is
    narrowed: the repair does not change its surviving weights (ch. 4, the
    producer-consumer pair).  A consumer is rewritten: every one of its
    surviving input columns gets a new value from the solve.  A producer's
    sibling normalisation is resized: `slice_channel_norm` rebuilds it at the new
    width and carries `weight`, `bias` and both running buffers across.
    `touched` is the union of all three.

    Counted over a set of module paths, so a consumer fed by two admitted
    producers is counted once.
    """
    mods = dict(model.named_modules())
    producers = {it["conv_name"] for it in admitted}
    consumers = {
        (e["name"] if isinstance(e, dict) else e)
        for it in admitted for e in it["next_layer_names"]
    }
    # Present-only: the wiring may name a sibling norm the model does not
    # carry under that path, and a KeyError here would be a crash rather than a
    # measurement.
    norms = {it["post_bn_name"] for it in admitted
             if it.get("post_bn_name")} & set(mods)
    narrowable = sum(_own(mods[n]) for n in sorted(producers))
    rewritten = sum(_own(mods[n]) for n in sorted(consumers))
    resized = sum(_own(mods[n]) for n in sorted(norms))
    # The first union is the figure the admission record holds; the second is what
    # surgery modifies.
    reachable = sum(_own(mods[n]) for n in sorted(producers | consumers))
    modified = sum(_own(mods[n]) for n in sorted(producers | consumers | norms))
    return narrowable, rewritten, resized, reachable, modified


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--out", default="results_final/cross_model/derived_tables/reachable_mass.json")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from suture.adapters import registry as R

    rec = {
        "_produced_by": "scripts/reachable_mass.py",
        "_command": f"python scripts/reachable_mass.py --out {args.out}",
        "_produced": str(datetime.date.today()),
        "_columns": {
            "producer_share_pct": "parameters in the admitted producers, over total "
                                  "parameters - the share whose layer widths the method "
                                  "can reduce. The figure chapter 5 quotes",
            "consumer_share_pct": "parameters in the consumer modules the admitted "
                                  "producers feed, over total parameters - the mass whose "
                                  "surviving values the solve rewrites. A producer's own "
                                  "surviving weights are not rewritten, only fewer",
            "resized_norm_share_pct": "parameters in the normalisation of each "
                                      "admitted producer, which surgery rebuilds at the "
                                      "new width, carrying weight, bias and both running "
                                      "buffers",
            "reachable_share_pct": "the union of producers and consumers, over total "
                                   "parameters. It leaves out the normalisation, which "
                                   "the method also changes, and is checked against the "
                                   "admission record",
            "modified_share_pct": "producers, consumers and their resized normalisation, "
                                  "over total parameters - what surgery modifies. Not a "
                                  "compression figure: it counts each consumer module "
                                  "whole, while surgery deletes only the input columns "
                                  "belonging to the pruned producer",
        },
        "networks": {},
    }

    for name, wiring, seed in MODELS:
        admitted = json.load(open(_ROOT / wiring))["admitted"]
        model = R.get(name).build(seed=seed, device=args.device)
        total = int(sum(p.numel() for p in model.parameters()))
        narrowable, rewritten, resized, reachable, modified = _masses(model, admitted)
        # `reachable_*` is producers united with consumers, which the check below
        # compares with the admission record; `modified_*` adds the normalisation.
        rec["networks"][name] = {
            "wiring": wiring,
            "params_total": total,
            "n_admitted": len(admitted),
            "producer_mass_params": narrowable,
            "producer_share_pct": round(100.0 * narrowable / total, 2),
            "consumer_mass_params": rewritten,
            "consumer_share_pct": round(100.0 * rewritten / total, 2),
            "resized_norm_mass_params": resized,
            "resized_norm_share_pct": round(100.0 * resized / total, 2),
            "reachable_mass_params": reachable,
            "reachable_share_pct": round(100.0 * reachable / total, 2),
            "modified_mass_params": modified,
            "modified_share_pct": round(100.0 * modified / total, 2),
        }
        print(f"{name:18s} total {total:>11,}  admitted {len(admitted):>3}  "
              f"narrowable {100.0*narrowable/total:>6.2f} %  "
              f"modified {100.0*modified/total:>6.2f} %")
        del model

    # --- gate: RF-DETR-Large must reproduce its admission record ----------
    record = json.load(open(_ROOT / ADMISSION))
    got = rec["networks"]["rfdetr_large"]
    for key in ("params_total", "n_admitted", "reachable_mass_params", "reachable_share_pct"):
        if got[key] != record[key]:
            raise SystemExit(
                f"GATE FAILED: rfdetr_large {key} is {got[key]!r} here and {record[key]!r} in "
                f"{ADMISSION}. The committed artefact wins; do not overwrite the output."
            )
    print(f"gate OK: rfdetr_large reproduces {ADMISSION} on 4 fields")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
