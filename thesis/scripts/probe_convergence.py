"""
===============================================================================
File:               probe_convergence.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Whether a single-layer propagation trace has converged in the number of
                    images, by comparing the two largest sizes measured.

                    The change is judged layer by layer, since the figure is a curve. The
                    summary gives two medians: over all paired layers, and over the ones the
                    cut can reach, because the others deviate by exactly zero.

Usage (from thesis/):
    python scripts/probe_convergence.py --model yolo_nas_pose_n
===============================================================================
"""
from __future__ import annotations

import argparse
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.engine.jsonio import strict_load, write_json  # noqa: E402
from thesis.results_layout import diagnostics_dir  # noqa: E402

PROBE_RE = re.compile(r"^(?P<stem>activation_propagation_single_.+)_probe(?P<n>\d+)\.json$")


def _traces(key: str) -> dict[str, dict[int, Path]]:
    """Probe-qualified single-layer traces, grouped by experiment stem."""
    found: dict[str, dict[int, Path]] = {}
    for p in sorted(diagnostics_dir(key).glob("activation_propagation_single_*_probe*.json")):
        m = PROBE_RE.match(p.name)
        if m:
            found.setdefault(m["stem"], {})[int(m["n"])] = p
    return found


def _arm(doc: dict, arm: str) -> dict[str, float]:
    """Paired deviations, with the schema invariant enforced.

    `paired` is the validity flag; a paired record must carry a finite
    deviation. Everything downstream does arithmetic on these, so a `null`
    slipping through would surface as a TypeError deep inside a median rather
    than as a statement about the artefact.
    """
    out = {}
    for r in doc["series"][arm]:
        if not r["paired"]:
            continue
        if r["deviation"] is None:
            raise SystemExit(
                f"  ! {arm}/{r['layer']}: paired=true with a null deviation. "
                "The artefact violates paired => finite.")
        out[r["layer"]] = r["deviation"]
    return out


def _summarise(doc: dict) -> dict:
    """Everything the chapter may quote from one trace, in one place."""
    none_, full = _arm(doc, "none"), _arm(doc, "full")
    layers = [r["layer"] for r in doc["series"]["none"]
              if r["layer"] in none_ and r["layer"] in full]
    zero = [l for l in layers if none_[l] == 0.0 and full[l] == 0.0]
    live = [l for l in layers if l not in set(zero)]
    marg = [none_[l] - full[l] for l in live]
    ratio = [full[l] / none_[l] for l in live]
    unpaired = [r["layer"] for r in doc["series"]["none"] if not r["paired"]]
    # Three denominators, with three different medians.
    #   all paired    every watched module with a counterpart 
    #   downstream    every paired module after the cut in execution order
    #   live          every paired module the cut actually perturbs
    # `downstream` and `live` differ by the branches that run after the cut but
    # do not consume it (the neck's skip reductions), which are exactly 0.0.
    order = [r["layer"] for r in doc["series"]["none"]]
    cut_at = min(order.index(l) for l in unpaired) if unpaired else -1
    downstream = [l for l in layers if order.index(l) > cut_at]
    return {
        "probe_images": doc["probe"]["n_images"],
        "n_watched": len(doc["series"]["none"]),
        "n_paired": len(layers),
        "n_unpaired": len(unpaired),
        "unpaired_layers": unpaired,
        "n_zero_both_arms": len(zero),
        "n_live": len(live),
        "first_live_layer": live[0] if live else None,
        "median_all_paired": {"none": st.median([none_[l] for l in layers]),
                              "full": st.median([full[l] for l in layers])},
        "n_downstream_by_position": len(downstream),
        "median_downstream": {"none": st.median([none_[l] for l in downstream]),
                              "full": st.median([full[l] for l in downstream])},
        "n_downstream_exactly_equal": sum(
            1 for l in downstream if none_[l] == full[l]),
        "median_live": {"none": st.median([none_[l] for l in live]),
                        "full": st.median([full[l] for l in live])},
        "max_live": {"none": max(none_[l] for l in live),
                     "full": max(full[l] for l in live)},
        "margin_live": {"min": min(marg), "median": st.median(marg),
                        "n_inversions": sum(1 for m in marg if m <= 0)},
        "ratio_full_over_none_live": {"median": st.median(ratio),
                                      "min": min(ratio), "max": max(ratio)},
    }


def _compare(lo: dict, hi: dict) -> dict:
    """Per-layer agreement between two probe sizes, both arms."""
    out: dict = {}
    for arm in ("none", "full"):
        a, b = _arm(lo, arm), _arm(hi, arm)
        if a.keys() != b.keys():
            raise SystemExit("  ! the two probes paired different layer sets; "
                             "they are not comparable")
        shared = list(a)
        absd = sorted(abs(a[l] - b[l]) for l in shared)
        reld = sorted(abs(a[l] - b[l]) / b[l] for l in shared if b[l] > 0)
        out[arm] = {
            "n_layers": len(shared),
            "abs_diff": {"median": st.median(absd),
                         "p90": absd[int(0.9 * (len(absd) - 1))],
                         "max": absd[-1]},
            "rel_diff": {"median": st.median(reld),
                         "p90": reld[int(0.9 * (len(reld) - 1))],
                         "max": reld[-1]},
        }
    an, af = _arm(lo, "none"), _arm(lo, "full")
    bn, bf = _arm(hi, "none"), _arm(hi, "full")
    live = [l for l in bn if not (bn[l] == 0.0 and bf[l] == 0.0)]
    out["margin_sign_flips_live"] = sum(
        1 for l in live if (an[l] - af[l] > 0) != (bn[l] - bf[l] > 0))
    out["zero_set_identical"] = (
        {l for l in an if an[l] == 0.0 and af[l] == 0.0}
        == {l for l in bn if bn[l] == 0.0 and bf[l] == 0.0})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    groups = _traces(args.model)
    if not groups:
        raise SystemExit(
            f"  ! no probe-qualified single-layer traces for {args.model}. "
            "Run scripts/activation_propagation.py --single-layer at two "
            "probe sizes first.")

    records = []
    for stem, by_n in sorted(groups.items()):
        if len(by_n) < 2:
            raise SystemExit(
                f"  ! {stem} has one probe size ({sorted(by_n)}); a convergence "
                "record needs two. Before the filename carried the probe "
                "size, a second run OVERWROTE the first.")
        sizes = sorted(by_n)
        lo_n, hi_n = sizes[-2], sizes[-1]
        lo, hi = strict_load(by_n[lo_n]), strict_load(by_n[hi_n])
        for d, n in ((lo, lo_n), (hi, hi_n)):
            if d["probe"]["n_images"] != n:
                raise SystemExit(f"  ! {n} in the name, {d['probe']['n_images']} inside")
        for f in ("producer", "ratio", "hook_scope", "protocol_from_cell"):
            if lo.get(f) != hi.get(f):
                raise SystemExit(f"  ! the two traces disagree on {f}; not one experiment")
        records.append({
            "experiment": stem,
            "producer": hi["producer"], "ratio": hi["ratio"],
            "hook_scope": hi["hook_scope"],
            "protocol_from_cell": hi["protocol_from_cell"],
            "probe_sizes_measured": sizes,
            "canonical": {"probe_images": hi_n, "file": by_n[hi_n].name,
                          "why": "the largest probe measured"},
            "per_probe": {str(n): _summarise(strict_load(by_n[n])) for n in sizes},
            "agreement_between_two_largest": {
                "probes": [lo_n, hi_n], **_compare(lo, hi)},
        })
        s = records[-1]
        g = s["agreement_between_two_largest"]
        print(f"  {stem}")
        print(f"    probes {sizes}; canonical {hi_n} images")
        for arm in ("none", "full"):
            d = g[arm]["abs_diff"]
            print(f"    {arm:<5s} per-layer |diff| median {d['median']:.5f} "
                  f"p90 {d['p90']:.5f} max {d['max']:.5f}")
        print(f"    margin sign flips {g['margin_sign_flips_live']}, "
              f"zero set identical {g['zero_set_identical']}")

    out = diagnostics_dir(args.model) / "single_layer_probe_convergence.json"
    write_json(out, {
        "model": args.model,
        "_produced_by": "scripts/probe_convergence.py",
        "_warning": "DERIVED. Regenerate, never edit.",
        "quantity": "agreement of a single-layer propagation trace between its "
                    "two largest probe sizes, per layer and in summary",
        "note": "`median_all_paired` is taken over every paired module, "
                "including the ones the cut cannot reach, whose deviation is "
                "exactly 0.0 in both arms. `median_live` excludes them. The two "
                "answer different questions; a quoted median must say which.",
        "records": records})
    print(f"  wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
