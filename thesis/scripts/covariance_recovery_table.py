"""
===============================================================================
File:               covariance_recovery_table.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        How well the predictability of the removed activations orders the
                    layers by how much the repair recovers. Reads the output of
                    `conditional_covariance.py` and the single-layer sensitivity tables, and
                    writes Spearman coefficients as JSON and markdown.

                    Each predictor is set against
                      recovery              1 - damage_full / damage_none, and
                      recovery_incremental  1 - damage_full / damage_mean_shift, with
                                            `--mean-shift-csv`: what the solve adds to the
                                            mean shift, which is what a centred covariance
                                            describes.
                    The repaired damage itself is reported in a separate table: it orders the
                    layers differently from the recovery.

                    Where the denominator is below `--floor-pp` the target is noise, so the
                    coefficients are also given over the producers above the floor, against
                    the share and against the gain in points. The checks that hold depth
                    fixed or stay within one section of the network are descriptive, as is
                    every p-value: the layers of one network are not independent draws.
===============================================================================
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conditional_covariance import aggregate_by_producer  # noqa: E402
from thesis.engine.layer_profile import classify_section  # noqa: E402

# `eff_rank` is the METHOD §8 predictor, carried here as a
# competitor: it is a spectrum-concentration measure, not a conditional
# predictability one, and the two must be reported side by side.
PREDICTORS = ("r2_y_exact", "r2_y", "r2_x", "eff_rank", "depth")
TARGETS = ("recovery", "recovery_incremental", "gain_pp", "damage_full")
RETAINED_TARGETS = ("recovery_incremental", "gain_pp")
# Fewer retained producers than this give no coefficient: a rank correlation
# over three or four points takes a handful of values and says nothing.
MIN_RETAINED = 5
COUNT_KEYS = ("n_layers", "n_below_floor", "n_below_floor_mean_shift",
              "n_producers_aggregated", "n_producers_multi_consumer",
              "n_producers_dropped", "dropped_producers", "n_retained",
              "retained_by_section", "producers")
# What each producer's record carries, for a figure of the points behind a
# coefficient; a NaN is written as null so the JSON compares exactly.
PRODUCER_FIELDS = ("producer", "section", "depth", "r2_y_exact", "r2_x",
                   "damage_mean_shift", "damage_full", "recovery_incremental", "gain_pp")


def _finite(*cols):
    """The rows at which every column is a number (NaN fails `x == x`)."""
    return [row for row in zip(*cols) if all(v == v for v in row)]


def _rho(xs, ys, min_n=3):
    rows = _finite(xs, ys)
    if len(rows) < min_n:
        return None
    return float(spearmanr([a for a, _ in rows], [b for _, b in rows]).statistic)


def _rho_given(xs, ys, zs, min_n=MIN_RETAINED):
    """Spearman association of x and y with z held fixed: the partial
    correlation of the ranks."""
    rows = _finite(xs, ys, zs)
    if len(rows) < min_n:
        return None
    r = np.corrcoef([rankdata(col) for col in zip(*rows)])
    rxy, rxz, ryz = r[0, 1], r[0, 2], r[1, 2]
    den = ((1 - rxz ** 2) * (1 - ryz ** 2)) ** 0.5
    return float((rxy - rxz * ryz) / den) if den > 0 else None


def retained_checks(series: dict, floor_pp: float) -> dict:
    """The floor exclusion and the descriptive confounding checks, on the
    producers whose mean-shift damage reaches the floor."""
    keep = [i for i, d in enumerate(series["damage_mean_shift"]) if d >= floor_pp]
    sub = {k: [v[i] for i in keep] for k, v in series.items()}
    out = {"n_retained": len(keep)}
    for pred in PREDICTORS:
        for tgt in RETAINED_TARGETS:
            rho = _rho(sub[pred], sub[tgt], MIN_RETAINED)
            if rho is not None:
                out[f"retained_{pred}_vs_{tgt}"] = rho
    rho = _rho(sub["r2_y_exact"], sub["depth"], MIN_RETAINED)
    if rho is not None:
        out["retained_r2_y_exact_vs_depth"] = rho
    for tgt in RETAINED_TARGETS:
        rho = _rho_given(sub["r2_y_exact"], sub[tgt], sub["depth"])
        if rho is not None:
            out[f"retained_r2_y_exact_vs_{tgt}_given_depth"] = rho
    sections = {}
    for s in sorted(set(sub["section"])):
        idx = [i for i, t in enumerate(sub["section"]) if t == s]
        if len(idx) < MIN_RETAINED:
            continue
        rec = {"n": len(idx)}
        for tgt in RETAINED_TARGETS:
            rho = _rho([sub["r2_y_exact"][i] for i in idx],
                       [sub[tgt][i] for i in idx], MIN_RETAINED)
            if rho is not None:
                rec[f"r2_y_exact_vs_{tgt}"] = rho
        sections[s] = rec
    # Written whenever the network has two or more sections, even if only one
    # reaches the minimum: requiring two hid a backbone of 13 retained producers
    # behind a dash.
    if sections and len(set(series["section"])) >= 2:
        out["retained_by_section"] = sections
    return out


def _norm_seed(value):
    """The seed as the join key, `None` for a network with one checkpoint, whose
    CSV leaves the column empty and whose covariance file says `null`.
    """
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("none", "null"):
        return None
    return int(text)


def _load_rows(paths: list[str]) -> dict:
    """Single-layer sensitivity rows keyed by (seed, layer, ratio).

    Keyed on the ratio string as the CSV spells it, so a float round-trip
    cannot silently fail to join two tables that agree.
    The seed is normalised by `_norm_seed`.
    """
    out: dict[tuple, dict] = {}
    for path in paths:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                key = (_norm_seed(row["seed"]), row["layer"],
                       f'{float(row["ratio"]):g}')
                out.setdefault(key, {})[row["arm"]] = float(row["damage_pp"])
    return out


def _depth_index(covariance: dict) -> dict[str, int]:
    """Depth: each producer's position in one forward pass's execution order.

    Recorded by `conditional_covariance.py` from the model itself. The wiring's
    list order is alphabetical, which is not depth on a detector.
    """
    order = covariance.get("execution_order")
    if order is None:
        raise SystemExit("  ! the covariance file records no execution order; "
                         "re-run scripts/conditional_covariance.py")
    return {name: i for i, name in enumerate(order)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--covariance", nargs="+", required=True,
                    help="rung2_seed<N>.json from conditional_covariance.py")
    ap.add_argument("--none-csv", nargs="+", required=True,
                    help="single-layer sensitivity CSV(s), --arms none")
    ap.add_argument("--full-csv", nargs="+", required=True,
                    help="single-layer sensitivity CSV(s), --arms full")
    ap.add_argument("--mean-shift-csv", nargs="*", default=[],
                    help="the like-for-like baseline; without it "
                         "`recovery_incremental` is not computed")
    ap.add_argument("--floor-pp", type=float, default=0.5,
                    help="report cells whose `none` damage is below this")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    damage = _load_rows(list(args.none_csv) + list(args.full_csv)
                        + list(args.mean_shift_csv))

    per_seed: dict[str, dict] = {}
    ratios: list[str] = []
    for path in args.covariance:
        cov = json.loads(Path(path).read_text())
        seed = _norm_seed(cov["seed"])
        depth = _depth_index(cov)
        if not ratios:
            ratios = [f"{r:g}" for r in cov["ratios"]]

        for ratio in ratios:
            series: dict[str, list] = {k: [] for k in PREDICTORS + TARGETS
                                       + ("damage_mean_shift", "section", "producer")}
            below_floor = below_floor_ms = 0
            # One point per producer, not one per (producer, consumer)
            # record. A fan-out producer otherwise contributes several points
            # carrying the same recovery and the same depth -- pseudo-replication
            # that inflates n and silently overweights it. `aggregate_by_producer`
            # sums each R²'s numerator and denominator across the producer's
            # consumers and divides once, and DROPS a producer whose consumer set
            # is incomplete rather than summing over part of it.
            aggregates, dropped = aggregate_by_producer(cov["layers"], ratio)
            fanout = sum(1 for a in aggregates.values() if a["n_consumers"] > 1)
            for rec in aggregates.values():
                d = damage.get((seed, rec["producer"], ratio))
                if not d or "none" not in d or "full" not in d:
                    continue
                if d["none"] < args.floor_pp:
                    below_floor += 1
                # The incremental target divides by mean_shift damage, which
                # is SMALLER than `none`'s at every point — so its floor
                # exposure is worse, not equal, and must be counted separately.
                if "mean_shift" in d and d["mean_shift"] < args.floor_pp:
                    below_floor_ms += 1
                series["r2_x"].append(rec["r2_x"])
                series["r2_y"].append(rec["r2_y"])
                series["r2_y_exact"].append(
                    rec.get("r2_y_exact", float("nan")))
                series["eff_rank"].append(
                    rec.get("eff_rank_kk", float("nan")))
                series["depth"].append(depth[rec["producer"]])
                series["damage_full"].append(d["full"])
                series["recovery"].append(
                    1.0 - d["full"] / d["none"] if d["none"] else float("nan"))
                series["recovery_incremental"].append(
                    1.0 - d["full"] / d["mean_shift"]
                    if d.get("mean_shift") else float("nan"))
                series["gain_pp"].append(
                    d["mean_shift"] - d["full"] if "mean_shift" in d else float("nan"))
                series["damage_mean_shift"].append(d.get("mean_shift", float("nan")))
                series["section"].append(classify_section(rec["producer"]))
                series["producer"].append(rec["producer"])

            # A dropped producer is REPORTED, never merely skipped: an
            # incomplete consumer set changes what `n_layers` means, and a count
            # that goes nowhere is how a silently-shrinking table happens.
            cell = {"n_layers": len(series["depth"]),
                    "n_below_floor": below_floor,
                    "n_below_floor_mean_shift": below_floor_ms,
                    "n_producers_aggregated": len(aggregates),
                    "n_producers_multi_consumer": fanout,
                    "n_producers_dropped": len(dropped),
                    "dropped_producers": dict(sorted(dropped.items()))}
            if dropped:
                print(f"  ratio {ratio}: {len(dropped)} producer(s) dropped "
                      f"for an incomplete consumer set:", flush=True)
                for pname, why in sorted(dropped.items()):
                    print(f"      {pname}: {why}", flush=True)
            for pred in PREDICTORS:
                for tgt in TARGETS:
                    rho = _rho(series[pred], series[tgt])
                    if rho is not None:
                        cell[f"{pred}_vs_{tgt}"] = rho
            if args.mean_shift_csv:
                cell.update(retained_checks(series, args.floor_pp))
            cell["producers"] = [
                {k: (None if isinstance(series[k][i], float) and series[k][i] != series[k][i]
                     else series[k][i]) for k in PRODUCER_FIELDS}
                for i in range(len(series["producer"]))]
            per_seed.setdefault(ratio, {})[str(seed)] = cell

    median = {}
    for ratio, seeds in per_seed.items():
        # A coefficient is summarised only where every checkpoint has one: a
        # "median" over the one checkpoint that retained enough producers would
        # print a single checkpoint's value as a median over three.
        keys = {k for cell in seeds.values() for k in cell if k not in COUNT_KEYS
                and all(k in c for c in seeds.values())}
        median[ratio] = {
            k: statistics.median([c[k] for c in seeds.values()])
            for k in sorted(keys)}
        median[ratio]["n_layers"] = max(c["n_layers"] for c in seeds.values())
        for k in ("n_below_floor", "n_below_floor_mean_shift"):
            median[ratio][k] = max(c.get(k, 0) for c in seeds.values())
        # The retained count can differ between checkpoints: every one is kept.
        if any("n_retained" in c for c in seeds.values()):
            median[ratio]["n_retained"] = [c["n_retained"] for c in seeds.values()]
        by_sec: dict[str, dict[str, list]] = {}
        for c in seeds.values():
            for s, rec in c.get("retained_by_section", {}).items():
                for k, v in rec.items():
                    by_sec.setdefault(s, {}).setdefault(k, []).append(v)
        by_sec = {s: rec for s, rec in by_sec.items() if len(rec["n"]) == len(seeds)}
        if by_sec:
            median[ratio]["retained_by_section"] = {
                s: {k: (v if k == "n" else statistics.median(v)) for k, v in rec.items()
                    if len(v) == len(seeds)}
                for s, rec in by_sec.items()}

    out = {"covariance": args.covariance,
           "none_csv": args.none_csv, "full_csv": args.full_csv,
           "mean_shift_csv": args.mean_shift_csv,
           "floor_pp": args.floor_pp,
           "has_mean_shift": bool(args.mean_shift_csv),
           "ratios": ratios, "per_seed": per_seed, "median": median}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))

    # Every predictor in the main table is set against the same target; the damage
    # correlations go to a table of their own.
    tgt = "recovery_incremental" if args.mean_shift_csv else "recovery"
    tgt_name = "incremental recovery" if args.mean_shift_csv else "recovery"
    preds = [("r2_y_exact", "R²_y*"), ("r2_y", "R²_y"), ("r2_x", "R²_x"),
             ("eff_rank", "effective rank"), ("depth", "layer depth")]

    def _render(target: str, label: str, columns) -> str:
        # Spelled out: a bare "8+9ms/9" is unreadable to anyone who has not
        # written this script. Both counts are reported because the incremental
        # target divides by mean-shift damage, whose floor exposure is worse.
        head = (f"| ratio | " + " | ".join(f"{t} vs {label}" for _, t in columns)
                + " | producers below the damage floor |")
        out = [head, "|" + "---|" * (len(columns) + 2)]
        for ratio in ratios:
            m = median.get(ratio, {})
            cells = [f'{m[k]:+.3f}' if (k := f"{p}_vs_{target}") in m else "—"
                     for p, _ in columns]
            n_tot = m.get("n_layers", 0)
            if args.mean_shift_csv:
                floor = (f'{m.get("n_below_floor", 0)} cut-only, '
                         f'{m["n_below_floor_mean_shift"]} mean-shift, of {n_tot}')
            else:
                floor = f'{m.get("n_below_floor", 0)} of {n_tot}'
            out.append(f"| {ratio} | " + " | ".join(cells) + f' | {floor} |')
        return "\n".join(out)

    def _fmt(m, k):
        return f"{m[k]:+.3f}" if m.get(k) is not None and k in m else "—"

    def _render_retained() -> str:
        cols = [("retained_r2_y_exact_vs_recovery_incremental", "R²_y* vs incremental recovery"),
                ("retained_r2_y_exact_vs_gain_pp", "R²_y* vs gain (pp)"),
                ("retained_depth_vs_recovery_incremental", "depth vs incremental recovery"),
                ("retained_depth_vs_gain_pp", "depth vs gain (pp)"),
                ("retained_r2_y_exact_vs_depth", "R²_y* vs depth"),
                ("retained_r2_y_exact_vs_recovery_incremental_given_depth",
                 "R²_y* vs incremental recovery, depth held fixed"),
                ("retained_r2_y_exact_vs_gain_pp_given_depth",
                 "R²_y* vs gain, depth held fixed")]
        out = ["| ratio | producers retained | " + " | ".join(t for _, t in cols) + " |",
               "|" + "---|" * (len(cols) + 2)]
        for ratio in ratios:
            m = median.get(ratio, {})
            n = ", ".join(str(x) for x in m.get("n_retained", []))
            out.append(f"| {ratio} | {n} of {m.get('n_layers', 0)} | "
                       + " | ".join(_fmt(m, k) for k, _ in cols) + " |")
        rows = [(ratio, s, rec) for ratio in ratios
                for s, rec in median.get(ratio, {}).get("retained_by_section", {}).items()]
        if rows:
            out += ["", f"Within each section holding at least {MIN_RETAINED} retained "
                        "producers (`layer_profile.classify_section`):", "",
                    "| ratio | section | producers retained | R²_y* vs incremental recovery "
                    "| R²_y* vs gain (pp) |", "|---|---|---|---|---|"]
            for ratio, s, rec in rows:
                n = rec["n"] if isinstance(rec["n"], int) else ", ".join(map(str, rec["n"]))
                out.append(f"| {ratio} | {s} | {n} | "
                           f"{_fmt(rec, 'r2_y_exact_vs_recovery_incremental')} | "
                           f"{_fmt(rec, 'r2_y_exact_vs_gain_pp')} |")
        return "\n".join(out)

    table = (f"**Predictors vs {tgt_name}** — one common target.\n\n"
             + _render(tgt, tgt_name, preds)
             + "\n\n**Diagnostic — predictors vs repaired damage** "
               "(a different target; not comparable with the table above).\n\n"
             + _render("damage_full", "repaired damage", preds))
    if args.mean_shift_csv:
        table += (f"\n\n**Retained producers** — mean-shift damage at least "
                  f"{args.floor_pp:g} pp, so the incremental target's denominator is "
                  f"above the floor; the gain is mean-shift damage minus solve damage, "
                  f"in pp. No coefficient below {MIN_RETAINED} retained producers. "
                  f"Depth is a descriptive check for confounding, not a control.\n\n"
                  + _render_retained())
    print(table)
    if args.out_md:
        Path(args.out_md).write_text(table + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
