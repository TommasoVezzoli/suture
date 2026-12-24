"""
===============================================================================
File:               mac_table.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        The multiply-accumulates of every network, dense and at every allocated
                    operating point, counted by `flops.aten_macs`.

                    Each count is one forward pass over a network rebuilt from its plan. It
                    does not depend on the repair: the solve adds biases, and a bias is not a
                    multiply-accumulate.

Usage (from thesis/):
    python scripts/mac_table.py                    # all four networks
    python scripts/mac_table.py --model simplecnn
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

import torch                                                    # noqa: E402

from suture.algo.pruning import apply_plan_surgery                 # noqa: E402
from suture.adapters import registry as R                          # noqa: E402
from suture.utils.flops import aten_macs, count_params           # noqa: E402
from thesis.results_layout import (MODELS, cross_dir, ladder_csv_name,  # noqa: E402
                                        manifest_path, spec)


def _fill_module():
    """`fill_variant_matrix` owns the cell-to-plan matcher; do not reimplement it."""
    path = ROOT / "scripts" / "fill_variant_matrix.py"
    sp = importlib.util.spec_from_file_location("_fill", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


#: (key in the table, manifest family): the protocol's objective, then the second.
FAMILIES = (("points", "allocated"), ("points_macs", "allocated_macs"))


def _points(key: str, family: str = "allocated") -> list[dict]:
    """Every allocated cell of this model and objective, with its measured compression."""
    man = json.loads(manifest_path(key).read_text())
    out = []
    for cell in man["measurements"].get(family, []):
        for pt in cell.get("points", []):
            out.append({"cell": ROOT / cell["cell"],
                        "stamp": cell.get("stamp", {}),
                        "param_red_pct": pt["param_red_pct"],
                        "seed": pt.get("seed")})
            break                       # one structural point per cell
    return sorted(out, key=lambda e: e["param_red_pct"])


def _pruned_model(key: str, rspec, entry, fv, device: str):
    """Rebuild the network this cell measured, from its committed plan."""
    from suture.engine.selection import apply_panel, load_panel, panel_for_seed

    cell = entry["cell"]
    rows = list(csv.DictReader((cell / ladder_csv_name(key)).open()))
    seed = next((int(r["seed"]) for r in rows if r["seed"]), None)
    ref = next(r for r in rows if r["arm"] == "full"
               and (r["seed"] or None) == (None if seed is None else str(seed)))
    plan_path = fv._find_plan(key, cell, round(float(ref["param_red_pct"]), 6))
    panel_path = fv._find_panel(entry["stamp"]["scores_sha256"])
    plan_doc = json.loads(plan_path.read_text())

    model = rspec.build(seed=seed, device=device)
    model.eval()
    plan = apply_panel(plan_doc["plan"],
                       panel_for_seed(load_panel(panel_path), seed),
                       entry["stamp"]["metric"])
    # One shared consumer state across the whole plan, and the consumer
    # specs passed whole; see `apply_plan_surgery`.
    apply_plan_surgery(model, plan, device=device)
    return model, plan_path, seed, float(ref["param_red_pct"])


# What each network's dense count must be made of.  An operator with no
# registered handler contributes zero and says nothing, so a torch upgrade that
# drops a formula would quietly shrink a total.  This refuses instead.
EXPECTED_OPS: dict[str, set[str]] = {
    "simplecnn": {"aten.convolution", "aten.addmm"},
    "resnet20": {"aten.convolution", "aten.addmm"},
    "yolo_nas_pose_n": {"aten.convolution"},
    # `aten.bmm` is the attention products, a quarter of this network's
    # arithmetic, and the whole reason the aten counter was adopted.
    "rfdetr_large": {"aten.convolution", "aten.addmm", "aten.bmm"},
}


def _check_composition(key: str, counted: dict[str, int]) -> None:
    got = {k for k, v in counted.items() if k != "total" and v > 0}
    missing = EXPECTED_OPS[key] - got
    if missing:
        raise SystemExit(
            f"  ! {key}: the counter reported nothing for {sorted(missing)}. "
            f"An operator with no registered handler contributes zero silently, "
            f"so this is a wrong total, not a smaller one. Counted: "
            f"{sorted(got)} under torch {torch.__version__}.")


def _markdown(doc: dict) -> str:
    """The same table a reader can scan, regenerated beside the JSON."""
    L = ["# Multiply-accumulates, dense and at every allocated operating point",
         "",
         "Generated by `scripts/mac_table.py`; never edited by hand.",
         "",
         f"**Counter**: {doc['counter']}, under torch {doc['torch_version']}.",
         "",
         f"**Covers**: {doc['covers']}.",
         "",
         f"{doc['note']}.", ""]
    for key, rec in doc["models"].items():
        by = ", ".join(f"{k.split('.')[-1]} {v / 1e9:.4f} G"
                       for k, v in rec["macs_dense_by_op"].items())
        L += [f"## {rec['display_name']}", "",
              f"Input {rec['input_size']}, dense **{rec['macs_dense'] / 1e9:.4f} G** "
              f"multiply-accumulates ({by}), {rec['params_dense']:,} parameters.",
              "",
              "| operating point | parameters removed | MACs | MACs removed |",
              "|---|---|---|---|"]
        for p in rec["points"]:
            L.append(f"| {p['cell'].rsplit('/', 1)[-1]} | {p['param_red_pct']:.3f} % "
                     f"| {p['macs'] / 1e9:.4f} G | **{p['mac_red_pct']:.3f} %** |")
        L.append("")
        if rec.get("points_macs"):
            L += ["Allocated under the second objective (multiply-accumulates removed):", "",
                  "| operating point | parameters removed | MACs | MACs removed |",
                  "|---|---|---|---|"]
            for p in rec["points_macs"]:
                L.append(f"| {p['cell'].rsplit('/', 1)[-1]} | {p['param_red_pct']:.3f} % "
                         f"| {p['macs'] / 1e9:.4f} G | **{p['mac_red_pct']:.3f} %** |")
            L.append("")
    return "\n".join(L) + "\n"


def _rss() -> str:
    """Current resident memory, so a run that is heading for a kill says so."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return f"   [rss {int(line.split()[1]) // 1024} MiB]"
    except OSError:
        pass
    return ""


def _order_points(rec: dict, entries: list, cell_of: dict, pkey: str = "points") -> None:
    """Canonical point order, whatever order the parts were computed in.

    The committed file has one byte form and the gate compares bytes, so a
    table assembled across several processes must sort to the same order as a
    table built in one.
    """
    rank = {cell_of[id(e)]: i for i, e in enumerate(entries)}
    rec[pkey].sort(key=lambda p: rank.get(p["cell"], len(rank)))


PROVENANCE = ("torch_version", "torch_versions_verified", "reproductions")


def verified_versions(doc: dict) -> list[str]:
    """Versions this table is known to reproduce under.

    Absent means "only the one that produced it", so a table written before
    this field existed still reads correctly and needs no regeneration.
    """
    return list(doc.get("torch_versions_verified") or [doc["torch_version"]])


def _values_only(doc: dict) -> str:
    """The measurement, with provenance stripped, for comparing two runs."""
    return json.dumps({k: v for k, v in doc.items() if k not in PROVENANCE},
                      sort_keys=True)


def _record_verified(committed: Path, regenerated: Path) -> int:
    """Record that another machine reproduced this table, and keep its file.

    Refuses unless every value matches.

    The artefact is retained and its sha256 recorded, because an earlier
    version of this record was made against a file RECONSTRUCTED to match a
    diff that had been read by eye. That proves only that the reconstruction
    was done correctly; it does not prove the committed table matches what the
    other machine actually produced. The evidence must be the file, not a
    report about the file, so the file is copied in beside the table.
    """
    import hashlib
    import shutil

    if not committed.is_file():
        raise SystemExit(f"  ! no committed table at {committed}")
    if not regenerated.is_file():
        raise SystemExit(f"  ! no regenerated table at {regenerated}")
    raw = regenerated.read_bytes()
    a, b = json.loads(committed.read_text()), json.loads(raw)
    if _values_only(a) != _values_only(b):
        raise SystemExit(
            f"  ! {regenerated} does not reproduce {committed}: the values "
            "differ, not just the provenance. REFUSING to record it as "
            "verified. Diff the two per operating point.")
    ver = b["torch_version"]
    digest = hashlib.sha256(raw).hexdigest()

    reps = {r["torch_version"]: r for r in a.get("reproductions", [])}
    if ver in reps and reps[ver].get("sha256") == digest:
        print(f"  torch {ver} is already recorded, same artefact ({digest[:12]})")
        return 0

    # keep the artefact itself, not a claim about it
    store = committed.parent / "reproductions"
    store.mkdir(parents=True, exist_ok=True)
    kept = store / f"mac_costs_torch_{ver.replace('+', '_')}.json"
    shutil.copyfile(regenerated, kept)

    # The table is not always under the repository root (a scratch copy in a
    # test, a file on another machine), so record a repo-relative path when
    # there is one and the plain path otherwise, rather than raising.
    try:
        where = str(kept.relative_to(ROOT))
    except ValueError:
        where = str(kept)
    reps[ver] = {"torch_version": ver, "sha256": digest, "artefact": where,
                 "n_points": sum(len(m["points"]) for m in b["models"].values())}
    a["reproductions"] = [reps[k] for k in sorted(reps)]
    a["torch_versions_verified"] = sorted(set(verified_versions(a)) | {ver})
    committed.write_text(json.dumps(a, indent=2) + "\n")
    print(f"  values identical across {reps[ver]['n_points']} operating points")
    print(f"  recorded torch {ver}, sha256 {digest}")
    print(f"  artefact kept at {where}")
    print(f"  now verified under: {', '.join(a['torch_versions_verified'])}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", choices=sorted(MODELS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--record-verified-from", default=None, metavar="PATH",
                    help="PATH is a regeneration of this table produced under "
                         "another torch. Verify every value matches the "
                         "committed table, then record that torch version as "
                         "one the table reproduces under. Measures nothing.")
    ap.add_argument("--max-points", type=int, default=None, metavar="N",
                    help="WORKER MODE: compute at most N pending operating "
                         "points, then exit 0. With --resume and N=1 this is "
                         "one point per PROCESS, which is the only way to bound "
                         "peak memory on a model whose usage grows per point. "
                         "The caller re-invokes until the table is complete.")
    ap.add_argument("--resume", action="store_true",
                    help="keep the models already present in --out and compute "
                         "only the rest, writing after each model. The four "
                         "models run in one process and the counter's forward "
                         "pass retains its whole autograd graph (it needs a "
                         "grad_fn; see flops.aten_macs), so peak memory is "
                         "cumulative and RF-DETR-Large at 704 sq is the worst "
                         "of them. One model per process returns the memory to "
                         "the OS between models; this flag is what makes that "
                         "assemble into one table.")
    args = ap.parse_args()

    if args.record_verified_from:
        return _record_verified(
            Path(args.out) if args.out
            else cross_dir("derived_tables") / "mac_costs.json",
            Path(args.record_verified_from))

    fv = _fill_module()
    keys = args.model or list(MODELS)
    doc: dict = {
        "generated_by": "scripts/mac_table.py",
        # The counter is formula-based and its operator coverage can change
        # between releases, so the version it was produced under is part of the
        # artefact. A regeneration under a different torch is a different
        # measurement until it has been re-checked.
        "torch_version": torch.__version__,
        # Every version this table's values have been REPRODUCED under.
        # The counter is formula-based and an operator with no registered
        # handler contributes zero silently, so a torch change could shrink a
        # total without a word. That is why the version is part of the
        # artefact. But a single version makes the gate unpassable when the
        # machine with the memory to run RF-DETR-Large and the machine with the
        # recorded torch are different machines, which is the situation here.
        # So the guard is kept and widened: reproduction under a NEW version is
        # recorded explicitly, by --record-verified-from, and never assumed.
        "torch_versions_verified": [torch.__version__],
        "counter": "torch.utils.flop_counter.FlopCounterMode, math attention "
                   "backend forced; FLOPs halved to multiply-accumulates",
        "covers": "every convolution, matrix product and attention product one "
                  "forward pass executes, over the whole model, for one sample "
                  "at the network's own input size",
        "note": "a multiply-accumulate count does not depend on the repair "
                "variant: the solve writes biases, and a bias is an addition",
        "models": {},
    }

    out = Path(args.out) if args.out else cross_dir("derived_tables") / "mac_costs.json"
    if args.resume and out.is_file():
        prev = json.loads(out.read_text())
        # A table half-measured under one torch and half under another is a
        # mixed measurement, not a table. The version is part of the artefact.
        if prev.get("torch_version") != doc["torch_version"]:
            raise SystemExit(
                f"  ! {out} was written under torch {prev.get('torch_version')} "
                f"and this is {doc['torch_version']}. Resuming would mix two "
                "measurements. Delete it and start again.")
        doc["models"] = prev.get("models", {})
        # Do NOT drop a key that is already present. Presence means the
        # DENSE pass is done, not that the model is finished: a run killed
        # part-way leaves a record holding some of its points, and dropping the
        # key here would skip the rest forever. The per-point `have` check
        # below is what decides what still needs computing, and a fully
        # finished model costs no model build at all.
        started = [k for k in keys if k in doc["models"]]
        if started:
            part = ", ".join(
                f"{k} {len(doc['models'][k].get('points', []))} point(s)"
                for k in started)
            print(f"  resuming: {part}")

    def _write() -> None:
        # Canonical order, ALWAYS. The models may have been computed in any
        # order, across any number of processes; the committed file has one
        # byte form and the gate compares bytes.
        doc["models"] = {k: doc["models"][k] for k in MODELS if k in doc["models"]}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2) + "\n")
        out.with_suffix(".md").write_text(_markdown(doc))

    for key in keys:
        sp = spec(key)
        rspec = R.get(sp["model"])
        size = tuple(rspec.input_size)
        # --- the dense pass, unless a previous process already did it --------
        rec = doc["models"].get(key)
        if rec is None:
            dense_model = rspec.build(device=args.device)
            dense_model.eval()
            dense = aten_macs(dense_model, size, args.device)
            _check_composition(key, dense)
            rec = {"display_name": sp["display"], "input_size": list(size),
                   "macs_dense": dense["total"],
                   "macs_dense_by_op": {k: v for k, v in dense.items()
                                        if k != "total"},
                   "params_dense": int(count_params(dense_model)),
                   "points": []}
            del dense_model
            gc.collect()
            doc["models"][key] = rec
            _write()
            print(f"{sp['display']:>16}  dense {rec['macs_dense']/1e9:10.4f} G"
                  f"{_rss()}", flush=True)

        # --- the operating points, one at a time, each one durable -----------
        # PER POINT, not per model. RF-DETR-Large reached 10.7 GiB of
        # resident memory part-way through its eighth point and was killed;
        # writing only after the whole model threw away the six points that had
        # already succeeded. A point already recorded is never recomputed, so
        # re-running this command advances the table even if each run is killed.
        # Both allocation objectives: `points` (parameters, the protocol's) and,
        # only once its cells exist, `points_macs`, so a table without the second
        # objective keeps its form.
        budget = args.max_points
        for pkey, family in FAMILIES:
            entries = _points(key, family)
            if not entries and pkey not in rec:
                continue
            cell_of = {id(e): str(e["cell"].relative_to(ROOT)) for e in entries}
            # A point is identified by its cell AND the plan that cell measured: a
            # re-run recreates the same `budget_*` names with new plans, and a cost
            # keyed on the name alone would be printed beside another plan's accuracy.
            digest_of = {id(e): json.loads((e["cell"] / "cell.json").read_text())["plan_sha256"]
                         for e in entries}
            current = {(cell_of[id(e)], digest_of[id(e)]) for e in entries}
            rec[pkey] = [p for p in rec.get(pkey, [])
                         if (p["cell"], p.get("plan_sha256")) in current]
            have = {(p["cell"], p["plan_sha256"]) for p in rec[pkey]}
            for entry in entries:
                if (cell_of[id(entry)], digest_of[id(entry)]) in have:
                    continue
                if budget is not None and budget <= 0:
                    remaining = len([e for e in entries
                                     if (cell_of[id(e)], digest_of[id(e)]) not in have])
                    print(f"  worker budget spent; {remaining} point(s) still "
                          f"pending for {key} ({pkey}). Re-invoke to continue.", flush=True)
                    break
                if budget is not None:
                    budget -= 1
                model, plan_path, seed, red = _pruned_model(key, rspec, entry, fv,
                                                            args.device)
                got = aten_macs(model, size, args.device)
                del model
                gc.collect()
                rec[pkey].append({
                    "cell": cell_of[id(entry)],
                    "plan": str(plan_path.relative_to(ROOT)),
                    "plan_sha256": digest_of[id(entry)],
                    "seed": seed,
                    "param_red_pct": red,
                    "macs": got["total"],
                    "mac_red_pct": round(100.0 * (1 - got["total"] / rec["macs_dense"]), 3),
                })
                have.add((cell_of[id(entry)], digest_of[id(entry)]))
                _order_points(rec, entries, cell_of, pkey)
                _write()
                print(f"{'':>16}  {entry['cell'].name:>14} "
                      f"{got['total']/1e9:10.4f} G  "
                      f"{rec[pkey][-1]['mac_red_pct']:7.3f} %  "
                      f"(params {red:6.3f} %){_rss()}", flush=True)
            _order_points(rec, entries, cell_of, pkey)
            _write()
        gc.collect()

    _write()
    try:
        print("wrote", out.relative_to(ROOT))
    except ValueError:
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
