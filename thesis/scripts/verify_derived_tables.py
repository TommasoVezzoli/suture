"""
===============================================================================
File:               verify_derived_tables.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Rebuild every derived table from the committed cells and require it to
                    come back identical. Nothing is measured and no GPU is needed.

                    A generator that accepts an output path writes to a scratch directory;
                    the others write in place, and `_unchanged` restores every file they
                    touch. `--with-reachable-mass` also rebuilds the reachable parameters and
                    the operation counts, which load the four networks.

Usage (from thesis/):
    python scripts/verify_derived_tables.py
===============================================================================
"""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from thesis.results_layout import FINAL, cross_dir  # noqa: E402  # noqa: F401
from thesis.results_layout import ORDER as ORDER_MODELS  # noqa: E402

PY = sys.executable


def _run(cmd: list[str]) -> tuple[int, str]:
    """Run a generator and return (returncode, a diagnosable tail).

    The tail alone is NOT a diagnosis. A child killed by a signal writes no
    traceback, so the last bytes are whatever it happened to be printing, and a
    reader sees library warnings and concludes the warnings were the fault. The
    exit status is what distinguishes the cases, so it is put IN the message:
    a negative returncode is a SIGNAL (-9 is the OOM killer), not an error the
    script chose to report.
    """
    p = subprocess.run(cmd, capture_output=True, text=True)
    rc = p.returncode
    if rc < 0:
        try:
            name = signal.Signals(-rc).name
        except ValueError:
            name = "?"
        head = (f"KILLED BY SIGNAL {-rc} ({name}); the child wrote no traceback, "
                f"so the text below is where it stopped, not why. ")
    elif rc:
        head = f"exit {rc}; tail follows. "
    else:
        head = ""
    return rc, head + (p.stdout + p.stderr)[-1200:]


# Models whose MAC pass must be isolated, one operating point per process.
# Named explicitly rather than applied to everything: the other three finish
# a whole model in seconds and a process launch each would cost more than it
# saves. RF-DETR-Large is here because its usage grows per point and resets
# only on process exit; the cause is undiagnosed and documented as such.
PER_POINT_ISOLATION = {"rfdetr_large"}


def _model_cells(path: Path, key: str, pkey: str = "points") -> list[str]:
    """The operating points a partially built table already holds, in order."""
    if not path.is_file():
        return []
    try:
        rec = json.loads(path.read_text())["models"].get(key)
    except (ValueError, KeyError):
        return []
    return [p["cell"] for p in (rec or {}).get(pkey, [])]


def _model_points(path: Path, key: str, pkeys=("points",)) -> int:
    return sum(len(_model_cells(path, key, k)) for k in pkeys)


def _strip_counter_line(p: Path) -> str:
    """The markdown minus its provenance line, which names the torch version."""
    return "\n".join(l for l in p.read_text().splitlines()
                     if not l.startswith("**Counter**:"))


def _json_eq(a: Path, b: Path, ignore: tuple[str, ...] = ()) -> bool:
    """Numeric equality, ignoring fields that legitimately record a path."""
    da, db = json.loads(a.read_text()), json.loads(b.read_text())
    for k in ignore:
        da.pop(k, None)
        db.pop(k, None)
    return json.dumps(da, sort_keys=True) == json.dumps(db, sort_keys=True)



@contextlib.contextmanager
def _unchanged(paths):
    """Snapshot every path, hand the snapshot back, restore all of it after.

    Restoration is in `finally` and covers EXISTENCE as well as bytes.
    Three ways an in-place check has silently repaired what it was checking:

    * a generator writing a SECOND output nobody snapshotted -- the JSON check
      repaired a stale TeX table, and the TeX check then compared the
      repaired file against itself.  A corrupted table scored 10/10, exit 0.
    * a generator exiting non-zero AFTER writing, leaving partial output in
      place because the restore sat on the success path.
    * a generator DELETING an expected output, so the comparison raised before
      anything was put back.

    Restoring the committed bytes is deliberate even on failure: the point is
    that the repository is left exactly as it was found, so a real staleness
    is still there on the next run.
    """
    before = {p: (p.read_bytes() if p.is_file() else None) for p in paths}
    try:
        yield before
    finally:
        for p, b in before.items():
            if b is None:
                if p.is_file():
                    p.unlink()
            elif not p.is_file() or p.read_bytes() != b:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-reachable-mass", action="store_true")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="derived_"))
    checks: list[tuple[str, bool, str]] = []

    # --- 1. the conditional-predictability tables ---------------------------
    # Sources come from the COMMITTED table's own record, so this cannot
    # silently verify a different set of inputs from the one that produced it.
    for key in ("resnet20", "yolo_nas_pose_n", "rfdetr_large"):
        committed = cross_dir("conditional_predictability") / f"recovery_table_{key}.json"
        if not committed.is_file():
            continue
        rec = json.loads(committed.read_text())
        out, out_md = tmp / f"rec_{key}.json", tmp / f"rec_{key}.md"
        cmd = [PY, str(ROOT / "scripts" / "covariance_recovery_table.py"),
               "--covariance", *rec["covariance"],
               "--none-csv", *rec["none_csv"],
               "--full-csv", *rec["full_csv"],
               "--floor-pp", str(rec["floor_pp"]),
               "--out", str(out), "--out-md", str(out_md)]
        if rec.get("mean_shift_csv"):
            cmd += ["--mean-shift-csv", *rec["mean_shift_csv"]]
        rc, tail = _run(cmd)
        md_ok = (out_md.is_file() and
                 out_md.read_bytes() ==
                 (cross_dir("conditional_predictability") /
                  f"recovery_table_{key}.md").read_bytes())
        checks.append((f"recovery_table_{key}",
                       rc == 0 and out.is_file() and md_ok
                       and _json_eq(out, committed),
                       "byte" if rc == 0 else tail))

    # --- 1b. the calibration-draw table, once it exists ----------------------
    # Its generator refuses to write when a replicate's unrepaired score differs
    # from the protocol cell's, so a non-zero exit here is that gate firing.
    # Every output goes to tmp, the TeX included: a generator left to write
    # its TeX to the committed path repairs a stale file and the check passes.
    generated = ROOT / "latex/sections/generated"
    committed = cross_dir("derived_tables") / "calibration_draws.json"
    if committed.is_file():
        out, tex = tmp / "calibration_draws.json", tmp / "res_draws_table.tex"
        rc, tail = _run([PY, str(ROOT / "scripts" / "calibration_draws.py"),
                         "--out", str(out), "--tex", str(tex)])
        checks.append(("calibration_draws",
                       rc == 0 and out.is_file()
                       and out.read_bytes() == committed.read_bytes(),
                       "byte" if rc == 0 else tail))
        checks.append(("res_draws_table",
                       rc == 0 and tex.is_file()
                       and tex.read_bytes() == (generated / tex.name).read_bytes(),
                       "committed bytes are STALE (regenerate with calibration_draws.py)"
                       if rc == 0 else tail))

    # --- 1c. every allocated point under both objectives --------------------
    committed = cross_dir("derived_tables") / "objective_points.json"
    if committed.is_file():
        out = tmp / "objective_points.json"
        rc, tail = _run([PY, str(ROOT / "scripts" / "objective_points.py"),
                         "--out", str(out)])
        checks.append(("objective_points",
                       rc == 0 and out.is_file()
                       and out.read_bytes() == committed.read_bytes(),
                       "byte" if rc == 0 else tail))

    # --- 1c'. the plans built for the other variants, against the solve's ----
    committed = cross_dir("derived_tables") / "variant_built_plans.json"
    if committed.is_file():
        out, tex = tmp / "variant_built_plans.json", tmp / "app_variant_built.tex"
        rc, tail = _run([PY, str(ROOT / "scripts" / "variant_built_plans.py"),
                         "--out", str(out), "--tex", str(tex)])
        checks.append(("variant_built_plans",
                       rc == 0 and out.is_file()
                       and out.read_bytes() == committed.read_bytes()
                       and out.with_suffix(".md").read_bytes()
                       == committed.with_suffix(".md").read_bytes(),
                       "byte" if rc == 0 else tail))
        checks.append(("app_variant_built",
                       rc == 0 and tex.is_file()
                       and tex.read_bytes() == (ROOT / "latex/sections/generated"
                                                / tex.name).read_bytes(),
                       "committed bytes are STALE (regenerate with variant_built_plans.py)"
                       if rc == 0 else tail))

    # --- 1c''. the same checkpoints at a smaller input, on the MAC plane -----
    committed = cross_dir("derived_tables") / "smaller_inputs.json"
    if committed.is_file():
        out = tmp / "smaller_inputs.json"
        rc, tail = _run([PY, str(ROOT / "scripts" / "smaller_inputs.py"), "table",
                         "--out", str(out)])
        checks.append(("smaller_inputs",
                       rc == 0 and out.is_file()
                       and out.read_bytes() == committed.read_bytes()
                       and out.with_suffix(".md").read_bytes()
                       == committed.with_suffix(".md").read_bytes(),
                       "byte" if rc == 0 else tail))

    # --- 1d. the latency table, once the readouts exist --------------------
    # Its generator refuses a network failing `graph_matches`, a CPU dense drift
    # above 2 %, a failed or missing GPU mode, a GPU dense-against-dense reading
    # further than 1 % from 1, and a network that differs between the two
    # readouts, so a non-zero exit here is one of those gates firing.
    committed = cross_dir("derived_tables") / "latency.json"
    if committed.is_file():
        out = tmp / "latency.json"
        texs = [tmp / "res_latency_table.tex", tmp / "app_latency_tables.tex"]
        rc, tail = _run([PY, str(ROOT / "scripts" / "latency_table.py"), "--out", str(out),
                         "--tex", str(texs[0]), "--app-tex", str(texs[1])])
        checks.append(("latency",
                       rc == 0 and out.is_file()
                       and out.read_bytes() == committed.read_bytes()
                       and out.with_suffix(".md").read_bytes()
                       == committed.with_suffix(".md").read_bytes(),
                       "byte" if rc == 0 else tail))
        for tex in texs:
            checks.append((tex.stem,
                           rc == 0 and tex.is_file()
                           and tex.read_bytes() == (generated / tex.name).read_bytes(),
                           "committed bytes are STALE (regenerate with latency_table.py)"
                           if rc == 0 else tail))

    # --- 2. reachable mass, optional ----------------------------------------
    if args.with_reachable_mass:
        out = tmp / "reachable_mass.json"
        rc, tail = _run([PY, str(ROOT / "scripts" / "reachable_mass.py"),
                         "--out", str(out)])
        committed = cross_dir("derived_tables") / "reachable_mass.json"
        checks.append(("reachable_mass",
                       rc == 0 and out.is_file()
                       and _json_eq(out, committed,
                                     ignore=("command", "generated",
                                             "_command", "_produced")),
                       "numeric" if rc == 0 else tail))
    else:
        print("  (reachable_mass skipped; --with-reachable-mass loads all four "
              "pretrained networks)")

    # --- 2b. the multiply-accumulate table, optional -------------------------
    # Excluded by default for the same reason as reachable mass: it builds all
    # four pretrained networks. It is the source of every MAC figure the thesis
    # prints, so a stale one is a wrong printed number.
    if args.with_reachable_mass:
        out = tmp / "mac_costs.json"
        # One network per process: the counter keeps its whole autograd graph, so
        # running all four in one adds their memory up. `--resume` assembles the
        # parts in canonical order, byte for byte as a single process would.
        import importlib.util as _ilu
        _sp = _ilu.spec_from_file_location("mt", ROOT / "scripts" / "mac_table.py")
        _mt = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_mt)

        # RF-DETR-Large's memory also grows with every point counted in one
        # process, so it gets a process per point.
        rc, tail = 0, ""
        for key in ORDER_MODELS:
            # Both allocation objectives; the second only where its cells exist.
            wants = {pk: [str(e["cell"].relative_to(ROOT)) for e in _mt._points(key, fam)]
                     for pk, fam in _mt.FAMILIES}
            wants = {pk: w for pk, w in wants.items() if w or pk == "points"}
            want = [c for w in wants.values() for c in w]
            per_point = key in PER_POINT_ISOLATION
            cmd = [PY, str(ROOT / "scripts" / "mac_table.py"),
                   "--model", key, "--out", str(out), "--resume"]
            if per_point:
                cmd += ["--max-points", "1"]
            # bounded: one worker per point, plus one for the dense pass
            for _ in range(len(want) + 2 if per_point else 1):
                if _model_points(out, key, tuple(wants)) >= len(want):
                    break
                rc, tail = _run(cmd)
                if rc != 0:
                    tail = f"[model {key}] " + tail
                    break
            if rc != 0:
                break
            # Completeness and canonical order, per model, before moving on.
            got = [c for pk in wants for c in _model_cells(out, key, pk)]
            if got != want:
                why = f"{len(got)} of {len(want)} point(s) present"
                if len(got) == len(want):
                    at = next(i for i, (g, w) in enumerate(zip(got, want))
                              if g != w)
                    why = f"complete but out of canonical order at index {at}"
                rc, tail = 1, (f"[model {key}] the workers did not leave a "
                               f"complete table in canonical order: {why}")
                break
        committed = cross_dir("derived_tables") / "mac_costs.json"
        # Compare the MEASUREMENT, then check the provenance separately.
        # The torch version is part of the artefact on purpose: the counter is
        # formula-based, so an operator losing its handler in a release would
        # shrink a total silently. But the machine with the memory to run
        # RF-DETR-Large and the machine carrying the recorded torch are not the
        # same machine here, so comparing the version as if it were a value
        # makes the gate unpassable everywhere. The values must match exactly;
        # the version must be one the table is RECORDED as reproducing under,
        # and a new one is reported, never assumed.
        import importlib.util as _ilu
        _sp = _ilu.spec_from_file_location("mt", ROOT / "scripts" / "mac_table.py")
        _mt = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_mt)
        md_ok = (out.with_suffix(".md").is_file() and
                 _strip_counter_line(out.with_suffix(".md")) ==
                 _strip_counter_line(committed.with_suffix(".md")))
        values_ok = (rc == 0 and out.is_file()
                     and _json_eq(out, committed, ignore=_mt.PROVENANCE)
                     and md_ok)
        note = "byte" if rc == 0 else tail
        if values_ok:
            ran_under = json.loads(out.read_text())["torch_version"]
            known = _mt.verified_versions(json.loads(committed.read_text()))
            if ran_under not in known:
                values_ok = False
                note = (f"values REPRODUCE exactly under torch {ran_under}, but "
                        f"that version is not recorded (recorded: "
                        f"{', '.join(known)}). Record it:\n"
                        f"      python scripts/mac_table.py "
                        f"--record-verified-from {out}")
        checks.append(("mac_costs", values_ok, note))
    else:
        print("  (mac_costs skipped; --with-reachable-mass loads all four "
              "pretrained networks)")

    # --- 3. the per-model manifests ------------------------------------------
    # This used to regenerate IN PLACE and pass on a zero exit code, which is
    # not a check at all: a stale committed manifest was silently rewritten and
    # the gate still said PASS. Regenerate into a scratch tree and COMPARE.
    from thesis.results_layout import ORDER, manifest_path
    man = {k: manifest_path(k) for k in ORDER}
    with _unchanged(list(man.values())) as before:
        rc, tail = _run([PY, str(ROOT / "scripts" / "build_result_manifests.py"),
                         "--no-readme"])
        after = {k: (q.read_bytes() if q.is_file() else None)
                 for k, q in man.items()}
    absent = [k for k in ORDER if before[man[k]] is None]
    gone = [k for k in ORDER if before[man[k]] is not None and after[k] is None]
    drift = [k for k in ORDER if before[man[k]] is not None
             and after[k] is not None and after[k] != before[man[k]]]
    note = ""
    if absent:
        note = f"manifest(s) NOT committed: {absent}"
    elif gone:
        note = f"the generator DELETED committed manifest(s): {gone}"
    elif rc != 0:
        note = tail
    elif drift:
        note = (f"committed manifest(s) STALE (regenerate with "
                f"build_result_manifests.py): {drift}")
    checks.append(("manifests", not note, note))

    # --- 4. chapter 6's generated tables and the result matrix ---------------
    # These are inputs to the thesis, so a stale one is a wrong printed number.
    # GROUPED BY GENERATOR, and the grouping is load-bearing.
    # A generator that writes a JSON and a TeX, checked as two entries, ran
    # twice: the first invocation silently REPAIRED a stale TeX on disk, and the
    # second then compared the repaired file against itself and passed. A
    # deliberately corrupted variant table scored 10/10 and exit 0. One
    # invocation per generator, every output of that generator snapshotted
    # before it and compared after it.
    for script, targets in (
            ("operating_point_variants.py",
             (("operating_point_variants",
               cross_dir("derived_tables") / "operating_point_variants.json"),)),
            ("allocation_table.py",
             (("allocation_additivity",
               cross_dir("derived_tables") / "allocation_additivity.json"),
              ("res_allocation_table",
               ROOT / "latex/sections/generated/"
                      "res_allocation_table.tex"))),
            ("representative_points.py",
             (("representative_points",
               cross_dir("derived_tables") / "representative_points.json"),
              ("res_representative_table",
               ROOT / "latex/sections/generated/"
                      "res_representative_table.tex"),
              ("res_representative_variants",
               ROOT / "latex/sections/generated/"
                      "res_representative_variants.tex"))),
            ("appendix_tables.py",
             (("app_full_tables",
               ROOT / "latex/sections/generated/"
                      "app_full_tables.tex"),
              # The operation totals the appendix prints.
              ("app_cost_totals",
               ROOT / "latex/sections/generated/"
                      "app_cost_totals.tex"),
              ("app_mechanism_tables",
               ROOT / "latex/sections/generated/"
                      "app_mechanism_tables.tex"))),
            ("result_matrix.py",
             (("RESULT_MATRIX", ROOT / "RESULT_MATRIX.md"),))):
        paths = [q for _n, q in targets]
        with _unchanged(paths) as before:
            cmd = [PY, str(ROOT / "scripts" / script)]
            if script == "result_matrix.py":
                cmd += ["--markdown", str(targets[0][1])]
            rc, tail = _run(cmd)
            # Read every output BEFORE the guard puts the committed bytes back.
            after = {q: (q.read_bytes() if q.is_file() else None)
                     for q in paths}
        for name, target in targets:
            if before[target] is None:
                note = "not committed"
            elif after[target] is None:
                note = "the generator DELETED it"
            elif rc != 0:
                note = tail
            elif after[target] != before[target]:
                note = f"committed bytes are STALE (regenerate with {script})"
            else:
                note = ""
            checks.append((name, not note, note))

    width = max(len(n) for n, _, _ in checks)
    bad = 0
    for name, ok, note in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}  {note if not ok else ''}")
        bad += 0 if ok else 1
    print(f"\n  {len(checks) - bad}/{len(checks)} derived tables reproduce")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
