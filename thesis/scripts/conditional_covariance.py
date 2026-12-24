"""
===============================================================================
File:               conditional_covariance.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        How much of the removed activations could be predicted from the kept
                    ones, from the calibration second moments the repair uses. One
                    calibration pass, no evaluation.

                    With S the surviving inputs of the consumer, P the removed ones, A the
                    ridged covariance of S and W_P the consumer's weights on P, the residual
                    covariance of the ridge predictor is

                        E = S_PP - 2 S_PS A^-1 S_SP + S_PS A^-1 S_SS A^-1 S_SP,

                    and two shares are reported per layer and ratio:

                        R2_x = 1 - tr(E) / tr(S_PP)
                               every removed activation weighs the same;
                        R2_y = 1 - tr(W_P E W_P^T) / tr(W_P S_PP W_P^T)
                               weighted by how much the consumer reads each one.

                    `r2_y_exact` is the share the repair's own objective reaches at the same
                    ridge. The covariance is centred, so these describe the correlation term
                    and compare with the gain of `full` over `mean_shift`
                    (docs/METHOD.md §4 and §5).

                    The ridge is the repair's (`--l2`, `--ridge-form`). S is every surviving
                    input of the consumer, including channels other branches add through a
                    concatenation. The covariance is captured once per consumer at full
                    width, and each ratio reads a submatrix of it. Rows are taken through
                    `channel_patch_rows`, because `F.unfold` orders them by channel.

                    `covariance_recovery_table.py` sets the result against the measured
                    recovery.
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from suture.engine._wiring import channel_patch_rows  # noqa: E402
from suture.engine.compensation import RIDGE_FORMS  # noqa: E402
from suture.utils.jsonio import write_json  # noqa: E402


def _effective_rank(eigvals: torch.Tensor) -> float:
    """exp(H(p)) for p = eigenvalues normalised to a distribution.

    Reports how many directions Σ_KK actually spans: equal to `d` for a white
    Σ and collapsing towards 1 as the spectrum concentrates. A low effective
    rank is what makes the ridge load-bearing, so it is reported beside R².
    """
    ev = torch.clamp(eigvals.double(), min=0.0)
    tot = ev.sum()
    if tot <= 0:
        return 0.0
    p = ev / tot
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def _partition_rows(c_in: int, offset: int, pruned: list[int],
                    kh: int, kw: int) -> tuple[list[int], list[int]]:
    """Consumer-input patch rows for the survivors and for the removed channels.

    The survivor set is every surviving consumer input channel, not just the
    producer's kept ones. On a concatenation route the consumer also reads
    protected channels from other branches; the cut does not touch them and the
    real repair re-solves over them, so omitting them measures a strictly
    smaller regression than the engine performs. No effect where the producer
    spans the whole input (ResNet-20), load-bearing on YOLO.

    Producer output channel ``j`` lands at consumer input channel
    ``offset + j``. Then channel -> PATCH ROWS, never a direct index.
    """
    removed = {offset + j for j in pruned}
    kept_ch = [c for c in range(c_in) if c not in removed]
    return (channel_patch_rows(kept_ch, kh, kw),
            channel_patch_rows(sorted(removed), kh, kw))


def _conditional_r2(sigma: torch.Tensor, rows_k: list[int], rows_p: list[int],
                    ridge: float, w_pruned: torch.Tensor | None = None,
                    y_moments: tuple | None = None) -> dict:
    """Activation and consumer-weighted explained-variance, on one centred Σ.

    `rows_k` / `rows_p` are PATCH ROWS, not channels — the caller is responsible
    for having gone through `_partition_rows` / `channel_patch_rows`.

    `w_pruned` is the consumer's weight restricted to the removed patch rows,
    `[c_out_consumer, |P|]`. Given, `r2_y` is reported; omitted, only `r2_x`.
    """
    K = torch.tensor(rows_k, dtype=torch.long)
    P = torch.tensor(rows_p, dtype=torch.long)
    S_KK = sigma[K][:, K]
    S_PP = sigma[P][:, P]
    S_PK = sigma[P][:, K]

    tr_PP = float(torch.diagonal(S_PP).sum())

    # `ridge` is the repair's λ on the per-sample Σ (see the module header).
    A = S_KK + ridge * torch.eye(S_KK.shape[0], dtype=S_KK.dtype,
                                 device=S_KK.device)
    G = torch.linalg.solve(A, S_PK.t())            # [|K|, |P|] — the predictor

    # Residual COVARIANCE of the ridged predictor, as a matrix: the weighted
    # form needs the whole thing, not its trace.
    #   Σ_e = Σ_PP − 2 Σ_PK A⁻¹ Σ_KP + Σ_PK A⁻¹ Σ_KK A⁻¹ Σ_KP
    cross = S_PK @ G                                # Σ_PK A⁻¹ Σ_KP, symmetric
    quad = G.t() @ (S_KK @ G)                       # Σ_PK A⁻¹ Σ_KK A⁻¹ Σ_KP
    S_e = S_PP - cross - cross.t() + quad
    residual = float(torch.diagonal(S_e).sum())

    # `r2_x_schur` is the Schur complement tr(Σ_PP − Σ_PK A⁻¹ Σ_KP) that
    # `results_final/RESULTS.md`.3 writes down. With λ > 0 it is NOT a residual
    # and can sit either side of the true one; it is kept only so the number
    # can be checked against the design as written, and a test asserts the two
    # converge as λ → 0.
    # A pruned block with no variance (an input identical for every image,
    # such as a decoder's learned queries) has nothing to predict: every ratio
    # with it as denominator is undefined, written as null. The record is still
    # complete, its zero energies contributing nothing to a producer's sum.
    out = {
        "r2_x": float("nan") if tr_PP <= 0 else 1.0 - residual / tr_PP,
        "r2_x_schur": (float("nan") if tr_PP <= 0 else
                       1.0 - (tr_PP - float(torch.diagonal(cross).sum())) / tr_PP),
        "tr_pp": tr_PP,
        "tr_residual": residual,
        "eff_rank_kk": _effective_rank(torch.linalg.eigvalsh(S_KK)),
        "d_kept": int(S_KK.shape[0]),
        "d_pruned": int(S_PP.shape[0]),
    }

    # The consumer-weighted form — the quantity the closed form actually
    # optimises, since it reconstructs the consumer OUTPUT. A removed channel
    # the consumer barely reads cannot hurt it however unpredictable it is.
    if w_pruned is not None:
        Wp = w_pruned.to(S_PP.dtype)
        tr_pp_y = float((Wp @ S_PP * Wp).sum())
        tr_res_y = float((Wp @ S_e * Wp).sum())
        out.update({
            "r2_y": (float("nan") if tr_pp_y <= 0 else 1.0 - tr_res_y / tr_pp_y),
            "tr_pp_y": tr_pp_y,
            "tr_residual_y": tr_res_y,
        })
    else:
        out["r2_y"] = float("nan")

    # `r2_y` is a PREDICTIVE-ridge diagnostic and is NOT literally the
    # repair's objective at λ > 0. The engine ridge-regresses X_K -> Y DIRECTLY,
    # whose residual is
    #     W_K (I − Σ_KK A⁻¹) X_K  +  W_P (X_P − Σ_PK A⁻¹ X_K),
    # i.e. the direct solve also shrinks the surviving W_K contribution. `r2_y`
    # carries only the second term. The two agree as λ → 0 and differ at O(λ).
    # `r2_y_exact` is the real thing, off the SAME captured moments: with
    # W* = Σ_YK A⁻¹ the engine's own solution,
    #     R²_y_exact = 1 − [tr Σ_YY − 2 tr(W* Σ_KY) + tr(W* Σ_KK W*ᵀ)]
    #                      / tr(W_P Σ_PP W_Pᵀ)
    # — numerator the repaired output residual, denominator the UNREPAIRED one
    # (dropping P with W_K untouched leaves exactly W_P X_P).
    if y_moments is not None and w_pruned is not None:
        S_YK_full, tr_YY = y_moments
        S_YK = S_YK_full.to(S_KK.dtype)[:, K]
        W_star = torch.linalg.solve(A, S_YK.t()).t()
        tr_res = (tr_YY - 2.0 * float((W_star * S_YK).sum())
                  + float((W_star @ S_KK * W_star).sum()))
        out.update({
            "r2_y_exact": (float("nan") if out.get("tr_pp_y", 0.0) <= 0
                           else 1.0 - tr_res / out["tr_pp_y"]),
            "tr_residual_y_exact": tr_res,
        })
    return out


# The additive pieces, which is why a producer's consumers may be summed.
# Each R² here is `1 - numerator/denominator` where both sides are traces of a
# quadratic form in the CONSUMER's own output space — an energy. Energies add
# across a producer's consumers; the ratio does not. So the producer-level
# statistic sums each side and divides once, which weights every consumer by how
# much of the damage actually flows through it.
_R2_PARTS = {
    "r2_x": ("tr_residual", "tr_pp"),
    "r2_y": ("tr_residual_y", "tr_pp_y"),
    "r2_y_exact": ("tr_residual_y_exact", "tr_pp_y"),
}


def aggregate_by_producer(records, ratio):
    """Collapse per-(producer, consumer) records into one record per producer.

    `conditional_covariance.py` emits one record per pair. On YOLO-NAS-Pose-N 17
    producers feed more than one consumer. Correlating the raw
    records against a per-producer recovery would then

      * pseudo-replicate — a 3-consumer producer contributes three points
        carrying the *same* recovery, inflating n from 70 to 90 and silently
        weighting fan-out producers threefold; and
      * corrupt depth — enumerating records gives one producer three
        different depth indices.

    Sum `n_patches · numerator` and `n_patches · denominator`, then divide
    once: never average or median the per-consumer ratios, and never sum the
    traces unweighted. Σ is a per-patch average covariance, so a trace off it
    is an average energy per patch; the total is `n_c · trace_c`. Fan-out
    consumers need not share `n_c` (a stride-2 consumer sees a quarter the
    patches of a stride-1 one), and unweighted sums would give them equal say. A median of ratios is a
    distribution summary that weights a tiny consumer like a huge one; the
    summed form weights each consumer by its share of the energy, which is what
    "this producer's predictability" has to mean.

    A producer is returned only if every one of its consumers contributed.
    A partial aggregate is another quantity, so a producer with a skipped consumer (`--max-dim`) or a missing ratio is
    dropped and reported, never silently summed over what is left.

    Returns `(aggregates, dropped)` — `{producer: {...}}` and
    `{producer: reason}`.
    """
    by_prod: dict[str, list] = {}
    for rec in records:
        by_prod.setdefault(rec["producer"], []).append(rec)

    out: dict[str, dict] = {}
    dropped: dict[str, str] = {}
    for pname, recs in by_prod.items():
        skipped = [r for r in recs if "skipped" in r]
        if skipped:
            dropped[pname] = (f"{len(skipped)}/{len(recs)} consumer(s) skipped "
                              f"({skipped[0]['skipped']})")
            continue
        absent = [r for r in recs if ratio not in r.get("ratios", {})]
        if absent:
            dropped[pname] = (f"{len(absent)}/{len(recs)} consumer(s) carry no "
                              f"ratio {ratio}")
            continue

        stats = [r["ratios"][ratio] for r in recs]

        # Weight every trace by `n_patches`. `sigma = XtX/n - x̄x̄ᵀ` is a
        # per-patch average covariance, so every trace built from it is an
        # average energy *per patch*, not a total. Two consumers of the same
        # producer need not see the same number of patches — a stride-2 consumer
        # observes a quarter as many as a stride-1 one at the same input — so
        # summing the unweighted traces would give them equal say in the
        # producer's statistic. Total reconstruction energy is `n_c · trace_c`,
        # and that is what sums.
        # Every consumer is weighted, 1:1 producers included. The R² of a
        # lone consumer is identical either way (the weight cancels), but the
        # stored `*_num` / `*_den` are total-energy quantities and a weight of
        # 1.0 would record them in per-patch units instead — two
        # different quantities under one field name, and not comparable with a
        # fan-out producer's.
        if any(r.get("n_patches") is None for r in recs):
            dropped[pname] = ("a consumer carries no `n_patches`, so the traces "
                              "cannot be weighted into a total energy")
            continue
        weights = [float(r["n_patches"]) for r in recs]

        agg = {"producer": pname, "n_consumers": len(recs),
               "consumers": [r["consumer"] for r in recs],
               "n_patches": [int(w) for w in weights],
               "weighted_by": "n_patches"}
        for name, (num_key, den_key) in _R2_PARTS.items():
            num = sum(w * float(st[num_key]) for w, st in zip(weights, stats))
            den = sum(w * float(st[den_key]) for w, st in zip(weights, stats))
            agg[name] = float("nan") if den <= 0 else 1.0 - num / den
            agg[f"{name}_num"] = num
            agg[f"{name}_den"] = den

        # Effective rank is a property of one consumer's Σ_KK and is NOT an
        # energy, so it does not sum. It is reported as an energy-WEIGHTED MEAN
        # (weights `tr_pp_y`, each consumer's share of the unrepaired damage)
        # purely so the control variable stays defined at producer level.
        # It is a summary, not an aggregate, and may not be quoted as one.
        er_w = [w * float(st["tr_pp_y"]) for w, st in zip(weights, stats)]
        total_w = sum(er_w)
        # null in the file is an undefined value: read it back as NaN.
        ranks = [float("nan") if st.get("eff_rank_kk") is None else float(st["eff_rank_kk"])
                 for st in stats]
        agg["eff_rank_kk"] = (float("nan") if total_w <= 0 else
                              sum(r * w for r, w in zip(ranks, er_w)) / total_w)
        agg["eff_rank_kk_is_weighted_mean"] = True
        agg["d_pruned"] = sum(int(st["d_pruned"]) for st in stats)
        out[pname] = agg
    return out, dropped


def _offdiag_energy_fraction(sigma: torch.Tensor) -> float:
    """‖Σ − diag(Σ)‖²_F / ‖Σ‖²_F — how much of Σ is correlation.

    Zero means the channels are already uncorrelated, and then no re-solve can
    recover anything the magnitude cut did not already keep.
    """
    tot = float((sigma * sigma).sum())
    if tot <= 0:
        return float("nan")
    diag = float((torch.diagonal(sigma) ** 2).sum())
    return (tot - diag) / tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--wiring", required=True,
                    help="prunable_<model>.json — the admitted producers")
    ap.add_argument("--scores", default=None,
                    help="filter_scores_<model>.json; required for a panel metric")
    ap.add_argument("--metric", default="obc_greedy",
                    help="the selector whose keep-set partitions Σ (pass it "
                         "explicitly: the panel default is 'l2')")
    ap.add_argument("--ratios", nargs="+", type=float,
                    default=[0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
                    help="free: every ratio is an exact submatrix of one Gram")
    ap.add_argument("--n-calib-batches", type=int, default=None)
    ap.add_argument("--calib-batch-size", type=int, default=None)
    ap.add_argument("--ridge", type=float, default=1e-3, help="ridge coefficient")
    ap.add_argument("--ridge-form", required=True, choices=list(RIDGE_FORMS),
                    help="how --ridge sets λ (engine.compensation.RIDGE_FORMS); the cells'")
    ap.add_argument("--seed", default=None,
                    help="CHECKPOINT seed: which trained model to load, and "
                         "which per-seed panel to read. NOT the calibration "
                         "draw -- see --calib-seed.")
    ap.add_argument("--calib-seed", type=int, default=0,
                    help="the calibration draw, the same for every checkpoint, as "
                         "in `sensitivity.py`")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-dim", type=int, default=20000,
                    help="skip a consumer whose full patch dim exceeds this; a "
                         "[d,d] float64 Σ is the memory wall, not the capture")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from suture.engine.compensation import accumulate_consumer_grams
    from suture.adapters import registry as R
    from suture.engine.selection import (keep_from_panel, load_panel,
                                        panel_digest, panel_for_seed)
    from suture.utils.modules import get_layer

    spec = R.get(args.model)
    seed = None if args.seed in (None, "none", "None") else int(args.seed)

    wiring = json.loads(Path(args.wiring).read_text())
    admitted = wiring["admitted"]

    # Through the canonical loaders: a panel is a property of a CHECKPOINT,
    # so seeds 0/7/42 hold three different keep-sets in one file and picking the
    # wrong block would partition Σ by another checkpoint's selector.
    panel_layers, panel_sha = None, None
    if args.scores:
        panel_layers = panel_for_seed(load_panel(args.scores), seed)
        panel_sha = panel_digest(args.scores)

    print(f"=== {args.model}: conditional covariance over {len(admitted)} admitted "
          f"producers, selector {args.metric!r}", flush=True)

    # `seed` selects the checkpoint and its scores, `--calib-seed` the calibration
    # draw, which is the same for every checkpoint.
    model = spec.build(seed=seed, device=args.device)
    # The spec's OWN protocol draw unless overridden — never a local default.
    # `spec.default_calib_*` is what every ladder cell calibrates on, and the
    # whole point of this measurement is to read Σ off the same moments the
    # repair sees.
    n_batches = (args.n_calib_batches if args.n_calib_batches is not None
                 else spec.default_calib_batches)
    batch_size = (args.calib_batch_size if args.calib_batch_size is not None
                  else spec.default_calib_batch)
    calib = spec.calibrate(n_batches=n_batches, batch_size=batch_size,
                           seed=args.calib_seed, device=args.device)
    n_calib = sum(int(b.shape[0]) if hasattr(b, "shape") else 1 for b in calib)
    print(f"--- calibration: {len(calib)} batches, {n_calib} images", flush=True)
    from suture.engine.compensation import in_execution_order
    execution_order = [i["conv_name"] for i in
                       in_execution_order(model, admitted, calib, device=args.device)]

    records = []
    for item in admitted:
        pname = item["conv_name"]
        c_out = int(item["c_out"])
        for entry in item["next_layer_names"]:
            cname = entry["name"] if isinstance(entry, dict) else entry
            offset = int(entry.get("offset", 0)) if isinstance(entry, dict) else 0
            length = int(entry.get("length", c_out)) if isinstance(entry, dict) else c_out
            cmod = get_layer(model, cname)
            kh, kw = (cmod.kernel_size if hasattr(cmod, "kernel_size") else (1, 1))
            c_in = int(getattr(cmod, "in_channels", getattr(cmod, "in_features", 0)))
            d_full = c_in * kh * kw
            if d_full > args.max_dim:
                print(f"    skip {pname} -> {cname}: patch dim {d_full} > --max-dim",
                      flush=True)
                records.append({"producer": pname, "consumer": cname,
                                "skipped": f"patch dim {d_full} > {args.max_dim}"})
                continue

            # THE JOINT Gram: every input channel, not the kept set. The
            # function restricts X to `keep_in`, so the full range is what makes
            # Σ the joint second moment the partition is taken from.
            acc = accumulate_consumer_grams(
                model, cmod, calib, keep_in=range(c_in), device=args.device)
            # Channel-major flatten, the same layout `F.unfold` produces, so
            # column `r` of W_cons is patch row `r` of Σ. Conv: [c_out, c_in*kh*kw].
            # Linear: already [out, in] with kh = kw = 1.
            W_cons = cmod.weight.detach().reshape(
                cmod.weight.shape[0], -1).double().cpu()
            n = int(acc.count)
            # The algebra below runs on the CPU, whatever device captured the moments, so
            # that every number reported comes from one linear-algebra library.
            XtX, x_sum = acc.XtX.cpu(), acc.x_sum.cpu()
            YtX, y_sum, y_sq = acc.YtX.cpu(), acc.y_sum.cpu(), acc.y_sq.cpu()
            xbar = (x_sum / n).reshape(-1, 1)
            sigma = XtX / n - xbar @ xbar.t()              # centred, [d, d] f64
            lam = (args.ridge if args.ridge_form == "absolute"
                   else args.ridge * float(sigma.diagonal().mean()))
            # The consumer's OWN output moments, captured in the same pass —
            # what makes `r2_y_exact` the engine's actual objective.
            ybar = (y_sum / n).reshape(-1, 1)
            S_YK_full = YtX / n - ybar @ xbar.t()
            tr_YY = float((y_sq / n).sum() - (ybar * ybar).sum())

            offdiag = _offdiag_energy_fraction(sigma)
            base = {"producer": pname, "consumer": cname, "c_out": c_out,
                    "c_in": c_in, "k": [kh, kw], "d_full": d_full,
                    "offset": offset, "length": length, "n_patches": n,
                    "offdiag_energy_frac": offdiag, "ratios": {}}

            for ratio in args.ratios:
                if panel_layers is not None:
                    keep = keep_from_panel(panel_layers, pname, args.metric,
                                           c_out=c_out, ratio=ratio)
                else:
                    from suture.algo.scoring import (resolve_keep_count,
                                                    score_filters,
                                                    select_indices_to_prune)
                    W = get_layer(model, pname).weight.data
                    sc = score_filters(W, selection=args.metric)
                    keep, _ = select_indices_to_prune(
                        sc, keep_count=resolve_keep_count(c_out, ratio=ratio))
                pruned = sorted(set(range(c_out)) - set(keep))
                if not pruned or not keep:
                    continue
                rows_k, rows_p = _partition_rows(c_in, offset, pruned, kh, kw)
                base["ratios"][f"{ratio:g}"] = _conditional_r2(
                    sigma, rows_k, rows_p, lam,
                    w_pruned=W_cons[:, rows_p],
                    y_moments=(S_YK_full, tr_YY))

            records.append(base)
            r2x = {k: round(v["r2_x"], 3) for k, v in base["ratios"].items()}
            r2y = {k: round(v["r2_y_exact"], 3) for k, v in base["ratios"].items()}
            print(f"  {pname:<30} -> {cname:<30} offdiag {offdiag:6.3f}\n"
                  f"      R²_x {r2x}\n      R²_y* {r2y}", flush=True)
            del acc, sigma, W_cons, S_YK_full, XtX, YtX

    out = {"model": args.model, "metric": args.metric, "ridge": args.ridge,
           "ridge_form": args.ridge_form,
           "survivor_set": "every surviving consumer input channel, "
                           "including protected branches",
           "seed": seed, "calib_seed": args.calib_seed,
           "device": args.device, "n_calib_images": n_calib,
           "n_calib_batches": len(calib), "calib_batch_size": batch_size, "wiring": args.wiring,
           "scores": args.scores, "scores_sha256": panel_sha,
           "ratios": args.ratios, "execution_order": execution_order,
           "layers": records}
    # Strict JSON: an undefined ratio is null, never a bare NaN.
    write_json(args.out, out, indent=2, newline=False)
    print(f"\nwrote {args.out}  ({len(records)} consumer records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
