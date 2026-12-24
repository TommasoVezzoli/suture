# The results ledger

Every number the thesis prints comes from this document or from a generated table it names. Each
figure here is read off a committed file, which is named beside it. Paths are relative to `thesis/`,
except `docs/`, which is at the repository root.

All four networks are measured under [the protocol](../../docs/PROTOCOL.md), each on one trained
instance. The figures are read from the generated tables. `scripts/verify_derived_tables.py
--with-reachable-mass` rebuilds those tables from the measured cells, and
`scripts/verify_reproduction.py --all-plans` allocates every plan again from its recorded inputs (89
are reproduced; the single-layer plan was chosen by hand and has nothing to allocate).

Four networks, four ledgers: architecture, task, metric, split and package all change from one
network to the next, so no number here is differenced across two of them.

## The four networks

| network | metric, evaluation split | dense reference | parameters | multiply-accumulates |
|---|---|---|---|---|
| SimpleCNN | top-1, CIFAR-10 test (10,000) | 0.8588 | 552,714 | 0.006136 G |
| ResNet-20 | top-1, CIFAR-10 test (10,000) | 0.9184 | 272,474 | 0.040813 G |
| YOLO-NAS-Pose-N | OKS AP, `val2017` keypoint images (5,000) | 0.600780 | 6,856,107 (fused) | 9.368891 G |
| RF-DETR-Large | box AP, `val2017` (5,000) | 0.56517 | 33,933,218 | 62.783390 G |

- The dense reference is the `baseline` every committed allocated cell of that network records
  (`results_final/<network>/allocated/*/ladder_<model>.csv`). RF-DETR-Large's is measured with its
  attention converted.
- RF-DETR-Large's 33,933,218 parameters include **3,603,636 (10.62 %) that only its training uses**:
  it trains 13 groups of 300 queries (Group DETR) and runs one at inference, so the encoder-output
  heads of groups 1 to 12 (72 modules, 2,667,636 parameters) and the query-embedding rows 300 to 3,899
  (936,000) are never read. On the evaluated model, adding large noise to exactly these leaves both
  outputs bit-identical, and changing a used query row changes them (`scripts/check_training_only_params.py`;
  RF-DETR's `config.py`: "`num_queries * group_detr` predictions are produced in training
  mode; `num_queries` in eval mode"). They are counted, as the published 33.9 M counts them, and
  never pruned; inference uses 30,329,582 parameters, of which the method reaches 75.57 % (67.54 % of
  the full count).
- Every network is one trained instance; ResNet-20's is the one trained with seed 0.
- Parameters and multiply-accumulates are whole-model figures for one sample at the network's own
  input size, from `results_final/cross_model/derived_tables/mac_costs.json` (torch's ATen counter,
  math attention backend, FLOPs halved). The `macs_*` columns of a cell's CSV are hook-based counts
  that miss the attention products (on RF-DETR-Large's `budget_1.5`, 13.727 % against the counter's
  11.566 %); they are never quoted.
- YOLO-NAS-Pose-N is scored by the package's keypoint metric (`PoseEstimationMetrics`), which keeps
  30 detections per image; the standard COCO keypoint evaluation keeps 20. Its letterboxed frame is
  not a difference: the padding is added at the bottom and right, the annotated areas are rescaled
  with the image, and OKS is unchanged by a uniform rescaling. The Table 8 cell (`budget_5.0`, plan
  `1da97f6958c0`), re-scored from the same predictions, every network re-run to its committed score
  (`results_final/yolo_nas_pose_n/diagnostics/coco_rescore_budget_5.0.json`,
  `scripts/pose_rescore.py`):

  | scorer | dense | no repair | mean-shift | mean+var | solve | solve+var | recovered, solve |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | package metric, 30 per image (reported) | 0.600780 | 0.238848 | 0.250023 | 0.404579 | 0.566413 | 0.569127 | 90.5 % |
  | package metric, 20 per image | 0.597220 | 0.234852 | 0.245849 | 0.399388 | 0.563355 | 0.565753 | 90.7 % |
  | COCOeval, original coordinates, `maxDets` 20 | 0.596524 | 0.231423 | 0.241546 | 0.395927 | 0.562554 | 0.565023 | 90.7 % |

  The five variants keep one order under all three scorers; the mean shift leads no repair by 1.12,
  1.10 and 1.01 pp. The package's own test asserts 0.5968 ± 0.001 at 20 per image, and its recipe
  reports 0.597 under COCOeval. COCOeval's breakdown, recorded and not printed in the thesis:

  | COCOeval | dense | no repair | mean-shift | mean+var | solve | solve+var |
  |---|---:|---:|---:|---:|---:|---:|
  | AP50 | 0.832 | 0.430 | 0.469 | 0.621 | 0.799 | 0.802 |
  | AP75 | 0.656 | 0.214 | 0.213 | 0.419 | 0.616 | 0.619 |
  | AP, medium persons | 0.540 | 0.333 | 0.326 | 0.429 | 0.517 | 0.519 |
  | AP, large persons | 0.685 | 0.076 | 0.107 | 0.337 | 0.633 | 0.637 |
  | AR | 0.656 | 0.357 | 0.364 | 0.535 | 0.621 | 0.625 |

## The data draws

| network | calibration images | planning images | planning digest |
|---|---|---|---|
| SimpleCNN | 16,384 | 10,000 | `da28ee11acde` |
| ResNet-20 | 512 | 10,000 | `47cde0da38ea` |
| YOLO-NAS-Pose-N | 256 | 1,024 | `4b3476cc7dd9` |
| RF-DETR-Large | 512 | 1,024 | `70bc616daa7c` |

Calibration and planning images come from the training pool and are disjoint; the evaluation split
is never read by the repair, the selection, the sensitivity table or the choice of plan. Source:
`networks/splits.py`; the digests are the ones the committed plans record
(`sensitivity_cell.split_provenance`), the calibration sizes the ones every repaired row records
(`n_calib_images`).

## The ridge and the calibration size, each chosen by a rule fixed before measuring

Both come from the held-out reconstruction check (`scripts/calibration_check.py`): the repair is
fitted on the calibration images and scored on a later, disjoint block of the same fixed order;
`recovery` is 1 − (repaired residual / unrepaired residual)². No evaluation-split number enters
either choice. Measured at each network's `budget_5.0` cell;
source `results_final/<network>/diagnostics/calibration_check_budget_5.0*.json`.

**Calibration size**, as the thesis states it (Appendix B.4): at the size n the protocol uses, the
largest rise of a consumer's held-out recovery (adopted ridge) when n doubles, and when it doubles
again; a consumer whose in-sample recovery at n is not positive is left out.
None reaches 0.01.

| network | n | consumers | largest rise n → 2n | largest rise 2n → 4n |
|---|---|---|---|---|
| SimpleCNN | 16,384 | 3 (`fc1` behind the flatten skipped) | 0.0020 | not measurable (the pool holds fewer than 4n images) |
| ResNet-20 | 512 | 9 | 0.0051 | 0.0026 |
| YOLO-NAS-Pose-N | 256 | 20 | 0.0038 | 0.0027 |
| RF-DETR-Large | 512 | 28 of 29 (`transformer.decoder.ref_point_head.layers.1` left out) | 0.0093 | 0.0043 |

Read from the same files' nested prefixes: on RF-DETR-Large 256 → 512 rises 0.0150 and 512 → 1024
0.0093; on ResNet-20 128 → 256 rises 0.0325 and 256 → 512 0.0092. The thesis states the sufficiency
check above and claims no minimality.

It was re-checked on every admitted producer, each cut alone to half its width (the check's
`--admitted` form), at the protocol's size; every size is confirmed. Source:
`results_final/<network>/diagnostics/calibration_check_admitted_x4.json`.

| network | consumers | largest rise n → 2n | largest rise 2n → 4n | size | left out |
|---|---|---|---|---|---|
| ResNet-20 | 9 | 0.0032 | 0.0020 | 512 | none |
| YOLO-NAS-Pose-N | 90 | 0.0039 | 0.0025 | 256 | none |
| RF-DETR-Large | 37 | 0.0088 | 0.0041 | 512 | `transformer.decoder.ref_point_head.layers.1` (ridge-dominated) |

**Ridge.** With λ = α · s, s the mean variance of the
consumer's whole input before the cut, against the absolute ridge λ = 1e-3: every α ≤ 1e-2 costs
at most 0.0044 of held-out recovery on SimpleCNN (0.0032), ResNet-20 (0.0000) and
YOLO-NAS-Pose-N (0.0044), within the rule's 0.005; on RF-DETR-Large α = 1e-3 recovers 99.5 % of the
available held-out gain and α = 1e-2 66.6 %, below the rule's 90 %, so the rule takes **1e-3**.
The available gain is each consumer's best held-out recovery over the α grid, summed, less the
absolute ridge's.

## What the method can reach

Structural arithmetic over the committed wiring and the pretrained weights, over each network's
total parameter count. Source: `results_final/cross_model/derived_tables/reachable_mass.json`.

| network | admitted producers | producer share (narrowable) | producers and consumers | modified by surgery |
|---|---|---|---|---|
| SimpleCNN | 4 | 99.88 % | 100.0 % | 100.0 % |
| ResNet-20 | 9 | 44.82 % | 98.09 % | 98.33 % |
| YOLO-NAS-Pose-N | 70 | 83.53 % | 98.52 % | 98.74 % |
| RF-DETR-Large | 37 | 34.28 % | 67.54 % | 67.54 % |

- *Narrowable* is the parameters held in the admitted producers, the share whose widths the method
  can reduce. *Producers and consumers* adds the modules the solve rewrites; *modified* adds the
  normalisation surgery resizes. The last two count each consumer whole, so neither is ever a
  compression. Chapter 5 prints *producers and consumers* beside the narrowable share as the
  share the method narrows or re-solves (the solve rewrites every surviving weight of a consumer);
  *modified* stays in the appendix.
- RF-DETR-Large admits 37 producers; its six projector convolutions are refused because a
  LayerNorm across channels follows each.

## Planning: the single-layer sensitivity tables

**Instrument: single-layer, on the planning split, under the `full` repair.** One admitted producer
cut at a time to each of seven fractions (0.125 to 0.875), the rest of the network dense.

| network | table | producers × fractions | rows | damage range |
|---|---|---|---|---|
| SimpleCNN | `results_final/simplecnn/sensitivity/sensitivity_simplecnn.csv` | 4 × 7 | 28 | 0.18 to 50.36 pp |
| ResNet-20 | `pipeline/rung2_resnet20/sensitivity_resnet20.csv` | 9 × 7 | 63 | −0.01 to 23.25 pp |
| YOLO-NAS-Pose-N | `pipeline/rung3_yolo_nas_pose/sensitivity_yolo_nas_pose_n.csv` | 70 × 7 | 490 | −0.120 to 56.030 pp |
| RF-DETR-Large | `pipeline/rung4_rfdetr_large/sensitivity_rfdetr_large.csv` | 37 × 7 | 259 | −0.291 to 8.548 pp |

Damage is against the planning-split reference each table records (not citable as a dense
reference). On YOLO-NAS-Pose-N 14 of the 490 readings are negative, the least −0.120 pp; the
median by section (`layer_profile.classify_section`; 25 backbone, 26 neck and 19 head producers)
is 0.18, 0.29 and 0.04 pp at 0.125, 1.43, 1.74 and 1.02 pp at 0.5, and 5.33, 10.66 and 4.44 pp at
0.875 (backbone, neck, head). A negative reading is a cut that scored above the dense network on the planning split.
YOLO-NAS-Pose-N's three tables share one draw, one panel and one dense planning reference (0.665753).

## Allocation: what the allocator builds

**Instrument: allocated plans, on the planning split, under the `full` repair.** The allocator is
called, never studied. `r_add` is the realised joint damage divided by the summed single-layer
damage of the plan's cuts, negative readings counted as zero as the allocator counts them. Source:
`results_final/cross_model/derived_tables/allocation_additivity.json`.

| network | admitted | layers cut | parameters removed | predicted drop | realised drop | `r_add` | `r_add`, predicted 0.5 pp or more |
|---|---|---|---|---|---|---|---|
| SimpleCNN | 4 | 1 to 4 | 0.201 to 75.853 % | 0.18 to 14.64 pp | 0.18 to 13.89 pp | 0.86 to 1.02 | 0.86 to 1.02 (7 plans) |
| ResNet-20 | 9 | 5 to 9 | 7.569 to 46.291 % | 0.05 to 4.92 pp | 0.43 to 18.55 pp | 3.47 to 8.60 | 3.77 to 4.92 (7 plans) |
| YOLO-NAS-Pose-N | 70 | 11 to 26 | 11.500 to 46.439 % | 0.28 to 14.89 pp | 0.06 to 19.18 pp | 0.20 to 1.34 | 0.83 to 1.34 (9 plans) |
| RF-DETR-Large | 37 | 14 to 33 | 6.432 to 28.177 % | 0.03 to 7.36 pp | 1.42 to 16.62 pp | 2.26 to 47.36 | 2.26 to 3.67 (6 plans) |

The predicted drop is the plan's summed single-layer drops, the realised drop its joint cut, both
on the planning split. The last column leaves out the plans
predicted below 0.5 pp (the mechanism's floor), an exploratory display choice.

**The multiply-accumulate objective's plans**, same instrument and source (`models_macs`):

| network | layers cut | predicted drop | realised drop | realised minus predicted | `r_add` | `r_add`, predicted 0.5 pp or more |
|---|---|---|---|---|---|---|
| SimpleCNN | 1 to 4 | 0.18 to 14.51 pp | 0.18 to 14.02 pp | -0.49 to +0.22 pp | 0.86 to 1.04 | 0.86 to 1.04 (7 plans) |
| ResNet-20 | 4 to 9 | 0.02 to 2.90 pp | 0.12 to 17.97 pp | +0.10 to +15.07 pp | 5.94 to 7.62 | 5.94 to 6.51 (4 plans) |
| YOLO-NAS-Pose-N | 12 to 32 | 0.94 to 9.86 pp | 0.05 to 16.85 pp | -0.90 to +6.99 pp | 0.05 to 1.71 | 0.05 to 1.71 (7 plans) |
| RF-DETR-Large | 13 to 30 | 0.01 to 4.87 pp | 1.29 to 12.59 pp | +1.28 to +7.72 pp | 2.59 to 114.34 | 2.59 to 3.93 (4 plans) |

The pattern is the parameter objective's: the sum under-predicts at every plan of ResNet-20 and
RF-DETR-Large, over-predicts at YOLO-NAS-Pose-N's mild plans and under-predicts at its deep ones (by up
to 6.99 pp at the deepest), and stays within 0.49 pp on SimpleCNN. Chapter 6 shows both objectives per
network in one figure (`res_allocation_<network>.pdf`; the classifiers in the appendix).

**As Table 11 prints it** (same source, fields `n_under`, `gap_largest`, `r_add_above_floor_median`):
plans the sum under-predicts, the largest miss (realised minus predicted, signed, the one of largest
size) and the median `r_add` over the plans predicted 0.5 pp or more.

| network | parameter objective | multiply-accumulate objective |
|---|---|---|
| SimpleCNN | 2 of 9, −0.75 pp, 0.97 | 2 of 9, −0.49 pp, 0.97 |
| ResNet-20 | 10 of 10, +13.63 pp, 4.48 | 10 of 10, +15.07 pp, 6.26 |
| YOLO-NAS-Pose-N | 8 of 11, +4.29 pp, 1.29 | 3 of 7, +6.99 pp, 0.79 |
| RF-DETR-Large | 8 of 8, +9.26 pp, 2.90 | 7 of 7, +7.72 pp, 3.08 |

- The extremes sit where the predicted damage is near zero. YOLO-NAS-Pose-N reads 0.20, 0.95 and
  0.83 at its three mildest plans (predicted 0.284, 0.473 and 0.725 pp, realised 0.056, 0.450 and
  0.603 pp) and 1.24 to 1.34 at every other: the summed single-layer drops over-predict the joint
  drop at those three plans, the third of them above the 0.5 pp floor, and under-predict it from
  17.954 % of the parameters removed on. RF-DETR-Large reads 47.36 at its mildest plan (predicted 0.03 pp, realised
  1.421 pp) and 2.26 to 7.38 at the rest. ResNet-20 reads 8.60 at its mildest plan (predicted
  0.05 pp, realised 0.43 pp) and 3.47 to 4.92 at the rest.
- The allocator bounds the predicted drop by the penalty budget, not the realised drop, and
  `r_add` is realised over predicted, not over the budget. At the plans of *One point per network*
  (budgets 5.0, 1.0, 5.0 and 1.5 pp on SimpleCNN, ResNet-20, YOLO-NAS-Pose-N and RF-DETR-Large)
  the predicted drop is 4.97, 1.00, 4.93 and 1.42 pp and the realised drop 4.82, 4.57, 6.56 and
  4.70 pp (same file, `rows`).
- RF-DETR-Large's τ = 1 target is unreachable. The lowest candidate in its ladder, penalty budget
  0.02 pp, recruits 13 producers for a predicted 0.0113 pp and realises 1.292 pp at 5.852 % of
  parameters removed, so no candidate meets 1 pp and its committed plans run from τ = 1.5
  (`results_final/rfdetr_large/plans/candidates.json`). The multiply-accumulate objective's ladder
  starts from the same candidate (13 producers, predicted 0.0113 pp, realised 1.292 pp, 5.852 %),
  and its τ = 1 target is unreachable for the same reason
  (`results_final/rfdetr_large/plans_macs/candidates.json`).
- ResNet-20's τ = 0.25 target is unreachable under the parameter objective. The lowest candidate,
  penalty budget 0.02 pp, recruits 4 producers for a predicted 0.02 pp and realises 0.29 pp at
  4.204 % of parameters removed, so its plans run from τ = 0.5
  (`results_final/resnet20/plans/candidates.json`). The multiply-accumulate objective's lowest
  candidate, a different allocation of 4 producers (2.939 % of parameters and 9.394 % of
  multiply-accumulates removed), realises 0.12 pp and meets it
  (`results_final/resnet20/plans_macs/candidates.json`).

## The allocated operating points

**Instrument: allocated operating points, on the evaluation split.** Five variants at each plan:
no repair, the mean-shift correction, the mean-and-variance correction, the closed-form solve, and
the solve with the variance correction. A point is keyed on its cell directory and plan digest;
the compression printed is the repaired variant's, the conservative one (`RESULT_MATRIX.md`
prints the gap to `none` per network). *Loss* is dense minus the solve, in points of the measure;
*recovered* is the share of the unrepaired loss the solve recovers.

**At the metric's floor** (chance, 0.1000, on CIFAR-10; zero on the detectors), within 1 pp, read
from the cells: seven entries, none of them the solve's. Under the parameter objective,
YOLO-NAS-Pose-N without repair at its three deepest points (0.007483 at 36.346 %, 0.003383 at
39.604 %, 0.000002 at 46.439 %) and with the mean-shift correction at its two deepest (0.003816
and 0.000002), and RF-DETR-Large without repair at its deepest (0.005446 at 28.177 %); under the
multiply-accumulate objective, YOLO-NAS-Pose-N without repair at its deepest (0.006273 at 31.219 %
of multiply-accumulates removed). No classifier entry is within 1 pp of its floor.

### The headline

One cell on one network: **YOLO-NAS-Pose-N at `budget_5.0`** (plan `1da97f6958c0`), 30.327 % of
parameters and 13.338 % of multiply-accumulates removed. OKS AP 0.238848 unrepaired and 0.566413
after the solve, against a dense 0.600780: a loss of 3.44 pp, 90.5 % of the unrepaired loss
recovered. The deepest YOLO-NAS-Pose-N point (`budget_15.0`, 46.439 %) is a stress test, not the
headline.

### Where the headline plan cuts

Structural, from the profile of the headline cell's plan
(`results_final/yolo_nas_pose_n/diagnostics/arch_profile_budget_5.0.json`, `whole_model`:
parameters by ownership, multiply-accumulates from the same ATen counter, each an exact partition of
the total). Without the bias vectors the solve adds, so the parameter reduction is 30.350 %, the
unrepaired variant's, not the 30.327 % quoted for the cell.

| section | parameters, dense | removed from the section | share of all removed | multiply-accumulates, dense | removed from the section | share of all removed |
|---|---:|---:|---:|---:|---:|---:|
| backbone | 3,641,259 | 44.89 % | 78.6 % | 5.2625 G | 12.78 % | 53.8 % |
| neck | 1,045,448 | 3.92 % | 2.0 % | 1.8387 G | 1.96 % | 2.9 % |
| head | 2,169,400 | 18.68 % | 19.5 % | 2.2677 G | 23.86 % | 43.3 % |

**RF-DETR-Large's plan of Table 8** (`budget_1.5`, plan `56966d4051bc`), the same way, from
`results_final/rfdetr_large/diagnostics/arch_profile_budget_1.5.json` (`whole_model`), sections by
`layer_profile.classify_section`: the transformer section is the decoder, the head section the small
perceptrons that predict boxes and query positions. Its consumers already carry a bias, so the
structural reduction is the cell's, 15.961 %. The multiply-accumulate partition holds one negative
bucket of 6,988,800 under the transformer scope (a module entered twice), the same in the dense and
the pruned network, so it cancels in what is removed. The neck (the projector) and the query
embeddings lose nothing. The appendix section on where a plan takes its cost prints the shares
of all removed.

| section | parameters, dense | removed from the section | share of all removed | removed from the section, MACs | share of all removed, MACs |
|---|---:|---:|---:|---:|---:|
| backbone | 22,343,424 | 13.22 % | 54.5 % | 11.32 % | 88.7 % |
| decoder (transformer) | 5,887,872 | 38.48 % | 41.8 % | 29.89 % | 9.7 % |
| small perceptrons (head) | 4,241,458 | 4.66 % | 3.7 % | 16.21 % | 1.5 % |

### One point per network

The most compressed allocated point whose loss under the solve is below 5 pp. The rule reads the
evaluation split, so it is a retrospective reporting rule. It is not the
`budget_5.0` cell on every network: that name is a planning-split penalty budget, and at
`budget_5.0` RF-DETR-Large loses 10.41 pp. Source:
`results_final/cross_model/derived_tables/representative_points.json`.

| network | measure | cell | dense | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SimpleCNN | top-1 accuracy | `budget_5.0` | 0.8588 | 45.062 % | 40.565 % | 0.6221 | 0.7276 | 0.7624 | 0.8230 | 0.8231 | 3.58 pp | 84.9 % |
| ResNet-20 | top-1 accuracy | `budget_1.0` | 0.9184 | 28.064 % | 28.542 % | 0.3673 | 0.5545 | 0.8013 | 0.8789 | 0.8771 | 3.95 pp | 92.8 % |
| YOLO-NAS-Pose-N | OKS average precision | `budget_5.0` | 0.600780 | 30.327 % | 13.338 % | 0.238848 | 0.250023 | 0.404579 | 0.566413 | 0.569127 | 3.44 pp | 90.5 % |
| RF-DETR-Large | box average precision | `budget_1.5` | 0.565170 | 15.961 % | 11.566 % | 0.381980 | 0.390497 | 0.426484 | 0.526549 | 0.526721 | 3.86 pp | 78.9 % |

The rows are placed side by side and never differenced.

### Four points per network

Chosen by position on the compression axis alone, before any accuracy is read: the mildest, the
middle, the point at index ⌊0.75 (n − 1)⌋ and the deepest. Source:
`results_final/cross_model/derived_tables/operating_point_variants.json`, with each point's cell
and plan digest from `mac_costs.json`. Every allocated point, not only these four, is in
`latex/sections/generated/app_full_tables.tex`.

**SimpleCNN** (top-1 accuracy, dense 0.8588)

| cell | plan | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `budget_0.2` | `09da5a589aaa` | 0.201 % | 0.018 % | 0.8557 | 0.8578 | 0.8576 | 0.8570 | 0.8570 | 0.18 pp | 41.9 % |
| `budget_2.0` | `25a5982cd199` | 23.580 % | 21.875 % | 0.7930 | 0.8143 | 0.8227 | 0.8416 | 0.8412 | 1.72 pp | 73.9 % |
| `budget_5.0` | `78cd37c8507f` | 45.062 % | 40.565 % | 0.6221 | 0.7276 | 0.7624 | 0.8230 | 0.8231 | 3.58 pp | 84.9 % |
| `budget_15.0` | `923eb8adeebf` | 75.853 % | 60.092 % | 0.5181 | 0.4832 | 0.6201 | 0.7564 | 0.7578 | 10.24 pp | 69.9 % |

**ResNet-20** (top-1 accuracy, dense 0.9184)

| cell | plan | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `budget_0.05` | `e6d45fbb162c` | 7.569 % | 10.839 % | 0.8251 | 0.8745 | 0.8969 | 0.9072 | 0.9088 | 1.12 pp | 88.0 % |
| `budget_1.0` | `d67774a10580` | 28.064 % | 28.542 % | 0.3673 | 0.5545 | 0.8013 | 0.8789 | 0.8771 | 3.95 pp | 92.8 % |
| `budget_1.5` | `bff8df2f1c92` | 32.303 % | 32.517 % | 0.2682 | 0.4369 | 0.7651 | 0.8639 | 0.8647 | 5.45 pp | 91.6 % |
| `budget_5.0` | `bb5ed82c435b` | 46.291 % | 47.691 % | 0.1312 | 0.1827 | 0.5838 | 0.7777 | 0.7934 | 14.07 pp | 82.1 % |

**YOLO-NAS-Pose-N** (OKS average precision, dense 0.600780)

| cell | plan | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `budget_0.3` | `7db347312264` | 11.500 % | 6.221 % | 0.342884 | 0.549923 | 0.565309 | 0.600897 | 0.600275 | −0.01 pp | 100.0 % |
| `budget_2.0` | `d52408fbd8af` | 22.126 % | 9.718 % | 0.258915 | 0.380581 | 0.475377 | 0.588493 | 0.588986 | 1.23 pp | 96.4 % |
| `budget_5.0` | `1da97f6958c0` | 30.327 % | 13.338 % | 0.238848 | 0.250023 | 0.404579 | 0.566413 | 0.569127 | 3.44 pp | 90.5 % |
| `budget_15.0` | `f1eb4b9e4898` | 46.439 % | 26.523 % | 0.000002 | 0.000002 | 0.033195 | 0.453107 | 0.460425 | 14.77 pp | 75.4 % |

At `budget_0.3` the solve scores above the dense network (0.600897 against 0.600780), so its loss
is negative and its share recovered 100.05 %. Over all eleven points the share falls with every
step of compression, from 100.05 % to 75.42 % (`app_full_tables.tex`).

**RF-DETR-Large** (box average precision, dense 0.56517)

| cell | plan | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `budget_0.05` | `d91039308909` | 6.432 % | 7.270 % | 0.490396 | 0.495754 | 0.505817 | 0.547924 | 0.547998 | 1.72 pp | 76.9 % |
| `budget_1.5` | `56966d4051bc` | 15.961 % | 11.566 % | 0.381980 | 0.390497 | 0.426484 | 0.526549 | 0.526721 | 3.86 pp | 78.9 % |
| `budget_3.0` | `03ccb84df6c7` | 20.262 % | 15.764 % | 0.233002 | 0.295176 | 0.337308 | 0.501698 | 0.501719 | 6.35 pp | 80.9 % |
| `budget_7.5` | `1417d0d70db2` | 28.177 % | 23.801 % | 0.005446 | 0.089041 | 0.121367 | 0.417424 | 0.419792 | 14.77 pp | 73.6 % |

Over all eight plans of RF-DETR-Large's parameter objective (the thesis's full appendix table, read
from each cell's `ladder_rfdetr_large.csv`), the solve's share recovered runs from 73.6 %
(`budget_7.5`, 28.177 %) to 81.0 % (`budget_0.3`, 10.036 %: 0.544428 against 0.455902 without repair).
Over the fifteen plans of both objectives, the range §6.1 prints, it runs from 73.6 % to 83.4 % (the
multiply-accumulate objective's `budget_1.0`, 10.276 %; *The second allocation objective*), and on
YOLO-NAS-Pose-N the share falls with every step of each objective, to 77.3 % under the
multiply-accumulate objective.

### The variance correction on the detectors

Read from every allocated point
(`app_full_tables.tex`):
- **YOLO-NAS-Pose-N**: the solve with the variance correction scores below the plain solve at the
  five mildest points (11.500 to 20.828 %) and above it at every point from 22.126 % on, by most at
  the deepest (0.460425 against 0.453107 at 46.439 %). Across the calibration draws (below) the
  order at 25.215 % is reversed in the second replicate draw; it holds in all three draws at the
  five mildest points, at 22.126 % and from 30.327 % on.
- **RF-DETR-Large**: the two differ only in the fourth decimal at six of eight points; at 24.336 %
  the variance correction is lower (0.459542 against 0.461040) and at 28.177 % higher (0.419792
  against 0.417424).
- **The multiply-accumulate objective**, protocol draw (its replicates: *How far the calibration
  draw moves a point*): on YOLO-NAS-Pose-N the
  variance correction scores above the solve at its four most compressed points (from 15.925 % of
  multiply-accumulates removed, 0.584248 against 0.583733, to 31.219 %, 0.483534 against
  0.466041) and below it at the three mildest; read from the table in *The second allocation
  objective*.

### How far the calibration draw moves a point

**Instrument: allocated operating points, on the evaluation split.** At every allocated point of
both objectives the plan and its keep-sets are held fixed and the repair variants are measured again with further
calibration draws, each disjoint from the protocol draw, the planning slice and the other draws
(`splits.calibration_order`): one replicate on SimpleCNN, whose pool holds one, and two on the
other three networks. On the detectors a draw is one block
of images of the training pool, the same block at every point (*How a draw is chosen*). The unrepaired variant
reads no calibration data, and at every point it reproduces the protocol cell exactly, score and
parameter count; that is the table's gate. The second replicate draw measures the four repaired
variants only (ResNet-20 and both detectors), so the gate is checked on the first replicate draw,
and the unrepaired entries rest on two draws, not three. The spread is the largest minus the
smallest score across the draws, in points of the measure. The protocol cell remains the point estimate. With two or three draws a spread is an observed
range, not a confidence interval. Source:
`results_final/cross_model/derived_tables/calibration_draws.json`.

| network | points | draws, protocol included | no repair | mean-shift | mean+var | solve | solve+var |
|---|---:|---:|---|---|---|---|---|
| SimpleCNN | 9 | 2 | 0.00 / 0.00 pp | 0.03 / 0.21 pp | 0.03 / 0.13 pp | 0.05 / 0.34 pp | 0.04 / 0.31 pp |
| ResNet-20 | 10 | 3 | 0.00 / 0.00 pp | 0.47 / 1.22 pp | 0.25 / 0.86 pp | 0.14 / 0.71 pp | 0.14 / 0.35 pp |
| YOLO-NAS-Pose-N | 11 | 3 | 0.00 / 0.00 pp | 0.11 / 0.57 pp | 0.07 / 0.23 pp | 0.11 / 0.40 pp | 0.08 / 0.21 pp |
| RF-DETR-Large | 8 | 3 | 0.00 / 0.00 pp | 0.13 / 0.26 pp | 0.06 / 0.19 pp | 0.06 / 0.25 pp | 0.06 / 0.35 pp |

Each entry is the median and the largest spread over the network's points. The solve's largest
spread is at `budget_5.0` on both CIFAR networks: 0.34 pp on SimpleCNN (45.062 % of parameters
removed) and 0.71 pp on ResNet-20 (46.291 %). On YOLO-NAS-Pose-N it is 0.06 to 0.24 pp at every
point up to 39.604 % (0.24 pp at the headline cell, `budget_5.0`, 30.327 %) and 0.40 pp at the
deepest (46.439 %), where the solve scores 0.453107 in the protocol draw and 0.452860 and 0.449128
in the replicates (per-draw scores in the same file, `scores`). On RF-DETR-Large the solve's
largest spread is 0.25 pp (`budget_7.5`, 28.177 %).

**Paired margins beside the spreads** (same file, `margins`). The protocol draw's paired
margin at every point of the parameter objective, as the median over the points with the range,
in points of the measure:

| network | solve minus mean-and-variance correction | solve with variance correction minus solve |
|---|---|---|
| SimpleCNN | +1.89 (−0.06 to +13.63) pp | 0.00 (−0.06 to +0.15) pp |
| ResNet-20 | +7.16 (+1.03 to +19.39) pp | +0.08 (−0.18 to +1.57) pp |
| YOLO-NAS-Pose-N | +11.31 (+3.56 to +41.99) pp | +0.05 (−0.13 to +0.73) pp |
| RF-DETR-Large | +8.81 (+4.21 to +29.61) pp | 0.00 (−0.15 to +0.24) pp |

SimpleCNN's one negative margin of the solve against the mean-and-variance correction is at
`budget_0.2` (0.201 %), where all five variants lie within 0.21 pp of one another.

**The order of the variants across draws.** At each point, each pair of variants is *held* when its
order is the same in every draw measuring both, *reversed* when it is not, and *tied* when a draw
scores the two equal. Of 380 pairs (90, 100, 110 and 80 on the four networks), 8 are reversed and
3 tied. 7 of the 8 are the solve against the solve with the variance correction (1, 2, 1 and 3 on
the four networks), each overturning a protocol-draw margin of at most 0.18 pp; the other is the
mean-shift against the mean-and-variance correction on SimpleCNN at `budget_0.2` (0.02 pp in the
protocol draw). Two ties are SimpleCNN's (below); the third is no repair against the mean shift at
YOLO-NAS-Pose-N's deepest point, where both score near zero. The solve and the solve with the
variance correction keep their order against the other three variants at every point and draw: above all three everywhere except SimpleCNN's `budget_0.2`, where both are below the two
corrections (and above no repair) in both draws.

**Where the reversals of the two solves lie** (same file, `cells[].order.not_held`). ResNet-20, by
parameters removed: 20.649 % (the solve 0.07 pp above in the protocol draw, 0.14 pp below in the
first replicate) and 28.064 %, the `budget_1.0` cell of *One point per network* (0.18 pp above in
the protocol draw, 0.04 pp below in the first replicate). The solve with the variance correction is
above the solve in every draw at 7.569, 11.791, 32.303, 34.848, 38.875 and 46.291 %, and below it in
every draw at 17.048 and 24.463 %. YOLO-NAS-Pose-N: 25.215 % (the solve 0.08 pp below in the
protocol draw, 0.05 pp above in the second replicate). RF-DETR-Large: 6.432, 13.809 and 20.262 %.
SimpleCNN: 34.321 %, with ties at 0.201 and 22.839 %.

**The multiply-accumulate objective** (same file, `models_macs`; replicates in each network's
`calibration_draws_macs/`, same draws, same gate, which holds at every point). Spreads, median / largest:

| network | points | draws, protocol included | no repair | mean-shift | mean+var | solve | solve+var |
|---|---:|---:|---|---|---|---|---|
| SimpleCNN | 9 | 2 | 0.00 / 0.00 pp | 0.05 / 0.14 pp | 0.03 / 0.15 pp | 0.05 / 0.71 pp | 0.07 / 0.59 pp |
| ResNet-20 | 10 | 3 | 0.00 / 0.00 pp | 0.55 / 1.30 pp | 0.19 / 0.44 pp | 0.15 / 0.52 pp | 0.11 / 0.70 pp |
| YOLO-NAS-Pose-N | 7 | 3 | 0.00 / 0.00 pp | 0.04 / 0.17 pp | 0.05 / 0.34 pp | 0.10 / 0.21 pp | 0.07 / 0.23 pp |
| RF-DETR-Large | 7 | 3 | 0.00 / 0.00 pp | 0.09 / 0.22 pp | 0.06 / 0.14 pp | 0.07 / 0.12 pp | 0.04 / 0.13 pp |

Paired margins, protocol draw, median (range):

| network | solve minus mean-and-variance correction | solve with variance correction minus solve |
|---|---|---|
| SimpleCNN | +4.42 (-0.06 to +28.79) pp | 0.00 (-0.15 to +0.26) pp |
| ResNet-20 | +3.52 (+1.84 to +16.70) pp | +0.23 (-0.03 to +3.62) pp |
| YOLO-NAS-Pose-N | +7.80 (+3.40 to +33.98) pp | +0.05 (-0.06 to +1.75) pp |
| RF-DETR-Large | +9.90 (+4.06 to +27.64) pp | +0.03 (-0.07 to +0.38) pp |

Of 330 pairs (90, 100, 70 and 70), 7 are reversed and 1 tied; 6 of the 7 are the two solves, each
overturning a protocol-draw margin of at most 0.09 pp. Both solves are above the other three variants
at every point and draw except SimpleCNN's `budget_0.2`, the same plan as the parameter objective's
(`plan_sha256` 09da5a589aaa). The mean shift is below no repair in every draw at RF-DETR-Large's
7.291 and 10.276 % (by 0.91, 0.98, 0.94 and 0.17, 0.22, 0.28 pp), nowhere else. The solve with the
variance correction is above the solve in every draw at YOLO-NAS-Pose-N's four deepest plans
(18.358 to 27.064 % of parameters removed; at most 1.75 pp in the protocol draw), at 8 of
ResNet-20's 10 (at most 3.62 pp) and at RF-DETR-Large's three deepest (at most 0.38 pp). Under the
parameter objective, at YOLO-NAS-Pose-N's deepest point, the mean shift scores 0.000001 in the two
replicates against no repair's 0.000002, at the measure's floor; the protocol draw ties them.

**Where the protocol draw falls among the three draws.** Points at which the protocol draw gives
the strictly lowest of the three scores, for the mean-shift, mean-and-variance, solve and
solve-with-variance variants: YOLO-NAS-Pose-N 10, 5, 5 and 1 of 11; RF-DETR-Large 3, 2, 5 and 4 of 8;
ResNet-20 2, 1, 3 and 4 of 10. On the detectors one block of images serves every
point, so a draw's effect shows at every point at once.

**How a draw is chosen** (`splits.calibration_order`). The CIFAR networks order their training pool
once by `torch.randperm` under seed 0, RF-DETR-Large by increasing image id
(`bbox_dumps.coco_image_list`); the protocol draw is the first `n_calib` images of that order, and
replicate draw r the r-th block of `n_calib` in the same order once the protocol draw and the
planning slice are removed. The planning slice is a seeded random draw (`SPLIT_SEED`, 20260905) from
the pool without the protocol draw. YOLO-NAS-Pose-N's draws are listed
(`pipeline/rung3_yolo_nas_pose/calibration_draws_yolo_nas_pose_n.json`):
with its planning slice kept, the rest of the pool is put in a seeded order (seed 0) and cut into
blocks of 256, and the protocol draw and the two replicates are the first three blocks (11, 13 and
17) whose six content statistics all lie between the 20th and 80th percentiles of 1,000 random draws
of 256. Of the 18 blocks examined (0 to 17), these 3 are accepted (the draws file's `examined`).

**What YOLO-NAS-Pose-N's draws contain** (from the annotations alone; the same file's `.txt`).
Images holding a person with a visible keypoint: 48.0 % in the protocol draw, 46.1 % and 46.5 % in
replicates 1 and 2, against 47.8 % in the pool; persons per image 1.301, 1.219 and 1.148 (pool
1.267). The first 256 images of `person_keypoints_train2017.json`'s
order hold a person in 30.9 % of the images, fewer than any of 1,000 random draws, which is why the
blocks are chosen by content. Three plans allocated on that first block and repaired with either block
(`outputs/representative_draw_check/`), scored 0.16, 0.48 and 2.20 pp higher under the solve with
the representative block (0.589260, 0.567535 and 0.486591 against 0.587669, 0.562756 and 0.464628,
at 21.233, 28.340 and 43.838 % of the parameters removed), and identically without repair.

**What RF-DETR-Large's draws contain** (same script, `instances_train2017.json`, 512 images per draw,
1,000 random draws; `outputs/draw_composition/rfdetr_large.txt`). Its protocol draw, the first 512
images by id, is typical: objects per image 6.947 (24th percentile of the random draws), categories
per image 2.863 (33rd), images with a person 51.2 % (9th), object area 0.292 of the image (19th);
the distance of its category mix from the pool's is 0.099, the 65th percentile (random median
0.095). Replicate 2's category mix is farther from the pool's than every random draw (0.136).

### Plans built for the other variants

**Instrument: allocated operating points, evaluation split, protocol draw.** Every plan above was
built for the solve: the selector minimises the solve's residual, each layer was priced after the
solve, and each operating point was chosen by the solve's planning drop. Plans were rebuilt for no
repair and for the mean shift (each layer priced by that variant's single-layer table, each point
chosen by its planning drop; same selector, ridge, calibration draw, budget grid and twelve targets)
and scored under that variant and the solve on the identical cut (`scripts/variant_plans.py`, cells
under `outputs/variant_plans/`). They reach lower compression for the same targets: no repair's span
1.044 to 21.300 %, 1.250 to 21.005 % and 2.576 to 14.208 % of the parameters on ResNet-20,
YOLO-NAS-Pose-N and RF-DETR-Large, the mean shift's 4.408 to 25.520 %, 3.337 to 21.500 % and 4.982
to 15.609 %. RF-DETR-Large's mean-shift targets of 1, 1.5, 2 and 3 pp are unreachable on that table
(7 cuts priced at or below zero; 3.608 pp at the lowest budget). The reading was fixed before any of
these scores was read: the quantity over the parameter reductions
both families span. One calibration draw, so a margin under 1 pp is not read as an order.

| network | overlap with the solve's plans | share of no repair's loss the solve recovers: plans built for no repair | the solve's own plans |
|---|---|---|---|
| ResNet-20 | 7.569 to 21.300 % | 67.5 to 83.7 % (4 of 9 plans) | 88.0 to 94.4 % (4 of 10) |
| YOLO-NAS-Pose-N | 11.500 to 21.005 % | 81.7 to 85.7 % (4 of 10) | 97.2 to 100.0 % (5 of 11) |
| RF-DETR-Large | 6.432 to 14.208 % | 78.0 to 81.3 % (4 of 8) | 76.9 to 81.0 % (4 of 8) |

| network | overlap with the solve's plans | solve minus mean shift: plans built for the mean shift | the solve's own plans |
|---|---|---|---|
| ResNet-20 | 7.569 to 25.520 % | 1.00 to 5.39 pp (5 of 8 plans) | 3.27 to 25.67 pp (5 of 10) |
| YOLO-NAS-Pose-N | 11.500 to 21.500 % | 1.70 to 8.66 pp (3 of 8) | 5.10 to 19.30 pp (5 of 11) |
| RF-DETR-Large | 6.432 to 15.609 % | 3.91 to 9.80 pp (4 of 6) | 5.22 to 14.14 pp (4 of 8) |

The solve scores above the variant at every plan built for it: no repair 9 of 9, 10 of 10 and 8 of 8
(by 1 pp or more at 5, 4 and 7), the mean shift 8 of 8, 8 of 8 and 6 of 6 (by 1 pp or more at 5, 3
and 6). Over all plans built for no repair the share is 46.7 to 83.7 %, 27.0 to 85.7 % and 59.7 to
81.3 %; the mildest of them lose little without repair (0.18 pp on YOLO-NAS-Pose-N at 1.250 %), so a
share there divides a small loss. The appendix table of plans built for no repair prints a dash for
the share where the unrepaired loss is
below 0.5 pp, the floor of Table 11 and of the mechanism: YOLO-NAS-Pose-N's four mildest plans (1.250,
3.677, 6.012 and 6.557 %, 0.18 to 0.44 pp lost). Every plan's scores, parameters and targets, in all three
families: `results_final/cross_model/derived_tables/variant_built_plans.md` (`.json`).

## The second allocation objective: multiply-accumulates removed

**Instrument: allocated operating points, on the evaluation split.** The knapsack maximises the
multiply-accumulates a plan removes instead of its parameters; the budgets, the accuracy targets,
the clamped penalty, the selector and the repair are the parameter objective's
(`docs/PROTOCOL.md` §2.1). Each option is priced by `flops.aten_macs` on the network with that
one layer cut (`<inputs>/single_layer_macs_<model>.csv`), and candidates are ranked by their counted
reduction. The columns are those of the four-points tables above; the points are listed by
multiply-accumulates removed. Source: `results_final/cross_model/derived_tables/objective_points.json`,
digests and counts from `mac_costs.json` (`points_macs`).

On all four networks the solve
scores above no repair at all 33 points; under the parameter objective it does so at all 38 points
(read from the cells).

**SimpleCNN** (top-1 accuracy, dense 0.8588). Its three mildest points are the parameter
objective's plans (same digests), measured again in their own cells; every score matches.

| cell | plan | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `budget_0.2` | `09da5a589aaa` | 0.201 % | 0.018 % | 0.8557 | 0.8578 | 0.8576 | 0.8570 | 0.8570 | 0.18 pp | 41.9 % |
| `budget_0.5` | `c2cf254e576e` | 0.437 % | 11.414 % | 0.8411 | 0.8442 | 0.8455 | 0.8543 | 0.8539 | 0.45 pp | 74.6 % |
| `budget_1.0` | `d4e0225397e0` | 12.482 % | 12.499 % | 0.8317 | 0.8367 | 0.8393 | 0.8489 | 0.8483 | 0.99 pp | 63.5 % |
| `budget_1.5` | `d0c82bdfa369` | 1.277 % | 22.864 % | 0.7834 | 0.8182 | 0.8141 | 0.8448 | 0.8452 | 1.40 pp | 81.4 % |
| `budget_2.0` | `7c7686c90f8e` | 1.311 % | 34.242 % | 0.7568 | 0.7789 | 0.7935 | 0.8377 | 0.8380 | 2.11 pp | 79.3 % |
| `budget_3.0` | `45cd9bddc688` | 13.833 % | 41.353 % | 0.7135 | 0.7555 | 0.7710 | 0.8337 | 0.8322 | 2.51 pp | 82.7 % |
| `budget_5.0` | `272ab4c0dea3` | 35.165 % | 49.258 % | 0.5964 | 0.6967 | 0.7301 | 0.8209 | 0.8214 | 3.79 pp | 85.6 % |
| `budget_7.5` | `059c30147e1a` | 35.498 % | 58.269 % | 0.5043 | 0.6327 | 0.6834 | 0.8099 | 0.8091 | 4.89 pp | 86.2 % |
| `budget_15.0` | `65504ce236c0` | 56.896 % | 76.358 % | 0.2684 | 0.2996 | 0.4636 | 0.7515 | 0.7541 | 10.73 pp | 81.8 % |

**ResNet-20** (top-1 accuracy, dense 0.9184). No plan coincides with a parameter-objective plan.

| cell | plan | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `budget_0.02` | `a5b8d15ed628` | 2.939 % | 9.394 % | 0.8517 | 0.8741 | 0.8945 | 0.9129 | 0.9126 | 0.55 pp | 91.8 % |
| `budget_0.05` | `85261a57fd0c` | 3.572 % | 13.729 % | 0.8044 | 0.8480 | 0.8873 | 0.9089 | 0.9098 | 0.95 pp | 91.7 % |
| `budget_0.15` | `a0dd3eafde55` | 8.835 % | 19.510 % | 0.7079 | 0.8145 | 0.8804 | 0.9008 | 0.9018 | 1.76 pp | 91.6 % |
| `budget_0.2` | `bcb00db6ede7` | 9.047 % | 20.955 % | 0.6861 | 0.7865 | 0.8743 | 0.8969 | 0.8992 | 2.15 pp | 90.7 % |
| `budget_0.3` | `e0b4065e6fab` | 12.649 % | 23.845 % | 0.4863 | 0.7460 | 0.8652 | 0.8919 | 0.8939 | 2.65 pp | 93.9 % |
| `budget_0.5` | `1102115ac223` | 16.865 % | 27.820 % | 0.4123 | 0.6726 | 0.8426 | 0.8862 | 0.8885 | 3.22 pp | 93.6 % |
| `budget_1.0` | `c25c7a280e58` | 22.141 % | 34.684 % | 0.2455 | 0.5031 | 0.7998 | 0.8655 | 0.8734 | 5.29 pp | 92.1 % |
| `budget_1.5` | `97448ca8b6b0` | 23.415 % | 39.020 % | 0.1540 | 0.3882 | 0.7738 | 0.8443 | 0.8572 | 7.41 pp | 90.3 % |
| `budget_2.0` | `0fe7cb92d38e` | 29.349 % | 42.633 % | 0.1347 | 0.2752 | 0.6997 | 0.8258 | 0.8471 | 9.26 pp | 88.2 % |
| `budget_3.0` | `c8de6123fec3` | 34.436 % | 48.052 % | 0.1155 | 0.1446 | 0.6064 | 0.7734 | 0.8096 | 14.50 pp | 81.9 % |

**YOLO-NAS-Pose-N** (OKS average precision, dense 0.600780). No plan coincides with a
parameter-objective plan.

| cell | plan | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `budget_1.0` | `5c85cbd84efd` | 11.859 % | 9.496 % | 0.342901 | 0.553137 | 0.566746 | 0.600779 | 0.600182 | 0.00 pp | 100.0 % |
| `budget_1.5` | `786f73ce37ad` | 13.755 % | 11.590 % | 0.325256 | 0.531114 | 0.548141 | 0.592883 | 0.592869 | 0.79 pp | 97.1 % |
| `budget_2.0` | `2085b1b1e19c` | 16.930 % | 13.429 % | 0.312571 | 0.505905 | 0.537011 | 0.590845 | 0.590735 | 0.99 pp | 96.6 % |
| `budget_3.0` | `456ceea60c5b` | 18.358 % | 15.925 % | 0.300608 | 0.475155 | 0.505723 | 0.583733 | 0.584248 | 1.70 pp | 94.3 % |
| `budget_5.0` | `17b425f7c968` | 20.384 % | 21.171 % | 0.184416 | 0.342203 | 0.416119 | 0.559025 | 0.562924 | 4.18 pp | 90.0 % |
| `budget_7.5` | `31bd4ac66617` | 24.843 % | 26.623 % | 0.064688 | 0.174882 | 0.247974 | 0.513850 | 0.523754 | 8.69 pp | 83.8 % |
| `budget_10.0` | `7f0b3ceb162d` | 27.064 % | 31.219 % | 0.006273 | 0.042924 | 0.126220 | 0.466041 | 0.483534 | 13.47 pp | 77.3 % |

**RF-DETR-Large** (box average precision, dense 0.56517). No plan coincides with a
parameter-objective cell's; the mildest, `budget_0.02`, is the same allocation as the parameter
objective's lowest candidate (Allocation, above), which no parameter-objective target selects.

| cell | plan | parameters removed | MACs removed | no repair | mean-shift | mean+var | solve | solve+var | loss, solve | recovered, solve |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `budget_0.02` | `f3d8788ad8ad` | 5.852 % | 6.791 % | 0.494941 | 0.497964 | 0.508221 | 0.548807 | 0.549126 | 1.64 pp | 76.7 % |
| `budget_0.3` | `a00f806ac89b` | 6.964 % | 9.035 % | 0.462317 | 0.468491 | 0.485214 | 0.545327 | 0.545193 | 1.98 pp | 80.7 % |
| `budget_0.5` | `dc35bae7c029` | 7.291 % | 10.240 % | 0.428959 | 0.419900 | 0.461100 | 0.541877 | 0.541194 | 2.33 pp | 82.9 % |
| `budget_1.0` | `639e876d84cd` | 10.276 % | 12.914 % | 0.366608 | 0.364922 | 0.433117 | 0.532164 | 0.531771 | 3.30 pp | 83.4 % |
| `budget_2.0` | `f628be14be3a` | 12.645 % | 16.793 % | 0.256274 | 0.313667 | 0.347366 | 0.512312 | 0.513875 | 5.29 pp | 82.9 % |
| `budget_3.0` | `8444888f2989` | 17.203 % | 19.240 % | 0.179772 | 0.243972 | 0.287002 | 0.491942 | 0.493589 | 7.32 pp | 81.0 % |
| `budget_5.0` | `70269e93ba5b` | 21.313 % | 22.930 % | 0.022039 | 0.145708 | 0.176786 | 0.453201 | 0.456955 | 11.20 pp | 79.4 % |

### The two objectives, point against point

Measured points only: no curve is interpolated, and exact cost matches need not exist. On each
plane, multiply-accumulates removed or parameters removed against the solve's score, a point is
*dominated* when another point of the same network, under either objective, removes at least as
much at a score at least as high and is strictly better in one. A point holding the same plan
(SimpleCNN's three coinciding plans) never dominates its twin. Source: `objective_points.json`, `dominance` and each point's
`dominated_on_macs`, `dominated_on_params` and `same_plan_as`.

| network | MAC plane: undominated, MAC objective | MAC plane: undominated, parameter objective | parameter plane: undominated, parameter objective | parameter plane: undominated, MAC objective |
|---|---|---|---|---|
| SimpleCNN | 9 of 9 | 4 of 9 | 9 of 9 | 3 of 9 |
| ResNet-20 | 10 of 10 | 6 of 10 | 9 of 10 | 2 of 10 |
| YOLO-NAS-Pose-N | 7 of 7 | 1 of 11 | 11 of 11 | 1 of 7 |
| RF-DETR-Large | 7 of 7 | 2 of 8 | 8 of 8 | 2 of 7 |

Each objective's points are undominated on the plane it maximises, on every network but
ResNet-20, where the parameter objective's mildest point (`budget_0.05`, 7.569 %, solve 0.9072) is
dominated on the parameter plane by its own `budget_0.15` (11.791 %, 0.9077). On the detectors and
SimpleCNN the other objective's undominated points are SimpleCNN's three coinciding plans or lie
near the mild or the deep end of the measured range: on the multiply-accumulate plane, the
parameter objective's mildest YOLO-NAS-Pose-N point (6.221 % of MACs removed), its mildest and
deepest RF-DETR-Large points (7.270 % and 23.801 %) and its deepest SimpleCNN point (60.092 %); on
the parameter plane, the mildest multiply-accumulate-objective point of YOLO-NAS-Pose-N and the two
mildest of RF-DETR-Large. On ResNet-20 the parameter objective holds six undominated points on the
multiply-accumulate plane, every one from 24.568 % of MACs removed on except `budget_1.5`
(32.517 %), and its `budget_3.0` sits at the same 42.633 % and the same solve score, 0.8258, as the
multiply-accumulate objective's `budget_2.0`, a different plan; on the parameter plane the
multiply-accumulate objective's two mildest points are undominated (2.939 % and 3.572 %). Nearby pairs, on the
multiply-accumulate plane: on YOLO-NAS-Pose-N the headline cell (13.338 % of MACs removed, solve
0.566413) is dominated by the MAC objective's `budget_2.0` (13.429 %, 0.590845) and `budget_3.0`
(15.925 %, 0.583733); on RF-DETR-Large the parameter objective's `budget_5.0` (19.137 %, 0.461040)
is dominated by the MAC objective's `budget_3.0` (19.240 %, 0.491942).

## Latency on one GPU and one CPU

**Two instruments; no score is read.** Every committed detector
network, dense and at every allocated point under both objectives, rebuilt and repaired as its cell
measured it (its parameter count checked against the cell's), timed in single precision with
TensorFloat-32 off, on one NVIDIA A10G and an AMD EPYC 7R32 with 4 logical CPUs (torch 2.5.1,
ONNX Runtime 1.23.2).

- **GPU** (`scripts/gpu_speedup.py`, `results_final/<network>/diagnostics/gpu_speedup.json`):
  PyTorch on the evaluated module, each network timed against a dense network built beside it in
  the same process, after 10 untimed calls per network and setting, in 20 rounds of alternating
  order; the speed-up is the median over rounds of
  the dense time over the network's, so a drift of the device enters both sides. Three settings:
  batch 32, time per image (the figure reported); batch 1, the whole call; and batch 1 by the GPU's
  kernels alone, the profiler's summed kernel durations, which leave out the launches and the idle
  gaps between kernels. A second dense build timed against the first reads 1.000, 1.003 and 0.999
  on YOLO-NAS-Pose-N (batch 32, batch 1, kernels) and 0.998, 1.001 and 1.000 on RF-DETR-Large; the
  table is refused beyond 1 %.
- **CPU** (`scripts/latency.py`, `results_final/<network>/diagnostics/latency.json`): ONNX Runtime
  with its CPU provider on the exported graph, batch 1, median of 30 single calls after 5 untimed
  ones, over the mean of
  the dense network timed first and last (drift −0.04 % and +0.34 %; refused above 2 %). The
  exported graph agrees with PyTorch within a relative 1e-3 on all 8 reference images on
  YOLO-NAS-Pose-N, and on 3 to 7 of 8 on RF-DETR-Large, whose decoder keeps 300 proposals by a
  top-k; the cause of those disagreements is not isolated (`latency.json`, `validation`), and no
  exported graph was scored on the evaluation split. YOLO-NAS-Pose-N's `params/budget_15.0` was
  timed again once: its first median, 210.98 ms, sat 44 % above its own fastest decile, against
  at most 2.9 % for every other record of both detectors; timed again, 95.24 ms.

| network | setting | dense, ms per image | speed-up over the points | time saved per share of MACs removed, median | Spearman of the speed-up with MACs removed | with parameters removed |
|---|---|---:|---|---:|---:|---:|
| YOLO-NAS-Pose-N | GPU, batch 32 | 2.85 | 1.016 to 1.169 | 0.36 | +0.98 | +0.57 |
| YOLO-NAS-Pose-N | GPU, batch 1 | 13.12 | 0.978 to 0.998 | −0.07 | −0.63 | −0.68 |
| YOLO-NAS-Pose-N | GPU kernels alone, batch 1 | 4.53 | 1.014 to 1.146 | 0.40 | +0.99 | +0.77 |
| YOLO-NAS-Pose-N | CPU, batch 1 | 120.49 | 1.047 to 1.304 | 0.80 | +0.99 | +0.73 |
| RF-DETR-Large | GPU, batch 32 | 14.18 | 1.028 to 1.116 | 0.41 | +0.92 | +0.96 |
| RF-DETR-Large | GPU, batch 1 | 22.97 | 1.017 to 1.060 | 0.24 | +0.97 | +0.88 |
| RF-DETR-Large | GPU kernels alone, batch 1 | 18.78 | 1.024 to 1.090 | 0.35 | +0.94 | +0.96 |
| RF-DETR-Large | CPU, batch 1 | 828.92 | 1.054 to 1.272 | 0.90 | +0.97 | +0.87 |

- **Reporting rule**, fixed before any compressed network was timed: the body gives the GPU at
  batch 32 beside the CPU at batch 1; batch 1 and the kernel time one sentence each; every network
  in the appendix.
- On the CPU the time falls with 0.80 and 0.90 of the share of multiply-accumulates removed; on the
  GPU at batch 32 with 0.36 and 0.41. The largest speed-ups, on both devices, are at
  YOLO-NAS-Pose-N's `macs/budget_10.0` (31.219 % of MACs removed: 1.169 on the GPU, 1.304 on the
  CPU) and RF-DETR-Large's `params/budget_7.5` (23.801 %: 1.116, 1.272).
- At batch 1 the GPU's kernels take 4.53 of YOLO-NAS-Pose-N's 13.12 ms per call and 18.78 of
  RF-DETR-Large's 22.97 ms. The kernels shrink with the MACs removed (0.40 and 0.35 of the share);
  on YOLO-NAS-Pose-N the rest of the call, in which the GPU waits between kernels, does not, and
  the whole call is no faster (0.978 to 0.998). Its repaired networks run 505 to 520 kernels per
  forward against 499 for the dense network beside them; that the extra kernels are the bias
  additions the solve writes onto consumers that had none is plausible and not tested.
- The published latencies are measured on an NVIDIA T4 with TensorRT in FP16 at batch 1:
  2.35 ms for YOLO-NAS-Pose-N (super-gradients `YOLONAS-POSE.md`: "640x640 images on Nvidia T4
  GPU"; precision and batch not stated there) and 6.8 ms for RF-DETR-Large (paper and README:
  TensorRT 10.4, FP16, batch 1, CUDA graphs, 200 ms between passes). None of the figures above is
  comparable with them; no TensorRT engine was built.
- Measured and not reported: ONNX Runtime with its CUDA provider at batch 1 and the single-call
  PyTorch latency, both in `latency.json` (`ort_gpu`, `eager_gpu`).

Source: `results_final/cross_model/derived_tables/latency.json` (and `.md`), from the two readouts.

## How the two classifiers were trained

From `networks/simplecnn/results/train_history.json` and the training record saved with the ResNet-20 checkpoint (printed in B.1). Both: CIFAR-10 training split, RandomCrop(32, padding 4) and horizontal flip, SGD momentum 0.9, batch 128, cosine schedule, seed 0. SimpleCNN: 80 epochs, lr 0.05, Nesterov, weight decay 5e-4; the checkpoint is the epoch of highest test accuracy, epoch 79 at 0.8588 (epoch 80: 0.8582). ResNet-20: 200 epochs, lr 0.1, weight decay 1e-4, final accuracy 0.9184.

## What the pipeline cost

**Wall clock of the committed runs.** The detectors ran on one NVIDIA A10G (host CPU AMD EPYC
7R32); the classifiers on a laptop's CPU, so they have no GPU-hours. Each table row's `seconds`
(the cell's wall clock, its fresh process included) summed over the committed tables; the
elimination order and the candidate budgets have no per-row time and are read from the step
times in the run logs, which are not published.

What compressing one network to one accuracy target costs, parameter objective:

| stage | SimpleCNN (CPU) | ResNet-20 (CPU) | YOLO-NAS-Pose-N (A10G) | RF-DETR-Large (A10G) |
|---|---|---|---|---|
| elimination order (panel), log | 1.0 min | 0.2 min | 7.3 min | 102.0 min |
| single-layer sensitivity table | 0.24 h | 0.38 h | 6.02 h | 7.29 h |
| of which repair / scoring on the planning images | 0.14 / 0.08 h | 0.05 / 0.30 h | 1.25 / 2.90 h | 2.44 / 3.61 h |
| 16 candidate budgets and the dense network on the planning images, log | 9.2 min | 7.2 min | 20.1 min | 99.0 min |
| repair of the chosen plan, the solve (`t_repair`, the Table 8 cell) | 48 s | 9 s | 37 s | 296 s |
| total | 0.43 h | 0.51 h | 6.49 GPU-h | 10.72 GPU-h |

YOLO-NAS-Pose-N's table is the sum of its 490 rows. The rest of a
sensitivity table's time (0.02, 0.03, 1.87 and 1.24 h) is the fresh process each row
starts, a measurement rule rather than a need of the method. Of the solve's repair time, almost
all is the forward passes over the calibration images (`t_capture`); the solve itself is under a
second. The first plan step of RF-DETR-Large and of ResNet-20 exits non-zero because no candidate meets
the 1 pp and the 0.25 pp target; each has measured and written all 16 candidates by then.

What the measurement alone cost, not part of the method (summed rows, hours):

| | SimpleCNN | ResNet-20 | YOLO-NAS-Pose-N | RF-DETR-Large |
|---|---:|---:|---:|---:|
| the five variants on the evaluation split, every point | 0.50 | 0.33 | 2.30 | 5.65 |
| the replicate calibration draws | 0.88 | 0.58 | 4.22 | 10.50 |
| the single-layer tables without repair and with the mean shift | — | 0.77 | 11.75 | 13.48 |

No fine-tuning was run, so no epoch is timed on the A10G. Published, for context only and on
another GPU: the package recipe trains YOLO-NAS-Pose-N for 1,000 epochs in 93 h on 8 RTX 3090s
(`coco2017_yolo_nas_pose_n.yaml`, `coco2017_yolo_nas_pose_train_params.yaml`), about 0.74
GPU-hours per epoch.

## RF-DETR-Large against the published RF-DETR family

The same task, measure and evaluation split, set side by side. Published figures:
`robinson2025rfdetr` (ICLR 2026), Table 2 (N, S, M), Table 12 (L) and Table 7 (resolutions); where
each is printed.

| published variant | resolution | parameters | GFLOPs | box AP |
|---|---|---|---|---|
| RF-DETR-N | 384 | 30.5 M | 31.9 | 48.0 |
| RF-DETR-S | 512 | 32.1 M | 59.8 | 52.9 |
| RF-DETR-M | 576 | 33.7 M | 78.8 | 54.7 |
| RF-DETR-L | 704 | 33.9 M | 125.6 | 56.5 |

- The paper counts GFLOPs with PyTorch's `FlopCounterMode` as floating-point operations, two per
  multiply-accumulate (its App. C). This repository's counter is the same one, halved, and reads
  RF-DETR-Large at 62.783390 G multiply-accumulates, the paper's 125.6 GFLOPs; its 33.9 M is this
  repository's 33,933,218 parameters, and its 56.5 AP this repository's dense 0.56517.
- The four variants are sub-networks of one weight-sharing architecture-search training run on a
  DINOv2-S backbone, after Objects-365 pre-training (§4, App. A), and none is fine-tuned on COCO
  after the search (Table 11 caption). They differ in resolution and decoder depth, not in channel
  width (Table 7), which is why their parameter counts barely move while their compute does. They
  are trained networks. The points below are RF-DETR-Large at its own 704 resolution with channels
  removed and no training.
- The paper's COCO rows are its validation set with pycocotools (§4); the repository's
  documentation states the full 5,000-image `val2017` and an FP16 TensorRT artefact. This
  repository's figures are its own PyTorch evaluation of the same checkpoint.

This repository's RF-DETR-Large operating points (parameters from each cell's `ladder_rfdetr_large.csv`,
`full` row; multiply-accumulates from `mac_costs.json`; box AP from the cell):

| cell | parameters | parameters removed | multiply-accumulates | no repair | solve |
|---|---|---|---|---|---|
| dense | 33,933,218 | 0 % | 62.7834 G | 0.56517 | 0.56517 |
| `budget_0.05` | 31,750,658 | 6.432 % | 58.2188 G | 0.490396 | 0.547924 |
| `budget_0.3` | 30,527,522 | 10.036 % | 57.8393 G | 0.455902 | 0.544428 |
| `budget_0.75` | 29,649,410 | 12.624 % | 57.5896 G | 0.445935 | 0.542382 |
| `budget_1.0` | 29,247,362 | 13.809 % | 56.7218 G | 0.422525 | 0.535456 |
| `budget_1.5` | 28,517,090 | 15.961 % | 55.5221 G | 0.381980 | 0.526549 |
| `budget_3.0` | 27,057,682 | 20.262 % | 52.8860 G | 0.233002 | 0.501698 |
| `budget_5.0` | 25,675,234 | 24.336 % | 50.7683 G | 0.116764 | 0.461040 |
| `budget_7.5` | 24,371,842 | 28.177 % | 47.8402 G | 0.005446 | 0.417424 |

## The same checkpoints at a smaller input

**Instrument: the dense network at another input, evaluation split.** Each detector's checkpoint,
unpruned and unrepaired, fed a smaller input, scored by the evaluation every cell uses and costed by
`flops.aten_macs` as `mac_costs.json` is. RF-DETR-Large is resized to 576 and 512 px; its backbone
resamples its positional grid to the smaller input (the package's own mechanism), and the attention
conversion is exact there too (relative change 0.0). YOLO-NAS-Pose-N is letterboxed to 576 and
512 px; its preparation does not depend on the size (identical state and outputs). The native
controls, measured in the same run, reproduce the committed dense scores, and the native counts the
dense totals, exactly. Measured by `scripts/smaller_inputs.py` (measurements
under `outputs/smaller_inputs/`); derived table
`results_final/cross_model/derived_tables/smaller_inputs.md` (`.json`).

| network | input | parameters | multiply-accumulates | removed | score | loss |
|---|---|---|---|---|---|---|
| RF-DETR-Large | 704 (native) | 33,933,218 | 62,783,389,696 | 0 % | 0.565170 | 0 |
| RF-DETR-Large | 576 | 33,933,218 | 39,412,432,896 | 37.225 % | 0.547036 | 1.81 pp |
| RF-DETR-Large | 512 | 33,933,218 | 30,479,970,304 | 51.452 % | 0.531355 | 3.38 pp |
| YOLO-NAS-Pose-N | 640 (native) | 6,856,107 | 9,368,891,200 | 0 % | 0.600780 | 0 |
| YOLO-NAS-Pose-N | 576 | 6,856,107 | 7,588,801,872 | 19.000 % | 0.592606 | 0.82 pp |
| YOLO-NAS-Pose-N | 512 | 6,856,107 | 5,996,090,368 | 36.000 % | 0.580257 | 2.05 pp |

- A smaller input removes no parameter, so only the plane of multiply-accumulates removed compares.
  There, against the solve's score at every allocated point, a smaller input dominates 7 of 8 points
  of the parameter objective and 6 of 7 of the multiply-accumulate objective on RF-DETR-Large, and 7
  of 11 and 5 of 7 on YOLO-NAS-Pose-N. The points it does not dominate are each objective's mildest:
  RF-DETR-Large's at 7.270 % (0.547924) and 6.791 % (0.548807) of the multiply-accumulates removed;
  YOLO-NAS-Pose-N's at 6.221 % (0.600897), 6.818 % (0.600403), 7.776 % (0.598376) and 8.213 %
  (0.595739), and at 9.496 % (0.600779) and 11.590 % (0.592883). The thesis states it as "every
  plan except the few least compressed of each objective" (§6.3.1, with the dense points in the
  objectives figures; §1.3, §8.1): for computation alone a
  smaller input does better over most of the measured range, and it removes no parameter.
- RF-DETR-Large at 576 px measures 39.412 G multiply-accumulates and 0.547036; the published
  RF-DETR-M (table above) is printed at 78.8 GFLOPs, 39.4 G multiply-accumulates, and 54.7 AP. The
  two coincide in both, unpaired: M is a separately released checkpoint, not measured here.
- Not measured: the time of the smaller inputs. The pruned plans at a smaller input: next section.

## The allocated operating points at a smaller input

**Instrument: allocated operating points, evaluation split, another input side.** Every allocated
cell of both objectives on both detectors, cut and repaired by the solve at the native side on the
cell's calibration draw exactly as the cell measured it, evaluated at 576 and 512 px
(`scripts/pruned_smaller_inputs.py`; cells under
`outputs/pruned_smaller_inputs/`; native controls reproduce 0.566413 and 0.526549; parameter counts
equal the cells'; multiply-accumulates by `flops.aten_macs`, native gates reproduce
`mac_costs.json`). Derived table, with the dominance of every point against every other point of
the same detector (any side, any objective):
`results_final/cross_model/derived_tables/pruned_smaller_inputs.md` (`.json`).
- YOLO-NAS-Pose-N: the dense network at 576 and at 512 px is dominated by a pruned plan run at that
  side; at 512 px the parameter objective's mildest plan (`budget_0.3`, 11.500 %) removes 39.982 %
  of the multiply-accumulates at 0.580501, against the dense network's 0.580257 at 36.000 %.
- RF-DETR-Large: the dense network at 576 and 512 px is undominated; every plan run at 576 px is
  dominated.
- **As the thesis states it** (§6.3, Appendix table `app_smaller_inputs.tex` from the same JSON):
  each plan against the dense network at the same side. YOLO-NAS-Pose-N: the mildest plan of each
  objective (parameters 11.500 %, multiply-accumulates 11.859 % of the parameters removed) is within
  0.2 pp of the dense network at every side: 576 px 0.594111 and 0.593429 against 0.592606
  (+0.15, +0.08 pp); 512 px 0.580501 and 0.578468 against 0.580257 (+0.02, -0.18 pp). These margins
  are not bootstrapped; a single score's standard error over the evaluation images is about
  0.58 pp on this network (`eval_bootstrap.json`, `se_pp`), so no order is read, only "the same
  score". RF-DETR-Large: every plan scores below the dense network at its side; the best plan
  (multiply-accumulate objective, 5.852 % of the parameters) is 1.64 pp below at 704 px, 2.18 at
  576 px and 2.46 at 512 px.

## Uncertainty over the evaluation images

**Instrument: paired bootstrap over the evaluation split, allocated operating points.** Each
selected (cell, variant) was re-run through the cell worker with the metric's per-image inputs
recorded (`scripts/eval_bootstrap.py`; every
re-run reproduces its committed score, and the score recomputed from the records equals the cell's
to 1e-9). 1,000 resamples of the evaluation images with replacement, seed 0, shared by every variant
of a network; interval = 2.5th and 97.5th percentiles of the resampled margin; YOLO-NAS-Pose-N by
super-gradients' own aggregation, RF-DETR-Large by a vectorised pycocotools `accumulate` gated
against pycocotools on the full set and one resample. Margins: the two solves at every point; every
pair where all five lie within 1 pp; the mean shift against no repair where it is below by less
than 1 pp. Per model: `results_final/<model>/diagnostics/eval_bootstrap.json`. Not printed in the
thesis: §6.2 reads an order across the calibration draws only. The orders read
under both rules (every calibration draw and the interval excluding zero):
`results_final/cross_model/derived_tables/eval_bootstrap.md` (`.json`):
- solve with the variance correction against the solve, parameter objective: YOLO-NAS-Pose-N read
  at 7 of 11 (behind at 11.500, 14.194, 15.842 %; ahead from 30.327 %, at most 0.73 pp); ResNet-20
  at 3 of 10, the deepest, ahead (at most 1.57 pp); RF-DETR-Large at 1 of 8, the deepest, ahead
  (0.24 pp); SimpleCNN at none.
- the same pair, multiply-accumulate objective: YOLO-NAS-Pose-N ahead at the 3 deepest (at most
  1.75 pp) and behind at the mildest; ResNet-20 ahead at 5 of 10 (at most 3.62 pp); RF-DETR-Large
  ahead at the 2 deepest (at most 0.38 pp); SimpleCNN none.
- the mean shift below no repair on RF-DETR-Large's multiply-accumulate plans: read at 7.291 %
  (0.91 pp), not at 10.276 % (0.17 pp).
- **Spread** (the same per-model files): a single score's bootstrap
  standard error over the evaluation images is 0.28 to 0.62 pp across every score bootstrapped
  (SimpleCNN 0.34-0.42, ResNet-20 0.28-0.42, YOLO-NAS-Pose-N 0.58-0.62, RF-DETR-Large 0.44-0.49);
  the 95 % interval of every paired margin bootstrapped extends at most 0.60 pp either side
  (half-width; largest on ResNet-20, medians 0.20, 0.26, 0.09 and 0.11 pp).

## A correction of the whole network: Optimal Brain Compression's, matched to the dense network

**Instrument: allocated operating points, evaluation split, YOLO-NAS-Pose-N, one calibration batch.**
Optimal Brain Compression's statistics correction (its App. A.4): one batch of the cell's first 128
calibration images; the dense network's per-channel mean and standard deviation after every
BatchNorm; the cut network on the same batch, each BatchNorm output corrected as it is produced
(Y = sd_dense/sd_cut (X - mu_cut) + mu_dense, a producer's own norm against its kept channels),
folded into the norm's scale and shift. After the cut with no repair and after the solve, every
point of both objectives (`scripts/dense_matched_correction.py`;
`results_final/yolo_nas_pose_n/diagnostics/dense_matched_correction.json`). Gates: the control
reproduces 0.566413; the corrected dense network reproduces 0.600780 (the correction is the
identity there). Scales applied 0.737 to 10.975. One batch, one draw: no order is read between the
corrected solve and the solve.
- Without repair, corrected: below the mean-and-variance correction at every point of both
  objectives (by 2.71 to 32.51 pp); above no repair at every point but 30.327 % (0.079446 against
  0.238848); at the mildest plans 0.436 to 0.438 against 0.565 to 0.567 for mean+var.
- The solve against it: above by 16.27 to 51.45 pp at every point.
- After the solve, corrected: the score changes by -0.71 to +1.60 pp (deepest MAC plan +1.60).

## Normalisation statistics re-estimated (not a usable comparator)

**Instrument: as above, BatchNorm running statistics re-estimated.** Every BatchNorm's running
statistics reset and re-estimated on the cell's 256 calibration images (cumulative average, no
augmentation) (`scripts/bn_reestimation.py`; control reproduces 0.566413;
`results_final/yolo_nas_pose_n/diagnostics/bn_reestimation.json`). Re-estimated, the **dense**
network falls from 0.600780 to 0.361308, and the solve's networks to 0.360-0.453 at every point, so
the procedure, not the cut, sets the score: the stored statistics were accumulated on augmented
training batches, and clean images move them (on dense ResNet-20, 0.9184 to
0.8872; the first normalisation's input variance is 0.70 of the stored value). Optimal Brain
Compression re-estimates BatchNorm statistics "with standard augmentations" and found its
dense-matched correction "more effective than batchnorm tuning for YOLO" (its §6). Not printed.

## The single-layer demonstration

**Instrument: one producer cut alone, on the evaluation split.** YOLO-NAS-Pose-N's
`backbone.stage4.downsample.rbr_reparam`, cut to 256 of its 512 channels by the network's
selector: OKS AP 0.587918 unrepaired (1.29 pp below dense, 9.57 % of parameters removed) and
0.598020 after the solve (0.28 pp below dense, 9.566 %). Source:
`results_final/yolo_nas_pose_n/single_layer/stage4_downsample_r0.5/ladder_yolo_nas_pose_n.csv`. The
representation trace for the same cut is measured on the 5,000 images of the evaluation split
(the one the thesis prints, Figure 20 (a):
`results_final/yolo_nas_pose_n/diagnostics/activation_propagation_single_backbone_stage4_downsample_rbr_reparam_r0.5_probe5000_evaluation.json`;
`scripts/activation_propagation.py --probe-split evaluation`) and
also at three probe sizes of held-out training images (64, 128 and 512,
`activation_propagation_single_*_probe<n>.json`); it measures the representation, not a task
score. The relative deviation of each operator's output from the dense network's:
- 111 operator modules watched, 110 paired; the cut convolution is the unpaired one.
- The 31 paired observations before the cut are unchanged by construction. Of the 79 after it in
  execution order, on the evaluation split, the median deviation is 0.451 unrepaired and 0.184
  after the solve; 6 are exactly unchanged in both arms, and at every one of the other 73 the solve
  reduces the deviation (no inversions; per-module ratio of repaired to unrepaired deviation 0.318
  to 0.460, median 0.407). On the 512 training images: 0.453 and 0.184, the same 6 unchanged, no
  inversions, ratio 0.310 to 0.457, median 0.406.
- The probe-size check (`single_layer_probe_convergence.json`, training-image probes): between the
  128- and 512-image probes the per-module deviation differs by a median of 0.0039
  unrepaired and 0.0023 repaired (1.5 % and 2.1 % of the 512-image value), with no sign flip of the
  margin and identical unchanged sets; the median ratio of repaired to unrepaired deviation is
  0.402 at 128 images and 0.406 at 512. The probes are nested prefixes of one frozen order (all
  skip the same 256 calibration images): the 64 images are half of the 128, and the 128 a quarter
  of the 512.

**The whole plan, traced** (same instrument and quantity, the 5,000 images of the evaluation split;
no task score is read). Each detector's Table 8 plan under no repair, the mean shift and the solve; a
module is *live* when it is paired (its width unchanged) and deviates in some arm. Source:
`results_final/<network>/diagnostics/activation_propagation_budget_<b>_evaluation.json`. Traces
on 512 training images (`activation_propagation_budget_<b>.json`) give the same counts and orders, with
medians within 0.004 of those below.
- YOLO-NAS-Pose-N, `budget_5.0`: 111 modules watched, 95 paired, 35 of them exactly unchanged in
  every arm, 60 live. The solve deviates least at all 60 (median 0.438, against 0.822 without
  repair and 0.873 with the mean shift). The mean shift deviates more than no repair at 50 of the
  60, although it scores higher at this cell (OKS AP 0.250023 against 0.238848).
- RF-DETR-Large, `budget_1.5`: 86 modules watched before the trace stops at
  `transformer.decoder.ref_point_head.layers.0`, where the decoder's selection of proposals makes
  the two networks' activations index different objects, so 14 of the plan's 21 cuts lie inside
  the trace; 72 paired, 5 exactly unchanged, 67 live.
  The solve deviates least at all 67 (median 0.238, against 0.467 without repair and 0.424 with the
  mean shift), and the mean shift deviates less than no repair at all 67.

## Mechanism: conditional predictability

**Instrument: single-layer, planning split.** Spearman coefficients across producers between each
predictor and the incremental recovery (1 − solve damage / mean-shift damage: the share of the
damage left after the mean-shift correction that the solve removes), per fraction. Source:
`results_final/cross_model/conditional_predictability/recovery_table_<model>.md`.

| network | `R²_y*` vs incremental recovery | layer depth vs incremental recovery | producers below the 0.5 pp damage floor, cut only |
|---|---|---|---|
| ResNet-20 (9 producers) | +0.254 at 0.125 to +0.917 at 0.375 | −0.750 to −0.288 | 6 and 4 at 0.125 and 0.25, 0 from 0.375 on |
| YOLO-NAS-Pose-N (70 producers) | +0.156 at 0.875 to +0.652 at 0.375 | −0.398 to +0.479 | 22 and 10 at 0.125 and 0.25, 6 from 0.375 on |
| RF-DETR-Large (37 producers) | +0.121 at 0.25 to +0.787 at 0.5 | −0.267 to +0.268 | 33 and 18 at 0.125 and 0.25, 1 to 11 from 0.375 on |

The same predictors against the repaired damage, a different target, are in the same files and are
not comparable with the table above. The depth is the execution order.

**The floor exclusion and the confounding checks.** The incremental target divides by the
mean-shift damage, so a producer is *retained* only where its mean-shift damage is at least 0.5 pp,
and the association is read against both the fraction and the *gain*, mean-shift damage minus solve
damage in pp, which has no denominator. No coefficient is given with fewer than 5 retained
producers. Depth is checked descriptively: the
predictor's own association with depth, and its association with each target with depth held fixed
(partial rank correlation); depth, module type, cut severity and damage are not separated
experimentally, so neither is a control. Ranges over the fractions with a coefficient; per fraction
in the same files, *Retained producers*.

| network | producers retained, per fraction | `R²_y*` vs incremental recovery | `R²_y*` vs gain | `R²_y*` vs depth | `R²_y*` vs incremental recovery, depth held fixed | `R²_y*` vs gain, depth held fixed |
|---|---|---|---|---|---|---|
| ResNet-20 | 0, 3, 4, 8, 9, 9, 9 of 9 (coefficients from 0.5) | +0.783 to +0.881 | +0.533 to +0.786 | −0.367 to −0.250 | +0.774 to +0.923 | +0.799 to +0.931 |
| YOLO-NAS-Pose-N | 39, 58, then 64 of 70 | +0.244 at 0.875 to +0.803 at 0.125 | +0.271 to +0.737 | +0.589 to +0.753 | +0.576 to +0.715 | +0.401 to +0.557 |
| RF-DETR-Large | 3, 16, 22, 30, 32, 34, 34 of 37 (coefficients from 0.25) | +0.309 at 0.25 to +0.900 at 0.5 | +0.218 to +0.479 | +0.141 to +0.475 | +0.349 to +0.907 | +0.235 to +0.508 |

- On YOLO-NAS-Pose-N the predictor rises with depth, and depth is itself associated with the
  incremental recovery at the mild fractions (+0.680 at 0.125, falling to −0.300 at 0.875); with
  depth held fixed the association is +0.576 to +0.715. Within sections (`classify_section`), it is
  +0.295 to +0.915 in the backbone (14 to 25 retained producers) and +0.471 to +0.770 in the neck (16
  to 26), and −0.154 to +0.764 in the head (9 to 13), between −0.154 and +0.121 at 0.375 to 0.75.
- On RF-DETR-Large the backbone (13 to 23 retained producers, from 0.25) reads +0.225 to +0.887
  against the incremental recovery (+0.225 at 0.25, +0.603 at 0.375) and −0.049 to +0.638 against
  the gain; the decoder holds 6 or 7 retained producers from 0.5, and the small perceptrons fewer
  than 5 at every fraction.
- **The 0.5 pp floor** was set on ResNet-20 before either detector's table existed: below it the
  incremental target's denominator
  sits at the planning split's noise. Recomputed from the same files (`producers`) at 0.25 and
  1 pp, `R²_y*` against the incremental recovery stays positive at every fraction with five or
  more retained producers on all three networks, from +0.175 (RF-DETR-Large at 0.25, 27 retained,
  floor 0.25 pp) to +0.914 (YOLO-NAS-Pose-N at 0.125, 21 retained, floor 1 pp); at 0.5 pp the
  recomputation reproduces every committed coefficient.
- **The two weakest coefficients**, +0.244 (YOLO-NAS-Pose-N at 0.875, 64 retained) and +0.309
  (RF-DETR-Large at 0.25, 16 retained), have naive 95 % intervals that include zero (Fisher's z with
  the Spearman variance 1.06/(n − 3): −0.009 to +0.468 and −0.236 to +0.706); an interval that
  treated producers as independent would overstate the evidence, and they are not independent.
- On ResNet-20 every producer is in one section, so only the depth check applies.
- `R²_x` on the same retained producers (same files, `retained_r2_x_vs_*`): against the
  incremental recovery +0.700 to +0.881 (ResNet-20), +0.202 at 0.875 to +0.797 at 0.125
  (YOLO-NAS-Pose-N) and +0.365 at 0.25 to +0.908 at 0.5 (RF-DETR-Large); against the gain +0.450
  to +0.867, +0.264 to +0.747 and +0.224 to +0.520. It reads below `R²_y*` at every
  YOLO-NAS-Pose-N fraction, by 0.006 to 0.106, and above it at every RF-DETR-Large fraction, by
  0.008 to 0.056; on ResNet-20 the two differ by at most 0.083. `R²_x` does not read the
  consumer's weights.
- Effective rank on the retained producers (`retained_eff_rank_vs_*`; not printed in the thesis),
  against the incremental recovery: on YOLO-NAS-Pose-N −0.192 to +0.355, the largest at 0.875, where `R²_y*` reads
  +0.244; on RF-DETR-Large −0.256 at 0.25 and −0.497 to −0.708 from 0.375 on, about as strong
  as `R²_y*` with the opposite sign;
  on ResNet-20 −0.600 to −0.400.
- At the middle fraction, 0.5, YOLO-NAS-Pose-N retains 64 producers, 25 in the backbone, 26 in
  the neck and 13 in the head (per producer in the same file, `producers`). The head's 13 have
  `R²_y*` from 0.728 to 0.981, against at most 0.791 in the backbone and 0.805 in the neck, so
  part of the pooled +0.732 is a difference between sections.

## Recorded, not fixed

1. **The two-route gate** reads 1.16e-3 in RF-DETR-Large's `budget_0.05` and `budget_0.75` cells
   (`route_gap_max`, `full` row), on one consumer, `transformer.decoder.layers.0.self_attn.out`,
   above the gate's tolerance. Its input is the learned query embedding, the same for every image,
   and 98 % of its damage is the mean term (`mean_share` 0.981). The reported gap is the smaller of
   its two normalisations, 1.53e-3 against the consumer's damage and 1.16e-3 against its output
   energy. Nothing downstream reads the gate. Source:
   `results_final/rfdetr_large/allocated/<cell>/consumers_allocated_full.json`.
2. **The repair leaves `transformer.decoder.ref_point_head.layers.1` worse than no repair**: its
   producer is cut to a quarter of its width, and the relative residual is 0.092 to 0.094 % after
   the solve against 0.031 % unrepaired, in every RF-DETR-Large cell (`rel_full`, `rel_none`, same
   source). Here the ridge, not the data, limits the fit.
3. **YOLO-NAS-Pose-N's single-layer plan file records no selector** (its provenance carries no
   `selection_metric`), so the cell driver warns. The trace and the cell apply the same panel,
   `0af1e3b66993`, and cut the same channels.
4. **RF-DETR-Large's τ = 1 target is unreachable** under both objectives, and **ResNet-20's
   τ = 0.25** under the parameter objective (Allocation, above).

## Generated tables

A per-cell number is read from these and nowhere else; each is rebuilt by the commands in
`README.md` and gated by `scripts/verify_derived_tables.py`.

- `results_final/<network>/manifest.json`: what exists for each network, and which cells the
  reporting rules pick.
- `results_final/cross_model/derived_tables/`: `mac_costs.json`, `operating_point_variants.json`,
  `representative_points.json`, `reachable_mass.json`, `allocation_additivity.json`,
  `calibration_draws.json`, `objective_points.json`, `variant_built_plans.json`, `smaller_inputs.json`, `latency.json`.
- `results_final/cross_model/conditional_predictability/`: the three mechanism tables.
- `RESULT_MATRIX.md`: every (network, operating point, repair variant) cell.
- `latex/sections/generated/`: the LaTeX tables the thesis inputs.
