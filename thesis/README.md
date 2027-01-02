# The thesis

**An Analysis of Training-Free Compensation Methods for Structured Pruning of Object Detectors**
Tommaso Vezzoli, MSc in Artificial Intelligence, Bocconi University, 2026.
Supervisors: Chiara Plizzari and Luca Biggio.

The PDF is [`thesis.pdf`](thesis.pdf), the text of the submitted thesis with a title page added for this
copy. Its LaTeX sources are in [`latex/`](latex/).

## Abstract

Structured pruning reduces the size and computational cost of a trained neural network by removing
entire filters, producing a smaller network that runs on standard hardware. The accuracy lost in
the process is usually recovered by fine-tuning on labelled data, which is expensive and has to be
repeated for every model and compression level. Closed-form compensation aims to recover this loss
without training. Each layer that received the outputs of the removed filters is re-fitted by least
squares to reproduce its original output on a small set of unlabelled images. The method is well
established for image classifiers and language models but has been studied much less on object
detectors.

This thesis develops an automated pipeline for object detection, combining closed-form compensation
with established methods for choosing which filters to remove and how many to remove from each
layer. No step computes a gradient or trains the network, and labelled data are used only to decide
how much to prune each layer. The same implementation is applied to four networks that differ in
architecture and task. Two are the CIFAR-10 image classifiers SimpleCNN and ResNet-20. The other two
are detectors evaluated on COCO, YOLO-NAS-Pose-N for human pose and the transformer-based
RF-DETR-Large for objects.

Pruning plans are built for each network at a range of compression levels, either to remove
parameters or to remove multiply-accumulate operations. Each network is scored by the standard
metric of its task, top-1 accuracy or COCO average precision, on a scale from 0 to 1. Compensation
is compared with no repair and with two simpler corrections that restore only the mean, or the mean
and variance, of each channel. Further experiments test how much the results depend on the
calibration images and how well the single-layer measurements used for planning predict the loss
of a whole plan. The remaining error is also traced through the network, and the savings are
measured in operations and in running time.

Compensation raises the score of the pruned network at every plan measured, on all four networks,
and scores above both simpler corrections. The most compressed plan whose compensated score stays
within 0.05 of the original removes 16% to 45% of the parameters, depending on the network. At
these plans, compensation recovers 79% to 93% of the score lost to pruning. On YOLO-NAS-Pose-N, for
example, this plan removes 30% of the parameters and lowers keypoint average precision from 0.60 to
0.24. Compensation brings it back to 0.57. Across the layers of a network, compensation tends to
gain most over the mean correction where the removed channels are well predicted by the remaining
ones. This property can be measured on unlabelled images before any evaluation. These results
support compensation as a cheaper, training-free alternative to fine-tuning when a small loss in
accuracy is acceptable.

## What is in this folder

| path | what it holds |
|---|---|
| `thesis.pdf`, `latex/` | the thesis and its sources; `latex/figures/` draws every figure, `latex/sections/generated/` holds the tables the scripts write |
| `results_final/` | the committed evidence, one directory per network plus `cross_model/`. `results_final/RESULTS.md` states every number the thesis prints, or names the generated table it comes from |
| `pipeline/` | the measured inputs of ResNet-20 and both detectors: admitted layers, selector panel, sensitivity table and its stamp (SimpleCNN's are in `results_final/simplecnn/sensitivity/`) |
| `outputs/` | the results of the supplementary experiments the appendix reports |
| `engine/` | the code of the pipeline, on top of `suture`: the repair of the thesis and its variants, the registry of networks, the counters and timers |
| `scripts/` | the scripts that build every table and figure from the evidence, and the gates that check them |
| `RESULT_MATRIX.md` | generated: every (network, operating point, repair variant) cell |

The evidence records paths relative to this folder (`results_final/...`, `pipeline/...`), so
run the thesis scripts from here. `results_layout.py` is the only code that knows the tree's shape.

## Dense references

| network | dense score | evaluation split |
|---|---|---|
| SimpleCNN | 0.8588 | CIFAR-10 test, top-1 accuracy |
| ResNet-20 | 0.9184 | CIFAR-10 test, top-1 accuracy |
| YOLO-NAS-Pose-N | 0.600780 | COCO `val2017` (5,000 images), keypoint AP (OKS) |
| RF-DETR-Large | 0.56517 | COCO `val2017` (5,000 images), box AP |

The networks differ in architecture, task, metric and split, so no number is ever compared
across two of them.

## Checking the evidence

Neither check needs a GPU or a dataset. The first needs Python 3.10 and the packages installed below; the
second also loads the four checkpoints, to count the parameters each plan removes, and so needs the full
environment of [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) for the two detectors.

```bash
pip install -e ".[thesis]"      # Python 3.10
cd thesis
python scripts/verify_derived_tables.py               # every derived table regenerates byte for byte
python scripts/verify_reproduction.py --all-plans     # every plan is allocated again, identically
```

`verify_derived_tables.py --with-reachable-mass` also rebuilds the operation-count and
reachable-parameter tables, which needs the four checkpoints
([`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md)). The comparison is exact, so a newer Python with a
newer numpy can report two tables as different when only the last digit has changed. The settings behind every number are in
[`docs/PROTOCOL.md`](../docs/PROTOCOL.md).

## Rebuilding the tables and figures

After a new measurement, from `thesis/`, in this order:

```bash
python scripts/build_result_manifests.py
python scripts/mac_table.py                   # operation counts, read by the tables below
python scripts/result_matrix.py --markdown RESULT_MATRIX.md
python scripts/operating_point_variants.py
python scripts/allocation_table.py
python scripts/representative_points.py
python scripts/appendix_tables.py
python scripts/objective_points.py
python scripts/variant_built_plans.py
python scripts/smaller_inputs.py table
python scripts/pruned_smaller_inputs.py table
python scripts/calibration_draws.py
python scripts/latency_table.py
python latex/figures/make_figures.py ch06
```
