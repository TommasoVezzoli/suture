# The measurement protocol of the thesis

How every number in the thesis was measured. No value here was changed in response to an accuracy
result. The four networks differ in architecture, task, metric and split, so no number is ever
compared across two of them.

## 1. Data roles

Each network has three disjoint image sets, declared in `networks/splits.py` and checked at run time:

- **calibration**: what the repair is fitted on. No label is read.
- **planning**: a held-out part of the training pool, on which the sensitivity table is measured and
  the operating point chosen. Labels are read here.
- **evaluation**: the split of the reported metric, read only by the final measurement.

The planning images come from the pool the checkpoints were trained on. They are held out from the
calibration draw and are not unseen data.

## 2. The protocol

### 2.1 Common to all four networks

| item | value |
|---|---|
| Isolation | one evaluation per freshly started process (`suture.adapters.registry.run_cell_in_fresh_process`) |
| Admission | each candidate is cut alone to half its width and a fixed random input is forwarded; it is admitted if the forward runs and its consumers' surviving inputs equal the dense network's |
| Repair variants | `none`, `mean_shift`, `mean_var`, `full`, `full_var`, with the propagated target |
| Order | the order in which one forward pass executes the plan's layers |
| Ridge | relative, `λ = 10⁻³ · s` (§3.2) |
| Selection | `obc_greedy`, computed once per producer on the dense network with the repair's calibration images and ridge |
| Sensitivity grid | every admitted producer at 1/8 to 7/8 of its width, repaired with `full`, on the planning split |
| Operating points | an accuracy target τ on the planning split: allocate at each candidate penalty budget, cut, repair, measure, and keep the largest compression whose measured damage meets τ. Budgets: 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15 pp, on a penalty grid of 0.01 pp. Targets: 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20 pp (RF-DETR-Large from 1) |
| Allocation objective | parameters removed; a second set of plans maximises multiply-accumulates removed, with the same budgets, targets, selector and repair |
| Calibration replicates | further draws, disjoint from the protocol's draw, the planning images and each other, with every plan and keep-set fixed: one on SimpleCNN, two on the other networks |
| Tuning | nothing is tuned on the evaluation metric |

### 2.2 SimpleCNN, CIFAR-10

| item | value |
|---|---|
| Checkpoint | `simple_cnn_cifar10.pt`, 552,714 parameters |
| Metric | top-1 on the 10,000 test images; dense 0.8588 |
| Calibration | 16,384 training images, the start of a seeded permutation |
| Planning | 10,000 training images |
| Prunable layers | `conv1`, `conv2`, `fc1`, `fc2`; 100 % of the parameters reachable |

### 2.3 ResNet-20, CIFAR-10

| item | value |
|---|---|
| Checkpoint | `resnet20_cifar10_seed0.pt`, 272,474 parameters |
| Metric | top-1 on the 10,000 test images; dense 0.9184 |
| Calibration | 512 training images, the start of a seeded permutation |
| Planning | 10,000 training images |
| Prunable layers | the first convolution of each of the nine blocks (the second feeds the residual sum); 98.09 % reachable |

### 2.4 YOLO-NAS-Pose-N, COCO keypoints

| item | value |
|---|---|
| Checkpoint | `yolo_nas_pose_n_coco_pose.pth`; 6,856,107 parameters with its blocks fused, the form used throughout |
| Metric | OKS AP on the 5,000 `val2017` images, SuperGradients' `PoseEstimationMetrics`, 30 detections per image; dense 0.600780 |
| Decoding | confidence 0.01, NMS IoU 0.7, 300 candidates before NMS and 30 after, 640 × 640 input |
| Calibration | 256 `train2017` images: the first block of a seeded order whose six content statistics all lie between the 20th and 80th percentile of 1,000 random draws |
| Planning | 1,024 `train2017` images |
| Prunable layers | 70 of 109 convolutions; 98.52 % reachable |

### 2.5 RF-DETR-Large, COCO boxes

| item | value |
|---|---|
| Checkpoint | `rf-detr-large-2026.pth` (`RFDETRLargeConfig`); 33,933,218 parameters. `rf-detr-large.pth` is a different architecture |
| Input | 704 × 704, square resize |
| Metric | box AP on the 5,000 `val2017` images, `pycocotools`, 300 detections per image; dense 0.56517, measured with the attention converted |
| Attention | the 12 encoder and 4 decoder self-attentions are converted so that their value channels can be cut; the deformable cross-attention is not |
| Calibration | the first 512 `train2017` images |
| Planning | 1,024 `train2017` images |
| Prunable layers | 21 linear layers and 16 value projections; 67.54 % reachable. The projector's six convolutions are refused, since a LayerNorm across channels follows each |

### 2.6 Where a plan may be chosen

Measuring sensitivity on the evaluation split and then reporting the resulting plan on it would
select on the reported metric. The sensitivity table and the operating point are therefore both
measured on the planning split. `scripts/build_plan.py` refuses a table measured on any other role, and
each plan records a digest of its planning images.

### 2.7 The grid is the allocator's resolution

The allocator picks one measured option per layer, so a plan combines the grid's cuts and nothing in
between. Every admitted width of the four networks is a multiple of 8, so the grid is exactly
1/8 to 7/8.

## 3. Choices that needed a rule

### 3.1 Calibration size

A convolution contributes one sample per output position and a layer behind a flatten one per image,
so the size depends on the consumers and is set per network: 16,384, 512, 256 and 512 images. At the
size used, doubling the calibration set, and doubling it again, raises no consumer's recovery on
held-out images by 0.01 or more. A consumer whose recovery on its own fitting images is not positive is
left out, since there the ridge and not the data limits the fit. SimpleCNN's size is set by `fc1`, whose
4,096 inputs receive one sample per image and which the check cannot measure.
`thesis/scripts/calibration_check.py` runs the check.

### 3.2 Ridge

`λ = 10⁻³ · s`, with `s` the mean variance of the consumer's inputs before the cut, added to the
centred covariance; the bias is not penalised. The coefficient was chosen on held-out reconstruction
error, by a rule fixed before the grid was measured, and never on accuracy.

### 3.3 Selection

One selector on all four networks. Comparing selectors is not an aim of the thesis.

## 4. Not fixed

The device, the calibration batch size (the moments are sums over images) and wall-clock time.

## 5. How the inputs are produced

### 5.1 Selector panels

`scripts/filter_scores.py` writes one file of scores per network, from the repair's calibration images
and ridge. Later commands take it with `--scores` and the selector with `--metric`. A sensitivity table, a
plan and a cell record the panel's digest and refuse another.

### 5.2 Splits

`networks/splits.py` holds each network's pool, calibration size and planning size. The CIFAR draws are
the start of a seeded permutation, RF-DETR-Large's is the start of the pool, and YOLO-NAS-Pose-N's are
listed image by image in `thesis/pipeline/rung3_yolo_nas_pose/calibration_draws_yolo_nas_pose_n.json`.
The planning images are drawn from what the calibration draw leaves, under seed 20260905.

### 5.3 Cost

Each cell runs in its own process and records its phase times. YOLO-NAS-Pose-N's `train2017`
annotations are parsed once and cached (`networks/yolo_nas_pose_n/pose_ann_cache.py`).
