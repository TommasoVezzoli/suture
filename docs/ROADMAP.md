# Roadmap

Where `suture` is going, and why. The code and evidence of the thesis stay as they are in
[`thesis/`](../thesis/README.md); the library may now differ from it.

## The aim

Good tools already remove filters from almost any network, and expect fine-tuning afterwards.
[Torch-Pruning](https://github.com/VainF/Torch-Pruning) is the main one. Research code already repairs a
pruned network in closed form ([METHOD.md](METHOD.md) §3.1), for the networks of each paper.

`suture` aims to be the missing piece between them: **the repair step for a pruned PyTorch network,
whichever tool pruned it.** It should install in one line, work on common networks without changes, and
say clearly when it cannot help.

## What a review of version 0.1 found

The library was tried on 25 networks it was not built for, and on real images with pretrained
torchvision weights.

The findings marked *fixed* are tested in [`tests/unit/test_robustness.py`](../tests/unit/test_robustness.py).

| | finding | status |
|---|---|---|
| 1 | A layer also read by something that mixes channels but keeps its shape, such as a norm or a similarity matrix, was accepted and cut wrongly | fixed |
| 2 | A layer whose inputs never vary stopped the whole repair, as in the pretrained MobileNetV3-Small | fixed |
| 3 | A network with nothing to cut came back unchanged without a warning | fixed |
| 4 | `convert_attention` recognises neither timm nor recent Hugging Face attention, and does not say so | open |
| 5 | Every repaired layer runs the whole network over all the images | fixed |
| 6 | A half-precision network failed in the last check | fixed |
| 7 | Some refusals gave the wrong reason | fixed |
| 8 | The error left in each repaired layer was computed and not returned | fixed |
| 9 | No release on PyPI, and one Python version tested | open |
| 10 | A norm with a built-in activation, as in most convolutional networks of timm, lost the activation when cut, so its layer was refused | fixed |
| 11 | A layer scaled by squeeze-and-excitation is refused, which leaves out most of an EfficientNet | `repair` handles it once another tool has cut it; open in `compress` |

## Short term

### 0.2: reliable (done)

A network is cut correctly, or refused with a true reason.

- Findings 1 to 3, 6 to 8 and 10 are fixed, each with a test that fails without the fix.
- [`tests/networks`](../tests/networks/test_known_networks.py) holds a fixed list of 24 torchvision and timm
  models. Each one compresses and runs, or explains why not.
- The results of the thesis are unchanged: the same layers are admitted on its four networks, and the
  repaired weights of one ResNet-20 plan are identical bit for bit.
- The stricter test makes listing the prunable layers slower, 38 seconds against 28 on DenseNet-121 on a
  laptop CPU. That belongs to 0.4.

### 0.3: repair any pruned network (done)

- `suture.repair(original, pruned, images)` re-fits every layer after the first cut so that it reproduces the
  original network's outputs. It needs to know which filters each layer kept, not how the network is wired,
  so squeeze-and-excitation, grouped and re-parameterised networks are covered.
- The kept filters are read from the weights, because pruning tools copy the filters they keep. No tool needs
  a helper of its own.
- [`benchmarks/repair_imagenetv2.py`](../benchmarks/repair_imagenetv2.py) measures it on eight networks cut by
  Torch-Pruning. One pass over the images fits every layer: ResNet-50 with 256 images takes a few seconds on
  a GPU.
- Vision transformers are repaired well when their feed-forward layers are cut, and only in part when the
  attention or the embedding is.

Tried, and left out:

- *Asking the last layer of each residual sum to cancel the error already in it.* On one draw of 256 images
  it gained at most 0.006 in top-1 accuracy in five cases of six, and 0.03 in the sixth, a transformer cut
  everywhere. It needs the wiring of the network. Worth another look if transformers become a target.
- *Leaving the final layer out of the fit.* Better on some networks and worse on others, with no rule to tell
  them apart beforehand.

### 0.4: one repair, fast (this version)

- `compress` and `compress_to_target` use the single pass of `repair`. The pipeline of the thesis keeps its
  own repair, and its results are unchanged.
- The repair gives each output its original mean and spread back ([METHOD.md](METHOD.md) §6.3). Without it,
  the single pass was worse than the repair of the thesis on ResNet-50: a least-squares fit is a little
  weaker than its target, and over fifty layers the network fades out.
- The filters of every layer are ranked from one pass over the images. ResNet-50 with 256 images takes 10
  seconds in all on a GPU; the ranking alone took two minutes.

Top-1 accuracy on 8,000 images of ImageNetV2 for the same cut, made by `compress` with the filters of
smallest norm, repaired in both ways with 256 images, mean of two draws:

| network | parameters removed | original | repair of the thesis | repair of 0.4 |
|---|---|---|---|---|
| ResNet-18 | 28.0 % | 0.570 | 0.406 | **0.450** |
| ResNet-50 | 33.4 % | 0.629 | 0.278 | **0.451** |
| MobileNetV2 | 23.2 % | 0.589 | 0.281 | **0.457** |

The single pass was also run on the cuts of the thesis
([`benchmarks/repair_thesis_plans.py`](../benchmarks/repair_thesis_plans.py)). Full evaluation sets, same
filters removed and same calibration images:

| network | score | original | cut | repair of the thesis | repair of 0.4 |
|---|---|---|---|---|---|
| ResNet-20 | top-1 accuracy | 0.9184 | 0.3673 | 0.8789 | 0.8792 |
| YOLO-NAS-Pose-N | keypoint AP | 0.6008 | 0.2388 | 0.5664 | 0.5614 |
| RF-DETR-Large | box AP | 0.5652 | 0.3820 | 0.5265 | 0.5084 |

- On detectors the single pass comes close to the repair of the thesis and does not reach it. RF-DETR-Large
  is the wider gap, and the cause is not known.
- A first form of the single pass fitted every layer after the cut on the inputs it now receives, and brought
  YOLO-NAS-Pose-N to only 0.396. Two rules fixed it: only layers that lost inputs are fitted, on the
  original inputs and the present ones together ([METHOD.md](METHOD.md) §6.3).
- `suture.repair` was compared with the code of GRAIL on eight networks
  ([`benchmarks/compare_grail.py`](../benchmarks/compare_grail.py)); the README has the scores.

Tried, and left out:

- *Fitting every later layer on both sets of inputs*, also those that lost none. Better on ResNet-20, by 0.005
  at the cut above and by up to 0.013 at heavier ones, but YOLO-NAS-Pose-N falls to 0.506. A way to tell
  beforehand which layers gain from it would help both.

- Both `repair` and `compress` were run on the 24 listed networks with their published weights
  ([NETWORKS.md](NETWORKS.md)). `suture` ran on all of them; Torch-Pruning cannot cut two.
- The code that only the thesis uses left the package for [`thesis/engine/`](../thesis/engine).

Still to do: the first release on PyPI.

## Medium term

### 0.5: choose the cuts, whichever tool makes them

The benchmark of 0.3 removes the same fraction of every layer. Layers differ in how much they can lose, and
the thesis shows how to use that: measure each layer's sensitivity, then allocate the cuts.
`compress_to_target` does it, but only for the layers `compress` can cut, and it scores the network about
seven times per layer.

- Search over the groups of layers that Torch-Pruning finds, so that squeeze-and-excitation and residual
  paths are included. Torch-Pruning cuts, `suture` decides how much and which filters, and `repair` follows.
- A cheaper sensitivity. The error that the repair leaves is known in closed form for every width, without
  labels. To test: how well it predicts the measured loss, and how few scored networks are then enough.
- Budgets in parameters or in operations.
- *Done when* the searched plan is compared, at equal size and with the same repair, with the uniform cut and
  with the global ranking of Torch-Pruning, on the networks of the benchmark, with the time each one takes.

### 0.6: evidence people can compare

- Full ImageNet validation on common networks: uncut, cut, BatchNorm statistics re-estimated, repaired. The
  present benchmark uses ImageNetV2, which is public but smaller.
- A short fine-tune from the repaired and from the unrepaired network, which the thesis left open.
- Running time on a CPU and a GPU beside every accuracy, including where there is no gain.
- Closest published methods under one protocol, when their code allows it.

### 0.7: easy to adopt

- Tests on the oldest and newest supported Python and PyTorch.
- Attention from timm and from current Hugging Face models.
- The longest functions split.
- Short guides: repair a network cut by Torch-Pruning, compress a detector, export to ONNX.

## Long term

### 1.0: stable

- A public interface that will not change without notice, and documentation that covers all of it.
- Published benchmarks that anyone can repeat with one command.
- A short paper on the library and its benchmarks.

## Not planned

- **A second dependency tracer as broad as Torch-Pruning's.** It exists; `suture` should work with it.
- **Language models as a main target.** Several methods already repair them in closed form.
- **Quantisation or a training loop.** A repaired network is an ordinary `nn.Module`, so other tools apply.
- **More filter scores.** The repair matters more than the choice of score at moderate cuts.

## Rules for every change

1. Each fix has a test that fails without it.
2. Each number names the network, the data, the number of images and the baseline.
3. Scores of two networks are never compared.
4. The thesis evidence is never edited. A change that alters its results on purpose is noted here.
