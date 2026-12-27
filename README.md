# suture

**Remove filters from a trained network, then repair the layers that follow. The repair needs no
training, no labels and no gradients.**

Removing 30 % of YOLO-NAS-Pose-N's parameters drops its keypoint AP on COCO from 0.60 to 0.24. The
repair brings it back to 0.57.

Structured pruning deletes whole filters, which gives a smaller network that runs on standard
hardware. It also breaks the network: the layers that read the deleted filters were trained with them
present. `suture` re-solves the layers by least squares, so that each one reproduces its original
output on a small set of unlabelled images.

![Two filters are removed from one layer; the weights of the layer that reads them are re-fitted so that its output stays close to the original](https://raw.githubusercontent.com/TommasoVezzoli/suture/main/docs/images/repair.png)

This is also the code and the evidence of my master's thesis, which measures how far the repair works
on object detectors. See [The thesis](#the-thesis).

## Results

One compressed network per architecture, scored on the full evaluation split. "Pruned" and "repaired"
are the same cut, without and with the repair.

| network | score | original | pruned | repaired | parameters removed | operations removed |
|---|---|---|---|---|---|---|
| SimpleCNN, CIFAR-10 | top-1 accuracy | 0.8588 | 0.6221 | **0.8230** | 45.1 % | 40.6 % |
| ResNet-20, CIFAR-10 | top-1 accuracy | 0.9184 | 0.3673 | **0.8789** | 28.1 % | 28.5 % |
| YOLO-NAS-Pose-N, COCO | keypoint AP | 0.6008 | 0.2388 | **0.5664** | 30.3 % | 13.3 % |
| RF-DETR-Large, COCO | box AP | 0.5652 | 0.3820 | **0.5265** | 16.0 % | 11.6 % |

These are the results of the thesis, with its own form of the repair. The package uses another one
([docs/METHOD.md](https://github.com/TommasoVezzoli/suture/blob/main/docs/METHOD.md) §6.3), which needs only the two networks and not their wiring. It is much better
on the ImageNet networks we tried, and a little worse on the detectors: on the same cuts it gives 0.8792 on
ResNet-20, 0.5614 on YOLO-NAS-Pose-N and 0.5084 on RF-DETR-Large. How much to cut from each layer was planned on separate labelled images. Each row is the most compressed
plan whose repaired score is within 0.05 of the original, picked once the scores were known. The networks
differ in task and metric, so compare within a row only. Every plan, repair variant and
running time is in [`thesis/results_final/RESULTS.md`](https://github.com/TommasoVezzoli/suture/blob/main/thesis/results_final/RESULTS.md).

## Install

```bash
git clone https://github.com/TommasoVezzoli/suture.git && cd suture
pip install -e .
pip install torchvision          # only for the example below
```

The package needs only `torch` and `numpy`. The four networks above need more:
[docs/REPRODUCIBILITY.md](https://github.com/TommasoVezzoli/suture/blob/main/docs/REPRODUCIBILITY.md).

## Compress your own network

```python
import torch, torchvision
import suture

model = torchvision.models.resnet18(weights="DEFAULT").eval()
images = [torch.randn(8, 3, 224, 224) for _ in range(2)]    # replace the noise with your images

result = suture.compress(model, images, ratio=0.3)

result.model            # the compressed network, an ordinary nn.Module
result.params_removed   # fraction of the parameters removed
result.refused          # {layer: reason} for every layer that cannot be cut on its own
result.repairs          # what each layer still misses, from 0 (exact) to about 1, on images held out of the fit
torch.save(result.model, "compressed.pt")
```

`images` is a list of input batches, preprocessed as for inference, without labels. A batch is a tensor, or
a dictionary of keyword arguments for networks that take several inputs. The noise above only
shows that the code runs. The repair fits the images it is given, so use real ones, and more of them.

`compress` traces the network, finds the layers that can be cut, ranks their filters, cuts them and
repairs what follows. Your model is not modified.

- **How much to cut.** `ratio=0.3` takes 30 % of the filters of every prunable layer.
  `ratio={"layer1.0.conv1": 0.5}` cuts only the layers you name, and `skip=[...]` protects some.
  A uniform ratio is a starting point; the next section finds one per layer.
- **Which filters go.** The default, `selection="obc_greedy"`, removes the filters the repair can best
  make up for. Compressing ResNet-18 with 16 images took 25 seconds on a laptop CPU, against 8 with
  `selection="l2"`, which reads only the weights.
- **How many images.** 256 already give most of the gain on the networks of the next section, and 1,024 do
  better. With few images the repair changes the weights less. All the batches are in memory at once;
  `low_memory=True` holds one, takes longer, and gives the same network.
- **Skip connections.** `streams=True` also cuts the skip paths of residual networks. All the layers
  added into a path lose the same channels, and every layer that reads the path is repaired. It is off
  by default: at equal size, cutting only the paths cost ResNet-20 more accuracy than cutting inside its
  blocks. Use it to go further than the blocks allow, or let `compress_to_target` weigh the two.
- **Linear layers and transformers.** `linear=True` also cuts linear layers. To cut self-attention, call
  `suture.algo.attention.convert_attention(model, images[0])` first: it rewrites each attention in place,
  checks that the output is unchanged, and lets `compress` cut its value channels evenly in every head.
- **Saving.** The layers have new shapes, so save the whole module or export it. The original class
  cannot load the compressed `state_dict`. Read it back with `torch.load(path, weights_only=False)`.

`suture.find_prunable(model, images[0])` lists the prunable layers without cutting anything. An input shape
works too.
[`examples/compress_resnet20.py`](https://github.com/TommasoVezzoli/suture/blob/main/examples/compress_resnet20.py) is a complete example with scores.

### Repair a network that another tool pruned

Cut the network with the tool you like, then give `repair` both versions:

```python
import copy
import torch_pruning as tp

pruned = copy.deepcopy(model)
tp.pruner.BasePruner(pruned, images[0], importance=tp.importance.MagnitudeImportance(),
                     pruning_ratio=0.15, ignored_layers=[pruned.fc]).step()

result = suture.repair(model, pruned, images)
result.model            # the repaired network
result.repairs          # what each layer still misses, on images held out of the fit
```

It works for any tool that removes filters and keeps the names of the layers. `suture` does not need to
understand how the network is wired, so this also covers networks that `compress` refuses, such as those with
squeeze-and-excitation. Repair before fine-tuning: the kept filters are recognised by their weights.

Top-1 accuracy on 8,000 images of ImageNetV2, after Torch-Pruning removed the filters of smallest norm from
every layer. There is no fine-tuning. The last three columns use the same 1,024 other images, without labels:

| network | parameters removed | original | cut | BatchNorm re-estimated | GRAIL | `suture` |
|---|---|---|---|---|---|---|
| ResNet-18 | 27.4 % | 0.570 | 0.073 | 0.348 | 0.473 | **0.497** |
| ResNet-50 | 26.9 % | 0.629 | 0.163 | 0.492 | 0.578 | **0.586** |
| MobileNetV2 | 15.6 % | 0.589 | 0.005 | 0.300 | 0.446 | **0.504** |
| MobileNetV3-Small | 15.3 % | 0.544 | 0.006 | 0.188 | 0.300 | **0.447** |
| EfficientNet-B0 | 16.7 % | 0.654 | 0.002 | 0.287 | 0.400 | **0.547** |
| RegNetY-400MF | 20.2 % | 0.608 | 0.002 | 0.280 | 0.403 | **0.497** |
| MobileNetV4-Small | 15.9 % | 0.603 | 0.002 | 0.236 | 0.319 | **0.498** |
| DeiT-Small, feed-forward layers only | 19.3 % | 0.679 | 0.521 | no BatchNorm | 0.629 | 0.629 |

[GRAIL](https://arxiv.org/abs/2602.23795) is the closest published method: it also repairs a network in closed form. We ran its own code
alone and with two forms of BatchNorm re-estimation, and show the best of the three. Its solver leaves
grouped layers as they are, which explains part of the gap on the networks that have them, all but the
ResNets and DeiT. On DeiT the two are level. GRAIL is also faster: at most 4 seconds on a GPU for these
repairs, against 4 to 18 for `suture`.

The last three columns are means over three draws of the images, and the scores of `suture` on one network
differ by less than 0.01 between draws. Compare within a row only. The scripts are
[`repair_imagenetv2.py`](https://github.com/TommasoVezzoli/suture/blob/main/benchmarks/repair_imagenetv2.py) and [`compare_grail.py`](https://github.com/TommasoVezzoli/suture/blob/main/benchmarks/compare_grail.py), and
[the results](https://github.com/TommasoVezzoli/suture/tree/main/benchmarks/results) also have the scores with 256 images.
In a transformer, cuts of the attention or of the embedding are repaired only in part.

### Let it choose the cuts

Layers differ in how much they can lose. Given a score, `compress_to_target` finds how much to cut from
each one:

```python
def accuracy(network):          # higher is better; held-out labelled data
    ...

result = suture.compress_to_target(model, images, accuracy, max_loss=0.02)

result.score_after              # within 0.02 of result.score_before, on the same data
result.sensitivity              # what each layer's cut costs alone
result.trials                   # every plan measured, with its predicted and real loss
```

1. **Sensitivity.** Each layer is cut alone to seven widths, repaired and scored.
2. **Allocation.** For a range of loss budgets, dynamic programming picks the cuts that remove the most
   parameters.
3. **Measurement.** Each plan is cut, repaired and scored as a whole, since losses in different layers do
   not simply add up. The most compressed plan within the target is returned.

It scores the network about seven times per layer, so use a fast score. The plan is chosen on that data:
report the final score on other data. If no plan meets the target, the network comes back uncut.
[`examples/compress_resnet20_to_target.py`](https://github.com/TommasoVezzoli/suture/blob/main/examples/compress_resnet20_to_target.py) runs it on ResNet-20
with a target of 0.05: 26.7 % of the parameters removed, test accuracy 0.8827. The plan of the thesis, in
the first table, was found with its own repair.

### The measured pipeline of the thesis

The scripts in [`scripts/`](https://github.com/TommasoVezzoli/suture/tree/main/scripts) run the same procedure one step at a time for a registered network.
They write every measurement to disk, can resume, evaluate each network in a fresh process, and can also
minimise operations instead of parameters. All the results above come from them.
[docs/PIPELINE.md](https://github.com/TommasoVezzoli/suture/blob/main/docs/PIPELINE.md) goes through the steps, including how to register a network.

## What can and cannot be cut

| supported | refused, with a reason |
|---|---|
| convolutions and linear layers, with the BatchNorm, per-channel norm or PReLU after them | grouped convolutions other than depthwise, and layers feeding them |
| depthwise convolutions, cut with the layer before them | layers whose channels multiply another's, as around squeeze-and-excitation |
| residual sums, with `streams=True` | layers read through a normalisation across channels |
| any stride, dilation and padding, including `"same"`, `reflect` and `circular` | layers whose channels the network returns, and layers that feed only a prediction |
| readers fed through concatenation, pooling, upsampling or a flatten | custom layers that compute something other than a convolution or a linear map |
| weight normalisation, spectral normalisation and weight standardisation | |
| the value channels of self-attention, after `suture.algo.attention.convert_attention` | |

A layer that computes its weight at every call, as under weight normalisation, comes back as an ordinary
layer holding that weight.

Each layer is tested by cutting it on a copy and running the network. It is refused if anything other than
the layers to be repaired notices the missing filters.
[`tests/networks`](https://github.com/TommasoVezzoli/suture/blob/main/tests/networks/test_known_networks.py) lists 24 networks of torchvision and timm, with
how many layers of each can be cut.

## Repository

| path | what it holds |
|---|---|
| [`suture/`](https://github.com/TommasoVezzoli/suture/tree/main/suture) | the package: `api.py`, then the algorithms, the repair engine and the counters |
| [`scripts/`](https://github.com/TommasoVezzoli/suture/tree/main/scripts) | the five steps of the measured pipeline |
| [`networks/`](https://github.com/TommasoVezzoli/suture/tree/main/networks) | the four networks of the thesis |
| [`docs/`](https://github.com/TommasoVezzoli/suture/tree/main/docs) | [the method](https://github.com/TommasoVezzoli/suture/blob/main/docs/METHOD.md), [the pipeline](https://github.com/TommasoVezzoli/suture/blob/main/docs/PIPELINE.md), [the measurement protocol](https://github.com/TommasoVezzoli/suture/blob/main/docs/PROTOCOL.md), [reproducibility](https://github.com/TommasoVezzoli/suture/blob/main/docs/REPRODUCIBILITY.md), [the roadmap](https://github.com/TommasoVezzoli/suture/blob/main/docs/ROADMAP.md) |
| [`benchmarks/`](https://github.com/TommasoVezzoli/suture/tree/main/benchmarks) | the repair of networks cut by Torch-Pruning, the comparison with GRAIL, and the cuts of the thesis, with results |
| [`thesis/`](https://github.com/TommasoVezzoli/suture/tree/main/thesis) | the thesis, every measured result, and the scripts behind each table and figure |
| [`tests/`](https://github.com/TommasoVezzoli/suture/tree/main/tests) | `pytest tests/unit` needs only the package, `tests/networks` also torchvision and timm; `tests/integration` and `tests/thesis` need the thesis environment, and skip what needs absent weights or data |
| [`examples/`](https://github.com/TommasoVezzoli/suture/tree/main/examples) | two complete compressions of ResNet-20 |

## The thesis

*An Analysis of Training-Free Compensation Methods for Structured Pruning of Object Detectors*,
MSc in Artificial Intelligence, Bocconi University, 2026. Supervisors: Chiara Plizzari and Luca Biggio.

The abstract, the sources and the evidence are in [`thesis/`](https://github.com/TommasoVezzoli/suture/blob/main/thesis/README.md). Closed-form repair is
not new, and the thesis credits each equation to its source; [docs/METHOD.md](https://github.com/TommasoVezzoli/suture/blob/main/docs/METHOD.md) lists
them. The thesis contributes an end-to-end pipeline for detectors, and an analysis of where the repair
works and where it stops working.

To cite it, use [CITATION.cff](https://github.com/TommasoVezzoli/suture/blob/main/CITATION.cff).

## Licence

[MIT](https://github.com/TommasoVezzoli/suture/blob/main/LICENSE) for the code in this repository. The pretrained detectors, COCO and CIFAR-10 have their
own licences.
