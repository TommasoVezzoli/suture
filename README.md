# suture

**Repair a pruned PyTorch network in seconds, without training. The repair needs no labels and no
gradients, only a few hundred images.**

Structured pruning deletes whole filters, which gives a smaller network that runs on standard hardware. It
also breaks the network: the layers that read the deleted filters were trained with them present.

Remove 27 % of ResNet-50's parameters with [Torch-Pruning](https://github.com/VainF/Torch-Pruning), and its
top-1 accuracy on ImageNetV2 falls from 0.629 to 0.163. `suture` brings it back to **0.586**, with 1,024
unlabelled images and 18 seconds on a GPU.

It solves the damaged layers again by least squares, so that each one gives its original output as closely as
the remaining filters allow.

![Two filters are removed from one layer; the weights of the layer that reads them are re-fitted so that its output stays close to the original](https://raw.githubusercontent.com/TommasoVezzoli/suture/main/docs/images/repair.png)

- **`suture.repair`** repairs a network that any tool has pruned.
- **`suture.compress`** prunes and repairs in one call.
- **`suture.compress_to_target`** finds how much to cut from each layer, for the largest loss you accept.

## Install

```bash
git clone https://github.com/TommasoVezzoli/suture.git && cd suture
pip install -e .
```

The package needs only `torch` and `numpy`. The examples below also use `torchvision`, and the first one
`torch-pruning`.

## Repair a network that another tool pruned

Cut the network with the tool you like, then give `repair` both versions:

```python
import copy
import torch, torchvision
import torch_pruning as tp
import suture

model = torchvision.models.resnet18(weights="DEFAULT").eval()
images = [torch.randn(8, 3, 224, 224) for _ in range(2)]    # replace the noise with your images

pruned = copy.deepcopy(model)
tp.pruner.BasePruner(pruned, images[0], importance=tp.importance.MagnitudeImportance(),
                     pruning_ratio=0.15, ignored_layers=[pruned.fc]).step()

result = suture.repair(model, pruned, images)
result.model            # the repaired network, an ordinary nn.Module
result.repairs          # what each layer still misses, from 0 (exact) to about 1, on images held out of the fit
```

It works for any tool that removes filters and keeps the names of the layers. `suture` does not need to
understand how the network is wired, so skip connections and squeeze-and-excitation are covered. Repair
before fine-tuning: the kept filters are recognised by their weights.

`images` is a list of input batches, preprocessed as for inference, without labels. A batch is a tensor, or
a dictionary of keyword arguments for networks that take several inputs. The noise above only
shows that the code runs. The repair fits the images it is given, so use real ones, and more of them.

## Prune and repair in one call

```python
result = suture.compress(model, images, ratio=0.3)

result.model            # the compressed network
result.params_removed   # fraction of the parameters removed
result.refused          # {layer: reason} for every layer that cannot be cut on its own
torch.save(result.model, "compressed.pt")
```

`compress` traces the network, finds the layers that can be cut, ranks their filters, cuts them and
repairs what follows. Your model is not modified.

- **How much to cut.** `ratio=0.3` takes 30 % of the filters of every prunable layer.
  `ratio={"layer1.0.conv1": 0.5}` cuts only the layers you name, and `skip=[...]` protects some.
  A uniform ratio is a starting point; the next section finds one per layer.
- **Which filters go.** The default, `selection="obc_greedy"`, removes the filters the repair can best
  make up for. Compressing ResNet-18 with 16 images took 25 seconds on a laptop CPU, against 8 with
  `selection="l2"`, which reads only the weights.
- **How many images.** 256 already give most of the gain on the networks of the results below, and 1,024 do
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

## Let it choose the cuts

Layers can differ in how much they can lose. Given a score, `compress_to_target` finds how much to cut from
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

This step does use labels, through your score, and it scores the network about seven times per layer, so use a
fast one. The plan is chosen on that data: report the final score on other data. If no plan meets the target,
the network comes back uncut.

[`examples/compress_resnet20_to_target.py`](https://github.com/TommasoVezzoli/suture/blob/main/examples/compress_resnet20_to_target.py) runs it on ResNet-20
with a target of 0.05: 26.7 % of the parameters removed, test accuracy 0.8827 against 0.9184. On this small
network a uniform `ratio` did about as well at the same size, so try that first.

## Results

### Networks pruned by Torch-Pruning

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

### 24 networks of torchvision and timm

Every network was cut by the same fractions, fixed beforehand, and repaired with 1,024 images. The table gives the
top-1 accuracy lost on ImageNetV2, as the median over the networks:

| cut | networks | parameters removed | lost, cut only | lost, repaired |
|---|---|---|---|---|
| Torch-Pruning, 10 % of the filters | 22 | 18 % | 0.538 | **0.083** |
| Torch-Pruning, 20 % | 22 | 34 % | 0.592 | **0.219** |
| `compress`, 20 % | 24 | 19 % | 0.338 | **0.050** |
| `compress`, 40 % | 24 | 37 % | 0.544 | **0.160** |

`compress` runs on all 24, and `repair` on the 22 that Torch-Pruning can cut. The repair helped every time, but by
how much depends on the network: after the first cut, AlexNet stays 0.012 below its original score and GhostNet
0.235. [docs/NETWORKS.md](https://github.com/TommasoVezzoli/suture/blob/main/docs/NETWORKS.md) has every score and the two failures.

### Object detectors

Keypoint AP and box AP on the 5,000 images of COCO `val2017`, one run each:

| network | parameters removed | original | cut | `suture` |
|---|---|---|---|---|
| YOLO-NAS-Pose-N | 30.3 % | 0.601 | 0.239 | **0.561** |
| RF-DETR-Large | 16.0 % | 0.565 | 0.382 | **0.508** |

The cuts are those of [the thesis](#the-thesis), planned layer by layer on separate labelled images. Its own repair, which needs
to know how the network is wired, gives 0.566 and 0.527 on them. The gap on RF-DETR-Large is not explained yet. The script is
[`repair_thesis_plans.py`](https://github.com/TommasoVezzoli/suture/blob/main/benchmarks/repair_thesis_plans.py).

## Limits

- **The repair recovers what the remaining filters can predict**, not everything. The deeper the cut, the less
  comes back. Three of the 22 networks cut by Torch-Pruning still lose more than 0.4 of accuracy when 20 % of every
  layer goes.
- **It has not been compared with fine-tuning**, nor tested as a step before it.
- **Transformers are repaired well only when their feed-forward layers are cut.** Cuts of the attention or of
  the embedding are repaired in part.
- **A smaller network is not always much faster.** Measure the running time on your own hardware.

## What `compress` can and cannot cut

These limits are those of `compress`. `repair` takes networks that `compress` refuses, once another tool has cut
them.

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

## How it works

Each layer that lost inputs is fitted to the output of the same layer in the original network, by ridge least
squares. The strength of the ridge is chosen on images held out of the fit. Every output then gets its
original mean and spread back. The layers are taken in the order they run, so each one can make up for part of
the error before it.

Closed-form repair is not new. [docs/METHOD.md](https://github.com/TommasoVezzoli/suture/blob/main/docs/METHOD.md) gives the equations, credits
each one to its source, and describes this form of the repair in §6.3.

## Repository

| path | what it holds |
|---|---|
| [`suture/`](https://github.com/TommasoVezzoli/suture/tree/main/suture) | the package: `api.py`, then the algorithms and the repair engine |
| [`examples/`](https://github.com/TommasoVezzoli/suture/tree/main/examples) | two complete compressions of ResNet-20 |
| [`benchmarks/`](https://github.com/TommasoVezzoli/suture/tree/main/benchmarks) | the scripts and results behind the tables above |
| [`docs/`](https://github.com/TommasoVezzoli/suture/tree/main/docs) | [the method](https://github.com/TommasoVezzoli/suture/blob/main/docs/METHOD.md), [the roadmap](https://github.com/TommasoVezzoli/suture/blob/main/docs/ROADMAP.md), and the guides to the pipeline of the thesis |
| [`tests/`](https://github.com/TommasoVezzoli/suture/tree/main/tests) | `pytest tests/unit` needs no other package, `tests/networks` also torchvision and timm |
| [`thesis/`](https://github.com/TommasoVezzoli/suture/tree/main/thesis), [`scripts/`](https://github.com/TommasoVezzoli/suture/tree/main/scripts), [`networks/`](https://github.com/TommasoVezzoli/suture/tree/main/networks) | the thesis, its pipeline and its four networks |

## The thesis

`suture` grew out of my master's thesis, *An Analysis of Training-Free Compensation Methods for Structured
Pruning of Object Detectors*, MSc in Artificial Intelligence, Bocconi University, 2026. Supervisors: Chiara
Plizzari and Luca Biggio.

The thesis contributes an end-to-end pipeline for detectors, and an analysis of where the repair works and
where it stops working. It uses an earlier form of the repair. On four networks, its most compressed plans
within 0.05 of the original score remove 16 % to 45 % of the parameters, and the repair recovers 79 % to 93 % of the score lost.

The text, every measured result and the scripts behind each table are in
[`thesis/`](https://github.com/TommasoVezzoli/suture/blob/main/thesis/README.md). [docs/PIPELINE.md](https://github.com/TommasoVezzoli/suture/blob/main/docs/PIPELINE.md)
goes through the pipeline, and [docs/REPRODUCIBILITY.md](https://github.com/TommasoVezzoli/suture/blob/main/docs/REPRODUCIBILITY.md) says how
to repeat it. To cite the work, use [CITATION.cff](https://github.com/TommasoVezzoli/suture/blob/main/CITATION.cff).

## Licence

[MIT](https://github.com/TommasoVezzoli/suture/blob/main/LICENSE) for the code in this repository. The pretrained detectors, COCO and CIFAR-10 have their
own licences.
