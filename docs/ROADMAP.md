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
| 5 | Every repaired layer runs the whole network over all the images | open |
| 6 | A half-precision network failed in the last check | fixed |
| 7 | Some refusals gave the wrong reason | fixed |
| 8 | The error left in each repaired layer was computed and not returned | fixed |
| 9 | No release on PyPI, and one Python version tested | open |
| 10 | A norm with a built-in activation, as in most convolutional networks of timm, lost the activation when cut, so its layer was refused | fixed |
| 11 | A layer scaled by squeeze-and-excitation is refused, which leaves out most of an EfficientNet | open |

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

### 0.3: repair any pruned network (in progress)

- `suture.repair(original, pruned, images)` re-fits every layer after the first cut so that it reproduces the
  original network's outputs. It needs to know which filters each layer kept, not how the network is wired,
  so squeeze-and-excitation and re-parameterised networks are within reach.
- The kept filters are read from the weights, because pruning tools copy the filters they keep. No tool needs
  a helper of its own, and `kept={layer: [indices]}` serves the networks where this fails.
- The fit is written in [`dense_target.py`](../suture/engine/dense_target.py). The public function, its tests
  and its documentation are still to come.
- *Done when* a network pruned by Torch-Pruning is repaired in three lines, on convolutional networks and
  vision transformers.

### 0.4: fast

- Sample the positions of large feature maps, capture several layers in one pass, and stop each pass at the
  last layer it needs.
- *Done when* ResNet-50 is repaired with 256 images in under a minute on one GPU, at an accuracy that does
  not differ from the exact repair beyond the noise between calibration draws.

## Medium term

### 0.5: evidence people can compare

- Full ImageNet validation on common networks: uncut, cut, BatchNorm statistics re-estimated, repaired.
- A uniform cut against the searched one, to show when `compress_to_target` is worth its cost.
- A short fine-tune from the repaired and from the unrepaired network, which the thesis left open.
- Running time on a CPU and a GPU beside every accuracy, including where there is no gain.
- Closest published methods under one protocol, when their code allows it.

### 0.6: easy to adopt

- Release on PyPI, and tests on the oldest and newest supported Python and PyTorch.
- Attention from timm and from current Hugging Face models.
- Thesis-only modules out of the package; the longest functions split.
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
