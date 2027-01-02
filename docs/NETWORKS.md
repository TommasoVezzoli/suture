# Tests on 24 networks with published weights

Every network listed in [`tests/networks`](../tests/networks/test_known_networks.py), from torchvision and timm,
was cut and repaired in two ways:

- **Torch-Pruning, then `suture.repair`.** Torch-Pruning removes the filters of smallest norm, 10 % and then
  20 % of every layer it can cut.
- **`suture.compress`.** It removes 20 % and then 40 % of the filters of every layer it can cut. It cuts fewer
  layers than Torch-Pruning, hence the larger fractions.

The fractions were fixed beforehand and are the same for every network. Scores are top-1 accuracy on 8,000
images of ImageNetV2. The repair uses 1,024 other images, without labels, and there is no fine-tuning. Each
score is one run. *Removed* is the share of parameters, *cut* the score with no repair, and *BatchNorm* the
score when only the BatchNorm statistics are re-estimated, on the same images; a dash means that the network
has none.

## What comes out

- `compress` runs on all 24 networks. `repair` runs on all 22 that Torch-Pruning can cut.
- In each of the 92 repairs, the score is above that of the cut network, and above BatchNorm re-estimation in
  each of the 72 where it applies.
- The result depends on the network. After the 10 % cut by Torch-Pruning, AlexNet stays 0.012 below its original
  score and GhostNet 0.235.
- Deep cuts are not recovered. GhostNet, RepVGG-A0 and the RegNetY-004 of timm lose more than 0.4 after the 20 %
  cut by Torch-Pruning.
- Repairs take 3 to 31 seconds on a GPU, and `compress` takes 4 to 53.

The two failures are in Torch-Pruning 1.6.1, before any repair. It stops with an error on ShuffleNetV2, and the
MixNet-S it returns does not run, because timm fixes the sizes of its channel groups when the network is built.

## Cut by Torch-Pruning, repaired by `suture.repair`

The first four columns after the original score are for 10 % of the filters, the last four for 20 %.

| network | original | removed | cut | BatchNorm | repaired | removed | cut | BatchNorm | repaired |
|---|---|---|---|---|---|---|---|---|---|
| resnet18 | 0.570 | 18.9 % | 0.175 | 0.433 | **0.526** | 35.5 % | 0.030 | 0.242 | **0.461** |
| resnet50 | 0.629 | 18.5 % | 0.374 | 0.558 | **0.603** | 34.9 % | 0.018 | 0.391 | **0.559** |
| mobilenet_v2 | 0.589 | 15.6 % | 0.005 | 0.301 | **0.502** | 29.8 % | 0.001 | 0.042 | **0.355** |
| mobilenet_v3_small | 0.544 | 15.3 % | 0.006 | 0.189 | **0.447** | 29.3 % | 0.001 | 0.026 | **0.303** |
| efficientnet_b0 | 0.655 | 16.7 % | 0.002 | 0.285 | **0.548** | 31.6 % | 0.001 | 0.069 | **0.389** |
| shufflenet_v2_x1_0 | 0.557 | fails |  |  |  | fails |  |  |  |
| squeezenet1_1 | 0.449 | 16.0 % | 0.017 | - | **0.385** | 29.9 % | 0.002 | - | **0.245** |
| mnasnet1_0 | 0.601 | 16.2 % | 0.218 | 0.477 | **0.554** | 30.8 % | 0.004 | 0.241 | **0.467** |
| regnet_y_400mf | 0.608 | 20.2 % | 0.002 | 0.281 | **0.498** | 38.1 % | 0.002 | 0.034 | **0.326** |
| googlenet | 0.574 | 18.0 % | 0.257 | 0.447 | **0.532** | 33.8 % | 0.017 | 0.247 | **0.464** |
| convnext_tiny | 0.708 | 18.8 % | 0.297 | - | **0.664** | 35.4 % | 0.007 | - | **0.593** |
| alexnet | 0.433 | 18.5 % | 0.276 | - | **0.421** | 35.1 % | 0.079 | - | **0.374** |
| vgg11_bn | 0.570 | 18.9 % | 0.417 | 0.464 | **0.549** | 35.6 % | 0.075 | 0.298 | **0.515** |
| resnet18 (timm) | 0.587 | 18.9 % | 0.002 | 0.339 | **0.504** | 35.5 % | 0.002 | 0.129 | **0.395** |
| mobilenetv3_small_100 (timm) | 0.539 | 15.3 % | 0.001 | 0.138 | **0.420** | 29.3 % | 0.001 | 0.023 | **0.281** |
| mobilenetv4_conv_small (timm) | 0.603 | 15.9 % | 0.002 | 0.235 | **0.498** | 30.3 % | 0.001 | 0.039 | **0.328** |
| efficientnet_b0 (timm) | 0.654 | 16.7 % | 0.002 | 0.285 | **0.548** | 31.6 % | 0.001 | 0.069 | **0.389** |
| efficientnet_lite0 (timm) | 0.625 | 16.3 % | 0.093 | 0.400 | **0.556** | 31.0 % | 0.001 | 0.118 | **0.419** |
| ghostnet_100 (timm) | 0.604 | 22.2 % | 0.003 | 0.053 | **0.369** | 41.4 % | 0.001 | 0.003 | **0.082** |
| mixnet_s (timm) | 0.629 | fails |  |  |  | fails |  |  |  |
| regnety_004 (timm) | 0.632 | 20.2 % | 0.001 | 0.162 | **0.450** | 38.1 % | 0.002 | 0.013 | **0.153** |
| convnext_atto (timm) | 0.636 | 17.9 % | 0.029 | - | **0.552** | 34.1 % | 0.002 | - | **0.387** |
| repvgg_a0 (timm) | 0.589 | 18.2 % | 0.001 | 0.188 | **0.419** | 34.1 % | 0.002 | 0.018 | **0.153** |
| vit_tiny_patch16_224 (timm) | 0.629 | 6.2 % | 0.517 | - | **0.600** | 12.4 % | 0.315 | - | **0.545** |

In ViT-Tiny only the feed-forward layers are cut.

## Cut and repaired by `suture.compress`

The first four columns after the original score are for 20 % of the filters, the last four for 40 %.

| network | original | removed | cut | BatchNorm | repaired | removed | cut | BatchNorm | repaired |
|---|---|---|---|---|---|---|---|---|---|
| resnet18 | 0.570 | 18.7 % | 0.182 | 0.451 | **0.527** | 37.4 % | 0.007 | 0.240 | **0.447** |
| resnet50 | 0.629 | 23.2 % | 0.009 | 0.465 | **0.569** | 42.9 % | 0.002 | 0.092 | **0.439** |
| mobilenet_v2 | 0.589 | 23.2 % | 0.001 | 0.215 | **0.527** | 44.9 % | 0.001 | 0.011 | **0.369** |
| mobilenet_v3_small | 0.544 | 8.6 % | 0.292 | 0.382 | **0.503** | 17.4 % | 0.018 | 0.121 | **0.342** |
| efficientnet_b0 | 0.655 | 11.3 % | 0.597 | 0.585 | **0.627** | 22.2 % | 0.338 | 0.489 | **0.564** |
| shufflenet_v2_x1_0 | 0.557 | 19.2 % | 0.160 | 0.366 | **0.499** | 38.5 % | 0.006 | 0.075 | **0.346** |
| squeezenet1_1 | 0.449 | 28.6 % | 0.005 | - | **0.339** | 53.4 % | 0.001 | - | **0.147** |
| mnasnet1_0 | 0.601 | 22.8 % | 0.003 | 0.390 | **0.544** | 44.2 % | 0.001 | 0.061 | **0.396** |
| regnet_y_400mf | 0.608 | 3.0 % | 0.600 | 0.592 | **0.605** | 6.1 % | 0.483 | 0.567 | **0.603** |
| googlenet | 0.574 | 33.0 % | 0.012 | 0.253 | **0.456** | 59.9 % | 0.001 | 0.025 | **0.245** |
| convnext_tiny¹ | 0.708 | 18.1 % | 0.651 | - | **0.672** | 36.2 % | 0.492 | - | **0.594** |
| alexnet | 0.433 | 13.7 % | 0.145 | - | **0.387** | 27.2 % | 0.018 | - | **0.305** |
| vgg11_bn | 0.570 | 17.9 % | 0.124 | 0.303 | **0.515** | 35.2 % | 0.003 | 0.037 | **0.407** |
| resnet18 (timm) | 0.587 | 18.7 % | 0.369 | 0.492 | **0.537** | 37.4 % | 0.021 | 0.273 | **0.438** |
| mobilenetv3_small_100 (timm) | 0.539 | 20.4 % | 0.011 | 0.387 | **0.500** | 39.1 % | 0.003 | 0.146 | **0.405** |
| mobilenetv4_conv_small (timm) | 0.603 | 25.3 % | 0.001 | 0.346 | **0.516** | 48.0 % | 0.001 | 0.025 | **0.326** |
| efficientnet_b0 (timm) | 0.654 | 11.3 % | 0.597 | 0.585 | **0.627** | 22.2 % | 0.337 | 0.489 | **0.564** |
| efficientnet_lite0 (timm) | 0.625 | 22.6 % | 0.006 | 0.462 | **0.574** | 43.9 % | 0.001 | 0.108 | **0.435** |
| ghostnet_100 (timm) | 0.604 | 19.8 % | 0.543 | 0.542 | **0.582** | 37.8 % | 0.409 | 0.415 | **0.536** |
| mixnet_s (timm) | 0.629 | 12.6 % | 0.599 | 0.597 | **0.618** | 25.3 % | 0.542 | 0.556 | **0.594** |
| regnety_004 (timm) | 0.632 | 3.0 % | 0.622 | 0.612 | **0.629** | 6.1 % | 0.598 | 0.595 | **0.622** |
| convnext_atto (timm) | 0.636 | 16.2 % | 0.382 | - | **0.552** | 32.5 % | 0.070 | - | **0.433** |
| repvgg_a0 (timm)² | 0.589 | 33.4 % | 0.003 | 0.155 | **0.461** | 60.2 % | 0.001 | 0.004 | **0.207** |
| vit_tiny_patch16_224 (timm)¹ | 0.629 | 12.4 % | 0.434 | - | **0.579** | 24.8 % | 0.114 | - | **0.472** |

¹ With `linear=True`, because no layer can be cut by default. ² With `linear=True` and `streams=True`, for the same
reason.

Some networks lose few parameters because most of their layers are refused: the two RegNetY lose only 6 % at the
deeper cut. The best way to cut also depends on the network. With about 35 % of the parameters removed, VGG-11
keeps 0.515 when cut by Torch-Pruning and 0.407 when cut by `compress`, which leaves its large linear layers alone
by default. With about 34 % removed, RepVGG-A0 keeps 0.153 and 0.461.

## Reading the tables

- Compare within a row only.
- All images are resized to 256 pixels and cropped to 224, so the original scores of some timm networks are a
  little different from those with their own preprocessing.
- EfficientNet-B0 has the same weights in both libraries, so its two rows count as one network.
- One run each. In the [other benchmark](../README.md#networks-pruned-by-torch-pruning), the scores of `suture` on
  one network differ by less than 0.01 between draws of the images.

The script is [`repair_known_networks.py`](../benchmarks/repair_known_networks.py) and the scores are in
[`repair_known_networks.json`](../benchmarks/results/repair_known_networks.json).
