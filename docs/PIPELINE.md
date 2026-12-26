# Compressing a registered network, step by step

This guide takes one pretrained network through the whole procedure: find the layers that can be
pruned, score their filters, measure what each cut costs, allocate a plan, cut and repair it, and
evaluate the result. The four networks of the thesis went through these steps, and their outputs are
in [`thesis/results_final/`](../thesis/results_final/README.md).

To compress a network from Python without registering it, start from the [README](../README.md)
instead: `suture.compress_to_target` runs the same procedure in one call. The method itself is described in [METHOD.md](METHOD.md).

Commands run from the repository root, in the environment of
[REPRODUCIBILITY.md](REPRODUCIBILITY.md). `<net>` is a registered network, `<in>` a directory of your
choice for the measured inputs.

## 1. Register the network

Networks live in `networks/`. An adapter builds a `ModelSpec` (`suture/adapters/registry.py`) out of
four functions and registers it; its module is added to `_LAZY` in the registry.

| function | what it does |
|---|---|
| `build` | returns the pretrained network in eval mode |
| `calibrate` | returns batches of unlabelled inputs, in a fixed order |
| `evaluate` | returns the task score, on the evaluation or the planning split |
| `prunable_set` | returns the prunable layers, usually through `conv_prunable_set` or `linear_prunable_set` |

`networks/cifar.py` is the shortest example. Keep the three image sets disjoint: calibration (no
labels), planning (sensitivity and choice of plan) and evaluation (the reported score).

Every score is measured by `run_cell_in_fresh_process`: one new Python process builds, cuts, repairs
and evaluates once, then exits.

## 2. Find the prunable layers

```bash
python scripts/admission.py --model <net> --probe-ratio 0.5 --out-dir <in>
```

A forward trace finds the consumers of every layer. Each candidate is then cut alone to half its
width, and a fixed random input is forwarded. It is admitted only if the forward runs and its
consumers' surviving inputs equal the dense network's. The result is `prunable_<net>.json`, which the
later steps look for beside the sensitivity table.

Layers that feed only a prediction are refused with a reason. So are, by default, depthwise layers and
layers whose output is added to another's. Two flags cut them in groups that lose the same channels:
`--depthwise` cuts a depthwise convolution with the layer before it, and `--streams` cuts all the layers
added into a skip path together ([METHOD.md](METHOD.md) §6.2). Give the same flags to this step and to
step 4; the later steps read the groups from the files. The thesis used neither.

## 3. Score the filters

```bash
python scripts/filter_scores.py --model <net> --metrics obc_greedy \
    --wiring <in>/prunable_<net>.json --ridge-form relative --out <in>/filter_scores.json
```

`obc_greedy` removes, at each step, the channel whose removal raises the repair's own objective least.
It runs once per layer, on the dense network. The panel can hold other scores (`l2`, `wvr`, `taylor`,
two Fisher variants, `snr`, `act_var`, random).

Every later command takes the score's name with `--metric` and the panel with `--scores`. A plan
allocated under one score and cut under another is a different network, so a mismatch is refused.
`--ridge-form` is required for the same reason; `relative` is the form used throughout.

## 4. Measure each layer alone

```bash
python scripts/sensitivity.py --model <net> --split planning --arm full --ridge-form relative \
    --metric obc_greedy --scores <in>/filter_scores.json --keep-points 7 --out-dir <in>
```

One layer is cut at a time, to 1/8, 2/8, ... 7/8 of its width, repaired and scored. These seven depths
are the only ones the allocator can choose. This step and the next read labels; the repair never does.

The calibration size depends on the layers. A convolution gives one sample per output position, a
layer behind a flatten one per image, so a small network can need the larger set.
`thesis/scripts/calibration_check.py` tests a size on held-out images.

## 5. Allocate a plan

```bash
python scripts/build_plan.py --model <net> --sensitivity <in>/sensitivity_<net>.csv \
    --wiring <in>/prunable_<net>.json --metric obc_greedy --scores <in>/filter_scores.json \
    --ridge-form relative --target-damage-pp 5.0 \
    --budget-grid 0.02 0.05 0.1 0.15 0.2 0.3 0.5 0.75 1 1.5 2 3 5 7.5 10 15 \
    --candidates-out <in>/candidates.json --out plan.json
```

`--target-damage-pp` is the loss you accept on the planning split, in percentage points. For each
budget of the grid the allocator picks the cuts that remove the most parameters while their summed
single-layer damage stays within the budget. Each plan is then cut, repaired and measured, and the
most compressed one that meets the target is kept. `--candidates <file>` reuses those measurements for
another target. `--budget` allocates at one budget directly, with no measurement.

The summed damage is a prediction. Layers interact, and the real loss can be larger, so measure the
plan. `--objective macs` maximises the multiply-accumulates removed instead of the parameters; its
costs come from `thesis/scripts/single_layer_macs.py`.

## 6. Cut, repair and evaluate

```bash
python scripts/ladder.py --model <net> --plan-json plan.json --ridge-form relative \
    --metric obc_greedy --scores <in>/filter_scores.json \
    --arms none mean_shift mean_var full full_var --out-dir <results directory>
```

| variant | what it does |
|---|---|
| `none` | cuts and repairs nothing: the reference for how much the repair recovers |
| `mean_shift` | corrects the bias for the removed channels' mean |
| `mean_var` | mean shift, then a rescaling of each output channel to the original variance |
| `full` | the least-squares re-solve, the method itself |
| `full_var` | the re-solve, then the same rescaling |

Use one output directory per plan. A repaired network can hold a few more parameters than the
unrepaired one at the same plan, because the solve gives a bias to consumers that had none.

## 7. Inspect a network

```bash
python -m thesis.cli models                  # the registered networks
python -m thesis.cli config --model <net>    # the settings its results were measured under
python -m thesis.cli status --model <net>    # which steps have results on disk
python -m thesis.cli cost   --model <net>    # parameters, buffers, operations
```

These commands write nothing.
