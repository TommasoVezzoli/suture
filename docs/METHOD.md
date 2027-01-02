# The method, as the code implements it

This is the contract between the mathematics and the package: if `suture/` disagrees with this
file, the code is wrong. The derivations and proofs are in the [thesis](../thesis/README.md),
Chapter 4 and Appendix A; this file states what the code must do and where it does it.

## 1. What the method is

Structured pruning removes whole filters from a layer, the **producer**. Every layer that reads its
output, a **consumer**, loses the matching input channels. The consumers' weights were trained with
those inputs present, so their outputs are now systematically wrong. **Compensation** re-solves each
consumer's surviving weights in closed form, so that it reproduces its original output as closely as
possible on a small set of unlabelled calibration inputs.

There are no labels and no gradients. Each repair step costs one forward pass over the calibration
set, on the network as the earlier steps left it (§6), and one linear solve per consumer.

## 2. Notation

| symbol | meaning |
|---|---|
| `c_in, c_out` | input and output channels of a consumer |
| `K = K_h·K_w` | its kernel size, 1 for a linear layer |
| `d = c_in·K` | length of one flattened input patch |
| `N` | calibration samples: images × positions for a convolution, images × tokens for a linear layer |
| `X ∈ R^{d×N}` | the consumer's input patches, one per column, channel by channel |
| `Y = WX + b ∈ R^{c_out×N}` | its original output |
| `S`, `P` | surviving and pruned input channels |
| `X_S ∈ R^{\|S\|K×N}` | the rows of `X` that belong to surviving channels |
| `λ` | ridge on the per-sample covariance |

Convolution weights are laid out `[C_out, C_in, K_h, K_w]`. A higher score means a more important
filter. `keep` and `pruned` index lists are sorted and together cover `range(C_out)` exactly.

## 3. The objective and its closed form

Find weights over the surviving inputs, and a bias, that minimise

```
‖ Y − (W_S X_S + b·1ᵀ) ‖²_F
```

Centring removes the bias, and a ridge conditions the system. With `X_{S,c} = X_S − x̄_S 1ᵀ` and
`Y_c = Y − ȳ 1ᵀ`:

```
W_S* = (Y_c X_{S,c}ᵀ)(X_{S,c} X_{S,c}ᵀ + λN·I)⁻¹
b*   = ȳ − W_S* x̄_S
```

The input Gram `X_S X_Sᵀ` and the cross-moment `Y X_Sᵀ` hold everything the solve needs. Their size
depends on `|S|K` and not on `N`, so both accumulate in fixed memory, in float64. A consumer with more
than 4,096 inputs and fewer samples than inputs, such as the first linear layer of VGG, keeps its samples
instead: the same solution is then computed from an `N × N` matrix.

**The ridge is relative.** `λ = α·s` with `α = 1e-3`, where `s` is the mean variance of the
consumer's whole input over all its input rows, before the cut. It is added to the centred
per-sample covariance, and the bias is not penalised. Rescaling all inputs by one factor therefore
leaves the repaired output unchanged; rescaling one channel against another does not. `s` is never
taken over the survivors alone: with one `λ` per consumer, the greedy selector (§7) and the repair
minimise the same objective. `engine.ranking.RIDGE_FORMS` also holds `absolute` (`λ = α`), kept
so that a stamp written without a form can be read; no reported result uses it.

**When the captured statistics are exact.** Pruning deletes channels and leaves the surviving
channels of the producer unchanged. The consumer's surviving inputs are unchanged too, provided
every operation between the two acts channel by channel: BatchNorm at inference, elementwise
activations, pooling, upsampling, concatenation. Capturing `X` before the cut and restricting it to
`S` then gives exactly what the pruned consumer will read. A normalisation across channels breaks
this, because it renormalises the survivors after a cut. So does any other operation that reads the
removed channels, such as a similarity between feature vectors, and that one may not lie between the two.
`algo.discovery.admit_prunable` detects both. It cuts each candidate on a copy, and compares it with the
whole network in which the consumers alone ignore the removed channels. The consumers' surviving inputs
and every output of the network must agree, to a relative tolerance `SURVIVOR_RTOL`, or the producer is
refused. When only an output differs, the comparison is repeated in double precision, because a detector
that sorts its predictions can turn a rounding error into a large difference.

**A consumer whose inputs never vary** has nothing to fit: its covariance is zero and so is the ridge.
The bias alone then restores its output, which is constant too.

**A linear consumer is the base case.** Patch extraction exists to reduce a convolution to the
linear problem; for `nn.Linear` there is nothing to extract and `K = 1`. A 1×1 convolution and a
linear layer holding the same weights must therefore be repaired identically, which
`tests/unit/test_linear_equivalence.py` checks.

**One solve serves all output channels.** The Hessian of the objective depends only on the inputs,
and a structured mask is the same for every output row, so `c_out` masked systems share one matrix.

### 3.1 Attribution

| component | source |
|---|---|
| the layer-wise objective and its Hessian | Frantar and Alistarh, *Optimal Brain Compression*; earlier He et al., *Channel Pruning*, and Luo et al., *ThiNet* |
| the restricted closed-form solve, with one mask shared by all rows | Meng et al., *OSSCAR* |
| closed-form repair of consumers after structured removal | *GRAIL* and *CORP* |
| giving each output back its original spread | Jordan et al., *REPAIR*, for merged networks; Saikumar and Varghese, *REFLOW*, and Zhan et al., *Adaptive Signal Resuscitation*, for sparse ones |
| the split of the repair's gain into a mean and a correlation term | *CORP* |
| the allocation by dynamic programming over per-layer options | Frantar and Alistarh, *SPDY* |

Full references are in the thesis bibliography; Appendix A of the thesis attributes each equation.

## 4. The fitted bias generalises mean-shift compensation

`b*` absorbs the mean contribution of the removed channels. After a rectifier those channels are
non-negative, so removing them shifts the consumer's output by a constant, which the bias cancels.
Mean-shift compensation does only this and leaves the surviving weights as they are.

## 5. What marginal statistics can recover

BatchNorm's running statistics give each channel's mean and variance and nothing about how channels
vary together. If the inputs are taken to be uncorrelated, the solve reduces to

```
W* = W_S   (unchanged)          b* = b + W_P μ_P
```

which is mean-shift compensation. The gain of the full repair over no repair splits as

```
J_none − J* = tr(W_P Σ_PS Σ†_SS Σ_SP W_Pᵀ)  +  ‖W_P μ_P‖²
              └──── correlation term ────┘     └ mean term ┘
```

with centred covariances `Σ` and `J` a per-sample expectation. Marginal statistics reach the mean
term only. The correlation term measures how well the survivors stand in for the removed channels.

### 5.1 Where the means come from

`μ_P` is the mean of the consumer's **input**, after the activation. BatchNorm stores the moments of
**its own input**, before normalisation and activation. The two are different quantities, so a
BatchNorm buffer must never be substituted for the captured mean (`utils/bn_stats.py` guards the
reads). Under the sequential protocol there is a second reason: the captured mean is that of the
partly compressed network, while the buffer describes the dense one.

### 5.2 The bound applies to minimisers of the objective

Mean-shift is the best repair that marginal statistics can build **among minimisers of the
layer-wise objective**. A correction that leaves that set is not bound by it. `mean_var` is one:

```
mean_shift : W_S unchanged,               b = b + W_P μ_P
mean_var   : W̃ = diag(σ_i/σ^ms_i)·W_S,    b̃ = ȳ − W̃ x̄_S
```

`σ_i` is the standard deviation of the captured target and `σ^ms_i` that of the mean-shifted output,
per output channel (`decomposition.mean_var_parameters`; the factor is 1 on a channel with no
surviving variance). The mean-shifted output can be too quiet or too loud, and `mean_var` corrects
either.

## 6. Repairing a whole plan

The library and the thesis repair a plan differently. `suture.compress`, `suture.compress_to_target` and
`suture.repair` all use the single pass of §6.3. The scripts of the pipeline, and so every result of the
thesis, use the sequential repair described first.

A **plan** is a list of producers with their consumers, following norm and keep count. Its layers
are processed in the order one forward pass executes them
(`compensation.in_execution_order`), whatever the order of the list. For each layer, the statistics
are captured on the network with every earlier planned layer already cut **and** repaired, and the
target is what the consumer's current weights output on that input before this cut. A consumer fed by
several planned producers is solved once per producer, and each solve starts from the weights the
previous one left.

Each step preserves its layer's behaviour on the input that layer actually receives. Errors still
accumulate along the network.

### 6.1 The dense target

`repair_plan_sequential(target='dense')` uses the dense network's activation as the target instead
(*OSSCAR*, Eq. 33), at the cost of one more forward pass per batch. It is implemented and tested, and
no reported result uses it. On the first cut of a plan the two targets coincide. The mean and
correlation split of §5 does not apply to it, and the variants `mean_shift` and `mean_var` are refused
under it.

### 6.2 Layers cut together

Some layers carry the same channels and must lose the same ones. A plan item lists them under
`coupled`, and one elimination order (§7) serves the whole group.

- **A depthwise convolution** computes output channel `c` from input channel `c` alone. It loses the
  channels of the layer before it, its surviving outputs do not change, and the consumers are the
  layers after it.
- **A residual stream** is written by every layer whose output is added to it. The elimination order
  minimises the error summed over all the layers that read the stream, and each of them is repaired.
  In the pipeline, the statistics are captured before the stream is cut. They are exact for the first
  consumer and approximate for the later ones, whose inputs pass through consumers already repaired.

The groups are found by `algo.discovery.trace_candidates`, options `depthwise` and `streams`.
`suture.compress` always uses the first and takes the second as an argument; the scripts have a flag
for each. No result of the thesis uses either.

### 6.3 The single pass

This repair starts from two networks, before and after a cut made by any tool. It does not know the plan,
and does not need the wiring. The convolutions and linear layers are taken in the order they run, from the
first one that was cut. The target of each is the output of the same layer in the original network (the
dense target of §6.1), restricted to the filters it kept.

- **Only layers that lost inputs are fitted again.** The others keep their weights, and only the mean and
  spread of their outputs are corrected. Fitting them too helped some classifiers a little and harmed a
  detector badly.
- **The fit uses two sets of inputs together**: those of the original network, for the channels the layer
  still reads, and those it now receives. The second set lets a layer make up for the errors of the layers
  before it. Used alone it weakens rare responses, because a least-squares fit on inputs with errors
  shrinks, and a detector lives on rare responses.
- **Kept filters.** Pruning copies the filters it keeps, so each one is found again in the original layer
  by its weight values. A layer trained further cannot be matched, and its filters must then be given. The
  channels a layer still reads are found in the same way; if they cannot be, the layer is fitted on the
  inputs it now receives alone.
- **Any operation may lie between two layers**, including products and normalisations across channels. The
  inputs are measured and not derived, so the condition of §3 is not needed. The repair is then approximate
  where such an operation changes the surviving channels.
- **A choice made inside the network is repeated.** A two-stage detector keeps its best candidates and works
  on them in that order. During the repair the pruned network keeps those the original kept, in the same
  order, or the two would be compared for different objects. This covers choices made by `topk`.
- **The ridge pulls towards the weights the layer has**: with `W₀` those weights, the penalty is
  `λ‖W − W₀‖²`. With few samples the layer stays close to what it was.
- **The ridge is chosen for each layer.** Every fifth image is held out, five strengths from `1e-3` to `10`
  are tried, and so is leaving `W₀` alone. The best on the held-out images is fitted again on all of them.
- **Each output gets back its original spread.** A least-squares fit varies less than its target (§8).
  One layer loses little, but the losses multiply along the network, while the normalisations after the
  layers still expect the original values. Each output is scaled so that its mean and standard deviation
  over the calibration images are those of the original layer, by a factor of at most 3.
- **A sample of the outputs is enough.** Neighbouring pixels say nearly the same thing, so each layer reads
  a few positions of each image, drawn once with a fixed seed.
- **Attention is repaired only in part.** Queries and keys meet in a product and a softmax, and what their
  removed dimensions contributed is not given back by fitting each of them. A cut of the feed-forward layers
  is repaired like that of any linear layer.
- **A bias is added** to each corrected layer that has none.
- **One pass.** Each batch stops before a layer, waits while it is corrected, and goes on through it.
  Every batch is then in memory at once; `low_memory` holds one, and runs the network once per layer.

No result of the thesis uses this path.

## 7. Selecting the filters

Every reported result selects with greedy structured OBC, `obc_greedy`: channels are removed one at a
time, each time the one whose removal raises the repair's own ridge-penalised objective least after
the survivors are re-solved. For a block `B` of rows belonging to one channel, the exact increase is
`tr(W_B ([Ȟ]_BB)⁻¹ W_Bᵀ)`, with `Ȟ` the inverse of the ridged Gram and `W` the current optimum. It is
summed over consumers after dividing each by its centred output energy. The inverse is updated after
each removal by a block Schur complement, as in *OSSCAR*, which is exact because `λ` stays fixed
throughout the elimination.

The elimination order is computed once per producer, on the dense network, from the repair's
calibration images and ridge (`scripts/filter_scores.py`), and every keep count takes its top
channels. For an attention value projection the channels are grouped by head and each step removes the
cheapest channel among the heads with the most channels left, so the heads always keep equal widths.

The library computes the same order from a sample of the outputs, 64 positions per image and layer, and
collects the statistics of all the layers in one pass.

The surgery functions default to the L2 norm of the filters when no selection is given.

## 8. Validity and limits

- **A following BatchNorm changes nothing.** At inference it is a per-channel affine map, so matching
  the output after it reweights each row by a constant and has the same minimiser. This holds exactly
  at `λ = 0`, and does not extend to the selector, whose criterion sums across rows.
- **The solve shrinks the output.** A least-squares fit has less variance than its target.
  `full_var` rescales each output channel of the solve to the captured target's standard deviation and
  re-anchors the bias (`compensation.variance_correct`). It leaves the least-squares solution, and its
  cost on the local objective at `λ = 0` is `Σ_i(σ_i − σ*_i)²`. The target is always the captured one,
  never the dense network's.
- **The repair is limited by what the survivors predict.** `R²_y*` is the fraction of the removed
  channels' contribution to the consumer's output that the survivors predict linearly, computed from the
  repair's own moments (`thesis/scripts/conditional_covariance.py`).
- **Residual sums are cut only on request.** Producers whose outputs are added must keep the same
  channels, so they are refused unless `streams` cuts them as one group (§6.2). The same holds for
  producers that share a consumer's entire input, such as a head run once per pyramid level.
- **Products of channels are refused.** In a squeeze-and-excitation block one branch computes a factor
  for each channel of another. The trace does not follow the product, so a layer on either side of it
  is refused.
- **Reshapes of the channel axis are refused, with two exceptions.** A channel-major flatten before a
  linear layer gives each channel a block of `H·W` consecutive inputs and is handled exactly. A
  self-attention converted by `algo.attention.convert_attention` exposes its value channels as ordinary
  channels, cut equally in every head. Query and key channels pass through the softmax and have no
  closed-form repair.
- **Normalisation across channels**, and any other operation that reads all the channels, is refused (§3).
- **Layers that compute their weight at every call** (weight or spectral normalisation, weight
  standardisation) are first rewritten as ordinary layers holding the weight that runs, and only if the
  output is the same (`algo.plain.make_plain`). Any other subclass that replaces the forward of a
  convolution or linear layer is refused, as a producer and as a consumer.
- **The network's outputs keep their shape.** A producer whose channels the network returns is refused.

## 9. Implementation map and defaults

| piece | location |
|---|---|
| the single pass (§6.3) | `suture/engine/dense_target.py` |
| moment accumulation and its solve, the greedy selector | `suture/engine/ranking.py` |
| producer and consumer geometry, concatenation offsets, patch rows | `suture/engine/_wiring.py` |
| slicing of layers and their norms | `suture/algo/surgery.py`, `suture/algo/pruning.py` |
| wiring discovery by tracing | `suture/utils/topology.py` |
| admission by cutting and comparing | `suture/algo/discovery.py` |
| attention conversion | `suture/algo/attention.py` |
| layers with a computed weight, made ordinary | `suture/algo/plain.py` |
| allocation | `suture/algo/allocation.py` |

The pipeline of the thesis has its own code, outside the package. The variants and defaults below are its.

| piece | location |
|---|---|
| capture, write-back, variance correction, execution order | `thesis/engine/compensation.py` |
| the sequential repair, its variants, the mean and correlation split | `thesis/engine/decomposition.py` |
| selector panel | `thesis/engine/selection.py` |
| parameter and operation counts | `thesis/engine/accounting.py`, `thesis/engine/flops.py` |
| network registry and the one-evaluation-per-process runner | `thesis/engine/registry.py` |

| repair variant | what it does |
|---|---|
| `none` | cuts and repairs nothing |
| `mean_shift` | corrects the bias for the removed channels' mean (§4) |
| `mean_var` | mean shift, then rescales each output channel to the target's variance (§5.2) |
| `full` | the closed-form solve (§3) |
| `full_var` | the solve, then the same rescaling (§8) |

| setting | default |
|---|---|
| ridge | relative, `α = 1e-3` |
| target | propagated (§6) |
| bias | fitted, not penalised |
| accumulation | float64 |

**Conventions.** Surgery functions return new modules, keep the source's dtype and device, and never
modify their input. The kind and size of a layer are read through `_wiring`, never from
`.out_channels` or `.kernel_size` directly, so that linear and convolutional layers share one path.
`post_bn_fn=None` means that a network has no BatchNorm-derived options; asking for one raises.
