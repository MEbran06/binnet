---
title: The training step
tags:
  - binnet
  - foundations
---

# The training step

The previous notes give every piece; this one puts them in order. One training step on one example:

```mermaid
graph TD
    X[input bits x] --> F1[layer 1 forward<br/>save input and pre-activations]
    F1 --> F2[layer 2 forward]
    F2 --> L[loss: votes on the output bits]
    L --> B2[layer 2 backward]
    B2 --> B1[layer 1 backward]
    B2 -. votes for its input .-> B1
```

**Forward.** Each layer computes its pre-activations and output bits, and keeps its input and pre-activations for the backward pass.

**Loss.** The output bits are compared with what they should be; the result is one vote per output bit ([[Votes]]).

**Backward, layer by layer from the top.** Each layer:

1. selects the active outputs and their targets from the votes and its saved pre-activations ([[Choosing which neurons to train]]);
2. computes votes for its input through its *current* weights, before changing them ([[Votes]]);
3. pushes each active row toward $\text{target}\;?\;x : \lnot x$ through its counters ([[Counter optimizer]]);
4. updates its thresholds ([[Thresholds]]);
5. returns the input votes, which become the votes on the previous layer's output.

That is the whole algorithm. Compared with float backpropagation:

| float backprop | binnet |
|---|---|
| gradient on each activation | vote on each bit |
| derivative of the activation | selection near the threshold (window or $\operatorname{sech}^2$ surrogate) |
| $W^\top \delta$ | input votes via the transposed weights |
| $w \leftarrow w - \eta\,\delta x$ | counter steps toward $\text{target}\;?\;x:\lnot x$, with probability = learning rate |
| bias gradient | ErrorDriven thresholds |
| batch normalization | Balance thresholds |

> [!info] In the code
> `Trainable` (interface), `train_step_with` and `train_step` in `binnet/train/binary_train.hpp`; `LinearTrainer` implements `forward_train` / `backward` for `BinaryLinear`. A new layer type needs only its own trainer; the loop, the counters and the threshold rules are shared.

## Multi-core and reproducible

The layer trainers split their rows over CPU threads in blocks of 32. Each block draws its random numbers from a hash of its position and the step number, not from whichever thread runs it, so training gives **identical results for any number of threads**. This property is kept all the way to the transformer ([[Data-parallel training]]); it makes every experiment exactly repeatable.

Next part: [[Class codes]].
