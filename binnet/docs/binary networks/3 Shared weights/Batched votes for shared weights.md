---
title: Batched votes for shared weights
tags:
  - binnet
  - shared-weights
---

# Batched votes for shared weights

In an ordinary layer, each weight is used once per example, so it gets at most one vote per example. Many layers *share* their weights across positions:

- a **convolution** kernel is applied at every pixel,
- a **recurrent** cell is applied at every time step,
- a **transformer** layer is applied at every token.

Such a weight receives one vote from every position, and they disagree. One position's vote is mostly noise: whether a particular kernel weight should be +1 depends on what the kernel should detect *overall*, not on one pixel.

## The rule: add up, then step once

Instead of nudging the counter for every vote, each weight **counts** its votes, over all positions of all the examples in a batch, and then takes **one** step toward the majority:

$$
\text{votes for 1} > \text{votes for 0} \;\Rightarrow\; \text{counter} + 1, \qquad \text{votes for 1} < \text{votes for 0} \;\Rightarrow\; \text{counter} - 1
$$

(each with the learning-rate probability, see [[Counter optimizer]]). Each position's vote on weight $(i, j)$ is the usual "should be 1" test, $\text{target}_i\;?\;x_j : \lnot x_j$ ([[Votes]]).

This is the binary version of what float training does automatically: the gradient of a shared weight is the *sum* of the gradients from all positions, and a mini-batch sums over examples too.

Counting is cheap. Votes are added with bit-sliced counters, 32 weights per instruction (`sliced_add` in `binary_train.hpp`), and the majority test compares the counters with half the count, also 32 at a time.

## The evidence

Convolutions on CIFAR-10 (10,000 training images, 10 epochs, test accuracy):

| network | test |
|---|---|
| 2 convolutions, **frozen at random** | 42.0% |
| 2 convolutions, a step per vote (`cbatch=1`) | 40.6% |
| 2 convolutions, votes added over 32 images (`cbatch=32`) | **45.8%** |
| 5 convolutions, `cbatch=32` | **47.8%** |

Stepping on every vote was *worse than not training the kernels at all*: the noise of single positions undid whatever the kernels had learned. Adding votes over 32 images fixed it.

Recurrent networks showed the same thing even more sharply: on a task that needs memory of a few steps, updating after every step instead of per batch of sequences failed already when the memory needed was 2 steps (see [[Recurrent networks with votes]]).

> [!important]
> Every shared-weight layer since (convolutions, recurrent cells, every transformer layer) uses this rule. In the transformer, all votes of a batch of 16 sequences are added before any weight moves ([[Data-parallel training]]).

## Immediate and batched layers can coexist

Some layers do better with an update per example, with a size that reflects the vote. The output layer of a sequence model, whose votes carry a probability, is one (see [[Output codes and cross-entropy]]). binnet's shared trainer supports both: *batched* (count, then one majority step) and *immediate* (a step per vote, probability $\lvert v\rvert$ / max). When many sequences are trained in parallel, an immediate layer's steps are also collected and applied as the net count, $\lvert \text{ups} - \text{downs}\rvert / G$ steps toward the winner for a group of $G$ sequences.

> [!info] In the code
> `ConvTrainer` (`conv_trainer.hpp`, option `batch`) for convolutions; `SharedLinearTrainer` (`shared_linear_trainer.hpp`) for any `BinaryLinear` applied at many steps: `forward_step` at each step, `backward_step` with that step's votes, and `end_sequence`, which applies the majority every `batch` sequences.

Next: [[Binary convolutions]].
