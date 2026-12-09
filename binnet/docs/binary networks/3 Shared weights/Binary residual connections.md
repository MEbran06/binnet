---
title: Binary residual connections
tags:
  - binnet
  - shared-weights
---

# Binary residual connections

In a float ResNet or transformer, a residual connection adds a layer's input to its output: $y = x + F(x)$. The layer only has to learn a *change*, and gradients reach lower layers directly along the identity path. A binary network cannot add $x$ to $F(x)$ and stay binary, but it can get the same two effects.

## Forward: a pull toward the input bit

Output bit $j$ of a residual layer gets an extra $\pm s$ in its pre-activation, from bit $j$ of the shortcut's source:

$$
\text{pre}_j = \underbrace{\textstyle\sum_i w_{ji} x_i - \theta_j}_{\text{the layer}} \;+\; \begin{cases} +s & \text{skip}_j = 1 \\ -s & \text{skip}_j = 0 \end{cases}
$$

The bit **keeps its input value unless the layer disagrees strongly enough** to outvote $s$. The shortcut weight is set relative to the spread of the layer's own pre-activation:

$$
s = S \cdot \sqrt{\text{fan-in}}
$$

With $S = 1$, the layer overrules the shortcut on a fair share of bits but not on most (in the transformer, measured at 18–35% of bits). Input and output must have the same number of bits for the shortcut to line up.

For convolutions, a **residual block** takes its shortcut past *two* convolutions, as in ResNet: $\text{out} = \text{sign}(b(a(x)) + (\pm s \text{ from } x))$, added before pooling.

## Backward: votes straight down the shortcut

Every vote on a residual output is passed to two places:

1. through the layer, as usual ([[Votes]]),
2. **straight down the shortcut** to the same bit of the source, untouched by the layer's selection or weights.

The two are added, like the two gradient paths of a ResNet block. The shortcut path carries the training signal to lower layers without passing through any weights.

## The scale of the shortcut's votes matters

The two kinds of votes that meet at the source are not naturally on the same scale. A hidden layer passes down counts (each active neuron adds $\pm 1$), while votes arriving from an output layer carry probabilities and can be dozens of times larger. In the transformer the shortcut's votes were measured at **50–200× the size** of the votes the layer itself sent to the same bits. Added as they were, they drowned the layer's own message: every block learned only what the output wanted from the final stream, and nothing of what the next block needed from it.

The fix: before adding, rescale the shortcut's votes to the same mean size as the layer's own votes on those bits. With that, the earlier transformer blocks came into real use (see [[Reading a model with ablations]]).

> [!tip] General lesson
> Whenever votes from two paths are added, match their scales first. See [[Design principles]].

## Status

Shortcuts reliably do their mechanical job: the forward pass keeps information flowing, and with rescaled votes every block of a deep stack is used. They have **not yet improved the final score** of the networks we trained (on CIFAR-10 or in the transformer); in the transformer they mostly redistribute the work of attention across blocks. They are kept as an option (`set_skip` for convolutions, `resid=S` for the transformer) because a network whose layers are all in use is the better starting point for the attention work in [[Open problems]].

> [!info] In the code
> `BinaryLinear::forward_skip_into`, `BinaryConv2d::set_skip`, `residual_block.hpp`, `residual_block_trainer.hpp`; the transformer's shortcut votes are rescaled in `add_shortcut_votes` (`train_transformer.cpp`).

Next part: [[Recurrent networks with votes]].
