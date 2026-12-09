---
title: Votes
tags:
  - binnet
  - foundations
---

# Votes — the binary gradient

In float backpropagation, every value in the network receives a gradient: a real number saying which way that value should move to reduce the loss, and how strongly. A binary network needs the same information, but its values are bits, so the question becomes simpler: *should this bit be 1 or 0, and how sure are we?*

A **vote** answers it. It is one integer per bit:

| vote | meaning |
|---|---|
| $v > 0$ | this bit should be 1 ($+1$) |
| $v < 0$ | this bit should be 0 ($-1$) |
| $v = 0$ | no opinion |
| $\lvert v \rvert$ | how strongly the layers above agree |

Votes flow backwards through the network exactly where gradients would.

## Where votes start: the loss

At the output, the loss produces the first votes. The simplest one, the **Hamming loss**, wants the output to equal a target bit vector, and votes $+1$ for every target bit that is 1 and $-1$ for every target bit that is 0. Better losses for classification and prediction are covered in [[Class codes]] and [[Output codes and cross-entropy]]; they differ only in which bits get votes and how large.

## How a layer passes votes down

A layer receives votes on its outputs. It first decides which outputs to actually train (see [[Choosing which neurons to train]]): call those the *active* outputs, each with a *target* value. Then it computes votes for its inputs.

Ask: for active neuron $i$ with target $t_i$, which value of input $j$ would push $\text{pre}_i$ toward the target? Input $j$ contributes $w_{ij} x_j$. If the neuron should be on, it helps when $x_j = w_{ij}$; if it should be off, it helps when $x_j \ne w_{ij}$. So each active neuron votes on input $j$:

$$
\text{vote}_j \mathrel{+}= \begin{cases} +1 & \text{if } w_{ij} = t_i \\ -1 & \text{otherwise} \end{cases}
$$

(with bits: $w = 1, t = 1$ wants $x = 1$; $w = 0, t = 0$ wants $x = 1$ too, since disagreeing with a $-1$ weight means being $+1$.)

Summed over the active neurons, this is the transpose of the weight matrix applied to the $\pm 1$ error, the same expression as the backpropagated gradient $W^\top \delta$:

$$
\text{vote}_j = \sum_{i \in \text{active}} w_{ij}\, t_i \qquad (w, t \in \{-1,+1\})
$$

> [!info] In the code
> `LinearTrainer::input_votes` (`binnet/train/linear_trainer.hpp`). The trainer keeps a transposed copy of the weights, so 32 output neurons are compared with one XOR and one popcount per input.

## How a layer uses its own votes

The same active neurons and targets tell the layer how to change its own weights: an active neuron that should be on wants each weight to *agree* with its input, and one that should be off wants each weight to *disagree*. So each active row is pushed toward

$$
\text{target}_i\;?\;x \;:\; \lnot x
$$

That is the binary version of the weight gradient $\delta_i x_j$. How a push turns into a weight change is the job of the [[Counter optimizer]].

## Weighted votes

Votes start as $\pm 1$ counts, but a vote's *size* carries information too. When the loss knows how wrong an output is (for example a probability), its votes can be scaled by it, and an output layer can then train each output with a probability proportional to $\lvert v\rvert$. That is how the cross-entropy gradient enters the binary world (see [[Output codes and cross-entropy]]).

> [!warning] Votes from different sources must be on the same scale
> Votes that reach the same bit from two different paths are added. If one path's votes are systematically 100× larger, the other path's information is simply lost. This became important for [[Binary residual connections]]; see [[Design principles]].

Next: [[Choosing which neurons to train]].
