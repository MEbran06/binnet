---
title: The binary neuron
tags:
  - binnet
  - foundations
---

# The binary neuron

## From a float neuron to a binary one

A float neuron computes a weighted sum of its inputs, adds a bias, and applies a nonlinearity:

$$
y = f\Big(\sum_j w_j x_j + b\Big)
$$

A **binary neuron** keeps the same shape but restricts every number that matters:

- every input $x_j$ is $+1$ or $-1$,
- every weight $w_j$ is $+1$ or $-1$,
- the output is $+1$ or $-1$: the sign of the sum minus an integer threshold $\theta$.

$$
\text{pre} = \sum_{j=1}^{n} w_j x_j \;-\; \theta, \qquad y = \begin{cases} +1 & \text{pre} \ge 0 \\ -1 & \text{pre} < 0 \end{cases}
$$

`pre` is the **pre-activation**. It is an integer, and it is the only "analog" quantity in the whole network: it says how far the neuron is from flipping. That number becomes central to training (see [[Choosing which neurons to train]]).

## Why the sum is an XOR and a popcount

Store $+1$ as the bit 1 and $-1$ as the bit 0. The product $w_j x_j$ is $+1$ when the two bits are equal and $-1$ when they differ. So

$$
\sum_j w_j x_j = (\#\text{agree}) - (\#\text{disagree}) = n - 2\cdot\#\text{disagree} = n - 2\cdot\text{popcount}(w \oplus x)
$$

With the bits packed 32 to a machine word, one XOR compares 32 weights with 32 inputs, and one popcount counts the disagreements. A dot product of 1024 inputs is 32 XORs and 32 popcounts. This is the "XNOR-popcount" layer:

$$
\text{pre}_i = n - 2\,\text{popcount}(w_i \oplus x) - \theta_i
$$

> [!info] In the code
> `BinaryLinear` (`binnet/binary_linear.hpp`) stores each neuron's weights as a row of 32-bit words. `preact(i, x)` is the formula above; the output bit is `preact >= 0`. Rows are padded with zero bits past the last input so the padding never counts as a disagreement.

## What the threshold does

The threshold $\theta$ plays the part of the bias ($\theta = -b$). Because the sum is always an integer of the same parity as $n$, a threshold only matters in steps of 2. Thresholds are stored as 16-bit integers and trained separately from the weights (see [[Thresholds]]).

## Why bother

| | float32 neuron | binary neuron |
|---|---|---|
| storage per weight | 32 bits | 1 bit |
| multiply-add per weight | 1 float multiply + add | 1/32 of an XOR + popcount |
| hardware needed | FPU | integer ALU only |

A network of a million weights is about 125 KB of bits, small enough to live in a microcontroller's flash and be read in place (see [[Running on the ESP32]]).

The price is that nothing is differentiable: a sign function has zero gradient almost everywhere, and a weight that can only be $\pm 1$ cannot take a small step. The rest of the foundations explain how training works anyway: [[Votes]] replace gradients, and a [[Counter optimizer]] replaces small steps.

## A layer

A layer is many neurons reading the same input vector. Its output is a bit vector, which is the next layer's input. Nothing ever leaves the bit domain: there is no float between layers.

Next: [[Encoding inputs as bits]].
