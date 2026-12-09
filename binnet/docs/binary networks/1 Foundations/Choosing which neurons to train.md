---
title: Choosing which neurons to train
tags:
  - binnet
  - foundations
---

# Choosing which neurons to train

The output of a binary neuron is a step function of its pre-activation. Its derivative is zero everywhere except at the threshold, where it is infinite. Float training of binary networks gets around this with a **straight-through estimator**: pretend the step has a usable derivative near the threshold. binnet does the same thing, without floats, by deciding *which neurons are allowed to learn* from a vote.

## The idea: train the neurons that are close to flipping

A neuron whose pre-activation is $-3$ flips with one or two weight changes. A neuron at $-200$ would need about a hundred. Changing the far neuron's weights wastes effort and disturbs its other inputs without changing its output. So a layer trains a neuron only if it got a vote *and* it is close to its threshold.

### The window (hard version)

Neuron $i$ is **active** if it received a vote and

$$
\lvert \text{pre}_i \rvert \le W, \qquad W = 2\sqrt{n}
$$

where $n$ is the fan-in. The scale $\sqrt{n}$ is natural: the pre-activation of a neuron with random weights spreads like $\sqrt{n}$. Its **target** is the sign of the vote.

For the last layer there is one addition: an output bit that is *wrong* is trained however far it is from its threshold (`train_wrong`), because at the output every wrong bit is a real error.

### The surrogate (soft version)

The window is all-or-nothing. A smoother rule is used for hidden layers: neuron $i$ trains with probability

$$
p_i = f(v_i)\cdot g(\text{pre}_i), \qquad g(a) = \operatorname{sech}^2(a/W), \qquad f(v) = \min\!\Big(1, \frac{\lvert v\rvert}{2\,\mathrm{rms}(v)}\Big)
$$

- $g$ is the derivative of $\tanh$: the classic *surrogate gradient* of a step function. A neuron right at the threshold trains with probability ~1, one at $3W$ almost never.
- $f$ scales by how strongly the layer above voted, relative to the typical vote in this layer. A vote that is no larger than random noise trains less often.

In expectation, the update then follows the float-backprop gradient $v_i \cdot g(\text{pre}_i)$, using only integer comparisons and random draws. The surrogate was part of the best MNIST result ([[MNIST classifier]]) and is the default for hidden layers everywhere since.

> [!info] In the code
> `select_active_into` (window) and `select_active_surrogate_into` (surrogate) in `binnet/train/binary_train.hpp`. The $\operatorname{sech}^2$ values come from a 64-entry table of 16-bit probabilities, so the draw is one table lookup, one multiply and one random number.

## Why randomness is fine here

Training with probability $p$ instead of by an amount $p$ gives the same expected change. Each individual decision is noisy, but over many examples the noise averages out, and the [[Counter optimizer]] adds a second layer of averaging before any weight actually flips.

Next: [[Counter optimizer]].
