---
title: Counter optimizer
tags:
  - binnet
  - foundations
---

# Counter optimizer — how a weight bit learns

A float weight can move by $0.001$. A binary weight can only flip, and a flip is a big change: it moves the neuron's pre-activation by 2. If every vote flipped a weight, the network would forget everything it had learned the moment a noisy example came along. Something has to *remember how sure* the network is about each bit, without being a float.

## A saturating counter per weight

Each weight bit gets a $K$-bit counter ($K = 8$, values 0…255). The weight **is** the counter's top bit:

- counter $\ge 128$ → weight $= +1$
- counter $< 128$ → weight $= -1$

A push toward 1 adds 1 to the counter; a push toward 0 subtracts 1. Counters stop at 0 and 255 instead of wrapping around. The weight flips only when its counter crosses the midpoint.

```mermaid
graph LR
    A["0 … 127<br/>weight −1"] -- "+1 at 127" --> B["128 … 255<br/>weight +1"]
    B -- "−1 at 128" --> A
```

This gives each weight a memory:

- A weight that has been confirmed many times sits far from the midpoint and needs many contrary votes to flip: up to $2^{K-1} = 128$.
- A new or contested weight sits near the midpoint and flips easily.

Counters **start right next to their flip point** (127 or 128, matching the random starting weight), so early training is fast and weights settle as evidence accumulates.

> [!note] The float analogy
> This plays the role of the hidden real-valued "latent weight" that float methods for binary networks (e.g. BinaryNet) keep during training. Here the latent value is an 8-bit integer, and it is the *only* training state per weight.

## Learning rate as a probability

A float optimizer scales its step by a learning rate. A counter can only step by 1, so the learning rate becomes a **probability**: each push actually moves the counter with probability $1/2^{s}$ (`lr_shift = s`), or more generally $p/256$. A smaller rate means a weight needs more consistent votes before it moves, which averages out noise, exactly what a small learning rate does.

Random masks make this cheap: ANDing $s$ random 32-bit words gives a word whose bits are 1 with probability $1/2^s$, which selects which of 32 weights move at once.

## Bit planes: 32 counters per instruction

Counters are stored "bit-sliced": plane $p$ of a word holds bit $p$ of the counters of 32 weights. Adding 1 to many counters at once is a ripple-carry over the planes using only AND and XOR, 32 lanes in parallel, with masks that stop counters at their limits. The weight words themselves are the top plane, so inference reads them directly with no conversion.

> [!info] In the code
> `CounterOptimizer` and `add_and_subtract` in `binnet/train/binary_train.hpp`. `nudge(k, want, allowed, rng)` moves the counters of word $k$ one step toward `want`, in randomly chosen lanes, and returns the weight bits that flipped. The trainer uses that to keep its transposed copy of the weights in sync.

## Counting many votes before stepping

The same bit-sliced trick counts votes: adding a bit vector to 32 parallel counters at once (`sliced_add`). That is how a weight shared by many positions adds up all its votes before taking a single step, the rule described in [[Batched votes for shared weights]].

Next: [[Thresholds]].
