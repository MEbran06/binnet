---
title: Encoding inputs as bits
tags:
  - binnet
  - foundations
---

# Encoding inputs as bits

A binary network only reads bits, so every input has to become a bit vector first. How that is done matters a lot, because a binary weight cannot be "small": every input bit adds exactly $+1$ or $-1$ to every neuron that reads it (see [[The binary neuron]]).

## Pixels: thresholds and thermometer codes

The simplest encoding of a gray pixel (0–255) is one bit: on if the pixel is brighter than 127. That throws away everything except "dark or light".

A **thermometer code** keeps more. With $L$ levels, a pixel gets $L$ bits, one per cut-point, and bit $k$ is on if the pixel is at least the $k$-th cut-point:

| pixel | bit at 64 | bit at 128 | bit at 192 |
|---|---|---|---|
| 30 | 0 | 0 | 0 |
| 100 | 1 | 0 | 0 |
| 150 | 1 | 1 | 0 |
| 220 | 1 | 1 | 1 |

The cut-points are $256\,k/(L+1)$. The code is ordered: brighter pixels switch on more bits, so a neuron can respond to "brighter than 128" with one weight, or to brightness as a whole by agreeing with all three bits. For MNIST, $L = 3$ gives $784 \times 3 = 2352$ input bits and was part of the best classifier ([[MNIST classifier]]). Color images get $L$ bits per channel (e.g. RRRGGGBBB for CIFAR-10).

> [!info] In the code
> `thermometer_image` and `thermometer_pixels` in `binnet/bitvec.hpp`. The second lays the bits out pixel by pixel ("channels last") for convolutions.

## Symbols: dense random codes, not one-hot

For symbols (characters, digits in a sequence, tokens), the obvious encoding is one-hot: one bit per symbol, only the current symbol's bit on. In a binary network this is a poor choice, and the reason teaches something general.

With one-hot, almost every input bit is 0, which means $-1$, on every step. A neuron reading it sees a large constant contribution, $-(\text{number of symbols} - 1)$ times its weights, plus one informative bit. Every weight change shifts that constant, so training mostly moves the constant and barely the signal.

A **dense random code** gives each symbol a fixed random pattern with about half its bits on. Now every input bit varies from symbol to symbol and carries information. In the recurrent-network experiments, switching from one-hot to dense codes extended how far back in time training could reach from about 4 steps to about 6 (see [[Recurrent networks with votes]]).

Dense random codes are the starting point of **learned embeddings**: in the transformer each token's code starts random and is then trained (see [[Token embeddings]]).

> [!tip] The general rule
> Every input bit should *vary* across examples. A bit that is almost always the same value is not neutral in a binary network: it is a constant $\pm 1$ pushed into every neuron that reads it.

Next: [[Votes]].
