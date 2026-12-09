---
title: Binary convolutions
tags:
  - binnet
  - shared-weights
---

# Binary convolutions

A binary convolution is the binary neuron ([[The binary neuron]]) applied at every pixel with the same weights, the **kernel**.

## Layout: channels last

An image of $h \times w$ pixels with $c$ channels is one bit vector, pixel by pixel, each pixel owning $\lceil c/32 \rceil$ words. With 32 channels a pixel is exactly one word, so the dot product of a 3×3 kernel with the pixels under it is 9 XORs and 9 popcounts. A flattened image is just this bit vector, so a fully connected `BinaryLinear` can read a convolution's output directly.

## The layer

$c_\text{out}$ kernels of $k \times k$ pixels × $c_\text{in}$ channels, one threshold per kernel. Output pixel $(y, x)$, channel $j$:

$$
\text{pre} = \sum_{\text{offsets inside the image}} \big(\pm 1 \text{ dot product of kernel } j \text{ with the input pixel there}\big) - \theta_j
$$

"Same" padding: offsets that fall outside the image are **skipped** (they add 0) rather than read as $-1$ pixels, so the border doesn't look like a dark frame.

## Pooling is an OR

2×2 pooling outputs the **OR** of the four bits it covers. Since each bit is $\text{pre} \ge 0$, the OR is on exactly when the *largest* of the four pre-activations is $\ge 0$:

$$
\text{OR}_k(\text{pre}_k \ge 0) = (\max_k \text{pre}_k \ge 0)
$$

so OR-pooling *is* max-pooling, followed by the sign. Training follows: a pooled bit's vote goes only to the position that won the max, exactly as in float max-pooling.

## Training

- **Shared kernels:** every trained position votes on every kernel weight; the votes are counted (bit-sliced) and each weight takes one step toward the majority, over a mini-batch of images ([[Batched votes for shared weights]]).
- **Votes for the input** are the transposed convolution: input pixel $q$ collects, from every trained position whose kernel covers it, $+1$ per channel where the kernel weight agrees with the target and $-1$ where it doesn't.
- **Thresholds** use Balance per channel, counted over all output pixels of the image ([[Thresholds]]).

> [!info] In the code
> `BinaryConv2d` (`binnet/binary_conv.hpp`), `ConvTrainer` (`binnet/train/conv_trainer.hpp`), experiment `bnn-experiments/cnn/train_cnn.cpp`. Architectures are written as `arch=c32,c32p,c64,c64p,c128p,l512`: `cN` a convolution with N channels, `p` adds pooling, `lN` a fully connected layer.

## Results

On CIFAR-10 (color photos), with 3 thermometer bits per color channel, five binary convolutions plus a fully connected layer reached **47.8%** test accuracy trained on 10,000 images for 10 epochs (chance: 10%). These networks are small and short-trained; the point of the experiment was the training rule for shared weights, which every later model relies on.

Next: [[Binary residual connections]].
