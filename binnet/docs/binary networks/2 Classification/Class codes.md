---
title: Class codes
tags:
  - binnet
  - classification
---

# Class codes

A classifier has to turn output *bits* into one of $C$ classes. The obvious choice, one output bit per class, is fragile: a single flipped bit changes or erases the answer, and one neuron has to carry each class alone.

## A block of bits per class

binnet gives each class a **block of 4 output bits**: class 0 owns bits 0–3, class 1 bits 4–7, and so on (10 classes → 40 outputs). The target for label $c$ is all ones in block $c$ and zeros everywhere else.

**Prediction:** the class whose block has the most 1s. This is the same as picking the nearest valid code by Hamming distance. Ties in the count are broken by reading each block as a 4-bit number.

**When the bits cannot decide** (every block empty, or two winning blocks with identical bits) the output layer's *pre-activations* break the tie: the block with the largest summed pre-activation wins. On MNIST this "scored" decoding was worth about 2.6 points over bits alone (96.87% vs 94.26% test, see [[MNIST classifier]]). The scores are integers already computed in the forward pass, so this costs nothing extra.

## A balanced loss

With the plain Hamming loss, 36 of 40 bits are pushed toward 0 on every example. The network quickly learns that "everything off" is almost always mostly right, and outputs nothing.

The **balanced class loss** changes which bits get votes:

- the correct block: always pushed **on**;
- any other bit: pushed **off only if it is wrongly on**; a bit that is correctly off gets no vote.

So the loss only ever complains about real mistakes, and "all off" is no longer a safe answer.

> [!info] In the code
> `class_code`, `class_votes`, `decode_class` and `decode_class_scored` in `binnet/class_code.hpp`. The header has no training dependencies, so the ESP32 firmware uses the same decoder.

## Where this idea goes next

Blocks of bits per class work well for 10 balanced classes. For many classes with very unequal frequencies, such as the next character or word in a text, a block only lights up when its class is more likely than not, which almost never happens. The fix is to score every class against a code and compare the scores, which leads to [[Output codes and cross-entropy]].

Next: [[MNIST classifier]].
