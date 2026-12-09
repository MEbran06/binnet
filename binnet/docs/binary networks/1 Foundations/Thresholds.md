---
title: Thresholds
tags:
  - binnet
  - foundations
---

# Thresholds — the binary bias and batch norm

Each neuron has an integer threshold $\theta$ (see [[The binary neuron]]). Thresholds are trained by two different rules, depending on what the layer is for.

## Error-driven: the bias update (output layers)

For an output layer, the targets are known, so the threshold can simply move toward them. For each active output (see [[Choosing which neurons to train]]):

- should be on → lower $\theta$ by 2 (easier to fire)
- should be off → raise $\theta$ by 2 (harder to fire)

each with probability 1/4. This is the bias gradient step of float training, in integer steps. It is called **ErrorDriven** in the code.

## Balance: the batch-norm replacement (hidden layers)

Hidden layers have a problem output layers don't have: a hidden neuron can drift until it always fires or never fires. Then it outputs a constant, carries no information, and, being far from its threshold, never gets trained again. It is dead. Worse, if many neurons die, every input gets nearly the same code.

Float networks prevent this with batch normalization, which re-centers every neuron's inputs. The binary replacement is **homeostasis**: keep every hidden neuron firing about half the time.

- neuron fired → raise $\theta$ by 1
- neuron stayed silent → lower $\theta$ by 1

each applied to a random 1 in 8 neurons per step. A neuron that fires more than half the time drifts up until it doesn't, and vice versa. This is the **Balance** rule, the default for hidden layers.

> [!tip] Why half the time
> A bit that is on half the time carries the most information (one full bit). Balance keeps every hidden neuron in that regime, and, because its pre-activation then hovers around the threshold, keeps it trainable.

## When Balance is the wrong rule

Balance assumes a neuron *should* be on half the time. For most hidden neurons that is right. A neuron whose job is to be off most of the time (a switch rather than a feature) must instead use an error-driven threshold, otherwise Balance forces it back to 50%.

A related lesson came from training on many positions at once: a threshold is one number shared by every position a layer runs at, and moving it by a full step for every position's opinion made it overshoot and swing between "always" and "never". Threshold changes are therefore averaged over the batch (see [[Data-parallel training]] and [[Design principles]]).

> [!info] In the code
> `nudge_thresholds` (ErrorDriven) and `balance_thresholds` (Balance) in `binnet/train/binary_train.hpp`; `ThresholdRule` / `SharedThresholds` choose between them per layer.

Next: [[The training step]].
