---
title: Design principles
tags:
  - binnet
  - principles
---

# Design principles

Rules for training binary networks with votes. Each was learned from a specific problem, and each is now built into the code. They are the most reusable part of this work: any new layer type should be checked against them.

### 1. Every input bit should vary
A bit that is almost always the same value is not neutral: it pushes a constant $\pm 1$ into every neuron that reads it. Use dense codes (about half the bits on), not one-hot.
*Learned from:* one-hot symbol inputs, which limited how far back a recurrent network could learn. → [[Encoding inputs as bits]]

### 2. Train the neurons that are close to flipping, in proportion to the vote
Select neurons by a surrogate gradient of their distance to the threshold, scaled by how strongly they were voted. → [[Choosing which neurons to train]]

### 3. A weight shared by many positions adds up its votes, then steps once
One position's vote is mostly noise. Count all votes over a batch, then take one majority step.
*Learned from:* convolutions trained a vote at a time did worse than random frozen ones; recurrent cells updated every step failed at a 2-step memory. → [[Batched votes for shared weights]]

### 4. Hidden neurons fire half the time; switches follow their votes
Balance thresholds keep hidden neurons informative and alive. A neuron meant to be off most of the time needs an error-driven threshold instead. → [[Thresholds]]

### 5. Changes made "every step" must be averaged over a parallel batch
In a batch trained against frozen weights, small per-step changes lose their feedback and land together. Divide them by the batch size.
*Learned from:* thresholds that swung between "always" and "never" firing when their batch changes were summed. → [[Data-parallel training]]

### 6. When a shared value runs to its limit, look for a bias in its votes before changing its step rule
A single integer shared by thousands of positions (a distance score) moves one step by the sign of its summed votes. The sign of a large sum amplifies any *systematic* bias in the votes, so a value stuck at its limit usually means biased votes, not a bad step rule. Making the step shrink with disagreement ($\sum v / \sum \lvert v\rvert$) hides the symptom and freezes the value: real but noisy signals stop moving it too.
*Learned from:* distance scores that saturated so that 10 of 12 heads read only their own position. We first switched to agreement-share steps; the scores then stayed near 0, no head learned to read the previous token, and attention contributed a third as much. The real cause was the rounding bias of principle 7. With symmetric rounding, the sign step learns previous-token heads and no head saturates at distance 0. → [[Binary attention]]

### 7. Every rounding must be unbiased
`x >> k` rounds toward $-\infty$ and adds about $-0.5$ to every negative vote; summed over many small votes, that bias can be larger than the signal. Scaled votes round to nearest, the same both ways. A count of steps ($\lvert\text{net}\rvert / G$) must not be rounded down either: the fraction becomes one more step with that probability, so the expected number of steps is exact.
*Learned from:* the shift bias measured at 3× the true sum of the distance-score votes; it pushed every distance score down and made attention values nearly constant. → [[Binary attention]]. Rounding the output layer's batched steps down discarded every net count below 16 per batch, a bias against rare outputs worth 0.03–0.06 bits/char on frozen features. → [[Data-parallel training]]

### 8. Votes from two paths must be on the same scale before they are added
Rescale to the receiving layer's own vote size.
*Learned from:* shortcut votes 50–200× larger than a layer's own, which made earlier transformer blocks learn only what the output wanted. → [[Binary residual connections]]

### 9. "Off" must be a true zero, not a constant pattern
In a binary network a constant bit pattern is a real input: the next layer learns it as a bias and comes to prefer it. To switch something off, exclude its bits from the pre-activation (and give their weights votes that cancel out on average).
*Learned from:* inputs switched off by setting them to all zeros, whose readers' weights became a bias that made "off" look better and better. → `BinaryLinear::preact_masked`

### 10. Measure before changing
Deterministic training (identical for any thread count), ablations by character kind, and per-head statistics made it possible to test explanations instead of guessing. Several fixes above came from a hypothesis that turned out wrong when measured, and a measurement that pointed to the real cause. → [[Reading a model with ablations]]
