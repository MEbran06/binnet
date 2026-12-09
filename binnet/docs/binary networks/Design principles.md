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

### 6. A number shared across many positions moves by agreement, not by sign
A single integer (a threshold, a distance score) shared by thousands of positions should move by $\sum v / \sum \lvert v\rvert$, not one full step by the sign of $\sum v$. The sign of a large sum amplifies any small bias: a 53/47 lean, invisible in any single batch, still drives the value to its limit over a run. With pure noise, full steps make it wander.
*Learned from:* distance scores that saturated so that 10 of 12 attention heads only read their own position; switch thresholds that wandered until stuck at 0% or 100%. → [[Binary attention]]

### 7. Scaling a vote must round symmetrically
`x >> k` rounds toward $-\infty$ and adds about $-0.5$ to every negative vote. Summed over many small votes, that bias can be larger than the signal.
*Learned from:* measured at 3× the true sum of the distance-score votes; it pushed every distance score down and made attention values nearly constant. → [[Binary attention]]

### 8. Votes from two paths must be on the same scale before they are added
Rescale to the receiving layer's own vote size.
*Learned from:* shortcut votes 50–200× larger than a layer's own, which made earlier transformer blocks learn only what the output wanted. → [[Binary residual connections]]

### 9. "Off" must be a true zero, not a constant pattern
In a binary network a constant bit pattern is a real input: the next layer learns it as a bias and comes to prefer it. To switch something off, exclude its bits from the pre-activation (and give their weights votes that cancel out on average).
*Learned from:* inputs switched off by setting them to all zeros, whose readers' weights became a bias that made "off" look better and better. → `BinaryLinear::preact_masked`

### 10. Measure before changing
Deterministic training (identical for any thread count), ablations by character kind, and per-head statistics made it possible to test explanations instead of guessing. Several fixes above came from a hypothesis that turned out wrong when measured, and a measurement that pointed to the real cause. → [[Reading a model with ablations]]
