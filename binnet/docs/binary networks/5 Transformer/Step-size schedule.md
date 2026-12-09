---
title: Step-size schedule
tags:
  - binnet
  - transformer
  - training
---

# Step-size schedule

Float training lowers its learning rate over time: large steps to make progress, small steps to settle. The binary model does the same with a single **rate factor** $r \in [0, 1]$ that the schedule sets batch by batch, and that scales every learned part:

| part | how $r$ enters |
|---|---|
| weight counters | each step happens with probability $r / 2^{\text{lr}}$, in units of 1/256 (the smallest real step is 1/256 of a full one) |
| output layer | same, with its own base rate |
| embeddings, output codes, distance scores | updated every $1/r$ batches |
| token biases | change scaled by $r$ |

## Linear decay to zero

The default schedule is a straight line from full steps to none over exactly the planned number of epochs:

$$
r_b = 1 - \frac{b}{B} \qquad \text{at batch } b \text{ of } B
$$

Decaying all the way to zero ("D2Z") is the schedule recommended for language-model training in recent work (*Straight to Zero*, ICLR 2025), and it matches what we see: the largest improvements of a run come in its last epochs, when the steps become small and the counters settle on the evidence they have accumulated. A typical run improves by 0.1–0.2 bits per character over its last quarter.

## How long to train

Because the decay is tied to the planned length, a longer plan also keeps steps large for longer. In practice the final score depended surprisingly little on length beyond a point: with 3 blocks, 40 epochs reached 2.294 and 80 epochs 2.287 bits per character on validation (earlier code version, see [[Results]]). Most of what the model can learn with its current design, it learns in the first few dozen epochs.

> [!info] In the code
> `binnet/train/schedule.hpp`: `Schedule` with `rate()`, `step()`, `epoch_end()`, `done()`; `LinearToZero` is the default (`sched=linear`).

Next: [[Reading a model with ablations]].
