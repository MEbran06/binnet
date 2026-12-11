---
title: Data-parallel training
tags:
  - binnet
  - transformer
  - training
---

# Data-parallel training

The transformer trains on **batches of 16 sequences**. Within a batch the weights are frozen; at its end all the batch's votes are added up and applied at once. This is the shared-weight rule ([[Batched votes for shared weights]]) and also what makes multi-core training exact.

## How a batch runs

1. The batch's sequences are split over the CPU threads. Each thread has its own **trainer set**: for every layer, a record of which rows were trained, toward which target, at which positions, with which inputs. Nothing changes the weights during the batch, so every thread sees exactly the weights every other thread sees.
2. At the batch end, the records are **counted**: for every weight, how many trained positions wanted it to be 1 and how many wanted 0. The counting is bit-sliced and split by rows over all threads.
3. Each **batched** layer moves every weight one counter step toward its majority.
4. Each **immediate** layer (the output layer) would normally have stepped after every vote. Instead, with $u$ votes for 1 and $n-u$ for 0 over the batch, its counter takes $\lvert 2u - n\rvert / G$ steps toward the winner for a batch of $G$ sequences. The fraction becomes one more step with that probability, so the expected number of steps is exact. (Rounded down, every net count below $G$ was lost each batch: a bias against rare outputs and weak signals.)
5. **Thresholds** and other per-step changes are **averaged over the batch**: each moves by its collected change divided by $G$, with the remainder carried over.
6. Embedding, output-code, distance-score and bias votes are applied once from their batch sums.

> [!warning] Why per-step changes must be averaged
> A threshold normally takes a small step after every training step, with feedback in between: by the next step it already fires a bit differently. In a batch, all those small steps are computed against the same frozen threshold and land together, with no feedback between them. Summed, they overshoot, and thresholds swung between "always fires" and "never fires". Averaged over the batch, they behave like a single well-informed step. See [[Design principles]].

## Identical results for any number of threads

Each sequence draws its random numbers from its own stream, seeded by *(seed, epoch, sequence index)*, and each weight row's update draws from a stream seeded by *(batch, layer, row)*. Which thread trains which sequence therefore never matters, and all sums are of integers. **The result is bit-for-bit identical for any thread count.** A run on an 8-thread laptop and on a 2-core server produce the same model, which makes every experiment exactly reproducible and diagnostics comparable across machines.

## Batch size: more updates win

Smaller batches gave better models, down to a limit:

- 16 sequences per batch did better than the earlier default of 32, and 64 did not help;
- at 8, updates became too noisy and results got worse.

A larger batch averages each update over more evidence, but gives fewer updates per epoch. As in float training, the number of updates mattered more than how clean each one was, until noise took over.

> [!info] In the code
> `SharedLinearTrainer` deferred mode (`set_deferred`, `absorb`, `apply_deferred`, `copy_transposed_from`) in `binnet/train/shared_linear_trainer.hpp`; the batch loop and merge in `train_transformer.cpp`; `ThreadPool` in `binnet/train/thread_pool.hpp`.

Next: [[Step-size schedule]].
