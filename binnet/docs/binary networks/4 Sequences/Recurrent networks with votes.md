---
title: Recurrent networks with votes
tags:
  - binnet
  - sequences
---

# Recurrent networks with votes

A recurrent network reads a sequence one symbol at a time and keeps a **state** that summarizes what it has seen. In binnet the state is a bit vector, and the simplest cell (Elman) is one binary layer reading the previous state and the current input:

$$
h_t = \operatorname{sign}\!\big(W\,[h_{t-1};\,x_t] - \theta\big)
$$

The same $W$ is used at every step, so it is a shared-weight layer ([[Batched votes for shared weights]]).

## Backpropagation through time, with votes

Training runs the whole sequence forward, keeping every step's inputs and pre-activations, then walks backwards from the last step:

1. The votes on $h_t$ are the votes coming back from step $t+1$, plus the output layer's votes if step $t$ has a loss.
2. The cell turns them into votes on its input $[h_{t-1}; x_t]$ exactly as any layer does ([[Votes]]).
3. The $h_{t-1}$ part becomes the incoming votes of step $t-1$.

Weight votes are added up over all steps of a batch of 32 sequences before any weight moves. Votes passed back through the cell to the previous state are divided by a small constant (4 by default) before they are added to that step's other votes.

## How far back does the signal reach?

A **delay task** measures it directly: the input is a stream of random digits, and at each step the network must output the digit it saw $d$ steps ago. Test accuracy (chance 10%):

| delay $d$ | trained cell | frozen random cell |
|---|---|---|
| 3 | 99.9% | 15.6% |
| 4 | 98.2% | 13.0% |
| 6 | 55.6% | 15.8% |
| 8 | 11.6% | 10.5% |

Measured directly, the votes on the state keep about the same size at every distance (about 2.3 per bit from 0 to 47 steps back): they neither explode nor vanish. But beyond ~6 steps they no longer carry useful information. Two choices were essential to reach that far:

- **Batched updates.** Updating after every step instead of per batch failed already at $d = 2$.
- **Dense random input codes** instead of one-hot. One-hot inputs cut the reach to about 4 steps ([[Encoding inputs as bits]]).

## Next-character prediction

On Tiny Shakespeare (65 characters; 90% train, 5% validation, 5% test), a 512-bit recurrent state predicted the next character with **30.0%** test accuracy, using a learned 64-bit code per character for the output ([[Output codes and cross-entropy]]). Counting the most likely next character after the last 1–4 characters gets 27–53% on the same text, so the binary RNN was still well short of what context can give.

## A lesson that led to attention

A plain binary MLP that reads the last $k$ characters directly ("window MLP") did *better* with 2 characters (33.0%) than with 8 (30.0%). More context made it worse. The reason is specific to binary weights: **a binary weight cannot be zero**. Every input bit adds exactly $\pm 1$ to every neuron, so the many bits that are irrelevant to a neuron add noise that drowns the few relevant ones. A float network can learn near-zero weights for irrelevant inputs; a binary layer has to *select* its inputs some other way.

That is exactly what **attention** does: it chooses which positions to read, instead of reading them all through fixed weights. It is the reason the sequence work moved to the [[Binary attention|binary transformer]].

> [!info] In the code
> `BinaryRNN` (`binnet/recurrent.hpp`), `RecurrentTrainer` (`binnet/train/recurrent_trainer.hpp`), experiment `bnn-experiments/rnn/train_rnn.cpp` (`task=delay`, `task=text`).

Next: [[Output codes and cross-entropy]].
