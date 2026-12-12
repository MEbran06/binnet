---
title: Results
tags:
  - binnet
  - transformer
  - results
---

# Results

All transformer results are on Tiny Shakespeare in **bits per character** (lower is better), with the 2048-token BPE vocabulary ([[Tokens and bits per character]]).

## The binary transformer

| model | epochs | validation | test |
|---|---|---|---|
| counting: token frequencies | — | 3.326 | |
| counting: previous token (the trainer's simple estimate) | — | 2.541 | |
| counting: Kneser–Ney bigram, same tokens | — | 2.308 | |
| counting: Kneser–Ney trigram / 5-gram, same tokens | — | 2.083 / 2.073 | |
| 2 blocks (early code) | 15 | 2.351 | 2.592 |
| 3 blocks (early code) | 40 | 2.294 | 2.523 |
| 3 blocks (early code) | 80 | 2.287 | 2.508 |
| 3 blocks, agreement-share distance steps | 40 | 2.341 | 2.550 |
| 3 blocks, sign-step distance scores | 40 | 2.322 | 2.538 |
| 3 blocks, sign-step distance scores, seeds 1 / 2 | 20 | 2.342 / 2.346 | 2.554 / 2.571 |
| **3 blocks, current code** (+ token shift), seeds 1 / 2 | 20 | **2.302 / 2.303** | **2.511 / 2.515** |

The early runs predate the symmetric rounding of scaled votes ([[Binary attention]]). **Seed variation:** two 3-block, 20-epoch runs differing only in the seed score 2.342 / 2.346 on validation and 2.554 / 2.571 on test, so validation differences under about 0.01 and test differences under about 0.035 are noise. Validation is the steadier measure. Twenty epochs reach within about 0.02 of forty, so 20-epoch pairs are the standard comparison. The token shift ([[Transformer architecture]]) is the first change since the early runs that beats the seed noise by a wide margin (about 0.04 on validation, 0.05 on test).

What the comparisons show:

- **Against a properly smoothed counter the binary model is not yet ahead.** The trainer's built-in previous-token estimate is badly smoothed; a Kneser–Ney bigram on the same tokens scores 2.308, and a trigram 2.083. The binary model's advantage over the simple estimate (0.2 bits/char) is mostly the smoothing.
- **Most of the binary model's shortfall against the trigram is inside words**, and it fits even the training text worse than a bigram counter there: a learning problem, not overfitting.
- More blocks help (2 → 3), and training past ~40 epochs adds very little ([[Step-size schedule]]).

## How much context the model uses

The fair yardstick is a float model of similar size: how much does it gain from context, per kind of position, and what share of that does the binary model capture? nanoGPT's gain is measured by cutting its context at token boundaries (current token only vs full context). The binary model's is measured by ablation, with self-reading heads kept (test, bits/char):

| position | nanoGPT's context gain | binary, agreement steps | binary, current code |
|---|---|---|---|
| word start | 0.125 | 0.052 | 0.073 |
| inside a word | 0.554 | about 0 | 0.229 |
| after a line break | 0.617 | (over 100%) | 0.623 |
| all | 0.310 | 0.136 (44%) | 0.164 (53%) |

The ablation numbers overstate word starts: a direct test (does the prediction shift the way the previous token says it should?) gives a correlation of only 0.06–0.08 there, against 0.56–0.77 after line breaks. **Word starts are where the binary model uses no real context**, and they are the largest share of the gap to nanoGPT.

Depth matters for this: retrained with 1, 2 and 4 layers, nanoGPT gains 0.051, 0.086 and 0.125 at word starts from context, and only the 4-layer model gets much from beyond the previous token.

## Compared with a float transformer

nanoGPT, Andrej Karpathy's minimal GPT, was trained on the same text with its small CPU configuration (about 0.8 million float32 parameters). Scored on nanoGPT's own validation span (the last 10% of the text) in bits per character:

| model | bits/char on nanoGPT's validation span | size |
|---|---|---|
| nanoGPT, small CPU config (4 layers) | 2.147 | 3.2 MB of float32 weights (9 MB checkpoint) |
| nanoGPT, 2 layers / 1 layer | 2.229 / 2.305 | |
| Kneser–Ney 5-gram on the binary model's tokens | 2.232 | |
| binary transformer, 2 blocks | 2.46 | about 1 MB model file |
| binary transformer, 3 blocks | 2.40 | 1.2 MB of weight bits (1.56 MB model file) |

(binary results from the earlier code version.)

The float model is still about 0.25 bits per character better. The binary model's weights are about 2.7× smaller than nanoGPT's, trains without any floating-point arithmetic, and runs inference with XOR, popcount and integer additions. The largest share of the gap (about 41%) is at **word starts**, where the binary model uses no real context; closing it is the main open question ([[Open problems]]).

## Earlier milestones

| task | model | result |
|---|---|---|
| MNIST digits | binary MLP 2352–1024–1024–40 | **96.87%** test, 433 KB ([[MNIST classifier]]) |
| CIFAR-10 photos (10k images, 10 epochs) | 5 binary convolutions + 1 fully connected | 47.8% test ([[Binary convolutions]]) |
| delay task | binary RNN | 98.2% at 4 steps, 55.6% at 6 ([[Recurrent networks with votes]]) |
| next character | binary RNN, 512-bit state, 64-bit output codes | 30.0% test accuracy |
