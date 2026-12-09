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
| counting: previous token | — | 2.541 | |
| 2 blocks | 15 | 2.351 | 2.592 |
| 3 blocks | 40 | 2.294 | 2.523 |
| 3 blocks | 80 | 2.287 | 2.508 |
| **3 blocks, current code** | 40 | **2.341** | **2.550** |

The first three runs used the code before two attention-training fixes (symmetric rounding of scaled votes, and distance scores that move by agreement; see [[Binary attention]]). Those fixes are correct and change what the attention heads learn, but the current code's single run scores about 0.03–0.05 higher. We have not yet measured how much a single run varies with the random seed, so differences of that size between single runs should not be over-read.

What every version shows:

- The model beats the previous-token baseline by about 0.2–0.25 bits per character: it uses more than the last token.
- More blocks help (2 → 3), and training past ~40 epochs adds very little ([[Step-size schedule]]).

## Compared with a float transformer

nanoGPT, Andrej Karpathy's minimal GPT, was trained on the same text with its small CPU configuration (about 0.8 million float32 parameters). Scored on nanoGPT's own validation span (the last 10% of the text) in bits per character:

| model | bits/char on nanoGPT's validation span | size |
|---|---|---|
| nanoGPT, small CPU config | about 2.15–2.20 | 3.2 MB of float32 weights (9 MB checkpoint) |
| binary transformer, 2 blocks | 2.46 | about 1 MB model file |
| binary transformer, 3 blocks | 2.40 | 1.2 MB of weight bits (1.56 MB model file) |

(binary results from the earlier code version.)

The float model is still about 0.2 bits per character better. The binary model's weights are about 2.7× smaller than nanoGPT's, trains without any floating-point arithmetic, and runs inference with XOR, popcount and integer additions. Per [[Reading a model with ablations]], most of the gap is at **word starts**, where the binary model barely uses context; closing it is the main open question ([[Open problems]]).

## Earlier milestones

| task | model | result |
|---|---|---|
| MNIST digits | binary MLP 2352–1024–1024–40 | **96.87%** test, 433 KB ([[MNIST classifier]]) |
| CIFAR-10 photos (10k images, 10 epochs) | 5 binary convolutions + 1 fully connected | 47.8% test ([[Binary convolutions]]) |
| delay task | binary RNN | 98.2% at 4 steps, 55.6% at 6 ([[Recurrent networks with votes]]) |
| next character | binary RNN, 512-bit state, 64-bit output codes | 30.0% test accuracy |
