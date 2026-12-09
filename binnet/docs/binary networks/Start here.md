---
title: Binary networks — start here
tags:
  - binnet
  - index
---

# Binary networks — start here

This vault explains **binnet**, a library of *fully binary* neural networks, and the theory behind it, from a single binary neuron up to a binary transformer that writes Shakespeare-like text.

"Fully binary" means three things at once:

1. **Weights are single bits** (+1 or −1). No floating-point weights exist anywhere, not even hidden ones during training.
2. **Activations are single bits.** Every neuron outputs +1 or −1.
3. **Training uses only bits and small integers.** There is no backpropagation of real-valued gradients. Instead, layers pass *votes* (small integers) backwards, and each weight bit keeps a small *counter* that decides when the bit flips.

The goal is a network that can be trained on an ordinary PC and run on a microcontroller (the ESP32) using nothing but XOR, popcount and integer comparisons.

> [!abstract] The one-paragraph version
> A binary neuron computes "how many of my inputs agree with my weights", compares it with a threshold, and outputs one bit. To train it, the layer above tells each neuron which value it *should* have had (a vote). A neuron close to its threshold is cheap to flip, so it is the one that learns: each of its weight bits is nudged toward agreeing with the input when the neuron should be on, and toward disagreeing when it should be off. Each nudge moves a small saturating counter, and the weight flips only when the counter crosses its midpoint. The same votes are passed down to the layer below through the weights, exactly where float backprop would pass a gradient. Everything else in this vault is built from that idea.

## Reading path

The notes are meant to be read in order; each one only uses ideas from the notes before it.

### 1. Foundations — one layer, trained with votes
1. [[The binary neuron]] — XNOR-popcount, the pre-activation, the threshold
2. [[Encoding inputs as bits]] — thresholds, thermometer codes, dense random codes
3. [[Votes]] — the binary replacement for a gradient
4. [[Choosing which neurons to train]] — the window and the surrogate gradient
5. [[Counter optimizer]] — how a weight bit learns without a float
6. [[Thresholds]] — the binary bias and the binary batch norm
7. [[The training step]] — forward, loss, backward, put together

### 2. Classification — the first working network
8. [[Class codes]] — several output bits per class, and a balanced loss
9. [[MNIST classifier]] — 96.87% test accuracy with a 433 KB model
10. [[Running on the ESP32]] — model files, flash, and XOR + popcount on a microcontroller

### 3. Shared weights
11. [[Batched votes for shared weights]] — the single most important training rule after the counter
12. [[Binary convolutions]] — kernels, OR-pooling, transposed votes
13. [[Binary residual connections]] — a shortcut as a pull toward the input bit

### 4. Sequences
14. [[Recurrent networks with votes]] — backpropagation through time with votes
15. [[Output codes and cross-entropy]] — scoring many classes against learned codes

### 5. The binary transformer
16. [[Tokens and bits per character]]
17. [[Token embeddings]]
18. [[Binary attention]]
19. [[Transformer architecture]]
20. [[Data-parallel training]]
21. [[Step-size schedule]]
22. [[Reading a model with ablations]]
23. [[Results]]

### Cross-cutting
- [[Design principles]] — rules we learned the hard way, each traced to the problem that taught it
- [[Open problems]] — where the theory currently stops
- [[Glossary]]

## Where things live in the code

| Folder | Contents |
|---|---|
| `binnet/include/binnet/` | inference: bit vectors, linear and convolution layers, class codes, model files |
| `binnet/include/binnet/train/` | training only (PC): votes, counters, thresholds, layer trainers, schedules |
| `bnn-experiments/` | the experiments: MNIST MLP, CNN, RNN, transformer |
| `neuralnet_example/` | ESP32 firmware that runs a trained MNIST model |
