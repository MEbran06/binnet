---
title: Glossary
tags:
  - binnet
  - glossary
---

# Glossary

**Ablation** — replacing a part's output bits by their most common values to measure how much the model relies on it. [[Reading a model with ablations]]

**Active output** — an output neuron selected for training on this step, with a target value. [[Choosing which neurons to train]]

**Balance (thresholds)** — the hidden-layer threshold rule that keeps each neuron firing about half the time; the binary batch norm. [[Thresholds]]

**Batched update** — counting a shared weight's votes over a batch and taking one majority step. [[Batched votes for shared weights]]

**Bits per character** — cross-entropy of the model's predictions in bits, per character of text. [[Tokens and bits per character]]

**BPE** — byte-pair encoding, the tokenizer: frequent adjacent pieces merged into tokens. [[Tokens and bits per character]]

**Class code** — a block of 4 output bits per class for classification. [[Class codes]]

**Counter** — the 8-bit saturating integer behind each weight bit; the weight is its top bit. [[Counter optimizer]]

**Distance score** — a learned score per attention head and distance back, the model's only position information. [[Binary attention]]

**Embedding** — a token's learned input code (512 bits). [[Token embeddings]]

**ErrorDriven (thresholds)** — the output-layer threshold rule that moves thresholds toward the targets; the binary bias update. [[Thresholds]]

**Immediate update** — a layer that steps on every vote instead of per batch (the output layer). [[Batched votes for shared weights]]

**Mixing layer** — the binary layer after attention that reads the block input and the heads' outputs. [[Transformer architecture]]

**Output code** — a token's learned code that the output scores against; separate from its embedding. [[Output codes and cross-entropy]]

**Pre-activation** — the integer $\sum w x - \theta$ before the sign; how far a neuron is from flipping. [[The binary neuron]]

**Rate factor** — the schedule's multiplier, from 1 down to 0, on every kind of update. [[Step-size schedule]]

**Shortcut** — a $\pm s$ pull toward an input bit, the binary residual connection. [[Binary residual connections]]

**Surrogate selection** — choosing neurons to train with probability $\propto \operatorname{sech}^2(\text{pre}/W) \times$ vote strength. [[Choosing which neurons to train]]

**Thermometer code** — several bits per pixel, one per brightness cut-point. [[Encoding inputs as bits]]

**Vote** — an integer per bit: sign = the value it should have, size = how strongly. The binary gradient. [[Votes]]

**Window (selection)** — training only neurons within $2\sqrt{\text{fan-in}}$ of their threshold. [[Choosing which neurons to train]]

**XNOR-popcount** — the binary dot product: $n - 2\,\text{popcount}(w \oplus x)$. [[The binary neuron]]
