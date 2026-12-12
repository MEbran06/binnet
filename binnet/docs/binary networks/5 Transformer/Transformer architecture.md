---
title: Transformer architecture
tags:
  - binnet
  - transformer
---

# Transformer architecture

The binary transformer predicts the next token at every position of a window of **80 tokens**: the first 16 only provide context ("warm-up"), and the last 64 each get a loss. Every position is processed in parallel; there is no recurrence.

## Data flow

```mermaid
graph TD
    T[token at position t] --> E[embedding: 512 bits]
    E --> X1[block 1 input x_t]
    X1 --> A1[attention: 4 heads x 64 bits]
    X1 --> H1[mixing layer H: reads x_t, the heads and x_t-1 → 512 bits]
    A1 --> H1
    H1 --> M1[block MLP: 1024 hidden → 512 bits]
    M1 --> X2["block 2 input: block 1 output + token code (1024 bits)"]
    E -.-> X2
    X2 --> B2[block 2: same structure]
    B2 --> XL["last block: attention + mixing"]
    XL --> MLP[last MLP: 1024 hidden]
    MLP --> OUT["output layer: 512 integers y"]
    XL --> OUT
    E -.-> OUT
    OUT --> S["scores s_c = y · code_c + bias_c → softmax"]
```

### Per block

1. **Input** $x_t$: block 1 reads the token's embedding (512 bits). Every later block reads the previous block's 512 output bits **together with the token's code again** (1024 bits). Re-feeding the token code gives every block direct access to *which token this is*, next to what earlier blocks made of the context.
2. **Attention**: 4 heads of 64-bit q/k/v ([[Binary attention]]) → 256 bits.
3. **Mixing layer** $H$: a binary layer reading $[x_t;\, a_t;\, x_{t-1}]$ → 512 bits. It combines the current position with what the heads brought in and with the previous position's block input (a *token shift*, as in the RWKV models); it plays the role of a float transformer's output projection *and* the residual addition.

> [!success] Token shift: the previous position, delivered whole
> A float readout on a frozen model showed that the attention heads deliver the previous token poorly: given the true previous token, the readout predicted inside words at 2.09 bits/char; given what the heads delivered, at 2.37. Feeding $x_{t-1}$ straight into $H$ costs 15% more weights and improved validation from 2.342 / 2.346 to 2.302 / 2.303 (two seeds each, 3 blocks, 20 epochs; seed noise about 0.004). The gain is mostly inside words (2.69 → 2.59) and on punctuation (2.82 → 2.72); word starts move little (2.08 → 2.07). The votes on the shifted part go back to position $t-1$.
4. **Block MLP**: a hidden layer of 1024 binary neurons reading $[H \text{ output};\,\text{token code}]$, then a layer back to 512 bits that also reads the MLP's own input (a skip connection, so the MLP can pass its input through).

### Output

The last block's MLP hidden layer (1024) feeds the **output layer**, which reads $[\text{MLP};\, h_t;\, \text{token code}]$ (fan-in 2048) and outputs 512 **integers** $y$, its pre-activations. Every token $c$ is scored by $s_c = \sum_b y_b\,e_{cb} + \text{bias}_c$ against its own output code, followed by a softmax ([[Output codes and cross-entropy]]).

Note the **direct path** from the token code to the output: the model can predict from the current token alone, and the blocks add context on top. Ablations show how much each path contributes ([[Reading a model with ablations]]).

## Layer types and their training rules

| layer | selection | thresholds | updates |
|---|---|---|---|
| q, k, v, mixing, MLP layers | surrogate | Balance | batched majority ([[Batched votes for shared weights]]) |
| output layer | every voted output, with probability $\lvert v\rvert/64$ | ErrorDriven | per vote, collected as net steps per batch |
| embeddings, output codes | — | — | int8 counters, sign of summed votes |
| distance scores | — | — | one step by the sign of the summed votes |
| token biases | — | — | cross-entropy gradient, averaged per batch |

## Size

With 3 blocks: about **9.96 million binary weights (1.2 MB of bits)**. The model file, which also holds the embeddings, output codes, biases, distance scores and the tokenizer, is about 1.56 MB. Inference uses XOR, popcount, integer additions and shifts; only sampling a token from the final scores uses an exponential.

> [!info] In the code
> `bnn-experiments/transformer/train_transformer.cpp` (training), `model.hpp` (model file and integer-only forward pass), `generate.cpp` (text generation). Options `blocks=`, `hidden=`, `heads=`, `adim=`, `omlp=`, `ebits=`, `vocab=` set the sizes; defaults: 2 blocks, 512 hidden, 4 heads, 256 attention bits, 1024 MLP, 512-bit codes, 2048 tokens.

Next: [[Data-parallel training]].
