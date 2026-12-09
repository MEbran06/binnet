---
title: Token embeddings
tags:
  - binnet
  - transformer
---

# Token embeddings

Each token is read by the network as a **code** of 512 bits: its embedding. Embeddings start as dense random codes ([[Encoding inputs as bits]]) and are then **learned**, like weights.

## A table trained by votes

The embedding table has one 512-bit row per token. Wherever a token's code is read, the layer reading it passes votes back to its input bits ([[Votes]]); those votes, for the code of the token at that position, are added to that token's row. The code is read in many places:

- the first block's attention (q, k, v) and mixing layer,
- every later block, which reads the token code again next to the previous block's output,
- the block MLPs and the last MLP,
- the output layer's direct input.

At the end of a batch, each embedding bit's summed vote moves a small saturating counter (−8…7) one step toward its sign; the bit is the counter's sign. The steps follow the [[Step-size schedule]].

**The first 64 bits never change.** They stay at their random start and act as a fixed identity for each token: however the other bits move, two tokens can never collapse into the same code.

## What the embeddings learn

After training, related tokens end up close in Hamming distance. Among the 448 learned bits (random codes differ in about half of them, ~224), for example:

| token | nearest tokens (bits apart) |
|---|---|
| `" my"` | `"My"` 110, `" thy"` 111, `"Thy"` 134, `" his"` 141 |
| `" your"` | `" our"` 124, `"Your"` 124, `" his"` 130, `" their"` 131 |
| `" is"` | `"Is"` 145, `" was"` 148, `" were"` 151, `" are"` 153 |

The table has discovered capitalization pairs, possessives and forms of *to be* purely from the votes of next-token prediction.

## Input codes and output codes are separate tables

The output scores every token against a code ([[Output codes and cross-entropy]]). The same table could serve both purposes (as "weight tying" does in float language models), but in the binary model that did much worse: **2.533 vs 2.387** bits per character on validation, mostly on characters inside words. So each token has an **embedding**, trained only by the network's reads, and a separate **output code**, trained only by the output's votes. Both start from the same random code.

## Width

512-bit codes did clearly better than 256; 768 gave only a moderate further gain, so 512 is the default.

> [!info] In the code
> `model.emb` (embeddings), `model.ocode` (output codes), counters `ecnt` / `ocnt` and `apply_emb` in `train_transformer.cpp`; `embfix = 64`.

Next: [[Binary attention]].
