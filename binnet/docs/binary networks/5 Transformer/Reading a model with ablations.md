---
title: Reading a model with ablations
tags:
  - binnet
  - transformer
  - analysis
---

# Reading a model with ablations

A score says how good a model is, not *how* it works. To see what each part contributes, we **ablate** it: replace its output bits with constants and measure how much worse the predictions get.

## The method

1. Run the model over the validation text and record, for every part, how often each of its output bits is on.
2. Replace the part's output with its **most common value** for every bit (a constant that carries no information about the input but keeps the downstream layers in their usual operating range).
3. Measure the increase in bits per character, split by **what kind of character is being predicted**:

| kind | share of characters | what it tests |
|---|---|---|
| inside a word | 23% | finishing a word that has started |
| word start | 61% | choosing the next word |
| after a line break | 8% | text structure: speaker names, line starts |
| other | 8% | punctuation, spaces |

Large numbers mean the part matters; numbers near zero mean the model doesn't rely on it.

The same tool ablates single **attention heads**, and describes each head: its share of weight by distance back, how many positions it effectively reads, whether position or content decides where it looks, and what is at the positions it reads (for example, how often a head attends to an earlier copy of the token that comes next).

> [!info] In the code
> `bnn-experiments/transformer/diag_parts.cpp`:
> `diag_parts model=FILE data=data/tinyshakespeare.txt [all=1]`. Read-only: it never changes the model.

## What a trained model looks like

The current 3-block model (40 epochs, validation 2.341 bits/char), increase in bits per character when a part is replaced:

| part | in-word | word start | after line break | other | **all** |
|---|---|---|---|---|---|
| attention, block 1 | +0.002 | −0.001 | −0.017 | +0.005 | −0.001 |
| MLP, block 1 | −0.081 | +0.052 | +0.189 | +0.514 | +0.070 |
| attention, block 2 | −0.000 | +0.025 | −0.010 | −0.099 | +0.006 |
| MLP, block 2 | −0.023 | +0.057 | +0.313 | +0.223 | +0.072 |
| attention, block 3 | +0.265 | −0.006 | +0.816 | +0.032 | +0.126 |
| last MLP | +0.249 | +0.209 | +0.434 | +0.483 | +0.259 |
| last block's output, direct to output | +0.062 | +0.036 | +0.221 | +0.297 | +0.078 |
| **current token's code, direct to output** | **+1.094** | +0.096 | +0.672 | +0.356 | **+0.394** |

What it says:

- **The current token is the strongest source.** Its direct path to the output is worth 0.39 bits per character overall and over a full bit inside words. Much of the prediction is "given this token, what usually follows".
- **The MLPs carry a lot**, especially the last one, and the block MLPs for punctuation and line structure.
- **Attention helps with structure, not word choice.** The last block's attention is worth 0.82 bits after line breaks (who speaks next, how a line starts) and 0.27 inside words. Its most valuable head reads the **previous token**. But at **word starts, 61% of all characters, no attention layer is worth more than 0.025 bits**: the model chooses the next word almost without using context.

That last point is the main gap between this model and float transformers of similar size; it is the subject of [[Open problems]].

## Why this matters for the theory

Ablations turned several vague hunches into measurable statements, and each design change since has been judged by them, not only by the final score: whether shortcuts made early blocks useful ([[Binary residual connections]]), whether a fix changed what heads attend to ([[Binary attention]]), and where the model still falls short.

Next: [[Results]].
