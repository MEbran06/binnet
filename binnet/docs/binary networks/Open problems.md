---
title: Open problems
tags:
  - binnet
  - open
---

# Open problems

Where the theory currently stops. These are not failures to document but the questions the next work should answer.

## Context barely helps choose the next word

At word starts, 61% of all characters, removing any attention layer changes the prediction by at most a few hundredths of a bit per character ([[Reading a model with ablations]]). The model picks words mostly from the current token and from how common words are. A float transformer of similar size uses context here, and that is most of the remaining gap ([[Results]]).

## Content heads find the right positions, then lose them

Heads that attend by content do find useful positions: in the current model, three heads put 9–10% of their weight on earlier positions holding the very token that comes next, about 5× what position alone would give. But the same heads put about 70–80% of their weight on newlines, commas and colons, and their output is a **weighted majority vote** ([[Binary attention]]). Once the frequent punctuation holds more than half the weight, every output bit takes its value and whatever else the head found is erased. Their outputs are 83–93% constant, and removing them costs nothing.

In a float transformer the same "attention sink" is harmless: the output is a weighted *average*, so a 9% weight still passes 9% of a vector, and the sink's value is learned to be near zero. A binary majority is winner-take-all.

## Votes on a head's output may not credit useful context

A layer's votes on its inputs depend only on its weights and its targets ([[Votes]]); they don't account for what its other inputs already provide. A head that copies information the mixing layer already gets from the current token is rewarded as much as one that brings in something new. Float gradients, by contrast, are residual: once a path explains something, other paths get little gradient for it. This may be why heads drift toward cheap, redundant behaviour. It is a hypothesis; the mechanism has not been measured yet.

## Options that work mechanically but have not improved the score

- **Shortcuts** (`resid=S`) make every block of a deep stack useful, but move attention's work between blocks rather than adding to it ([[Binary residual connections]]).
- **Per-head gates** (`gate=1`): a binary switch per head and position, after gated attention in float transformers (Qiu et al., NeurIPS 2025). They remove the newline/comma sinks, but have not yet made heads carry word-level context. Building them taught [[Design principles]] 6 and 9.

Both stay as options, off by default.

## Run-to-run variation

All comparisons so far are single runs. How much a score moves with the random seed is unknown, so differences of a few hundredths of a bit per character between two runs are not yet reliable evidence.
