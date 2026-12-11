---
title: Open problems
tags:
  - binnet
  - open
---

# Open problems

Where the theory currently stops. These are not failures to document but the questions the next work should answer.

## Word starts get nothing from context

At word starts (61% of characters) the binary model's prediction does not move the way the earlier tokens say it should (correlation 0.06–0.08 with what a trigram would add, against 0.56–0.77 after line breaks, where the model does use context). A float model of similar size gains 0.125 bits/char there ([[Results]]). What is known:

- **The information is fetched.** A distance-1 head carries the previous token almost perfectly at word starts (decodable 89–95% of the time).
- **The output codes could express its effect.** Fitting the best output vector per (current, previous) context with the existing codes recovers about half of what a trigram adds at word starts, on held-out text.
- **The network never forms the combination.** Feeding the heads' bits directly to the last layers, or adding their elementwise product with the current token's code, changes nothing. Training separate heads only on word-start votes makes them look far back, but what they fetch is still unused.
- **It needs depth.** Even nanoGPT gets most of its word-start gain only with 2 or more layers, so tests of word-start fixes must use at least 2 blocks.

## The output layer ends far from what its inputs allow

On the final, frozen features of an attention-free model, a freshly trained binary output layer (same codes, same biases) reaches 2.54 on test, against 2.67 for the jointly trained one. Binary precision is not the limit (a float layer does no better), nor is the counter's state (8-bit counters with unbiased rounding match a float shadow). The gap comes from training jointly with features that keep moving. A short final phase that trains only the output layer is being tested.

## Heads find positions through H, then H loses them

The mixing layer H keeps only 11–32% of the previous token's identity that a head delivers (decodable 0.9 at the head, 0.1–0.3 after H). Bypassing H did not help (see above), so the loss in H is not the whole story, but it means the heads' context reaches the output weakly.

## Options that work mechanically but have not improved the score

- **Shortcuts** (`resid=S`) make every block of a deep stack useful, but move attention's work between blocks rather than adding to it ([[Binary residual connections]]).
- **Per-head gates** (`gate=1`): a binary switch per head and position, after gated attention in float transformers (Qiu et al., NeurIPS 2025). They remove the newline/comma sinks, but have not yet made heads carry word-level context. Building them taught [[Design principles]] 9.

Both stay as options, off by default.

## Run-to-run variation

Two 2-block runs that differ only in the seed differ by 0.017 on test and 0.028 on validation. A 3-block seed pair has not been run; differences under about 0.03 between single runs are not evidence.
