---
title: Output codes and cross-entropy
tags:
  - binnet
  - sequences
---

# Output codes and cross-entropy

Predicting the next character or word is classification with many classes of very unequal frequency, and the answer is a *probability distribution*, not a single right class. Two steps turned the [[Class codes]] idea into something that works there.

## Step 1: a code per class, every bit a fair question

With one block of bits per class, a block learns to light up only when its class is *more likely than not*. In text that almost never happens: even the most likely next character usually has well under 50% probability. Most blocks learn to stay off.

Instead, give every class a **code** of many bits (64 for characters), spread over all output bits, and predict the class whose code is nearest to the output. Now each output bit asks a question like "is the next character one of this half of the alphabet?", which is a roughly 50/50 question, and every bit learns. In the character RNN this raised test accuracy from **26.2%** (4-bit blocks) to **30.0%** (64-bit codes).

## Step 2: score every class, and use the cross-entropy gradient

Picking the nearest code throws away *how* near. The transformer's output keeps it.

The last layer outputs $D$ **integers** $y_b$ (its pre-activations, not their signs). Class $c$ has an output code $e_c \in \{-1,+1\}^D$ and an integer bias $b_c$, and its score is

$$
s_c = \sum_{b=1}^{D} y_b\, e_{cb} + b_c
$$

a dot product of the integer outputs with the class's $\pm 1$ code. The probability of class $c$ is a softmax with a fixed temperature $\tau$:

$$
P(c) = \frac{e^{s_c/\tau}}{\sum_{c'} e^{s_{c'}/\tau}}
$$

The temperature is set by the scale of the scores: $\tau = \sqrt{D \cdot \text{fan-in}}$ (1024 for $D = 512$ and fan-in 2048). The read-out temperature used for reporting is then chosen on validation data.

**Training follows the cross-entropy gradient exactly**, written as votes:

| what | vote | meaning |
|---|---|---|
| output $y_b$ | $64\,\big(e_{\text{true},b} - \bar e_b\big)$, where $\bar e_b = \sum_c P(c)\,e_{cb}$ | push $y_b$ toward the true code's bit, away from the model's average bit |
| code $e_c$ | $\big(\mathbb 1[c = \text{true}] - P(c)\big)\, y$ | move the true class's code toward $y$, likely wrong classes away |
| bias $b_c$ | $\mathbb 1[c = \text{true}] - P(c)$ | |

These are the derivatives of $-\log P(\text{true})$ with respect to $y$, $e_c$ and $b_c$. The vote on $y_b$ is computed in fixed point, so it is exact and identical on every machine. The output layer trains each voted output with probability $\lvert v\rvert / 64$, so outputs that matter more train more often, and their votes to the layer below are weighted the same way ([[Votes]]).

The codes are learned too: each code bit has a small saturating counter that steps toward the sign of its summed votes. The codes start random.

> [!important] Output codes separate from input codes
> In the transformer, each token has its own **output code**, separate from the **embedding** that the network reads as input (see [[Token embeddings]]). Sharing one table for both did much worse: 2.533 vs 2.387 bits per character on validation, mostly inside words.

## Measuring in bits per character

Because the output is a probability, prediction quality is measured as **cross-entropy in bits**: $-\log_2 P(\text{true})$ averaged over the text. Dividing by the number of characters gives **bits per character**, which compares across models with different tokenizations (see [[Tokens and bits per character]]). Lower is better. For reference points on Tiny Shakespeare, see the counting baselines in [[Tokens and bits per character]].

Next part: [[Tokens and bits per character]].
