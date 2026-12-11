---
title: Binary attention
tags:
  - binnet
  - transformer
---

# Binary attention

Attention lets the model, at position $t$, *choose* which earlier positions to read. That is exactly what a binary layer cannot do on its own: its weights cannot be zero, so it cannot ignore irrelevant inputs (see the window-MLP lesson in [[Recurrent networks with votes]]). Attention selects positions by their content instead.

Everything below is per **head**; the model has 4 heads of 64 bits per block.

## Forward

**Queries, keys and values** are binary layers on the block's input $x_t$:

$$
q_t = \operatorname{sign}(W_q x_t), \quad k_t = \operatorname{sign}(W_k x_t), \quad v_t = \operatorname{sign}(W_v x_t) \qquad (64 \text{ bits each})
$$

**Scores.** Position $t$ scores every earlier position $u \le t$ (causal) by agreement of query and key, plus a learned score for the distance:

$$
s(t,u) = \underbrace{q_t \cdot k_u}_{\text{XNOR-popcount},\;-64\ldots64} \;+\; \text{rel}[t-u]
$$

The distance scores $\text{rel}[d]$ (one per head and distance, within $\pm 64$) are the model's **only** sense of position: there are no position codes on the inputs, as in T5-style relative attention. They let a head prefer, say, the previous token, independently of content.

**Weights: a softmax made of powers of two.** Let $s_\text{max}$ be the best score at $t$. Position $u$ gets weight

$$
w_u = 2^{\,7 - \lfloor (s_\text{max} - s_u)/\tau_a \rfloor}, \qquad w_u = 0 \text{ when the exponent would go below } 0
$$

with $\tau_a = 4$ for 64-bit heads (it scales like $\sqrt{\text{head bits}}$, the spread of random scores). The best position gets $2^7 = 128$; every 4 points lower halves the weight; positions more than 32 points below the best get nothing. This is $e^{s/\tau}$ rounded to powers of two: a softmax that needs only shifts.

**Output: a weighted majority of the values.** Each output bit is the sign of the weighted vote of the attended values:

$$
a_t[b] = \operatorname{sign}\Big(\sum_u w_u\,(2v_u[b]-1)\Big)
$$

The 4 heads' 64-bit outputs side by side form the attention output $a_t$, which the block's mixing layer reads together with $x_t$ ([[Transformer architecture]]).

## Backward

The mixing layer passes votes to $a_t$ ([[Votes]]). From there:

1. **Which output bits can change.** A bit of $a_t$ only flips if its weighted majority is close, so each vote is weighted by $\operatorname{sech}^2\big(\text{acc}/\sqrt{\textstyle\sum w^2}\big)$, the surrogate of [[Choosing which neurons to train]] applied to the majority.
2. **Values.** Each attended value $v_u$ receives the votes on $a_t$ in proportion to its weight $w_u$, then trains $W_v$ like any layer.
3. **Scores: the softmax gradient.** How well does value $u$ match what $a_t$ should be? Its *alignment* is $A_u = \sum_b g_b\,(\pm v_u[b])$, the votes $g_b$ on $a_t$ signed by $u$'s bits. The softmax gradient raises the scores of positions that align better than the weighted average:
   $$\Delta s(t,u) \propto p_u\,(A_u - \bar A), \qquad p_u = w_u / \textstyle\sum w$$
4. **Queries and keys.** A score vote on $(t,u)$ becomes votes on $q_t$ (agree more with $k_u$) and on $k_u$ (agree more with $q_t$), which train $W_q$ and $W_k$.
5. **Distance scores.** $\text{rel}[d]$ collects the score votes of every pair at distance $d$ (see below).

## Two training details that matter

> [!important] Distance scores move one step by the sign of their summed votes
> One $\text{rel}[d]$ is shared by thousands of pairs per batch; each batch it moves one step (1/8 score unit) by the sign of their summed votes. An early version of this rule ended with 10 of 12 heads at the maximum bonus for distance 0, reading only their own position. That was blamed on the sign rule and replaced by a step of $\sum v / \sum \lvert v\rvert$, but the cause was the rounding bias described next. Under the agreement-share step the scores stayed within a few units of 0: no head learned to read the previous token. With symmetric rounding and the sign step, 1-block models grow heads that put 55–80% of their weight on the previous token, attention contributes about 3× as much (0.08 vs 0.03 bits/char), and no head saturates at distance 0. In a 3-block model one last-block head does sit at the distance-0 cap, but it is a *feature head*: forcing it to read only its own position changes nothing (2.537 vs 2.538), so it computes extra features of the current token, not context. See [[Design principles]].

> [!important] Scaling votes must round symmetrically
> Three kinds of votes are scaled down by powers of two in integer arithmetic: the score votes ($2^7$), the votes on the bits of $a_t$ after their surrogate weighting ($2^{12}$), and the value votes ($2^4$). A binary shift `x >> k` rounds toward $-\infty$: $-0.3$ becomes $-1$ while $+0.3$ becomes $0$, a bias of about $-0.5$ per vote. On the distance scores this bias measured **3× the true sum** of the votes and pushed every score down; on values it pushed bits toward 0 until values became nearly constant. All three now round to nearest, the same both ways, and the distance scores sum the unscaled votes.

## What heads learn

Two kinds of heads appear:

- **Position heads** read a fixed distance, most often the **previous token** (e.g. 68% of a head's weight at distance 1). These are consistently the most valuable heads, especially after line breaks.
- **Content heads** spread over several positions far back, driven by $q \cdot k$. They do find relevant earlier positions (positions holding the next token, at several times chance), but so far that information rarely survives the majority vote; see [[Open problems]].

> [!info] In the code
> Training: `attn_mix` and the attention backward in `train_transformer.cpp` (`apply_rel` for distance scores, `rdiv2` for symmetric rounding). Inference: `tfm::attend` in `model.hpp`. Constants: `atau`, `wlev = 8`.

Next: [[Transformer architecture]].
