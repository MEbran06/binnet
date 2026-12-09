---
title: Tokens and bits per character
tags:
  - binnet
  - transformer
---

# Tokens and bits per character

The transformer predicts text one **token** at a time. Its test text is **Tiny Shakespeare** (about 1.1 million characters of plays), split into contiguous blocks: the first 90% for training, the next 5% for validation, the last 5% for test.

## Byte-pair encoding, learned on the training text

Characters alone make sequences long and each step uninformative; whole words leave many rare words. **Byte-pair encoding (BPE)** sits in between:

1. Cut the text into **chunks**: a run of letters and apostrophes together with the space before it (`" thou"`, `" king's"`), or any other single character (punctuation, newline, a lone space).
2. Start with every character as its own token.
3. Repeatedly merge the most frequent adjacent pair of tokens into a new token (ties go to the smaller pair). **Merges never cross chunk boundaries**, so a token never spans two words.
4. Stop at the vocabulary size: **2048 tokens**.

On Tiny Shakespeare this gives about **2.91 characters per token**. Frequent words become single tokens (`" the"`, `" my"`, `"And"`); rare words are spelled with pieces. A vocabulary of 2048 worked better than the smaller ones we tried.

The tokenizer is learned on the training text only and stored in the model file, so generation uses exactly the same tokens.

## Bits per character

Every prediction is a probability distribution over the 2048 tokens ([[Output codes and cross-entropy]]). Its quality is the cross-entropy of the true token, in bits. Summed over a text and divided by the number of **characters** (not tokens), this is **bits per character**: the number of bits an ideal compressor using the model would need per character of text.

Measuring per character makes models comparable across tokenizations: a model with longer tokens makes fewer, harder predictions, and the per-character figure accounts for that.

## Counting baselines

Every run first prints two baselines computed on the same tokens, so a score always has a reference:

| predictor (validation) | bits/char |
|---|---|
| token frequencies, no context | 3.326 |
| previous token only (counts, backed off to frequencies) | 2.541 |

The previous-token baseline is strong: it already captures most two-token patterns. A model has to beat 2.541 to show that it uses more than the last token.

> [!info] In the code
> `Bpe` in `bnn-experiments/transformer/model.hpp` (shared by training and generation); baselines and splits at the top of `train_transformer.cpp`.

Next: [[Token embeddings]].
