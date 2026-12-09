---
title: MNIST classifier
tags:
  - binnet
  - classification
  - results
---

# MNIST classifier — the first working network

Everything in [[The training step]] comes together in a fully binary multi-layer perceptron on MNIST (28×28 handwritten digits, 10 classes).

## The network

| layer | in → out | notes |
|---|---|---|
| input | 784 pixels → 2352 bits | 3-level thermometer code ([[Encoding inputs as bits]]) |
| hidden 1 | 2352 → 1024 | surrogate selection, Balance thresholds |
| hidden 2 | 1024 → 1024 | surrogate selection, Balance thresholds |
| output | 1024 → 40 | 4 bits per class, trains every wrong bit, ErrorDriven thresholds |

Training: [[Counter optimizer]] with learning rate $1/2^3$, the balanced class loss ([[Class codes]]), 200 epochs. 10,000 training images are held out for validation; the model with the best validation accuracy is saved, and the test set is used exactly once, at the end, on that saved model.

```
train_mlp data/mnist epochs=200 hidden=1024,1024 levels=3 surrogate=1 lr=3 out=models/mnist_1024x2_therm3_200ep.bnn
```

## Result

| | |
|---|---|
| test accuracy | **96.87%** (bits-only decoding 94.26%) |
| best validation | 97.09% (epoch 198) |
| model file | 433 KB, weights and thresholds only |
| arithmetic | XOR, popcount, integer compare |

No floating-point number is used to train or run it.

## What made the difference

- **Thermometer inputs** instead of a single threshold per pixel: the network sees three brightness levels.
- **The surrogate selection** for hidden layers ([[Choosing which neurons to train]]): neurons near their threshold train most, in proportion to how strongly they were voted.
- **The balanced class loss** with scored decoding ([[Class codes]]).
- **Balance thresholds** in the hidden layers, which keep every neuron alive ([[Thresholds]]).
- **A small learning rate and many epochs.** Accuracy kept creeping up for 200 epochs: counters average out noisy votes slowly.

> [!info] In the code
> `bnn-experiments/mnist_mlp/train_mlp.cpp` trains; `eval_model.cpp` reports the test accuracy of a saved file. The log of the best run is `bnn-experiments/models/mnist_1024x2_therm3_200ep.log`.

Next: [[Running on the ESP32]].
