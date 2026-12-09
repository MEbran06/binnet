---
title: Running on the ESP32
tags:
  - binnet
  - classification
  - embedded
---

# Running on the ESP32

The reason for making everything binary is to run the network on a microcontroller. The ESP32 firmware in `neuralnet_example/` runs the trained [[MNIST classifier]].

## A model file you can execute in place

The **BNN1** model file stores every layer exactly as `BinaryLinear` keeps it in memory: packed 32-bit weight words, row by row, little-endian, followed by the 16-bit thresholds.

| part | contents |
|---|---|
| 32-byte header | magic `BNN1`, version, layer count, input encoding (bits per pixel, pixels), class code (classes, bits per class), file size, CRC32 |
| layer table | per layer: inputs, outputs, offset of the weights, offset of the thresholds |
| per layer | weights on a 16-byte boundary, then thresholds |

Because the layout in the file *is* the layout in memory, a loaded model doesn't copy anything: `BinaryLinear::view` makes a read-only layer that points into the file's bytes. On the ESP32 those bytes are in flash, so **the weights use no RAM at all**.

> [!info] In the code
> `binnet/model_io.hpp`: `save_model`, `load_model` (PC) and `parse_model` (any buffer, including flash; optional CRC check).

## Firmware steps

1. **Load.** The model file is compiled into the firmware with an assembler `.incbin`, aligned to 16 bytes. The alignment matters: the ESP32 can only read 32-bit words from flash at addresses that are multiples of 4, and the build system's own file embedding doesn't guarantee that.
2. **Place.** The largest layers that fit into free RAM (keeping a reserve) are copied there, because RAM is faster to read than flash; the rest stay in flash.
3. **Encode.** A test image is turned into the same 3-level thermometer bits as in training.
4. **Run.** The bits go through the layers; the 40 output bits are decoded with the same class-code decoder as on the PC.
5. **Report.** Prediction, time per step and memory, over the serial port.

## Counting bits without a popcount instruction

The ESP32's Xtensa cores have no popcount instruction, and the compiler's `__builtin_popcount` becomes a library call. binnet counts bits with a branch-free **SWAR** routine instead: add neighbouring bits in pairs, then pairs into nibbles, nibbles into bytes, and the four bytes with one multiply. On the ESP32 this measured **23 cycles per 32-bit word, against 73** for the library call. On PCs the same function compiles to the hardware instruction, 64 bits at a time.

> [!info] In the code
> `popcount32` and the mismatch-sum helpers in `binnet/bits.hpp`; the firmware is `neuralnet_example/main/main.cpp`, with a benchmark of per-layer time, flash vs RAM, and popcount variants in `benchmark.hpp`.

## The split between training and inference

Everything under `binnet/train/` is for the PC only. The headers the ESP32 needs (bit vectors, layers, class codes, model files, popcount) have no training code and no dynamic dependencies, so the firmware stays small.

Next part: [[Batched votes for shared weights]].
