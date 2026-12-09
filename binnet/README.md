# binnet

Fully binary neural networks: 1-bit weights and activations, integer thresholds,
inference with XOR + popcount, and training with only bit operations and small
integer counters. Header-only C++17. Runs on a PC and on the ESP32.

## Layout

```
include/binnet/
  bits.hpp            popcount32 / ctz32: hardware instruction where there is one, SWAR on the ESP32
  bitvec.hpp          BitVec (packed bits), pack_image, thermometer_image
  nn.hpp              NN<In, Out>: base class for inference modules
  binary_linear.hpp   BinaryLinear: XNOR-popcount layer, owning or view mode
  binary_conv.hpp     BinaryConv2d: XNOR-popcount convolution, optional OR (max) pooling
  residual_block.hpp  ResNet-style block: two convolutions, shortcut past both
  recurrent.hpp       BinaryRNN (Elman) and BinaryGRU (bitwise multiplexer gate) cells
  class_code.hpp      classification with 4 bits per class, decoders, class_votes
  model_io.hpp        BNN1 model files: save_model, load_model, parse_model
  train/              training only (PC): never needed on the board
    binary_train.hpp    Trainable, votes, select_active (window / surrogate),
                        CounterOptimizer, threshold rules, train_step
    linear_trainer.hpp  LinearTrainer: training for BinaryLinear
    conv_trainer.hpp    ConvTrainer: training for BinaryConv2d (majority vote over
                        the positions that share a kernel)
    residual_block_trainer.hpp  training for a residual block (votes go down both paths)
    shared_linear_trainer.hpp   a BinaryLinear used at every time step: votes added
                        up over the steps of a batch of sequences, then one nudge
    recurrent_trainer.hpp       backpropagation through time with votes (RNN / GRU)
    thread_pool.hpp     ThreadPool: multi-core training (set LinearTrainConfig::pool)
  data/
    mnist.hpp         MNIST loader (PC)
tests/                round-trip and correctness tests
```

Everything is in the `binnet` namespace.

## Using it on a PC

```cmake
add_subdirectory(path/to/binnet binnet)
target_link_libraries(my_program PRIVATE binnet)
```

To run the tests on their own:

```
cmake -S binnet -B build
cmake --build build
ctest --test-dir build
```

## Convolutions

Images for `BinaryConv2d` are laid out per pixel ("channels last"): each pixel
owns ceil(channels / 32) words, so with 32 channels one pixel is one word.
`thermometer_pixels` (bitvec.hpp) encodes 8-bit images, color or gray, this way.
A convolution's output is a plain `BitVec`, so a `BinaryLinear` can follow it
directly. Model files (BNN1) don't store convolution layers yet.

`ConvTrainConfig` options worth knowing:
- `batch`: add up each kernel weight's votes over this many images before
  nudging it once (mini-batch). 32 works well; 1 is too noisy for shared weights.
- `centered`: decide each weight by whether its input bit tells "on" positions
  from "off" ones, rather than by a plain majority.
- `BinaryConv2d::set_skip(s)`: residual connection (input channels = output
  channels); votes also go straight down the shortcut.

## Using it on the ESP32

Add the folder to `EXTRA_COMPONENT_DIRS` in the project's `CMakeLists.txt` and
`REQUIRES binnet` in your component. Load a trained model straight from flash,
without copying the weights:

```cpp
#include "binnet/model_io.hpp"

binnet::Model model;
const char* error = nullptr;
if (!binnet::parse_model(data, size, model, /*check_crc=*/true, &error)) { /* bad file */ }
// model.layers[l](x) runs layer l; the weights stay in flash.
```

## Model files (BNN1)

A 32-byte header (magic, version, layer count, input encoding, class code),
a layer table, then each layer's weights exactly as `BinaryLinear` stores them
(16-byte aligned) and its `int16` thresholds. A CRC32 protects the contents.
The full layout is documented at the top of `model_io.hpp`.
