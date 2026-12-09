# binnet

**Fully binary neural networks, trained without floating-point arithmetic.**

- **1-bit weights and 1-bit activations.** A neuron is an XOR, a popcount and an integer comparison.
- **Trained with bits and small integers only.** Instead of real-valued gradients, layers pass integer *votes* backwards, and each weight bit keeps a small saturating counter that decides when it flips. There are no hidden float weights, not even during training.
- **Runs on a microcontroller.** Trained models run on an ESP32 straight from flash.

The project goes from a single binary neuron up to a binary transformer that writes Shakespeare-like text.

## Where things stand

| task | model | result |
|---|---|---|
| MNIST digits | binary MLP, 433 KB | 96.87% test accuracy |
| CIFAR-10 (10k images, 10 epochs) | 5 binary convolutions | 47.8% test accuracy |
| Tiny Shakespeare, next token | binary transformer, 3 blocks, 1.2 MB of weight bits | 2.341 bits/char validation, 2.550 test |

The transformer is work in progress. On the same tokens, a Kneser–Ney count model with two tokens of context reaches 2.08 bits/char, so there is clear headroom; finding where the binary model loses it is the current research.

## Documentation

`binnet/docs/binary networks/` is an [Obsidian](https://obsidian.md) vault that teaches the theory from the ground up: the binary neuron, votes, the counter optimizer, thresholds, shared weights, recurrent networks, output codes, and the binary transformer. Start with [Start here](binnet/docs/binary%20networks/Start%20here.md).

The notes read fine on GitHub, but their `[[links]]` between notes only work when you open the folder as a vault in Obsidian.

## Layout

| folder | contents |
|---|---|
| `binnet/` | the header-only C++17 library: inference (`include/binnet/`), training (`include/binnet/train/`), tests, and the docs vault |
| `bnn-experiments/` | experiments: MNIST MLP, CNN (MNIST, CIFAR-10), recurrent networks, the binary transformer and its analysis tool |
| `neuralnet_example/` | ESP-IDF firmware that runs the MNIST model on an ESP32 |

## Building

You need a C++17 compiler (GCC/MinGW, Clang or MSVC) and CMake 3.16+.

```
cd bnn-experiments
cmake -B build
cmake --build build --config Release
```

The transformer's analysis tool is built directly:

```
g++ -std=c++17 -O3 -march=native -I../binnet/include transformer/diag_parts.cpp -o diag_parts
```

### Try the included models

```
cd bnn-experiments
./build/generate model=shakespeare_3b_fixed.btf tokens=200
./build/eval_model models/mnist_1024x2_therm3_200ep.bnn data/mnist   # needs MNIST, see below
```

### Train the transformer

```
./build/train_transformer threads=8 blocks=3 epochs=40 save=my_model.btf
```

Training is deterministic: the same options give the same model on any machine and any number of threads. A 3-block, 40-epoch run takes about 2 hours on an 8-thread laptop CPU.

## Data

Tiny Shakespeare (`bnn-experiments/data/tinyshakespeare.txt`, from [karpathy/char-rnn](https://github.com/karpathy/char-rnn)) is included. The image datasets are not:

- **MNIST:** put the four files `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte` (uncompressed) in `bnn-experiments/data/mnist/`.
- **CIFAR-10:** download the *binary version* from the [CIFAR-10 page](https://www.cs.toronto.edu/~kriz/cifar.html) and put `data_batch_1.bin` … `data_batch_5.bin` and `test_batch.bin` in `bnn-experiments/data/cifar10/`.

`bnn-experiments/README.md` describes every experiment and its options; it also mentions a `bin/` folder of prebuilt Windows programs and `data/mnist.zip`, which are not part of this repository.

## ESP32 firmware

`neuralnet_example/` is an ESP-IDF project. It compiles the MNIST model from `bnn-experiments/models/` into the firmware and classifies a test digit, reporting time and memory. Build and flash it with the ESP-IDF tools (`idf.py build flash monitor`).

## License

No license has been chosen yet, so all rights are reserved for now. You're welcome to read the code and the docs; please get in touch before reusing it.
