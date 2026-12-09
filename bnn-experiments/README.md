# bnn-experiments

Training experiments built on the `binnet` library (`../binnet`). These run on
a PC; the firmware in `../neuralnet_example` only uses the library to run a
trained model.

## Data

`data/mnist.zip` holds the four MNIST files. Extract it once so the files are in
`data/mnist/` (in Windows Explorer: right-click → Extract All → `data\mnist`):

```
data/mnist/train-images-idx3-ubyte
data/mnist/train-labels-idx1-ubyte
data/mnist/t10k-images-idx3-ubyte
data/mnist/t10k-labels-idx1-ubyte
```

## Ready-built programs (Windows)

`bin/` has `train_mlp.exe` and `eval_model.exe`, built for 64-bit Windows on
Intel/AMD CPUs from about 2015 on (x86-64-v3: AVX2 and hardware popcount).
No compiler needed. If you change the code, build it yourself instead.

## Build

```
cmake -B build
cmake --build build --config Release
```

Needs a C++17 compiler (GCC/MinGW, Clang or MSVC) and CMake 3.16+. On Windows,
"Visual Studio Build Tools" with the "Desktop development with C++" workload
includes both. The programs end up in `build/` (with Visual Studio:
`build/Release/`).

## Experiments

| Program | What it does |
|---|---|
| `train_mlp` | MNIST classifier with 4 bits per class. Holds out 10k images for validation, saves the best-validation model, reports test accuracy once at the end. Uses every CPU thread by default. Options are `key=value`, listed at the top of the file. |
| `train_rnn` | Binary recurrent networks: a delay task (repeat the symbol from d steps ago) and next-character prediction on text. See "Recurrent networks" below. |
| `train_transformer` | Binary transformer for next-token prediction on text. See "Transformer" below. |
| `generate` | Generates text with a model saved by `train_transformer save=FILE`. |
| `train_cnn` | MNIST classifier with binary convolution layers (`arch=c32p,c64p,l512` by default). Same validation/test rules as `train_mlp`; keeps the best model in memory (model files don't support convolutions yet). |
| `eval_model` | Test accuracy of a saved model file. |
| `train_ae` | 784-256-16-256-784 autoencoder; writes a picture of reconstructions. |
| `train_classifier` | Classifiers on the autoencoder's 16-bit codes, and a direct 784-256-40 classifier. |

Best so far: 96.87% test with a 433 KB model (`models/mnist_1024x2_therm3_200ep.bnn`):

```
train_mlp data/mnist epochs=200 hidden=1024,1024 levels=3 surrogate=1 lr=3 out=models/mnist_1024x2_therm3_200ep.bnn
eval_model models/mnist_1024x2_therm3_200ep.bnn data/mnist
```

Matching BinaryNet's size (3 hidden layers of 2048, ~1.6 MB model):

```
bin\train_mlp.exe data\mnist epochs=200 hidden=2048,2048,2048 levels=3 surrogate=1 lr=3 out=models\mnist_3x2048_200ep.bnn
```

CIFAR-10 (color photos, 32x32, 10 classes). `data/cifar10/` holds the six
files of the official "binary version" (`data_batch_1.bin` … `data_batch_5.bin`,
`test_batch.bin`). Each pixel is encoded as 3 thermometer bits per color
(RRRGGGBBB); 45,000 images train, 5,000 validate:

```
bin\train_cnn.exe data\cifar10 dataset=cifar10 arch=c32,c32p,c64,c64p,c128p,l512 flip=1 epochs=50
```

Convolution weights are shared by every position, so each image gives every
one of them a vote. One image's vote is mostly noise, so by default (`cbatch=32`)
each weight adds up its votes over 32 images and then moves once, by the sign of
the total. Without that (`cbatch=1`), trained convolutions did worse on CIFAR-10
than random frozen ones. Results on 10,000 training images, 10 epochs:

| Network | Test |
|---|---|
| 2 convolutions, frozen at random | 42.0% |
| 2 convolutions, `cbatch=1` | 40.6% |
| 2 convolutions, `cbatch=32` | 45.8% |
| 5 convolutions, `cbatch=32` | 47.8% |
| 5 convolutions with 2 residual layers (`c32r`, `c64r`) | 46.4% |

Very deep networks (ResNet-style). `bN` is a residual block: two N-channel
convolutions with a shortcut from the block's input past both of them; `bNp`
pools at the end. These two networks have the same 15 convolutions, with and
without shortcuts (`skip=S` sets the shortcut weight, S * sqrt(fan-in), default 1):

```
bin\train_cnn.exe data\cifar10 dataset=cifar10 flip=1 epochs=30 arch=c32,c32,c32,c32,c32,c32,c32p,c64,c64,c64,c64,c64,c64,c64p,c128p,l512
bin\train_cnn.exe data\cifar10 dataset=cifar10 flip=1 epochs=30 arch=c32,b32,b32,b32p,c64,b64,b64,b64p,c128p,l512
bin\train_cnn.exe data\cifar10 dataset=cifar10 flip=1 epochs=30 arch=c32,b32,b32,b32p,c64,b64,b64,b64p,c128p,l512 skip=0.5
```

## Recurrent networks

`train_rnn` trains a binary RNN by backpropagation through time with votes.
Its weights are shared by every time step, so, like convolution kernels, they
add up their votes over a batch of sequences (`batch=32`) before moving.

Delay task: at every step, output the symbol seen d steps earlier. It measures
how far back in time the training signal reaches (test accuracy, chance 10%):

| d | trained (dense input codes) | frozen random cell |
|---|---|---|
| 3 | 99.9% | 15.6% |
| 4 | 98.2% | 13.0% |
| 6 | 55.6% | 15.8% |
| 8 | 11.6% | 10.5% |

The votes on the state stay the same size at every distance (about 2.3 per
bit, 0 to 47 steps back): nothing explodes or shrinks, but past ~6 steps they
no longer carry useful information. Updating after every step instead of in
batches fails already at d = 2, and one-hot inputs (almost all bits -1) cut the
reach to about 4 steps; random dense codes per symbol (`input=dense`, default) fix that.

```
bin\train_rnn.exe task=delay d=4
bin\train_rnn.exe task=text data=data\tinyshakespeare.txt hidden=512 epochs=20
bin\train_rnn.exe task=text data=data\tinyshakespeare.txt cell=window k=8 hidden=512
```

Text (`data/tinyshakespeare.txt`, 65 characters; first 90% train, next 5%
validation, last 5% test). Predicting the most likely next character from the
last 1, 2, 3, 4 characters by counting gets 27%, 38%, 48%, 53% on the validation
text. Results (test accuracy):

| Model | Test |
|---|---|
| RNN, 512 state bits, 4 output bits per character (`out=blocks`) | 26.2% |
| RNN, 512 state bits, 64-bit output code per character (`out=code`, default) | 30.0% |
| Window MLP, last 2 characters (`cell=window k=2`) | 31.9% |
| Window MLP, last 2 characters, batched updates (`wbatch=32`) | 33.0% |
| Window MLP, last 8 characters, batched updates | 30.0% |

With `out=code` the network outputs a 64-bit code and the character whose code
matches best wins; every output bit then asks a roughly 50/50 question. With
`out=blocks`, a character's bits only learn to light up when it is more likely
than not, which is rare in text. More context makes the window MLP worse: with
binary weights every input bit adds +-1 to every neuron, so the many irrelevant
bits drown the few useful ones (a binary weight can't be 0). The GRU cell
(`cell=gru`) does not work well yet: its gate learns to keep almost every bit.

## Transformer

`transformer/train_transformer.cpp` is a binary transformer that predicts the
next BPE token of a text (2048 tokens learned on the training text). Its design
is fixed: learned token embeddings, two blocks of binary attention heads with
learned relative-position scores and MLPs, and an output that scores every token
against its own learned output code (separate from its embedding). The options only set its size, learning rates, threads and a few
diagnostics (`diag_...`); they are listed at the top of the file, and unknown
options are rejected. The defaults are the current best setup:

```
g++ -std=c++17 -O2 -march=native -Wall -Wextra -I../binnet/include transformer/train_transformer.cpp -o train_transformer -lpthread
train_transformer threads=8
```

Each batch of 32 sequences is split over the threads and trained against
frozen weights; at the batch's end all votes are added up and applied once.
Every sequence has its own random stream, so the results are identical for any
`threads=N`. Results are reported in bits per character (lower is better) so
they compare with character models (and across vocabulary sizes). With the
defaults, 15 epochs reach 2.35 on Tiny Shakespeare's validation text and 2.59
on its test text; the run also prints counting baselines (token frequencies,
previous token) on the same tokens.

The step size falls linearly to zero over exactly `epochs` epochs by default
(`sched=linear`). With `sched=wsd`, steps stay full while validation keeps
improving, a cooldown to zero starts after `patience` epochs without a new best,
and the run then ends on its own; `epochs` is only the maximum. The schedules
live in `binnet/train/schedule.hpp`.

To keep a trained model and generate text with it:

```
train_transformer threads=8 save=shakespeare.btf
g++ -std=c++17 -O2 -march=native -Wall -Wextra -I../binnet/include transformer/generate.cpp -o generate -lpthread
generate model=shakespeare.btf prompt="ROMEO:\n" tokens=300
```

The model file holds everything generation needs: the weights, the token
embeddings, output codes and biases, the learned distance scores, the read-out temperature
and the tokenizer. `transformer/model.hpp` reads it and runs the model with
integers and bits only (apart from the softmax when sampling); `generate`
options are listed at the top of `transformer/generate.cpp`.

## Multi-core training

`threads=N` sets the number of CPU threads (default: all of them). Results are
identical for any thread count above 1; `threads=1` runs the original
single-thread code (slightly different random choices, same quality).

The best-validation model is saved every time validation improves, so a run
that is stopped early still leaves its best model on disk. Each epoch prints
an estimate of the time left.

For multi-hour runs on a laptop: keep it plugged in, use the "Best
performance" power mode, and stop it from sleeping (it pauses the run).
