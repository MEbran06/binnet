// Train a fully binary autoencoder on MNIST: 784 -> 256 -> 16 -> 256 -> 784.
// The network is four BinaryLinear layers; the generic train_step() in
// binary_train.hpp trains them through LinearTrainer.
// Loss = number of pixels where the reconstruction differs from the input (XOR + popcount).
//
// Build: from bnn-experiments/, see README.md (cmake -B build && cmake --build build)
// Run:   ./train_ae <mnist_dir> [epochs]

#include "binnet/binary_linear.hpp"
#include "binnet/train/linear_trainer.hpp"
#include "binnet/data/mnist.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace binnet;

using Network = std::vector<BinaryLinear>;

int hamming(const BitVec& a, const BitVec& b) {
    int d = 0;
    for (size_t w = 0; w < a.words.size(); ++w) d += popcount32(a.words[w] ^ b.words[w]);
    return d;
}

BitVec encode(const Network& net, const BitVec& image) { return net[1](net[0](image)); }
BitVec decode(const Network& net, const BitVec& code)  { return net[3](net[2](code)); }

// Average number of wrong pixels per reconstructed test image.
double reconstruction_error(const Network& net, const MnistSet& test) {
    long long wrong = 0;
    for (const BitVec& x : test.images) wrong += hamming(x, decode(net, encode(net, x)));
    return (double)wrong / test.images.size();
}

// Classify digits without training on labels: label each 16-bit code with
// the most common digit among training images that produce it, then look up
// each test image's code (or the nearest code that was seen).
double lookup_table_accuracy(const Network& net, const MnistSet& train, const MnistSet& test) {
    std::vector<std::array<int, 10>> counts(1 << 16, std::array<int, 10>{});
    for (size_t i = 0; i < train.images.size(); ++i)
        counts[encode(net, train.images[i]).words[0]][train.labels[i]]++;

    std::vector<int> label(1 << 16, -1);
    std::vector<uint32_t> seen;
    for (uint32_t c = 0; c < (1u << 16); ++c) {
        int best = 0, total = 0;
        for (int d = 0; d < 10; ++d) { total += counts[c][d]; if (counts[c][d] > counts[c][best]) best = d; }
        if (total) { label[c] = best; seen.push_back(c); }
    }

    int correct = 0;
    for (size_t i = 0; i < test.images.size(); ++i) {
        uint32_t c = encode(net, test.images[i]).words[0];
        if (label[c] < 0) {                       // unseen code: use the nearest seen one
            int best_d = 99;
            for (uint32_t s : seen) {
                int d = popcount32(s ^ c);
                if (d < best_d) { best_d = d; c = s; }
            }
        }
        if (label[c] == test.labels[i]) ++correct;
    }
    return 100.0 * correct / test.images.size();
}

// Save the first 40 test digits: original on top, reconstruction below.
// Reconstruction colours: white = correct ink, red = missing ink, blue = extra ink.
void save_reconstructions(const Network& net, const MnistSet& test, const char* path) {
    const int cols = 10, rows = 4, scale = 3, gap = 4, cell = 28 * scale;
    const int width = cols * (cell + gap) + gap, height = rows * (2 * cell + 3 * gap) + gap;
    std::vector<uint8_t> rgb((size_t)width * height * 3, 40);

    auto paint = [&](int x0, int y0, int p, uint8_t r, uint8_t g, uint8_t b) {
        for (int dy = 0; dy < scale; ++dy)
            for (int dx = 0; dx < scale; ++dx) {
                size_t o = ((size_t)(y0 + (p / 28) * scale + dy) * width + x0 + (p % 28) * scale + dx) * 3;
                rgb[o] = r; rgb[o + 1] = g; rgb[o + 2] = b;
            }
    };

    for (int n = 0; n < cols * rows; ++n) {
        int x0 = gap + (n % cols) * (cell + gap);
        int y0 = gap + (n / cols) * (2 * cell + 3 * gap);
        const BitVec& original = test.images[n];
        BitVec recon = decode(net, encode(net, original));
        for (int p = 0; p < 784; ++p) {
            bool o = original.get(p), r = recon.get(p);
            paint(x0, y0, p, o ? 255 : 0, o ? 255 : 0, o ? 255 : 0);
            if (o && r)       paint(x0, y0 + cell + gap, p, 255, 255, 255);
            else if (o)       paint(x0, y0 + cell + gap, p, 230, 60, 60);
            else if (r)       paint(x0, y0 + cell + gap, p, 70, 120, 255);
            else              paint(x0, y0 + cell + gap, p, 0, 0, 0);
        }
    }
    FILE* f = fopen(path, "wb");
    fprintf(f, "P6\n%d %d\n255\n", width, height);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <mnist_dir> [epochs]\n", argv[0]); return 1; }
    const std::string dir = argv[1];
    const int epochs = argc > 2 ? atoi(argv[2]) : 4;

    MnistSet train = load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte");
    MnistSet test  = load_mnist(dir + "/t10k-images-idx3-ubyte",  dir + "/t10k-labels-idx1-ubyte");

    // The network: four BinaryLinear layers with random starting weights.
    const int sizes[5] = {784, 256, 16, 256, 784};
    Network net;
    for (int l = 0; l < 4; ++l) {
        net.emplace_back(sizes[l], sizes[l + 1]);
        net.back().randomize(0x9E3779B9u * (l + 1));
    }

    // One trainer per layer. Created after `net` is complete, because each
    // trainer keeps a reference to its layer. Hidden layers keep their units
    // balanced; the output layer trains every wrong pixel.
    LinearTrainConfig hidden;
    LinearTrainConfig output;
    output.train_wrong = true;
    output.thresholds  = ThresholdRule::ErrorDriven;

    std::vector<LinearTrainer> trainers;
    trainers.reserve(net.size());
    for (size_t l = 0; l < net.size(); ++l)
        trainers.emplace_back(net[l], l + 1 == net.size() ? output : hidden);

    std::vector<Trainable*> layers;              // the generic view of the same trainers
    for (LinearTrainer& t : trainers) layers.push_back(&t);

    Rng rng(42);
    std::vector<int> order(train.images.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;

    printf("epoch 0: %.1f wrong pixels per test image, lookup-table accuracy %.1f%%\n",
           reconstruction_error(net, test), lookup_table_accuracy(net, train, test));

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        for (int i = (int)order.size() - 1; i > 0; --i) std::swap(order[i], order[rng.below(i + 1)]);
        for (int idx : order) train_step(layers, train.images[idx], train.images[idx], rng);  // autoencoder: target = input

        printf("epoch %d: %.1f wrong pixels per test image, lookup-table accuracy %.1f%%\n",
               epoch, reconstruction_error(net, test), lookup_table_accuracy(net, train, test));
        fflush(stdout);
    }

    save_reconstructions(net, test, "reconstructions.ppm");
    printf("saved reconstructions.ppm\n");
    return 0;
}
