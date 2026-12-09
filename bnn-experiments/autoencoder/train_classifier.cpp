// MNIST classification with 4-bit-per-class output codes (see class_code.hpp).
//
// Two experiments, both trained with the same generic train_step:
//   A. Head on the autoencoder: train the 784-256-16-256-784 autoencoder,
//      freeze the encoder, then train a 16 -> 40 layer on its 16-bit codes.
//      Compared against the code -> label lookup table from train_ae.
//   B. Direct classifier: 784 -> 256 -> 40, trained on the labels from the start.
//
// Build: from bnn-experiments/, see README.md (cmake -B build && cmake --build build)
// Run:   ./train_classifier <mnist_dir> [ae_epochs] [head_epochs] [direct_epochs]

#include "binnet/binary_linear.hpp"
#include "binnet/class_code.hpp"
#include "binnet/train/linear_trainer.hpp"
#include "binnet/data/mnist.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace binnet;

constexpr int NUM_CLASSES = 10;
using Network = std::vector<BinaryLinear>;

// ---------------------------------------------------------------- helpers

Network make_network(const std::vector<int>& sizes, uint32_t seed) {
    Network net;
    net.reserve(sizes.size() - 1);
    for (size_t l = 0; l + 1 < sizes.size(); ++l) {
        net.emplace_back(sizes[l], sizes[l + 1]);
        net.back().randomize(seed * 0x9E3779B9u + (uint32_t)l * 0x85EBCA6Bu + 1);
    }
    return net;
}

// Trainers for a network: hidden layers balanced, last layer trains every wrong bit.
std::vector<LinearTrainer> make_trainers(Network& net) {
    LinearTrainConfig hidden, output;
    output.train_wrong = true;
    output.thresholds  = ThresholdRule::ErrorDriven;
    std::vector<LinearTrainer> trainers;
    trainers.reserve(net.size());
    for (size_t l = 0; l < net.size(); ++l)
        trainers.emplace_back(net[l], l + 1 == net.size() ? output : hidden);
    return trainers;
}

std::vector<Trainable*> as_trainable(std::vector<LinearTrainer>& trainers) {
    std::vector<Trainable*> v;
    for (LinearTrainer& t : trainers) v.push_back(&t);
    return v;
}

BitVec run(const Network& net, BitVec x, size_t from, size_t to) {
    for (size_t l = from; l < to; ++l) x = net[l](x);
    return x;
}

void shuffle(std::vector<int>& order, Rng& rng) {
    for (int i = (int)order.size() - 1; i > 0; --i) std::swap(order[i], order[rng.below(i + 1)]);
}

struct Score { double bits, scored, confused; };

// Accuracy with the bits-only decoder (confused counts as wrong) and with the
// pre-activation fallback, plus how often the bits alone were confused.
Score classify_score(const Network& net, const std::vector<BitVec>& inputs, const std::vector<uint8_t>& labels) {
    int correct_bits = 0, correct_scored = 0, confused = 0;
    std::vector<int> scores(net.back().out());
    for (size_t i = 0; i < inputs.size(); ++i) {
        BitVec h = run(net, inputs[i], 0, net.size() - 1);
        BitVec out = net.back()(h);
        net.back().scores(h, scores.data());
        bool conf;
        int pred = decode_class(out, NUM_CLASSES, &conf);
        if (conf) ++confused; else if (pred == labels[i]) ++correct_bits;
        if (decode_class_scored(out, scores.data(), NUM_CLASSES) == labels[i]) ++correct_scored;
    }
    double n = (double)inputs.size();
    return {100.0 * correct_bits / n, 100.0 * correct_scored / n, 100.0 * confused / n};
}

// Train `net` on (inputs, labels) with the Hamming loss or the balanced loss,
// printing test accuracy each epoch.
void train_classifier(Network& net, const std::vector<BitVec>& tr_x, const std::vector<uint8_t>& tr_y,
                      const std::vector<BitVec>& te_x, const std::vector<uint8_t>& te_y,
                      int epochs, bool balanced, Rng& rng) {
    std::vector<LinearTrainer> trainers = make_trainers(net);
    std::vector<Trainable*> layers = as_trainable(trainers);
    std::vector<int> order(tr_x.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    for (int e = 1; e <= epochs; ++e) {
        shuffle(order, rng);
        for (int idx : order) {
            int label = tr_y[idx];
            if (balanced)
                train_step_with(layers, tr_x[idx], [&](const BitVec& out) { return class_votes(out, label); }, rng);
            else
                train_step(layers, tr_x[idx], class_code(label, NUM_CLASSES), rng);
        }
        Score s = classify_score(net, te_x, te_y);
        printf("     epoch %2d: test accuracy %.1f%% (bits only, %.1f%% confused), %.1f%% with score fallback\n",
               e, s.bits, s.confused, s.scored);
        fflush(stdout);
    }
}

// Code -> majority label table, as in train_ae (for comparison with the head).
double lookup_accuracy(const std::vector<BitVec>& tr_codes, const std::vector<uint8_t>& tr_labels,
                       const std::vector<BitVec>& te_codes, const std::vector<uint8_t>& te_labels) {
    std::vector<std::array<int, 10>> counts(1 << 16, std::array<int, 10>{});
    for (size_t i = 0; i < tr_codes.size(); ++i) counts[tr_codes[i].words[0]][tr_labels[i]]++;
    std::vector<int> label(1 << 16, -1);
    std::vector<uint32_t> seen;
    for (uint32_t c = 0; c < (1u << 16); ++c) {
        int best = 0, total = 0;
        for (int d = 0; d < 10; ++d) { total += counts[c][d]; if (counts[c][d] > counts[c][best]) best = d; }
        if (total) { label[c] = best; seen.push_back(c); }
    }
    int correct = 0;
    for (size_t i = 0; i < te_codes.size(); ++i) {
        uint32_t c = te_codes[i].words[0];
        if (label[c] < 0) {
            int best_d = 99;
            for (uint32_t s : seen) { int d = popcount32(s ^ c); if (d < best_d) { best_d = d; c = s; } }
        }
        if (label[c] == te_labels[i]) ++correct;
    }
    return 100.0 * correct / te_codes.size();
}

// ---------------------------------------------------------------- main

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <mnist_dir> [ae_epochs] [head_epochs] [direct_epochs]\n", argv[0]); return 1; }
    const std::string dir = argv[1];
    const int ae_epochs     = argc > 2 ? atoi(argv[2]) : 4;
    const int head_epochs   = argc > 3 ? atoi(argv[3]) : 10;
    const int direct_epochs = argc > 4 ? atoi(argv[4]) : 10;

    MnistSet train = load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte");
    MnistSet test  = load_mnist(dir + "/t10k-images-idx3-ubyte",  dir + "/t10k-labels-idx1-ubyte");

    Rng rng(42);
    std::vector<int> order(train.images.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;

    // ---------------- A. head on the autoencoder's 16-bit codes
    printf("A. head 16 -> %d on frozen autoencoder codes\n", NUM_CLASSES * BITS_PER_CLASS);
    Network ae = make_network({784, 256, 16, 256, 784}, 1);
    {
        std::vector<LinearTrainer> trainers = make_trainers(ae);
        std::vector<Trainable*> layers = as_trainable(trainers);
        for (int e = 1; e <= ae_epochs; ++e) {
            shuffle(order, rng);
            for (int idx : order) train_step(layers, train.images[idx], train.images[idx], rng);
            printf("   autoencoder epoch %d done\n", e);
            fflush(stdout);
        }
    }   // trainers dropped here: the encoder is now frozen

    std::vector<BitVec> train_codes, test_codes;
    for (const BitVec& x : train.images) train_codes.push_back(run(ae, x, 0, 2));
    for (const BitVec& x : test.images)  test_codes.push_back(run(ae, x, 0, 2));
    printf("   lookup table on the same codes: %.1f%%\n",
           lookup_accuracy(train_codes, train.labels, test_codes, test.labels));

    for (int balanced = 0; balanced <= 1; ++balanced) {
        printf("   %s loss:\n", balanced ? "balanced" : "Hamming");
        Network head = make_network({16, NUM_CLASSES * BITS_PER_CLASS}, 2);
        train_classifier(head, train_codes, train.labels, test_codes, test.labels, head_epochs, balanced, rng);
    }

    printf("   two-layer head 16 -> 256 -> %d, balanced loss:\n", NUM_CLASSES * BITS_PER_CLASS);
    {
        Network head2 = make_network({16, 256, NUM_CLASSES * BITS_PER_CLASS}, 4);
        train_classifier(head2, train_codes, train.labels, test_codes, test.labels, head_epochs, true, rng);
    }

    // ---------------- B. direct classifier
    printf("B. direct classifier 784 -> 256 -> %d\n", NUM_CLASSES * BITS_PER_CLASS);
    for (int balanced = 0; balanced <= 1; ++balanced) {
        printf("   %s loss:\n", balanced ? "balanced" : "Hamming");
        Network clf = make_network({784, 256, NUM_CLASSES * BITS_PER_CLASS}, 3);
        train_classifier(clf, train.images, train.labels, test.images, test.labels, direct_epochs, balanced, rng);
    }
    return 0;
}
