// Train a fully binary convolutional network on MNIST or CIFAR-10 with 4-bit
// class codes.
//
// Build: from bnn-experiments/, see README.md (cmake -B build && cmake --build build)
// Run:   ./train_cnn <data_dir> [key=value ...]
//   e.g. ./train_cnn data/mnist epochs=20 arch=c32p,c64p,l512
//        ./train_cnn data/cifar10 dataset=cifar10 arch=c32,c32p,c64,c64p,c128p,l512 flip=1
//
// Options (defaults in brackets):
//   dataset=NAME  mnist (the 4 idx files) or cifar10 (the 6 .bin batch files) [mnist]
//   arch=SPEC     layers, comma-separated [c32p,c64p,l512]
//                   cN   3x3 convolution with N channels
//                   cNp  the same, followed by 2x2 OR (max) pooling
//                   cNr  residual: needs N = channels of the layer before (also cNrp)
//                   bN   ResNet-style residual block: two N-channel convolutions,
//                        with a shortcut from the block's input past both
//                        (needs N = channels of the layer before); bNp pools at the end
//                   lN   fully connected hidden layer with N outputs
//                 The 40-output classification layer is always added at the end.
//   k=N           convolution kernel size (odd) [3]
//   epochs=N      training epochs [10]
//   lr=S          learning rate of the fully connected layers, 1/2^S [3]
//   clr=S         learning rate of the convolution layers, 1/2^S [0]
//   skip=S        residual weight = S * sqrt(fan-in) of the layer [1.0]
//   margin=M      convolution majority must win by M * sqrt(positions) [0]
//   cbatch=N      convolution mini-batch: add up each weight's votes over N images,
//                 then nudge once by the sign [32]
//   centered=0|1  convolution update compares positions that want "on" with those
//                 that want "off", instead of a plain majority [0]
//   csurrogate=0|1  convolution layers use the surrogate selection (else window) [1]
//   levels=L      thermometer bits per pixel and color [3]
//   val=N         hold out the last N training images for validation
//                 [10000 for MNIST, 5000 for CIFAR-10]
//   flip=0|1      train on a random half of the images mirrored left-right [0]
//   seed=N        random seed [1]
//   threads=N     CPU threads [all of this machine's threads]
//   subset=N      train on only the first N training images (quick tests) [all]
//   valsub=N      validate on only the first N held-out images (quick tests) [all]
//
// As in train_mlp, the test set is used once, at the end, on the weights from
// the epoch with the best validation accuracy (kept in memory: model files do
// not support convolution layers yet).

#include "binnet/binary_conv.hpp"
#include "binnet/binary_linear.hpp"
#include "binnet/class_code.hpp"
#include "binnet/residual_block.hpp"
#include "binnet/train/conv_trainer.hpp"
#include "binnet/train/residual_block_trainer.hpp"
#include "binnet/train/linear_trainer.hpp"
#include "binnet/train/thread_pool.hpp"
#include "binnet/data/cifar10.hpp"
#include "binnet/data/mnist.hpp"

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace binnet;

constexpr int NUM_CLASSES = 10;

// A stack of convolution layers followed by fully connected ones.
struct Network {
    std::vector<BinaryConv2d> convs;
    std::vector<int> block_start;        // per conv: 1 if it is the first of a residual block
    std::vector<BinaryLinear> linears;   // the last one is the output layer

    BitVec features(const BitVec& x) const {
        BitVec h = x;
        for (size_t i = 0; i < convs.size(); ++i) {
            if (block_start[i]) { h = residual_block_forward(convs[i], convs[i + 1], h); ++i; }
            else h = convs[i](h);
        }
        for (size_t l = 0; l + 1 < linears.size(); ++l) h = linears[l](h);
        return h;
    }
};

struct Score { double bits, scored, confused; };

Score classify(const Network& net, const ImageSet& set, size_t begin, size_t end, ThreadPool* pool) {
    const int n = (int)(end - begin);
    std::vector<uint8_t> ok_bits(n), ok_scored(n), confused(n);
    auto run = [&](int b, int e) {
        std::vector<int> scores(net.linears.back().out());
        for (int k = b; k < e; ++k) {
            size_t i = begin + (size_t)k;
            BitVec h = net.features(set.images[i]);
            BitVec out = net.linears.back()(h);
            net.linears.back().scores(h, scores.data());
            bool conf;
            int pred = decode_class(out, NUM_CLASSES, &conf);
            confused[k] = conf;
            ok_bits[k] = !conf && pred == set.labels[i];
            ok_scored[k] = decode_class_scored(out, scores.data(), NUM_CLASSES) == set.labels[i];
        }
    };
    if (pool) pool->for_each_block(n, 64, run); else run(0, n);
    double nb = 0, ns = 0, nc = 0;
    for (int k = 0; k < n; ++k) { nb += ok_bits[k]; ns += ok_scored[k]; nc += confused[k]; }
    return {100.0 * nb / n, 100.0 * ns / n, 100.0 * nc / n};
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <mnist_dir> [key=value ...]  (see top of file)\n", argv[0]); return 1; }
    const std::string dir = argv[1];

    std::string arch = "c32p,c64p,l512", dataset = "mnist";
    int cbatch = 32;
    int k = 3, epochs = 10, lr = 3, clr = 0, levels = 3, val_size = -1, subset = 0, valsub = 0;
    bool flip = false;
    int threads = (int)std::thread::hardware_concurrency();
    double margin = 0, skip_scale = 1.0;
    bool csurrogate = true, centered = false;
    uint32_t seed = 1;
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        size_t eq = s.find('=');
        if (eq == std::string::npos) { fprintf(stderr, "expected key=value, got %s\n", s.c_str()); return 1; }
        std::string key = s.substr(0, eq), v = s.substr(eq + 1);
        if      (key == "arch")       arch = v;
        else if (key == "dataset")    dataset = v;
        else if (key == "flip")       flip = std::stoi(v) != 0;
        else if (key == "k")          k = std::stoi(v);
        else if (key == "epochs")     epochs = std::stoi(v);
        else if (key == "lr")         lr = std::stoi(v);
        else if (key == "clr")        clr = std::stoi(v);
        else if (key == "margin")     margin = std::stod(v);
        else if (key == "skip")       skip_scale = std::stod(v);
        else if (key == "csurrogate") csurrogate = std::stoi(v) != 0;
        else if (key == "centered")   centered = std::stoi(v) != 0;
        else if (key == "cbatch")     cbatch = std::stoi(v);
        else if (key == "levels")     levels = std::stoi(v);
        else if (key == "val")        val_size = std::stoi(v);
        else if (key == "seed")       seed = (uint32_t)std::stoul(v);
        else if (key == "threads")    threads = std::stoi(v);
        else if (key == "subset")     subset = std::stoi(v);
        else if (key == "valsub")     valsub = std::stoi(v);
        else { fprintf(stderr, "unknown option %s\n", key.c_str()); return 1; }
    }
    if (threads < 1) threads = 1;
    if (dataset != "mnist" && dataset != "cifar10") { fprintf(stderr, "dataset must be mnist or cifar10\n"); return 1; }
    const bool cifar = dataset == "cifar10";
    if (val_size < 0) val_size = cifar ? 5000 : 10000;
    const int img = cifar ? 32 : 28, colors = cifar ? 3 : 1;
    const int in_words = (colors * levels + 31) / 32;   // words per input pixel

    // Build the network from the spec, tracking the image shape.
    Network net;
    int h = img, w = img, c = colors * levels, flat = 0;
    {
        std::stringstream ss(arch);
        std::string tok;
        std::vector<int> hidden;
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            if (tok[0] == 'c' || tok[0] == 'b') {
                if (!hidden.empty()) { fprintf(stderr, "convolutions must come before fully connected layers\n"); return 1; }
                size_t digits = 1;
                while (digits < tok.size() && isdigit((unsigned char)tok[digits])) ++digits;
                std::string flags = tok.substr(digits);
                bool pool = flags.find('p') != std::string::npos, res = flags.find('r') != std::string::npos;
                int ch = std::stoi(tok.substr(1, digits - 1));
                const bool block = tok[0] == 'b';
                if ((res || block) && ch != c) { fprintf(stderr, "%s: a residual layer needs %d channels (the layer before)\n", tok.c_str(), c); return 1; }
                auto skip_for = [&](const BinaryConv2d& L) { return std::max(1, (int)std::lround(skip_scale * std::sqrt((double)L.fan_in()))); };
                if (block) {                 // a (no pooling, no own shortcut), then b with the block's shortcut
                    net.convs.emplace_back(h, w, c, ch, k, 1);
                    net.block_start.push_back(1);
                }
                net.convs.emplace_back(h, w, c, ch, k, pool ? 2 : 1);
                net.block_start.push_back(0);
                if (res || block) net.convs.back().set_skip(skip_for(net.convs.back()));
                h = net.convs.back().out_h(); w = net.convs.back().out_w(); c = ch;
            } else if (tok[0] == 'l') {
                hidden.push_back(std::stoi(tok.substr(1)));
            } else { fprintf(stderr, "bad layer %s\n", tok.c_str()); return 1; }
        }
        // Without convolutions, the input is packed tightly (see compact below).
        flat = net.convs.empty() ? img * img * colors * levels : net.convs.back().out_bits();
        int in = flat;
        for (int n : hidden) { net.linears.emplace_back(in, n); in = n; }
        net.linears.emplace_back(in, NUM_CLASSES * BITS_PER_CLASS);
    }
    uint32_t s = seed * 0x9E3779B9u + 1;
    long long conv_bits = 0, lin_bits = 0;
    for (BinaryConv2d& cv : net.convs) { cv.randomize(s += 0x85EBCA6Bu); conv_bits += (long long)cv.num_weight_words() * 32; }
    for (BinaryLinear& l : net.linears) { l.randomize(s += 0x85EBCA6Bu); lin_bits += (long long)l.out() * l.words_per_row() * 32; }

    ImageSet train = cifar ? load_cifar10(dir, true, levels)
                           : load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte", levels, true);
    ImageSet test  = cifar ? load_cifar10(dir, false, levels)
                           : load_mnist(dir + "/t10k-images-idx3-ubyte",  dir + "/t10k-labels-idx1-ubyte",  levels, true);
    // Fully connected only: drop each pixel's unused bits. In the per-pixel layout
    // they are always 0, and a fully connected layer would train weights on them.
    if (net.convs.empty()) {
        if (flip) { fprintf(stderr, "note: flip=1 needs a convolution layer; ignored\n"); flip = false; }
        const int bits = colors * levels;
        auto compact = [&](ImageSet& set) {
            for (BitVec& x : set.images) {
                BitVec d(img * img * bits);
                for (int p = 0; p < img * img; ++p)
                    for (int b = 0; b < bits; ++b)
                        if ((x.words[(size_t)p * in_words + (b >> 5)] >> (b & 31)) & 1u) d.set(p * bits + b, true);
                x = std::move(d);
            }
        };
        compact(train);
        compact(test);
    }
    const size_t n_total = train.images.size(), val_begin = n_total - (size_t)val_size;
    size_t n_train = val_begin;
    if (subset > 0 && (size_t)subset < n_train) n_train = (size_t)subset;
    size_t val_end = valsub > 0 ? std::min(n_total, val_begin + (size_t)valsub) : n_total;

    std::unique_ptr<ThreadPool> pool;
    if (threads > 1) pool = std::make_unique<ThreadPool>(threads);

    printf("%s, network: %dx%dx%d", dataset.c_str(), img, img, colors * levels);
    for (const BinaryConv2d& cv : net.convs)
        printf(" -> conv%dx%d %d%s%s -> %dx%dx%d", k, k, cv.out_c(), cv.skip() ? " +res" : "", cv.pool() > 1 ? " +pool" : "",
               cv.out_h(), cv.out_w(), cv.out_c());
    printf(" -> flat %d", flat);
    for (const BinaryLinear& l : net.linears) printf(" -> %d", l.out());
    printf("\nweights: conv %.1f KB, fully connected %.1f KB | lr 1/2^%d, conv lr 1/2^%d, conv batch %d, margin %.2f, %s%s%s | %zu train / %zu val | %d thread(s)\n",
           conv_bits / 8192.0, lin_bits / 8192.0, lr, clr, cbatch, margin, csurrogate ? "surrogate" : "window",
           centered ? ", centered" : "", flip ? ", random flips" : "", n_train, val_end - val_begin, threads);
    fflush(stdout);

    std::vector<ConvTrainer> ctrain;
    std::vector<ResidualBlockTrainer> btrain;
    ctrain.reserve(net.convs.size());
    btrain.reserve(net.convs.size());
    std::vector<Trainable*> layers;
    for (size_t i = 0; i < net.convs.size(); ++i) {
        ConvTrainConfig cc;
        cc.lr_shift = clr;
        cc.margin_scale = margin;
        cc.surrogate = csurrogate;
        cc.centered = centered;
        cc.batch = cbatch;
        cc.input_votes = i > 0;
        cc.pool = pool.get();
        if (net.block_start[i]) {
            btrain.emplace_back(net.convs[i], net.convs[i + 1], cc);
            layers.push_back(&btrain.back());
            ++i;
        } else {
            ctrain.emplace_back(net.convs[i], cc);
            layers.push_back(&ctrain.back());
        }
    }
    std::vector<LinearTrainer> ltrain;
    ltrain.reserve(net.linears.size());
    for (size_t i = 0; i < net.linears.size(); ++i) {
        LinearTrainConfig lc;
        lc.lr_shift = lr;
        lc.pool = pool.get();
        if (i + 1 == net.linears.size()) { lc.train_wrong = true; lc.thresholds = ThresholdRule::ErrorDriven; }
        else lc.surrogate = true;
        ltrain.emplace_back(net.linears[i], lc);
    }
    for (LinearTrainer& t : ltrain) layers.push_back(&t);

    Rng rng(seed * 7919u + 13);
    std::vector<int> order(n_train);
    for (size_t i = 0; i < n_train; ++i) order[i] = (int)i;

    Network best = net;
    double best_val = -1;
    int best_epoch = 0;
    const auto run_start = std::chrono::steady_clock::now();
    for (int e = 1; e <= epochs; ++e) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = (int)order.size() - 1; i > 0; --i) std::swap(order[i], order[rng.below(i + 1)]);
        double selected = 0;
        BitVec flipped;
        std::vector<std::vector<uint32_t>> conv_start;   // to count how many conv weights flip this epoch
        for (const BinaryConv2d& cv : net.convs) conv_start.emplace_back(cv.weights(), cv.weights() + cv.num_weight_words());
        for (int idx : order) {
            int label = train.labels[idx];
            const bool mirror = flip && (rng.next() & 1u);
            const BitVec& x = mirror ? (flipped = flip_horizontal(train.images[idx], img, img, in_words)) : train.images[idx];
            train_step_with(layers, x,
                            [&](const BitVec& out) { return class_votes(out, label); }, rng);
            if (!ctrain.empty() && !net.block_start.empty() && !net.block_start[0]) selected += ctrain[0].last_selected();
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        Score va = classify(net, train, val_begin, val_end, pool.get());
        Score tr = classify(net, train, 0, std::min<size_t>(5000, n_train), pool.get());
        std::string flips;
        for (size_t i = 0; i < net.convs.size(); ++i) {
            long changed = 0, total = (long)net.convs[i].num_weight_words() * 32;
            for (size_t w = 0; w < conv_start[i].size(); ++w) changed += popcount32(conv_start[i][w] ^ net.convs[i].weights()[w]);
            char buf[32];
            snprintf(buf, sizeof buf, "%s%.1f%%", i ? "/" : "", 100.0 * changed / total);
            flips += buf;
        }
        bool improved = va.scored > best_val;
        if (improved) { best_val = va.scored; best_epoch = e; best = net; }
        double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
        int eta_min = (int)(total / e * (epochs - e) / 60);
        printf("epoch %3d: val %.2f%% (bits only %.2f%%, %.1f%% confused) | train(5k) %.2f%% | conv1 trains %.0f positions/image | conv weights flipped %s | %.0fs | left ~%dh%02dm%s\n",
               e, va.scored, va.bits, va.confused, tr.scored, selected / n_train, flips.c_str(), secs,
               eta_min / 60, eta_min % 60, improved ? "  *best" : "");
        fflush(stdout);
    }

    Score te = classify(best, test, 0, test.images.size(), pool.get());
    printf("\nbest validation %.2f%% at epoch %d\n", best_val, best_epoch);
    printf("TEST accuracy of that model: %.2f%% (bits only %.2f%%, %.1f%% confused)\n", te.scored, te.bits, te.confused);
    return 0;
}
