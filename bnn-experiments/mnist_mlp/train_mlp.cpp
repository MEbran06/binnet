// Train a fully binary MLP classifier on MNIST with 4-bit class codes.
//
// Build: from bnn-experiments/, see README.md (cmake -B build && cmake --build build)
// Run:   ./train_mlp <mnist_dir> [key=value ...]
//   e.g. ./train_mlp data epochs=60 hidden=1024,1024 levels=3 surrogate=1 lr=3
//
// Options (defaults in brackets):
//   epochs=N      training epochs [20]
//   hidden=A,B    hidden layer sizes [1024,1024]
//   lr=S          learning rate 1/2^S per weight lane [4]
//   decay=N       add 1 to lr every N epochs (halves the learning rate); 0 = never [0]
//   levels=L      bits per pixel: 1 = threshold at 127, 3 = thermometer at 64/128/192 [1]
//   surrogate=0|1 hidden layers pick neurons with f(vote) * sech²(pre/W) [0]
//   val=N         hold out the last N training images for validation [10000]
//   seed=N        random seed [1]
//   out=FILE      where to save the best-validation model [best_model.bnn]
//   threads=N     CPU threads to train with; 1 = the original single-thread code
//                 [all of this machine's threads]
//   subset=N      train on only the first N training images (quick tests) [all]
//
// The test set is used exactly once: at the end, on the model from the epoch
// with the best validation accuracy. Nothing during training looks at it.
// That model is saved to `out` every time validation improves, and the final
// test score is computed on the model loaded back from that file.

#include "binnet/binary_linear.hpp"
#include "binnet/class_code.hpp"
#include "binnet/train/linear_trainer.hpp"
#include "binnet/train/thread_pool.hpp"
#include "binnet/data/mnist.hpp"
#include "binnet/model_io.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace binnet;

constexpr int NUM_CLASSES = 10;
using Network = std::vector<BinaryLinear>;

struct Score { double bits, scored, confused; };

// Accuracy on images [begin, end) of a set: your decoder (bits), and with the
// pre-activation fallback (scored). Images are spread over the pool's threads;
// each image writes only its own result, so no locks are needed.
Score classify(const Network& net, const MnistSet& set, size_t begin, size_t end, ThreadPool* pool) {
    const int n = (int)(end - begin);
    std::vector<uint8_t> ok_bits(n), ok_scored(n), confused(n);
    auto run = [&](int b, int e) {
        std::vector<int> scores(net.back().out());
        for (int k = b; k < e; ++k) {
            size_t i = begin + (size_t)k;
            BitVec h = set.images[i];
            for (size_t l = 0; l + 1 < net.size(); ++l) h = net[l](h);
            BitVec out = net.back()(h);
            net.back().scores(h, scores.data());
            bool conf;
            int pred = decode_class(out, NUM_CLASSES, &conf);
            confused[k] = conf;
            ok_bits[k] = !conf && pred == set.labels[i];
            ok_scored[k] = decode_class_scored(out, scores.data(), NUM_CLASSES) == set.labels[i];
        }
    };
    if (pool) pool->for_each_block(n, 256, run); else run(0, n);
    double nb = 0, ns = 0, nc = 0;
    for (int k = 0; k < n; ++k) { nb += ok_bits[k]; ns += ok_scored[k]; nc += confused[k]; }
    return {100.0 * nb / n, 100.0 * ns / n, 100.0 * nc / n};
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <mnist_dir> [key=value ...]  (see top of file)\n", argv[0]); return 1; }
    const std::string dir = argv[1];

    int epochs = 20, lr_shift = 4, decay_every = 0, levels = 1, val_size = 10000, subset = 0;
    int threads = (int)std::thread::hardware_concurrency();
    bool surrogate = false;
    uint32_t seed = 1;
    std::string hidden_arg = "1024,1024";
    std::string out_path = "best_model.bnn";
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        size_t eq = s.find('=');
        if (eq == std::string::npos) { fprintf(stderr, "expected key=value, got %s\n", s.c_str()); return 1; }
        std::string k = s.substr(0, eq), v = s.substr(eq + 1);
        if      (k == "epochs")    epochs = std::stoi(v);
        else if (k == "hidden")    hidden_arg = v;
        else if (k == "lr")        lr_shift = std::stoi(v);
        else if (k == "decay")     decay_every = std::stoi(v);
        else if (k == "levels")    levels = std::stoi(v);
        else if (k == "surrogate") surrogate = std::stoi(v) != 0;
        else if (k == "val")       val_size = std::stoi(v);
        else if (k == "seed")      seed = (uint32_t)std::stoul(v);
        else if (k == "out")       out_path = v;
        else if (k == "threads")   threads = std::stoi(v);
        else if (k == "subset")    subset = std::stoi(v);
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }

    std::vector<int> sizes{784 * levels};
    {
        std::stringstream ss(hidden_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) sizes.push_back(std::stoi(tok));
    }
    sizes.push_back(NUM_CLASSES * BITS_PER_CLASS);

    MnistSet train = load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte", levels);
    MnistSet test  = load_mnist(dir + "/t10k-images-idx3-ubyte",  dir + "/t10k-labels-idx1-ubyte",  levels);

    // Images [0, n_train) train the network, [n_train, end) are the validation set.
    const size_t n_total = train.images.size();
    size_t n_train = n_total - (size_t)val_size;
    if (subset > 0 && (size_t)subset < n_train) n_train = (size_t)subset;
    if (threads < 1) threads = 1;
    std::unique_ptr<ThreadPool> pool;
    if (threads > 1) pool = std::make_unique<ThreadPool>(threads);

    Network net;
    net.reserve(sizes.size() - 1);
    long long weights = 0;
    for (size_t l = 0; l + 1 < sizes.size(); ++l) {
        net.emplace_back(sizes[l], sizes[l + 1]);
        net.back().randomize(seed * 0x9E3779B9u + (uint32_t)l * 0x85EBCA6Bu + 1);
        weights += (long long)sizes[l] * sizes[l + 1];
    }
    long long weight_bytes = 0, theta_bytes = 0;
    for (const BinaryLinear& L : net) {
        weight_bytes += 4LL * L.out() * L.words_per_row();
        theta_bytes  += 2LL * L.out();
    }

    printf("network:");
    for (int s : sizes) printf(" %d", s);
    printf("  | %lld weights, %.1f KB packed + %.1f KB thresholds\n", weights, weight_bytes / 1024.0, theta_bytes / 1024.0);
    printf("lr 1/2^%d, decay every %d, %d bit(s) per pixel, %s selection, seed %u | %zu train / %d validation images | %d thread(s)\n",
           lr_shift, decay_every, levels, surrogate ? "surrogate" : "window", seed, n_train, val_size, threads);
    fflush(stdout);

    LinearTrainConfig hidden, output;
    hidden.lr_shift = output.lr_shift = lr_shift;
    hidden.surrogate = surrogate;
    hidden.pool = output.pool = pool.get();
    output.train_wrong = true;
    output.thresholds  = ThresholdRule::ErrorDriven;
    std::vector<LinearTrainer> trainers;
    trainers.reserve(net.size());
    for (size_t l = 0; l < net.size(); ++l)
        trainers.emplace_back(net[l], l + 1 == net.size() ? output : hidden);
    std::vector<Trainable*> layers;
    for (LinearTrainer& t : trainers) layers.push_back(&t);

    Rng rng(seed * 7919u + 13);
    std::vector<int> order(n_train);
    for (size_t i = 0; i < n_train; ++i) order[i] = (int)i;

    ModelInfo info;
    info.input_levels = levels;
    info.input_pixels = 784;
    info.num_classes = NUM_CLASSES;
    info.bits_per_class = BITS_PER_CLASS;

    double best_val = -1;
    int best_epoch = 0;
    const size_t val_begin = n_total - (size_t)val_size;
    const auto run_start = std::chrono::steady_clock::now();
    for (int e = 1; e <= epochs; ++e) {
        int shift = lr_shift + (decay_every > 0 ? (e - 1) / decay_every : 0);
        for (LinearTrainer& t : trainers) t.set_lr_shift(shift);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = (int)order.size() - 1; i > 0; --i) std::swap(order[i], order[rng.below(i + 1)]);
        for (int idx : order) {
            int label = train.labels[idx];
            train_step_with(layers, train.images[idx],
                            [&](const BitVec& out) { return class_votes(out, label); }, rng);
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        Score va = classify(net, train, val_begin, n_total, pool.get());
        Score tr = classify(net, train, 0, std::min<size_t>(10000, n_train), pool.get());
        bool improved = va.scored > best_val;
        if (improved) {
            best_val = va.scored;
            best_epoch = e;
            if (!save_model(out_path, net, info)) fprintf(stderr, "warning: could not save %s\n", out_path.c_str());
        }
        double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
        int eta_min = (int)(total / e * (epochs - e) / 60);
        printf("epoch %3d (lr 1/2^%d): val %.2f%% (bits only %.2f%%, %.1f%% confused) | train(10k) %.2f%% | %.0fs | left ~%dh%02dm%s\n",
               e, shift, va.scored, va.bits, va.confused, tr.scored, secs, eta_min / 60, eta_min % 60,
               improved ? "  *best" : "");
        fflush(stdout);
    }

    Model best;
    const char* err = nullptr;
    if (!load_model(out_path, best, &err)) { fprintf(stderr, "could not load %s: %s\n", out_path.c_str(), err); return 1; }
    Score te = classify(best.layers, test, 0, test.images.size(), pool.get());
    printf("\nbest validation %.2f%% at epoch %d, saved to %s\n", best_val, best_epoch, out_path.c_str());
    printf("TEST accuracy of that model (loaded from the file): %.2f%% (bits only %.2f%%, %.1f%% confused)\n",
           te.scored, te.bits, te.confused);
    return 0;
}
