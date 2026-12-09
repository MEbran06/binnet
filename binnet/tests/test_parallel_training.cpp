// Multi-core training must give exactly the same result for any number of
// threads. Trains a small network (with sizes that aren't multiples of 32, to
// test the edges) on random data with 1, 2, 3 and 5 threads and compares
// every weight and threshold.
// Built and run by the binnet CMake project (see README.md).

#include "binnet/binary_linear.hpp"
#include "binnet/class_code.hpp"
#include "binnet/train/linear_trainer.hpp"
#include "binnet/train/thread_pool.hpp"

#include <cstdio>
#include <vector>

using namespace binnet;

static std::vector<BinaryLinear> train(int threads, int steps) {
    const int sizes[4] = {300, 100, 70, 40};
    std::vector<BinaryLinear> net;
    for (int l = 0; l < 3; ++l) { net.emplace_back(sizes[l], sizes[l + 1]); net.back().randomize(77 + l); }

    ThreadPool pool(threads);
    LinearTrainConfig hidden, output;
    hidden.pool = output.pool = &pool;
    hidden.surrogate = true;
    hidden.lr_shift = output.lr_shift = 2;
    output.train_wrong = true;
    output.thresholds = ThresholdRule::ErrorDriven;
    std::vector<LinearTrainer> trainers;
    trainers.reserve(3);
    for (int l = 0; l < 3; ++l) trainers.emplace_back(net[l], l == 2 ? output : hidden);
    std::vector<Trainable*> layers{&trainers[0], &trainers[1], &trainers[2]};

    Rng data(5), rng(9);
    for (int s = 0; s < steps; ++s) {
        BitVec x(300);
        for (int k = 0; k < x.num_words(); ++k) x.words[k] = data.next();
        x.words.back() &= tail_mask(300);
        int label = (int)data.below(10);
        train_step_with(layers, x, [&](const BitVec& out) { return class_votes(out, label); }, rng);
    }
    return net;
}

static bool same(const std::vector<BinaryLinear>& a, const std::vector<BinaryLinear>& b) {
    for (size_t l = 0; l < a.size(); ++l) {
        size_t nw = (size_t)a[l].out() * a[l].words_per_row();
        for (size_t k = 0; k < nw; ++k) if (a[l].weights()[k] != b[l].weights()[k]) return false;
        for (int i = 0; i < a[l].out(); ++i) if (a[l].theta(i) != b[l].theta(i)) return false;
    }
    return true;
}

int main() {
    const int steps = 400;
    std::vector<BinaryLinear> one = train(1, steps);
    int bad = 0;
    for (int threads : {2, 3, 5}) {
        bool ok = same(one, train(threads, steps));
        printf("%d threads vs 1 thread: %s\n", threads, ok ? "identical" : "DIFFERENT");
        bad += !ok;
    }
    printf(bad ? "%d FAILED\n" : "multi-core training is identical for any thread count\n", bad);
    return bad != 0;
}
