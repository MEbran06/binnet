// The Trainer end to end on a task with a known answer, and its promises: the
// result does not depend on the number of threads, and the same seed gives the
// same model.
#include "binnet/binnet.hpp"
#include "check.hpp"
using namespace binnet;

// Inputs: 128 random bits. Label: which of 4 fixed random +-1 patterns agrees
// most with the input (a linear teacher: learnable to 100%).
struct Teacher {
    std::vector<BitVec> w;
    Teacher() { Rng g(77); for (int c = 0; c < 4; ++c) { BitVec b(128); for (int i = 0; i < 128; ++i) b.set(i, g.next() & 1); w.push_back(b); } }
    int label(const BitVec& x) const {
        int best = 0, bs = -1000;
        for (int c = 0; c < 4; ++c) { int s = 0; for (int i = 0; i < 128; ++i) s += x.get(i) == w[c].get(i) ? 1 : -1; if (s > bs) { bs = s; best = c; } }
        return best;
    }
};
struct Data {
    std::vector<BitVec> x; std::vector<int> y;
    Data(int n, uint64_t seed, const Teacher& t) {
        Rng g(seed);
        for (int k = 0; k < n; ++k) { BitVec b(128); for (int i = 0; i < 128; ++i) b.set(i, g.next() & 1); x.push_back(b); y.push_back(t.label(b)); }
    }
    size_t size() const { return x.size(); }
    Example<BitVec> get(size_t i) const { return {x[i], {y[i]}, 0}; }
};
struct Net : Module {
    Linear h{this, 128, 256};
    Classifier out{this, 256, 4};
    Output forward(const BitVec& x) { return out(h(Tensor(x))); }
};

struct Soft : Module {
    Linear h{this, 128, 256};
    Softmax out{this, 256, 4, 32};
    Output forward(const BitVec& x) { return out(h(Tensor(x))); }
};

int main() {
    Teacher teacher;
    Data train(4000, 1, teacher), val(1000, 2, teacher);
    // ---- it learns ----
    Net m;
    Trainer<Net> tr(m, TrainConfig().epochs(8).batch(16).threads(2).seed(5).quiet(true));
    const Metrics before = tr.evaluate(val);
    tr.fit(train, &val);
    const Metrics after = tr.evaluate(val);
    printf("linear teacher, 4 classes: accuracy %.1f%% before, %.1f%% after (%.3f bits)\n", 100 * before.accuracy, 100 * after.accuracy, after.bits);
    CHECK(after.accuracy > 0.75);
    // the same with a Softmax head: probabilities, and the cross-entropy goes down
    {
        Soft ms;
        Trainer<Soft> ts(ms, TrainConfig().epochs(8).batch(16).threads(2).seed(5).quiet(true));
        const Metrics b0 = ts.evaluate(val);
        ts.fit(train, &val);
        const Metrics a0 = ts.evaluate(val);
        printf("with a Softmax head: accuracy %.1f%%, %.3f bits (before: %.3f bits)\n", 100 * a0.accuracy, a0.bits, b0.bits);
        CHECK(a0.accuracy > 0.75);
        CHECK(a0.bits < b0.bits && a0.bits < 1.0);
    }
    // ---- same result on 1 and 3 threads, and for the same seed ----
    auto run = [&](int threads, uint64_t seed) {
        Net n;
        Trainer<Net> t(n, TrainConfig().epochs(2).batch(16).threads(threads).seed(seed).quiet(true));
        t.fit(train, &val);
        return n.to_bytes();
    };
    const auto a = run(1, 9), b = run(3, 9), c = run(1, 9), d = run(1, 10);
    CHECK(a == b);
    CHECK(a == c);
    CHECK(a != d);
    // one sample per update: the layers split each step over the threads; same result
    {
        struct Wide : Module {                     // wide enough for the layers to split their work
            Linear h{this, 512, 512};
            Classifier out{this, 512, 4};
            Output forward(const BitVec& x) { BitVec y(512); for (int i = 0; i < 512; ++i) y.set(i, x.get(i % 128)); return out(h(Tensor(y))); }
        };
        auto run1 = [&](int threads) {
            Wide n;
            Trainer<Wide> t(n, TrainConfig().epochs(2).batch(1).lr(0.125).threads(threads).seed(4).quiet(true));
            t.fit(train);
            const Metrics m = t.evaluate(val);
            return std::make_pair(n.to_bytes(), m.accuracy);
        };
        const auto s1 = run1(1), s3 = run1(3);
        printf("one sample per update: accuracy %.1f%%\n", 100 * s1.second);
        CHECK(s1.first == s3.first);
        CHECK(s1.second > 0.75);
    }
    // ---- an auxiliary loss: trains what it reads, same result on 1 and 3 threads ----
    {
        struct AuxNet : Module {
            Linear h{this, 128, 256};
            Softmax side{this, 256, 4, 32};
            Linear h2{this, 256, 256};
            Classifier out{this, 256, 4};
            Output forward(const BitVec& x) {
                Tensor a = h(Tensor(x));
                aux_loss(side(a));
                return out(h2(a));
            }
        };
        CHECK(current_tape() == nullptr);
        auto runa = [&](int threads) {
            AuxNet n;
            Trainer<AuxNet> t(n, TrainConfig().epochs(2).batch(16).threads(threads).seed(5).quiet(true));
            t.fit(train);
            // the side output learned the task too (its votes were applied)
            int right = 0;
            for (size_t i = 0; i < val.size(); ++i) {
                auto ex = val.get(i);
                Output o = n.side(n.h(Tensor(ex.input)));
                right += o.predict(0) == ex.target[0];
            }
            return std::make_pair(n.to_bytes(), (double)right / val.size());
        };
        const auto x1 = runa(1), x3 = runa(3);
        printf("auxiliary output alone: accuracy %.1f%%\n", 100 * x1.second);
        CHECK(x1.first == x3.first);
        CHECK(x1.second > 0.6);
    }
    return test_result("test_nn_trainer");
}
