// Attention: the forward pass against a direct implementation of its rule, and
// training end to end on a task only attention can do (copy the token from two
// positions back), with the same result at any thread count.
#include <climits>

#include "binnet/binnet.hpp"
#include "check.hpp"
using namespace binnet;

static BitVec random_bits(int n, Rng& g) {
    BitVec b(n);
    for (int i = 0; i < n; ++i) b.set(i, g.next() & 1);
    return b;
}

// The rule written out: scores q_t . k_u + rel[t - u] / 8 for u <= t, weights
// 2^(7 - e) for e = (best - score) / tau < 8, output the weighted majority of v.
static Tensor reference(Attention& a, const Tensor& x) {
    const int T = x.T(), d = a.head_bits();
    Tensor y(T, a.heads() * d);
    for (int h = 0; h < a.heads(); ++h) {
        Tensor q = a.projection(h, 0).forward(x), k = a.projection(h, 1).forward(x), v = a.projection(h, 2).forward(x);
        for (int t = 0; t < T; ++t) {
            std::vector<int> s(t + 1);
            int best = INT_MIN;
            for (int u = 0; u <= t; ++u) {
                int dot = 0;
                for (int i = 0; i < d; ++i) dot += q[t].get(i) == k[u].get(i) ? 1 : -1;
                s[u] = dot + (a.rel(h, t - u) >> 3);
                best = std::max(best, s[u]);
            }
            for (int b = 0; b < d; ++b) {
                long acc = 0;
                for (int u = 0; u <= t; ++u) {
                    const int e = (best - s[u]) / a.tau();
                    if (e < 8) acc += (v[u].get(b) ? 1 : -1) * (1L << (7 - e));
                }
                y[t].set(h * d + b, acc >= 0);
            }
        }
    }
    return y;
}

// Random tokens; the target at t >= 2 is the token at t - 2.
struct CopyData {
    std::vector<std::vector<int>> seqs;
    CopyData(int n, uint64_t seed) {
        Rng g(seed);
        for (int i = 0; i < n; ++i) {
            std::vector<int> s(16);
            for (int& x : s) x = (int)g.below(16);
            seqs.push_back(s);
        }
    }
    size_t size() const { return seqs.size(); }
    Example<std::vector<int>> get(size_t i) const {
        Example<std::vector<int>> ex{seqs[i], std::vector<int>(16, -1), 0};
        for (int t = 2; t < 16; ++t) { ex.target[t] = seqs[i][t - 2]; ex.units += 1; }
        return ex;
    }
};
struct Copier : Module {
    Embedding emb{this, 16, 128, 32};
    Attention att{this, 128, 2, 32, 16};
    Linear h{this, 128 + 64, 256};
    Softmax out{this, 256, emb};
    Output forward(const std::vector<int>& toks) {
        Tensor e = emb(toks);
        return out(h(concat(e, att(e))));
    }
};

int main() {
    // ---- forward = the rule ----
    {
        Module root;
        Attention a(&root, 96, 3, 32, 20);
        root.init(11);
        Rng g(5);
        for (int h = 0; h < 3; ++h)
            for (int dd = 0; dd < 20; ++dd) a.rel(h, dd) = (int)g.below(400) - 200;
        Tensor x(17, 96);
        for (int t = 0; t < 17; ++t) x[t] = random_bits(96, g);
        Tensor y = a(x), r = reference(a, x);
        CHECK(y.n == 96 && y.T() == 17);
        int diff = 0;
        for (int t = 0; t < 17; ++t) diff += y[t].words != r[t].words;
        CHECK(diff == 0);
        CHECK(a.tau() == 3);   // round(8 sqrt(32 / 256))
    }
    // ---- it learns to copy from two back (impossible from the current token: 4 bits) ----
    CopyData train(3000, 1), val(500, 2);
    std::vector<uint8_t> bytes1;
    {
        Copier m;
        Trainer<Copier> tr(m, TrainConfig().epochs(6).batch(16).threads(2).seed(3).quiet(true));
        const Metrics before = tr.evaluate(val);
        tr.fit(train, &val);
        const Metrics after = tr.evaluate(val);
        printf("copy from 2 back, 16 tokens: %.2f bits/token before, %.2f after, accuracy %.1f%%\n",
               before.bits_per_unit, after.bits_per_unit, 100 * after.accuracy);
        CHECK(after.bits_per_unit < 1.0);
        CHECK(after.accuracy > 0.8);
        // the distance scores should prefer distance 2 in at least one head
        bool prefers2 = false;
        for (int h = 0; h < 2; ++h) {
            int best = 0;
            for (int dd = 1; dd < 16; ++dd) if (m.att.rel(h, dd) > m.att.rel(h, best)) best = dd;
            prefers2 |= best == 2;
        }
        CHECK(prefers2);
        // save / load gives the same predictions
        Copier m2;
        const auto mb = m.to_bytes();
        CHECK(m2.from_bytes(mb.data(), mb.size()));
        Trainer<Copier> tr2(m2, TrainConfig().quiet(true));
        CHECK_NEAR(tr2.evaluate(val).bits, after.bits, 1e-9);
    }
    // ---- threads 1 == threads 3 ----
    {
        Copier a, b;
        Trainer<Copier> ta(a, TrainConfig().epochs(1).batch(16).threads(1).seed(9).quiet(true));
        Trainer<Copier> tb(b, TrainConfig().epochs(1).batch(16).threads(3).seed(9).quiet(true));
        CopyData small(400, 4);
        ta.fit(small);
        tb.fit(small);
        CHECK(a.to_bytes() == b.to_bytes());
    }
    return test_result("test_nn_attention");
}
