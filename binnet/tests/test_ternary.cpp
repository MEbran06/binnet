// Ternary weights (optional): checks against slow reference code.
//   - pre-activations with a mask
//   - the dead-zone rule: CounterOptimizer::active_mask vs the counter values
//   - LinearTrainer and SharedLinearTrainer with ternary: input votes (zero
//     weights pass none), and weights + masks after one update

#include "binnet/binary_linear.hpp"
#include "binnet/train/linear_trainer.hpp"
#include "binnet/train/shared_linear_trainer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace binnet;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

constexpr int K = CounterOptimizer::K, MID = 1 << (K - 1);

static BitVec random_bits(Rng& rng, int n) {
    BitVec v(n);
    for (int i = 0; i < n; ++i) v.set(i, rng.next() & 1u);
    return v;
}
static bool rule_active(int c, int depth) {
    const int delta = 1 << (K - 1 - depth);
    return c >= MID + delta || c < MID - delta;
}

static void test_preact() {
    Rng rng(1);
    BinaryLinear L(70, 9);
    L.randomize(3);
    L.enable_ternary();
    for (int i = 0; i < 9; ++i) {
        L.set_theta(i, (int)rng.below(7) - 3);
        for (int k = 0; k < L.words_per_row(); ++k) L.set_mask_word(i, k, rng.next());
    }
    BitVec x = random_bits(rng, 70);
    int bad = 0, bad_active = 0;
    for (int i = 0; i < 9; ++i) {
        int s = 0, n = 0;
        for (int j = 0; j < 70; ++j)
            if (L.weight_active(i, j)) { ++n; s += L.get_weight(i, j) == x.get(j) ? 1 : -1; }
        bad += L.preact(i, x) != s - L.theta(i);
        bad_active += L.active(i) != n;
    }
    CHECK(bad == 0 && bad_active == 0, "%d wrong pre-activations, %d wrong active counts", bad, bad_active);

    BinaryLinear B(70, 9);                       // all-active mask = the binary layer
    B.randomize(3);
    BinaryLinear T = B;
    T.enable_ternary();
    int diff = 0;
    for (int i = 0; i < 9; ++i) diff += B.preact(i, x) != T.preact(i, x);
    CHECK(diff == 0, "ternary with every weight active differs from binary");
}

static void test_dead_zone() {
    Rng rng(2);
    std::vector<uint32_t> w(4);
    for (auto& v : w) v = rng.next();
    for (int depth = 1; depth < K; ++depth) {
        std::vector<uint32_t> ww = w;
        CounterOptimizer opt(ww.data(), ww.size(), 0);
        opt.set_start_distance(1u << (K - 1 - depth));
        int bad_start = 0;
        for (size_t k = 0; k < ww.size(); ++k) {
            bad_start += opt.active_mask(k, depth) != ~0u;
            for (int l = 0; l < 32; ++l) {
                int c = opt.counter(k, l), d = 1 << (K - 1 - depth);
                bad_start += c != (((w[k] >> l) & 1u) ? MID + d : MID - 1 - d);
            }
        }
        CHECK(bad_start == 0, "depth %d: start counters wrong (%d)", depth, bad_start);
        int bad = 0;
        for (int step = 0; step < 300; ++step) {
            size_t k = rng.below((uint32_t)ww.size());
            opt.nudge(k, rng.next(), ~0u, rng);
            uint32_t m = opt.active_mask(k, depth);
            for (int l = 0; l < 32; ++l) bad += (((m >> l) & 1u) != 0) != rule_active(opt.counter(k, l), depth);
            for (int l = 0; l < 32; ++l) bad += (int)((ww[k] >> l) & 1u) != (opt.counter(k, l) >= MID);
        }
        CHECK(bad == 0, "depth %d: %d lanes where the mask or weight disagrees with the counter", depth, bad);
    }
}

// Reference for one training step on a layer whose counters all start at the
// ternary start (mid + delta or mid - 1 - delta): each weight moves by the
// sign of its votes (lr_shift 0), then mask = rule(counter).
struct Ref {
    int in, out, depth;
    std::vector<int> c;                       // counter per weight
    Ref(const BinaryLinear& L, int d) : in(L.in()), out(L.out()), depth(d), c((size_t)L.in() * L.out()) {
        int delta = 1 << (K - 1 - d);
        for (int i = 0; i < out; ++i)
            for (int j = 0; j < in; ++j) c[(size_t)i * in + j] = L.get_weight(i, j) ? MID + delta : MID - 1 - delta;
    }
    bool weight(int i, int j) const { return c[(size_t)i * in + j] >= MID; }
    bool active(int i, int j) const { return rule_active(c[(size_t)i * in + j], depth); }
};

static void test_linear_trainer() {
    Rng rng(4);
    const int in = 45, out = 37;
    for (int depth : {1, 3}) {
        BinaryLinear L(in, out);
        L.randomize(rng.next());
        LinearTrainConfig cfg;
        cfg.window_scale = 1e6; cfg.lr_shift = 0; cfg.ternary = depth;
        LinearTrainer T(L, cfg);
        Ref ref(L, depth);
        // First step: every weight active. Votes and update.
        for (int step = 0; step < 3; ++step) {
            BitVec x = random_bits(rng, in);
            BinaryLinear before = L;
            T.forward_train(x);
            Votes v(out);
            for (int& e : v) e = (int)rng.below(3) - 1;
            Votes got = T.backward(v, rng);
            int bad_votes = 0;
            for (int j = 0; j < in; ++j) {
                int want = 0;
                for (int i = 0; i < out; ++i)
                    if (v[i] && ref.active(i, j)) want += ref.weight(i, j) == (v[i] > 0) ? 1 : -1;
                bad_votes += got[j] != want;
            }
            CHECK(bad_votes == 0, "depth %d step %d: %d wrong input votes", depth, step, bad_votes);
            for (int i = 0; i < out; ++i)
                if (v[i])
                    for (int j = 0; j < in; ++j) {
                        bool want_one = (v[i] > 0) == x.get(j);
                        int& c = ref.c[(size_t)i * in + j];
                        if (want_one && c < (1 << K) - 1) ++c;
                        if (!want_one && c > 0) --c;
                    }
            int bad_w = 0, bad_m = 0;
            for (int i = 0; i < out; ++i)
                for (int j = 0; j < in; ++j) {
                    bad_w += L.get_weight(i, j) != ref.weight(i, j);
                    bad_m += L.weight_active(i, j) != ref.active(i, j);
                }
            CHECK(bad_w == 0 && bad_m == 0, "depth %d step %d: %d wrong weights, %d wrong masks", depth, step, bad_w, bad_m);
        }
        long inactive = 0;
        for (int i = 0; i < out; ++i) inactive += in - L.active(i);
        CHECK(inactive > 0, "depth %d: no weight ever became zero (test would be vacuous)", depth);
    }
}

static void test_shared_trainer() {
    Rng rng(5);
    const int in = 40, out = 33, depth = 2;
    BinaryLinear L(in, out);
    L.randomize(9);
    SharedLinearConfig cfg;
    cfg.surrogate = false; cfg.window_scale = 1e6; cfg.lr_shift = 0; cfg.batch = 1;
    cfg.thresholds = SharedThresholds::None; cfg.max_steps = 4; cfg.ternary = depth;
    SharedLinearTrainer T(L, cfg);
    Ref ref(L, depth);
    // One sequence of 3 steps, then the batch's majority nudge.
    std::vector<BitVec> xs;
    std::vector<Votes> vs;
    T.begin_sequence();
    for (int t = 0; t < 3; ++t) { xs.push_back(random_bits(rng, in)); T.forward_step(xs.back()); }
    std::vector<long> sum((size_t)in * out, 0);
    for (int t = 2; t >= 0; --t) {
        Votes v(out);
        for (int& e : v) e = (int)rng.below(3) - 1;
        T.backward_step(t, v, rng);
        for (int i = 0; i < out; ++i)
            if (v[i])
                for (int j = 0; j < in; ++j) sum[(size_t)i * in + j] += ((v[i] > 0) == xs[t].get(j)) ? 1 : -1;
    }
    T.end_sequence(rng);
    for (size_t q = 0; q < sum.size(); ++q) ref.c[q] += sum[q] > 0 ? 1 : sum[q] < 0 ? -1 : 0;
    int bad_w = 0, bad_m = 0;
    for (int i = 0; i < out; ++i)
        for (int j = 0; j < in; ++j) {
            bad_w += L.get_weight(i, j) != ref.weight(i, j);
            bad_m += L.weight_active(i, j) != ref.active(i, j);
        }
    CHECK(bad_w == 0 && bad_m == 0, "shared trainer: %d wrong weights, %d wrong masks", bad_w, bad_m);
}

// The sparse (proximal) rule: counters simulated exactly over several batches.
static void test_sparse_rule() {
    Rng rng(6);
    const int in = 40, out = 33, T = 8;
    const double lam = 0.6;
    BinaryLinear L(in, out);
    L.randomize(11);
    SharedLinearConfig cfg;
    cfg.surrogate = false; cfg.window_scale = 1e6; cfg.lr_shift = 0; cfg.batch = 1;
    cfg.thresholds = SharedThresholds::None; cfg.max_steps = T; cfg.sparse = lam;
    std::vector<int> c((size_t)in * out);
    for (int i = 0; i < out; ++i)
        for (int j = 0; j < in; ++j) c[(size_t)i * in + j] = L.get_weight(i, j) ? MID + 1 : MID - 2;
    SharedLinearTrainer tr(L, cfg);
    int moved_up = 0, moved_down = 0, shrunk = 0, zero_now = 0;
    for (int batch = 0; batch < 12; ++batch) {
        std::vector<BitVec> xs;
        tr.begin_sequence();
        for (int t = 0; t < T; ++t) { xs.push_back(random_bits(rng, in)); tr.forward_step(xs.back()); }
        std::vector<long> S((size_t)in * out, 0);
        std::vector<long> n(out, 0);
        // Rows 0-10 vote consistently (+), rows 11-21 consistently (-), the rest at random.
        for (int t = T - 1; t >= 0; --t) {
            Votes v(out);
            for (int i = 0; i < out; ++i) v[i] = (int)rng.below(3) - 1;
            tr.backward_step(t, v, rng);
            for (int i = 0; i < out; ++i)
                if (v[i]) {
                    ++n[i];
                    for (int j = 0; j < in; ++j) S[(size_t)i * in + j] += ((v[i] > 0) == xs[t].get(j)) ? 1 : -1;
                }
        }
        tr.end_sequence(rng);
        for (int i = 0; i < out; ++i)
            for (int j = 0; j < in; ++j) {
                int& cc = c[(size_t)i * in + j];
                long s = S[(size_t)i * in + j];
                if (n[i] > 0 && s > lam * n[i]) {
                    bool extra = cc == MID - 1;
                    cc = std::min(cc + 1 + (extra ? 1 : 0), (1 << K) - 1); ++moved_up;
                } else if (n[i] > 0 && s < -lam * n[i]) {
                    bool extra = cc == MID;
                    cc = std::max(cc - 1 - (extra ? 1 : 0), 0); ++moved_down;
                } else if (cc > MID) { --cc; ++shrunk; }
                else if (cc < MID - 1) { ++cc; ++shrunk; }
            }
        int bad_w = 0, bad_m = 0;
        zero_now = 0;
        for (int i = 0; i < out; ++i)
            for (int j = 0; j < in; ++j) {
                int cc = c[(size_t)i * in + j];
                bad_w += L.get_weight(i, j) != (cc >= MID);
                bad_m += L.weight_active(i, j) != (cc != MID && cc != MID - 1);
                zero_now += cc == MID || cc == MID - 1;
            }
        CHECK(bad_w == 0 && bad_m == 0, "sparse batch %d: %d wrong weights, %d wrong masks", batch, bad_w, bad_m);
    }
    CHECK(moved_up > 0 && moved_down > 0 && shrunk > 0 && zero_now > 0,
          "sparse test covers too little (up %d, down %d, shrink %d, zero %d)", moved_up, moved_down, shrunk, zero_now);
}

// Averaged-vote thresholding (rda): every weight's average simulated exactly.
static void test_rda() {
    Rng rng(8);
    const int in = 40, out = 33, T = 8, shift = 2;
    const double lam = 0.1;
    BinaryLinear L(in, out);
    L.randomize(13);
    SharedLinearConfig cfg;
    cfg.surrogate = false; cfg.window_scale = 1e6; cfg.batch = 1;
    cfg.thresholds = SharedThresholds::None; cfg.max_steps = T; cfg.rda = lam; cfg.rda_shift = shift;
    const int32_t ONE = SharedLinearTrainer::avg_one();
    std::vector<int32_t> a((size_t)in * out);
    std::vector<bool> sign((size_t)in * out);
    for (int i = 0; i < out; ++i)
        for (int j = 0; j < in; ++j) {
            sign[(size_t)i * in + j] = L.get_weight(i, j);
            a[(size_t)i * in + j] = L.get_weight(i, j) ? ONE / 2 : -ONE / 2;
        }
    SharedLinearTrainer tr(L, cfg);
    int all_active = 1;
    for (int i = 0; i < out; ++i) all_active &= L.active(i) == in;
    CHECK(all_active, "rda: weights should start active");
    long turned_off = 0, turned_on = 0;
    std::vector<bool> was_active((size_t)in * out, true);
    for (int batch = 0; batch < 10; ++batch) {
        std::vector<BitVec> xs;
        tr.begin_sequence();
        for (int t = 0; t < T; ++t) { xs.push_back(random_bits(rng, in)); tr.forward_step(xs.back()); }
        std::vector<long> S((size_t)in * out, 0), n(out, 0);
        for (int t = T - 1; t >= 0; --t) {
            Votes v(out);
            for (int i = 0; i < out; ++i) v[i] = i < 8 ? 1 : (i < 12 ? 0 : (int)rng.below(3) - 1);   // some rows consistent, some silent
            tr.backward_step(t, v, rng);
            for (int i = 0; i < out; ++i)
                if (v[i]) {
                    ++n[i];
                    for (int j = 0; j < in; ++j) S[(size_t)i * in + j] += ((v[i] > 0) == xs[t].get(j)) ? 1 : -1;
                }
        }
        tr.end_sequence(rng);
        int bad_w = 0, bad_m = 0;
        for (int i = 0; i < out; ++i)
            for (int j = 0; j < in; ++j) {
                size_t q = (size_t)i * in + j;
                int32_t g = n[i] > 0 ? (int32_t)((int64_t)S[q] * ONE / n[i]) : 0;
                a[q] += (g - a[q]) / (1 << shift);
                if (a[q] > 0) sign[q] = true; else if (a[q] < 0) sign[q] = false;
                bool act = std::llabs((int64_t)a[q]) > (int64_t)std::llround(lam * ONE);
                bad_w += L.get_weight(i, j) != sign[q];
                bad_m += L.weight_active(i, j) != act;
                if (was_active[q] && !act) ++turned_off;
                if (!was_active[q] && act) ++turned_on;
                was_active[q] = act;
            }
        CHECK(bad_w == 0 && bad_m == 0, "rda batch %d: %d wrong weights, %d wrong masks", batch, bad_w, bad_m);
    }
    CHECK(turned_off > 0 && turned_on > 0, "rda test covers too little (off %ld, on %ld)", turned_off, turned_on);
}

int main() {
    test_preact();
    test_dead_zone();
    test_linear_trainer();
    test_shared_trainer();
    test_sparse_rule();
    test_rda();
    if (failures) { printf("%d check(s) failed\n", failures); return 1; }
    printf("all ternary checks passed\n");
    return 0;
}
