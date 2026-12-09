// Checks the binary RNN / GRU cells and their training (backpropagation through
// time with votes) against slow reference code. Training uses a huge window,
// so every output with a vote is trained (no randomness), no threshold
// changes, and lr_shift 0, so each weight ends up at the sign of its summed
// votes (ties keep the old value).

#include "binnet/class_code.hpp"
#include "binnet/recurrent.hpp"
#include "binnet/train/recurrent_trainer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace binnet;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static BitVec random_bits(Rng& rng, int n) {
    BitVec v(n);
    for (int i = 0; i < n; ++i) v.set(i, rng.next() & 1u);
    return v;
}

static void test_concat_and_gru_step() {
    Rng rng(1);
    BitVec h = random_bits(rng, 64), x = random_bits(rng, 37);
    BitVec hx = concat_state(h, x);
    bool ok = hx.n == 101;
    for (int i = 0; i < 64; ++i) ok &= hx.get(i) == h.get(i);
    for (int i = 0; i < 37; ++i) ok &= hx.get(64 + i) == x.get(i);
    CHECK(ok, "concat_state layout");

    BinaryGRU g(64, 37);
    g.gate.randomize(2); g.cand.randomize(3);
    BitVec out = g.step(h, x), z = g.gate(hx), c = g.cand(hx);
    int bad = 0;
    for (int i = 0; i < 64; ++i) bad += out.get(i) != (z.get(i) ? h.get(i) : c.get(i));
    CHECK(bad == 0, "GRU step: %d wrong bits", bad);
}

// Reference: weight-vote sums for one layer, and W^T err for the input.
struct RefLayer {
    const BinaryLinear& L;
    std::vector<long> sum;
    explicit RefLayer(const BinaryLinear& l) : L(l), sum((size_t)l.out() * l.in(), 0) {}
    // Train with votes v on the output for input x; returns votes for the input.
    std::vector<int> backward(const BitVec& x, const std::vector<int>& v) {
        std::vector<int> vin(L.in(), 0);
        for (int i = 0; i < L.out(); ++i) {
            if (!v[i]) continue;
            bool target = v[i] > 0;
            for (int j = 0; j < L.in(); ++j) {
                vin[j] += L.get_weight(i, j) == target ? 1 : -1;
                sum[(size_t)i * L.in() + j] += (target == x.get(j)) ? 1 : -1;
            }
        }
        return vin;
    }
    int wrong_after(const BinaryLinear& trained) const {
        int bad = 0;
        for (int i = 0; i < L.out(); ++i)
            for (int j = 0; j < L.in(); ++j) {
                long s = sum[(size_t)i * L.in() + j];
                bool want = s > 0 ? true : s < 0 ? false : L.get_weight(i, j);
                bad += trained.get_weight(i, j) != want;
            }
        return bad;
    }
};

static void test_bptt(bool gru) {
    const int N = 64, X = 7, OUT = 8, T = 5;
    Rng rng(gru ? 11 : 12);
    BinaryRNN rnn(N, X);
    BinaryGRU g(N, X);
    BinaryLinear out(N, OUT);
    rnn.cell.randomize(rng.next()); g.gate.randomize(rng.next()); g.cand.randomize(rng.next());
    out.randomize(rng.next());
    std::vector<BitVec> xs;
    for (int t = 0; t < T; ++t) xs.push_back(random_bits(rng, X));
    std::vector<std::vector<int>> loss(T, std::vector<int>(OUT));
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < OUT; ++i) loss[t][i] = (int)rng.below(3) - 1;
    loss[2].clear();                                     // a step without loss

    const BinaryRNN rnn0 = rnn;
    const BinaryGRU g0 = g;
    const BinaryLinear out0 = out;

    // Reference forward + backward.
    std::vector<BitVec> hs{BitVec(N)}, zs, cs;
    for (int t = 0; t < T; ++t) {
        BitVec hx = concat_state(hs.back(), xs[t]);
        if (!gru) hs.push_back(rnn0.cell(hx));
        else { zs.push_back(g0.gate(hx)); cs.push_back(g0.cand(hx)); hs.push_back(g0.step(hs.back(), xs[t])); }
    }
    RefLayer r_cell(gru ? g0.cand : rnn0.cell), r_gate(g0.gate), r_out(out0);
    std::vector<int> dh(N, 0);
    for (int t = T - 1; t >= 0; --t) {
        std::vector<int> vh = dh;
        if (!loss[t].empty()) {
            std::vector<int> v = r_out.backward(hs[t + 1], loss[t]);
            for (int i = 0; i < N; ++i) vh[i] += v[i];
        }
        BitVec hx = concat_state(hs[t], xs[t]);
        if (!gru) {
            std::vector<int> v = r_cell.backward(hx, vh);
            dh.assign(v.begin(), v.begin() + N);
        } else {
            std::vector<int> vz(N, 0), vc(N, 0), d(N, 0);
            for (int i = 0; i < N; ++i) {
                int v = vh[i];
                if (!v) continue;
                if (zs[t].get(i)) d[i] += v; else vc[i] = v;
                if (hs[t].get(i) != cs[t].get(i)) vz[i] = (hs[t].get(i) == (v > 0)) ? std::abs(v) : -std::abs(v);
            }
            std::vector<int> a = r_gate.backward(hx, vz), b = r_cell.backward(hx, vc);
            for (int i = 0; i < N; ++i) d[i] += a[i] + b[i];
            dh = d;
        }
    }

    // The trainer.
    RecurrentTrainConfig cfg;
    for (SharedLinearConfig* c : {&cfg.cell, &cfg.gate, &cfg.output}) {
        c->surrogate = false; c->window_scale = 1e6; c->lr_shift = 0; c->batch = 1;
        c->thresholds = SharedThresholds::None; c->max_steps = T;
    }
    RecurrentTrainer tr = gru ? RecurrentTrainer(g, out, cfg) : RecurrentTrainer(rnn, out, cfg);
    std::vector<double> profile(T, 0.0);
    tr.train_sequence(xs, [&](int t, const BitVec&) { return loss[t]; }, rng, &profile);

    int bad_states = 0;
    for (int t = 0; t < T; ++t) bad_states += tr.state(t).words != hs[t + 1].words;
    CHECK(bad_states == 0, "%s: %d wrong states", gru ? "GRU" : "RNN", bad_states);
    CHECK(r_out.wrong_after(out) == 0, "%s: %d wrong output weights", gru ? "GRU" : "RNN", r_out.wrong_after(out));
    int bc = r_cell.wrong_after(gru ? g.cand : rnn.cell);
    CHECK(bc == 0, "%s: %d wrong cell weights", gru ? "GRU" : "RNN", bc);
    if (gru) CHECK(r_gate.wrong_after(g.gate) == 0, "GRU: %d wrong gate weights", r_gate.wrong_after(g.gate));
    bool changed = false;
    const BinaryLinear& cell_after = gru ? g.cand : rnn.cell;
    const BinaryLinear& cell_before = gru ? g0.cand : rnn0.cell;
    for (int i = 0; i < N && !changed; ++i)
        for (int j = 0; j < N + X; ++j) changed |= cell_after.get_weight(i, j) != cell_before.get_weight(i, j);
    CHECK(changed, "%s: the cell never changed (test would be vacuous)", gru ? "GRU" : "RNN");
    CHECK(profile[0] > 0, "%s: no votes reached the first step", gru ? "GRU" : "RNN");
}

// LSTM: reference forward (cell counters) and backward (gate votes, carry).
static void test_bptt_lstm() {
    const int N = 64, X = 7, OUT = 8, T = 6, CMAX = 3;
    Rng rng(13);
    BinaryLSTM m(N, X, CMAX);
    BinaryLinear out(N, OUT);
    m.forget.randomize(rng.next()); m.ingate.randomize(rng.next()); m.cand.randomize(rng.next());
    out.randomize(rng.next());
    std::vector<BitVec> xs;
    for (int t = 0; t < T; ++t) xs.push_back(random_bits(rng, X));
    std::vector<std::vector<int>> loss(T, std::vector<int>(OUT));
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < OUT; ++i) loss[t][i] = (int)rng.below(3) - 1;
    loss[2].clear();
    const BinaryLSTM m0 = m;
    const BinaryLinear out0 = out;

    std::vector<BitVec> hs{BitVec(N)}, fs, is, gs;
    std::vector<std::vector<int>> cs{std::vector<int>(N, 0)};
    for (int t = 0; t < T; ++t) {
        BitVec hx = concat_state(hs.back(), xs[t]);
        fs.push_back(m0.forget(hx)); is.push_back(m0.ingate(hx)); gs.push_back(m0.cand(hx));
        std::vector<int> c(N);
        BitVec h(N);
        for (int j = 0; j < N; ++j) {
            int v = fs[t].get(j) ? cs.back()[j] : 0;
            if (is[t].get(j)) v += gs[t].get(j) ? 1 : -1;
            c[j] = std::max(-CMAX, std::min(CMAX, v));
            if (c[j] > 0) h.set(j, true);
        }
        cs.push_back(c); hs.push_back(h);
    }
    // Check the inference step gives the same states.
    {
        BitVec h(N);
        std::vector<int8_t> c(N, 0);
        int bad = 0;
        for (int t = 0; t < T; ++t) {
            m0.step(h, c, xs[t]);
            bad += h.words != hs[t + 1].words;
            for (int j = 0; j < N; ++j) bad += c[j] != cs[t + 1][j];
        }
        CHECK(bad == 0, "LSTM step differs from the reference (%d)", bad);
    }
    RefLayer rf(m0.forget), ri(m0.ingate), rg(m0.cand), ro(out0);
    std::vector<int> dh(N, 0), dc(N, 0);
    long kept_carry = 0;
    for (int t = T - 1; t >= 0; --t) {
        std::vector<int> vh = dh;
        if (!loss[t].empty()) {
            std::vector<int> v = ro.backward(hs[t + 1], loss[t]);
            for (int j = 0; j < N; ++j) vh[j] += v[j];
        }
        std::vector<int> vf(N, 0), vi(N, 0), vg(N, 0), carry(N, 0);
        for (int j = 0; j < N; ++j) {
            int v = vh[j] + dc[j];
            if (!v) continue;
            bool want = v > 0;
            if (is[t].get(j)) vg[j] = v;
            vi[j] = (gs[t].get(j) == want) ? std::abs(v) : -std::abs(v);
            if (cs[t][j] != 0) vf[j] = ((cs[t][j] > 0) == want) ? std::abs(v) : -std::abs(v);
            if (fs[t].get(j)) { carry[j] = v; ++kept_carry; }
        }
        BitVec hx = concat_state(hs[t], xs[t]);
        std::vector<int> a = rf.backward(hx, vf), b = ri.backward(hx, vi), c = rg.backward(hx, vg);
        for (int j = 0; j < N; ++j) dh[j] = a[j] + b[j] + c[j];
        dc = carry;
    }

    RecurrentTrainConfig cfg;
    for (SharedLinearConfig* c : {&cfg.cell, &cfg.gate, &cfg.forget, &cfg.output}) {
        c->surrogate = false; c->window_scale = 1e6; c->lr_shift = 0; c->batch = 1;
        c->thresholds = SharedThresholds::None; c->max_steps = T;
    }
    RecurrentTrainer tr(m, out, cfg);
    tr.train_sequence(xs, [&](int t, const BitVec&) { return loss[t]; }, rng);

    int bad_states = 0;
    for (int t = 0; t < T; ++t) {
        bad_states += tr.state(t).words != hs[t + 1].words;
        for (int j = 0; j < N; ++j) bad_states += tr.cell(t)[j] != cs[t + 1][j];
    }
    CHECK(bad_states == 0, "LSTM: %d wrong states or cells", bad_states);
    CHECK(ro.wrong_after(out) == 0, "LSTM: %d wrong output weights", ro.wrong_after(out));
    CHECK(rf.wrong_after(m.forget) == 0, "LSTM: %d wrong forget-gate weights", rf.wrong_after(m.forget));
    CHECK(ri.wrong_after(m.ingate) == 0, "LSTM: %d wrong input-gate weights", ri.wrong_after(m.ingate));
    CHECK(rg.wrong_after(m.cand) == 0, "LSTM: %d wrong candidate weights", rg.wrong_after(m.cand));
    CHECK(kept_carry > 0, "LSTM test never carried votes through the cell (vacuous)");
}

// Weights must not move until `batch` sequences have been seen.
static void test_batch_waits() {
    Rng rng(5);
    BinaryRNN rnn(32, 4);
    BinaryLinear out(32, 8);
    rnn.cell.randomize(1); out.randomize(2);
    const BinaryRNN before = rnn;
    RecurrentTrainConfig cfg;
    for (SharedLinearConfig* c : {&cfg.cell, &cfg.gate, &cfg.output}) { c->lr_shift = 0; c->batch = 3; c->max_steps = 6; }
    RecurrentTrainer tr(rnn, out, cfg);
    std::vector<BitVec> xs;
    for (int t = 0; t < 6; ++t) xs.push_back(random_bits(rng, 4));
    auto loss = [](int, const BitVec& o) { return class_votes(o, 1); };
    tr.train_sequence(xs, loss, rng);
    tr.train_sequence(xs, loss, rng);
    bool same = true;
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 36; ++j) same &= rnn.cell.get_weight(i, j) == before.cell.get_weight(i, j);
    CHECK(same, "weights moved before the batch was complete");
    tr.train_sequence(xs, loss, rng);
    bool moved = false;
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 36; ++j) moved |= rnn.cell.get_weight(i, j) != before.cell.get_weight(i, j);
    CHECK(moved, "weights did not move after the batch");
}

int main() {
    test_concat_and_gru_step();
    test_bptt(false);
    test_bptt(true);
    test_bptt_lstm();
    test_batch_waits();
    if (failures) { printf("%d check(s) failed\n", failures); return 1; }
    printf("all recurrent checks passed\n");
    return 0;
}
