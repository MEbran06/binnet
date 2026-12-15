// Linear: inference matches BinaryLinear, and training through the tape does exactly
// what driving SharedLinearTrainer by hand does (votes passed back, weights and
// thresholds after the batch), for two workers and a sequence of 3 positions.
#include "binnet/binnet.hpp"
#include "check.hpp"
using namespace binnet;

struct One : Module { Linear lin{this, 100, 70}; };

static Tensor random_tensor(int T, int n, Rng& r) {
    Tensor x(T, n);
    for (int t = 0; t < T; ++t) for (int i = 0; i < n; ++i) x[t].set(i, r.next() & 1);
    return x;
}

int main() {
    One m;
    m.init(7);
    Linear& L = m.lin;
    Rng r(3);
    // ---- inference ----
    {
        Tensor x = random_tensor(5, 100, r);
        Tensor y = L(x);
        bool ok = y.T() == 5 && y.n == 70 && y.node == -1;
        for (int t = 0; t < 5; ++t) ok &= y[t].words == L.weights().forward(x[t]).words;
        CHECK(ok);
    }
    // ---- training: the module against SharedLinearTrainer by hand ----
    const int T = 3, B = 4, W = 2;
    BinaryLinear ref = L.weights();                       // same starting weights
    SharedLinearConfig c; c.batch = B; c.max_steps = T;
    SharedLinearTrainer d0(ref, c), d1(ref, c);
    d0.set_deferred(true, B); d1.set_deferred(true, B); d1.share_from(d0);
    SharedLinearTrainer* dall[2] = {&d0, &d1};
    {   // the dry run that tells the layer how many positions a sample has
        Tape t; t.counting = true; TapeScope s(&t);
        (void)L(random_tensor(T, 100, r));
    }
    TrainSetup setup; setup.workers = W; setup.batch = B;
    L.train_begin(setup);
    L.set_rate(1.0);
    d0.set_rate(256); d1.set_rate(256);
    bool votes_ok = true;
    for (int s = 0; s < B; ++s) {
        const int w = s % W;
        Tensor x = random_tensor(T, 100, r);
        std::vector<Votes> v(T, Votes(70));
        for (auto& vt : v) for (int& q : vt) q = (int)(r.next() % 41) - 20;
        // by hand
        SharedLinearTrainer& d = *dall[w];
        Rng rr(1000 + s);
        d.begin_sequence();
        for (int t = 0; t < T; ++t) d.forward_step(x[t]);
        std::vector<Votes> vin(T);
        for (int t = T - 1; t >= 0; --t) vin[t] = d.backward_step(t, v[t], rr);
        d.end_sequence(rr);
        // through the tape
        Tape tape; tape.worker = w; tape.rng = Rng(1000 + s);
        TapeScope scope(&tape);
        L.sample_begin(w);
        Tensor xi = x;
        xi.node = tape.record(T, 100, nullptr);
        Tensor y = L(xi);
        for (int t = 0; t < T; ++t) tape.add(y.node, t, v[t]);
        tape.backward();
        L.sample_end(w, tape.rng);
        for (int t = 0; t < T; ++t) votes_ok &= tape.grad(xi.node)[t] == vin[t];
    }
    CHECK(votes_ok);
    const uint64_t seed = 0x1234567;
    for (int k = 0; k < L.merge_tasks(); ++k) L.merge(k, seed);
    L.batch_end(1.0);
    d0.absorb_rows(d1, 0, 70);
    d0.apply_deferred_rows(true, seed, 0, 70, dall, 2);
    d0.absorb_stats(d1); d0.end_batch(true); d1.end_batch(true);
    bool same = true, changed = false;
    for (int i = 0; i < 70; ++i) {
        same &= L.weights().theta(i) == ref.theta(i);
        for (int j = 0; j < 100; ++j) same &= L.weights().get_weight(i, j) == ref.get_weight(i, j);
    }
    {   // and training did something
        One fresh; fresh.init(7);
        for (int i = 0; i < 70 && !changed; ++i)
            for (int j = 0; j < 100; ++j) if (fresh.lin.weights().get_weight(i, j) != L.weights().get_weight(i, j)) { changed = true; break; }
    }
    CHECK(same);
    CHECK(changed);
    L.train_end();
    return test_result("test_nn_linear");
}
