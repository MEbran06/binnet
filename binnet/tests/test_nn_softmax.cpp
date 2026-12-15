// Softmax: scores, the loss and the votes it puts on the output layer, against a
// direct calculation in floating point.
#include "binnet/binnet.hpp"
#include "check.hpp"
using namespace binnet;

struct Net : Module { Softmax out{this, 96, 13, 32}; };

int main() {
    Net m;
    m.init(11);
    Softmax& C = m.out;
    Rng r(5);
    Tensor h(2, 96);
    for (int t = 0; t < 2; ++t) for (int i = 0; i < 96; ++i) h[t].set(i, r.next() & 1);
    // ---- inference: integer outputs are the pre-activations; scores are code . y + bias ----
    Output o = C(h);
    CHECK(o.T() == 2 && (int)o.y[0].size() == 32 && o.node == -1);
    std::vector<double> s;
    o.scores(1, s);
    CHECK((int)s.size() == 13);
    // ---- training: loss and votes ----
    {
        Tape t; t.counting = true; TapeScope sc(&t);
        (void)C(h);
    }
    TrainSetup setup; setup.workers = 1; setup.batch = 1;
    C.train_begin(setup);
    Tape tape; TapeScope scope(&tape);
    Output ot = C(h);
    std::vector<int> target = {4, -1};
    const double loss = C.loss(ot, target);
    // floating-point reference at the training temperature sqrt(32 * 96)
    const double temp = std::sqrt(32.0 * 96);
    std::vector<double> sc;
    C.scores(ot.y[0], sc);
    double mx = sc[0];
    for (double v : sc) mx = std::max(mx, v);
    double z = 0;
    std::vector<double> p(13);
    for (int c = 0; c < 13; ++c) { p[c] = std::exp((sc[c] - mx) / temp); z += p[c]; }
    for (double& x : p) x /= z;
    CHECK_NEAR(loss, -std::log2(p[4]), 1e-9);
    // votes: 64 * (target code bit - mean bit under P), within rounding of the 2^-15 fixed point
    std::vector<std::vector<int>> codes(13, std::vector<int>(32));
    {   // read the codes back through the scores of unit outputs
        std::vector<int> e(32, 0);
        std::vector<double> s0, s1;
        C.scores(e, s0);
        for (int b = 0; b < 32; ++b) {
            e[b] = 1; C.scores(e, s1); e[b] = 0;
            for (int c = 0; c < 13; ++c) codes[c][b] = s1[c] - s0[c] > 0 ? 1 : 0;
        }
    }
    const Votes& g = tape.grad(ot.node)[0];
    bool ok = true;
    for (int b = 0; b < 32; ++b) {
        double mean = 0;
        for (int c = 0; c < 13; ++c) mean += p[c] * codes[c][b];
        const double want = 64 * (codes[4][b] - mean);
        ok &= std::fabs(g[b] - want) <= 1.0;
    }
    CHECK(ok);
    bool zero = true;                                    // no target at position 1: no votes there
    for (int x : tape.grad(ot.node)[1]) zero &= x == 0;
    CHECK(zero);
    // ---- the bias of the target class goes up, the others' do not ----
    std::vector<double> before;
    C.scores(std::vector<int>(32, 0), before);
    C.batch_end(1.0);
    std::vector<double> after;
    C.scores(std::vector<int>(32, 0), after);
    CHECK(after[4] > before[4]);
    bool down = true;
    for (int c = 0; c < 13; ++c) if (c != 4) down &= after[c] <= before[c];
    CHECK(down);
    C.train_end();
    return test_result("test_nn_softmax");
}
