// Classifier: its votes (the target's block on, wrongly fired bits off) and its
// prediction (most fired bits, then the larger pre-activation sum).
#include "binnet/binnet.hpp"
#include "check.hpp"
using namespace binnet;

struct Net : Module { Classifier out{this, 64, 5}; };

int main() {
    Net m;
    m.init(3);
    Classifier& C = m.out;
    std::vector<double> s;
    // prediction from outputs
    std::vector<int> y(20, -5);            // nothing fired
    y[8] = 3; y[9] = 1;                    // class 2: two bits fired
    y[12] = 7;                             // class 3: one bit fired, larger value
    C.scores(y, s);
    CHECK((int)s.size() == 5);
    CHECK(std::max_element(s.begin(), s.end()) - s.begin() == 2);
    y[13] = 0;                             // class 3: now two fired too, larger sum -> class 3
    C.scores(y, s);
    CHECK(std::max_element(s.begin(), s.end()) - s.begin() == 3);
    // votes
    Rng r(8);
    Tensor h(1, 64);
    for (int i = 0; i < 64; ++i) h[0].set(i, r.next() & 1);
    { Tape t; t.counting = true; TapeScope sc(&t); (void)C(h); }
    TrainSetup setup; setup.workers = 1; setup.batch = 1;
    C.train_begin(setup);
    Tape tape; TapeScope scope(&tape);
    Output o = C(h);
    const double wrong = C.loss(o, {1});
    const Votes& g = tape.grad(o.node)[0];
    bool ok = true;
    for (int b = 0; b < 20; ++b) {
        const int want = b / 4 == 1 ? 1 : (o.y[0][b] >= 0 ? -1 : 0);
        ok &= g[b] == want;
    }
    CHECK(ok);
    CHECK(wrong == (o.predict(0) != 1 ? 1.0 : 0.0));
    CHECK(!C.probabilistic());
    C.train_end();
    return test_result("test_nn_classifier");
}
