// The tape and the bit-rearranging operations: forward values and where votes go.
#include "binnet/binnet.hpp"
#include "check.hpp"
using namespace binnet;

static Tensor random_tensor(int T, int n, Rng& r) {
    Tensor x(T, n);
    for (int t = 0; t < T; ++t) for (int i = 0; i < n; ++i) x[t].set(i, r.next() & 1);
    return x;
}
static Votes random_votes(int n, Rng& r) { Votes v(n); for (int& x : v) x = (int)(r.next() % 21) - 10; return v; }

int main() {
    Rng r(42);
    // ---- forward values ----
    {
        Tensor a = random_tensor(3, 37, r), b = random_tensor(3, 70, r);
        Tensor c = concat(a, b);
        CHECK(c.n == 107 && c.T() == 3);
        bool ok = true;
        for (int t = 0; t < 3; ++t) {
            for (int i = 0; i < 37; ++i) ok &= c[t].get(i) == a[t].get(i);
            for (int i = 0; i < 70; ++i) ok &= c[t].get(37 + i) == b[t].get(i);
        }
        CHECK(ok);
        Tensor s = slice(c, 30, 20);
        ok = s.n == 20;
        for (int t = 0; t < 3; ++t) for (int i = 0; i < 20; ++i) ok &= s[t].get(i) == c[t].get(30 + i);
        CHECK(ok);
        Tensor h = shift(a, 1);
        ok = true;
        for (int i = 0; i < 37; ++i) ok &= h[0].get(i) == a[0].get(i) && h[2].get(i) == a[1].get(i);
        CHECK(ok);
        // padding bits stay zero (BitVec invariant)
        CHECK((c[0].words.back() >> (107 % 32)) == 0);
        CHECK(current_tape() == nullptr && c.node == -1);   // no tape: nothing recorded
    }
    // ---- votes: concat -> slice -> shift, against a hand calculation ----
    {
        Tape tape;
        TapeScope scope(&tape);
        Tensor a = random_tensor(4, 10, r), b = random_tensor(4, 6, r);
        a.node = tape.record(4, 10, nullptr);   // leaves: they keep the votes they get
        b.node = tape.record(4, 6, nullptr);
        Tensor c = concat(a, b);                // 16 bits
        Tensor s = slice(c, 8, 5);              // bits 8..12: a[8], a[9], b[0], b[1], b[2]
        Tensor h = shift(s, 2);                 // h[t] = s[max(0, t-2)]
        std::vector<Votes> g(4);
        for (int t = 0; t < 4; ++t) { g[t] = random_votes(5, r); tape.add(h.node, t, g[t]); }
        tape.backward();
        // expected: s gets h's votes moved back 2 positions (t = 0, 1, 2 all land on s[0])
        std::vector<Votes> gs(4, Votes(5, 0));
        for (int t = 0; t < 4; ++t) for (int i = 0; i < 5; ++i) gs[std::max(0, t - 2)][i] += g[t][i];
        bool ok = true;
        for (int t = 0; t < 4; ++t) {
            const Votes& ga = tape.grad(a.node)[t];
            const Votes& gb = tape.grad(b.node)[t];
            for (int i = 0; i < 10; ++i) ok &= ga[i] == (i >= 8 ? gs[t][i - 8] : 0);
            for (int i = 0; i < 6; ++i) ok &= gb[i] == (i < 3 ? gs[t][2 + i] : 0);
        }
        CHECK(ok);
    }
    // ---- a node used twice gets the sum of both uses' votes ----
    {
        Tape tape;
        TapeScope scope(&tape);
        Tensor a = random_tensor(2, 8, r);
        a.node = tape.record(2, 8, nullptr);
        Tensor c = concat(a, a);
        Votes v = random_votes(16, r);
        tape.add(c.node, 1, v);
        tape.backward();
        bool ok = true;
        for (int i = 0; i < 8; ++i) ok &= tape.grad(a.node)[1][i] == v[i] + v[8 + i] && tape.grad(a.node)[0][i] == 0;
        CHECK(ok);
    }
    return test_result("test_nn_tape");
}
