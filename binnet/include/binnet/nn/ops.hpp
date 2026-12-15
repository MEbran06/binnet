#pragma once
// Operations that rearrange bits. Each passes votes back exactly to the bits it
// took them from.
//
//   concat(a, b)      a's bits then b's bits, at each position
//   slice(x, at, n)   bits [at, at + n) of x, at each position
//   shift(x, k)       position t gets x's position t - k (positions t < k get position 0)

#include <algorithm>

#include "binnet/nn/tensor.hpp"

namespace binnet {

inline Tensor concat(const Tensor& a, const Tensor& b) {
    assert(a.T() == b.T());
    const int T = a.T();
    Tensor y(T, a.n + b.n);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < a.n; ++i) if (a[t].get(i)) y[t].set(i, true);
        for (int i = 0; i < b.n; ++i) if (b[t].get(i)) y[t].set(a.n + i, true);
    }
    Tape* tp = current_tape();
    if (tp && !tp->counting && (a.node >= 0 || b.node >= 0)) {
        const int an = a.node, bn = b.node, na = a.n, nb = b.n;
        y.node = tp->record(T, y.n, [=](Tape& tape, std::vector<Votes>& g) {
            for (int t = 0; t < T; ++t) {
                tape.add(an, t, g[t].data(), na);
                tape.add(bn, t, g[t].data() + na, nb);
            }
        });
    }
    return y;
}

inline Tensor slice(const Tensor& x, int at, int n) {
    assert(at >= 0 && at + n <= x.n);
    const int T = x.T();
    Tensor y(T, n);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < n; ++i) if (x[t].get(at + i)) y[t].set(i, true);
    Tape* tp = current_tape();
    if (tp && !tp->counting && x.node >= 0) {
        const int xn = x.node;
        y.node = tp->record(T, n, [=](Tape& tape, std::vector<Votes>& g) {
            for (int t = 0; t < T; ++t) tape.add(xn, t, g[t].data(), n, at);
        });
    }
    return y;
}

inline Tensor shift(const Tensor& x, int k = 1) {
    assert(k >= 0);
    const int T = x.T();
    Tensor y(T, x.n);
    for (int t = 0; t < T; ++t) y[t] = x[std::max(0, t - k)];
    Tape* tp = current_tape();
    if (tp && !tp->counting && x.node >= 0) {
        const int xn = x.node;
        y.node = tp->record(T, x.n, [=](Tape& tape, std::vector<Votes>& g) {
            for (int t = 0; t < T; ++t) tape.add(xn, std::max(0, t - k), g[t]);
        });
    }
    return y;
}

}  // namespace binnet
