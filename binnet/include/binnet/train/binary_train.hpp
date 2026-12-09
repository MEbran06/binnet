#pragma once
// Generic training for binary networks. Knows about bit vectors and packed
// weight words, but nothing about any particular layer type.
//
// The pieces, and their float-backprop equivalents:
//
//   Votes            one int per bit, the "gradient". Sign = the value the bit
//                    should have (+ means 1, - means 0), 0 = no opinion,
//                    magnitude = how strongly the layer above agrees.
//
//   Trainable        interface every trainable layer implements:
//                      forward_train(x)  run the layer, saving what backward needs
//                      backward(votes)   update own weights, return votes for its input
//
//   select_active()  turns votes into an ErrorSignal: which outputs to train
//                    and what they should be (the straight-through window).
//
//   CounterOptimizer the optimizer: gives every weight bit a K-bit counter and
//                    flips the bit when its counter crosses the middle.
//
//   nudge_thresholds / balance_thresholds
//                    bias update / batch-norm replacement, for layers with
//                    per-output thresholds.
//
//   hamming_votes()  the loss: votes that push each output bit toward a target.
//
//   train_step()     forward through all layers, loss, backward in reverse.

#include "binnet/bitvec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace binnet {

using Votes = std::vector<int>;

// Small fast random number generator (xorshift64*).
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 1) {}

    uint32_t next() {
        state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
        return (uint32_t)((state * 2685821657736338717ULL) >> 32);
    }
    // Random integer in [0, n).
    uint32_t below(uint32_t n) { return (uint32_t)(((uint64_t)next() * n) >> 32); }

    // Random word where each bit is 1 with probability 1/2^shift.
    // ANDing random words: 1 word -> 50%, 2 -> 25%, 3 -> 12.5%, ...
    uint32_t sparse_mask(int shift) {
        uint32_t m = ~0u;
        for (int i = 0; i < shift; ++i) m &= next();
        return m;
    }
    // Random word where each bit is 1 with probability p/256 (p in 0..256): per bit,
    // a random 8-bit number R < p, compared 32 lanes at a time from the lowest bit of
    // p up (below it R < p cannot be decided yet, so no draws are needed there).
    uint32_t rate_mask(uint32_t p) {
        if (p >= 256) return ~0u;
        if (p == 0) return 0;
        uint32_t lt = 0;
        for (int i = __builtin_ctz(p); i < 8; ++i) {
            const uint32_t r = next();
            lt = ((p >> i) & 1u) ? (~r | lt) : (lt & ~r);
        }
        return lt;
    }
};

struct ErrorSignal {
    BitVec active;   // 1 = this output should be pushed toward its target
    BitVec target;   // the value each active output should have
};

// Every trainable layer implements this. Separate from NN on purpose:
// inference layers stay const and small, training state lives elsewhere.
class Trainable {
public:
    virtual ~Trainable() = default;
    virtual BitVec forward_train(const BitVec& x) = 0;
    virtual Votes  backward(const Votes& votes_on_output, Rng& rng) = 0;
};

// ---------------------------------------------------------------- error selection

// Decide which outputs to train. An output is active if it got a vote and
// its pre-activation is within `window` of the threshold (closer units are
// cheap to flip, far ones are left alone). With `train_wrong`, outputs that
// are wrong are trained no matter how far they are (use for the last layer,
// where every wrong bit is a real error).
inline void select_active_into(ErrorSignal& err, const Votes& votes, const std::vector<int>& pre,
                               int window, bool train_wrong) {
    int n = (int)votes.size();
    err.active.reset(n); err.target.reset(n);
    for (int i = 0; i < n; ++i) {
        if (votes[i] == 0) continue;
        bool want_on = votes[i] > 0;
        bool is_on   = pre[i] >= 0;
        bool near    = std::abs(pre[i]) <= window;
        if (near || (train_wrong && want_on != is_on)) {
            err.active.set(i, true);
            err.target.set(i, want_on);
        }
    }
}
inline ErrorSignal select_active(const Votes& votes, const std::vector<int>& pre,
                                 int window, bool train_wrong) {
    ErrorSignal err;
    select_active_into(err, votes, pre, window, train_wrong);
    return err;
}

// ---------------------------------------------------------------- surrogate selection
//
// A softer version of select_active for hidden layers. Neuron j trains with
//
//     p_j = f(vote_j) * g(pre_j)          target = sign(vote_j)
//
//   g(a) = sech²(a / W)                   how close the neuron is to its threshold
//                                         (the derivative of tanh: the surrogate
//                                         gradient of the step function)
//   f(v) = min(1, |v| / (2 * rms(votes))) how strongly the layer above agrees,
//                                         relative to what random votes would give
//
// The expected update then follows the float-backprop gradient
// vote_j * g(pre_j), using only integers and random draws.

// sech²(u) for u = |a| / W in [0, 6), 64 bins, as 16-bit probabilities (0 … 65535).
static constexpr uint16_t SURROGATE[64] = {
    65391, 64256, 62063, 58956, 55127, 50791, 46163, 41441,
    36790, 32340, 28183, 24375, 20944, 17895, 15217, 12886,
    10875,  9151,  7681,  6434,  5380,  4493,  3747,  3122,
     2599,  2162,  1797,  1494,  1241,  1030,   855,   710,
      589,   489,   405,   336,   279,   231,   192,   159,
      132,   109,    91,    75,    62,    52,    43,    36,
       29,    24,    20,    17,    14,    12,    10,     8,
        7,     5,     5,     4,     3,     3,     2,     2,
};

// Multiplier that maps |a| to a table index: index = (|a| * scale) >> 16.
inline uint32_t surrogate_scale(int width) {
    return (uint32_t)((64ull << 16) / (6ull * (uint64_t)(width > 0 ? width : 1)));
}

inline uint32_t surrogate_g(int a, uint32_t scale) {
    uint64_t idx = ((uint64_t)(a < 0 ? -a : a) * scale) >> 16;
    return idx < 64 ? SURROGATE[idx] : 0;
}

// Integer square root (largest r with r*r <= x).
inline uint32_t isqrt(uint64_t x) {
    uint64_t r = 0, bit = 1ull << 62;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    return (uint32_t)r;
}

inline void select_active_surrogate_into(ErrorSignal& err, const Votes& votes, const std::vector<int>& pre,
                                         uint32_t scale, Rng& rng) {
    int n = (int)votes.size();
    err.active.reset(n); err.target.reset(n);

    uint64_t sum_sq = 0;
    for (int v : votes) sum_sq += (uint64_t)((int64_t)v * v);
    if (sum_sq == 0) return;                            // nobody voted
    uint64_t rms2 = 2ull * (isqrt(sum_sq / (uint64_t)n) > 0 ? isqrt(sum_sq / (uint64_t)n) : 1);

    for (int i = 0; i < n; ++i) {
        if (votes[i] == 0) continue;
        uint64_t mag = (uint64_t)(votes[i] < 0 ? -votes[i] : votes[i]);
        uint32_t f = mag >= rms2 ? 65535u : (uint32_t)(mag * 65535u / rms2);
        uint32_t p = (f * surrogate_g(pre[i], scale)) >> 16;
        if ((rng.next() & 0xFFFFu) < p) {
            err.active.set(i, true);
            err.target.set(i, votes[i] > 0);
        }
    }
}
inline ErrorSignal select_active_surrogate(const Votes& votes, const std::vector<int>& pre,
                                           uint32_t scale, Rng& rng) {
    ErrorSignal err;
    select_active_surrogate_into(err, votes, pre, scale, rng);
    return err;
}

// ---------------------------------------------------------------- optimizer

// Add 1 to the counters in `up` and subtract 1 from the counters in `down`
// (the two masks never overlap). planes[0] is the lowest bit, planes[K-1] the
// highest. Counters stop at their min and max instead of wrapping around.
inline void add_and_subtract(uint32_t* planes, int K, uint32_t up, uint32_t down) {
    uint32_t at_max = ~0u, at_min = ~0u;
    for (int p = 0; p < K; ++p) { at_max &= planes[p]; at_min &= ~planes[p]; }

    uint32_t carry = up & ~at_max;          // ripple-carry increment
    for (int p = 0; p < K && carry; ++p) {
        uint32_t next_carry = planes[p] & carry;
        planes[p] ^= carry;
        carry = next_carry;
    }
    uint32_t borrow = down & ~at_min;       // ripple-borrow decrement
    for (int p = 0; p < K && borrow; ++p) {
        uint32_t next_borrow = ~planes[p] & borrow;
        planes[p] ^= borrow;
        borrow = next_borrow;
    }
}

// Gives every bit of a packed weight buffer a K-bit counter. The weight bit is
// the counter's top bit, so the weight buffer itself is the top plane and this
// class only stores the K-1 lower planes (plane p of word k = bit p of the
// counters for the 32 weights in word k).
//
// The K-1 lower planes of each word are stored next to each other
// (low_[k * (K-1) + p]), so one nudge reads and writes one small stretch of
// memory instead of K-1 places far apart. That matters a lot for big layers,
// whose counters don't fit in the CPU cache, and for training on several cores.
//
// Works on any packed weights: it only sees words, never rows or layers.
class CounterOptimizer {
public:
    // Counter size in bits. Fixed at compile time so the scratch array in
    // nudge() is always exactly the right size. More bits = weights become
    // more stubborn (up to 2^(K-1) contrary nudges to flip a confirmed weight).
    static constexpr int K = 8;
    static_assert(K >= 2, "a counter needs at least one bit below the weight bit");

    // `weights` must already hold the starting weights.
    CounterOptimizer(uint32_t* weights, size_t num_words, int lr_shift)
        : w_(weights), n_(num_words), lr_shift_(lr_shift),
          low_((size_t)(K - 1) * num_words) {
        // Start every counter right next to its flip point:
        //   weight 1 -> counter 1000..0      weight 0 -> counter 0111..1
        for (size_t k = 0; k < n_; ++k)
            for (int p = 0; p < K - 1; ++p) low_[k * (K - 1) + p] = ~w_[k];
    }

    // Move the counters of word k one step toward `want` (up where want is 1,
    // down where it is 0). Only lanes in `allowed` are touched (pass the
    // padding mask here), and each one with probability 1/2^lr_shift.
    // Returns the weight bits that flipped.
    uint32_t nudge(size_t k, uint32_t want, uint32_t allowed, Rng& rng) {
        uint32_t lanes = (rate_ ? rng.rate_mask(rate_) : rng.sparse_mask(lr_shift_)) & allowed;
        if (!lanes) return 0;
        uint32_t* low = &low_[k * (K - 1)];      // this word's lower planes, side by side
        uint32_t planes[K];
        for (int p = 0; p < K - 1; ++p) planes[p] = low[p];
        planes[K - 1] = w_[k];
        add_and_subtract(planes, K, want & lanes, ~want & lanes);
        for (int p = 0; p < K - 1; ++p) low[p] = planes[p];
        uint32_t flipped = w_[k] ^ planes[K - 1];
        w_[k] = planes[K - 1];
        return flipped;
    }

    // ---- ternary weights ----
    // A counter's distance from its flip point says how sure it is. With
    // depth d (1 .. K-1), a weight is zero while its counter c is within
    // delta = 2^(K-1-d) of the flip point (mid = 2^(K-1)):
    //     active  <=>  c >= mid + delta  or  c < mid - delta
    // In bit-planes: active iff any of the d planes below the sign plane
    // differs from "the sign's opposite", i.e. OR over p = 1..d of
    // XNOR(sign plane, plane K-1-p). d = 1 is one XNOR for 32 weights.
    uint32_t active_mask(size_t k, int depth) const {
        const uint32_t sign = w_[k];
        const uint32_t* low = &low_[k * (K - 1)];
        uint32_t m = 0;
        for (int p = 1; p <= depth; ++p) m |= ~(sign ^ low[K - 1 - p]);
        return m;
    }

    // Move every counter `delta` steps away from its flip point, in the
    // direction of its weight (weight 1 -> mid + delta, weight 0 -> mid - 1 - delta).
    // With delta = 2^(K-1-d), every weight starts active (ternary depth d).
    void set_start_distance(uint32_t delta) {
        for (size_t k = 0; k < n_; ++k)
            for (int p = 0; p < K - 1; ++p)
                low_[k * (K - 1) + p] = ((delta >> p) & 1u) ? w_[k] : ~w_[k];
    }

    // Move the counters of word k one step up (lanes in `up`) or down (lanes in
    // `down`), without randomness. Returns the weight bits that flipped.
    uint32_t step(size_t k, uint32_t up, uint32_t down) {
        if (!(up | down)) return 0;
        uint32_t* low = &low_[k * (K - 1)];
        uint32_t planes[K];
        for (int p = 0; p < K - 1; ++p) planes[p] = low[p];
        planes[K - 1] = w_[k];
        add_and_subtract(planes, K, up, down);
        for (int p = 0; p < K - 1; ++p) low[p] = planes[p];
        uint32_t flipped = w_[k] ^ planes[K - 1];
        w_[k] = planes[K - 1];
        return flipped;
    }

    // The counter of lane `lane` in word k, 0 .. 2^K - 1 (for tests).
    int counter(size_t k, int lane) const {
        int c = (int)((w_[k] >> lane) & 1u) << (K - 1);
        for (int p = 0; p < K - 1; ++p) c |= (int)((low_[k * (K - 1) + p] >> lane) & 1u) << p;
        return c;
    }

    // Learning-rate schedule: a larger shift means fewer, more averaged updates.
    void set_lr_shift(int s) { lr_shift_ = s; rate_ = 0; }
    // Any rate p/256 (1..256). A power of two uses the 1/2^shift path, so results
    // stay exactly as with set_lr_shift.
    void set_rate(uint32_t p) {
        p = std::max(1u, std::min(256u, p));
        if ((p & (p - 1)) == 0) { int s = 0; while ((256u >> s) != p) ++s; set_lr_shift(s); }
        else rate_ = p;
    }
    int  lr_shift() const    { return lr_shift_; }

    // The low counter planes (the top plane is the weights themselves), for
    // saving and restoring a training run.
    std::vector<uint32_t>&       low_planes()       { return low_; }
    const std::vector<uint32_t>& low_planes() const { return low_; }

private:
    uint32_t* w_;
    size_t n_;
    int lr_shift_;
    uint32_t rate_ = 0;                 // set_rate: probability rate_/256 (0 = use lr_shift_)
    std::vector<uint32_t> low_;
};

// ---------------------------------------------------------------- bit-sliced counting
//
// 32 counters side by side: planes[b] holds bit b of all 32 counts, so adding
// a word of 32 bits counts all 32 lanes at once. Used to add up many bit
// vectors without unpacking them (e.g. the votes of every position that shares
// a convolution kernel). Counters must have enough planes never to overflow.

// Add 1 to the lanes where v has a 1.
inline void sliced_add(uint32_t* planes, int B, uint32_t v) {
    for (int b = 0; b < B && v; ++b) {
        uint32_t carry = planes[b] & v;
        planes[b] ^= v;
        v = carry;
    }
}

// Lanes whose count is greater than c.
inline uint32_t sliced_greater(const uint32_t* planes, int B, long c) {
    if (c < 0) return ~0u;
    if (c >= (1L << B) - 1) return 0;
    uint32_t gt = 0, eq = ~0u;              // decided greater / still equal, from the top bit down
    for (int b = B - 1; b >= 0; --b) {
        if ((c >> b) & 1) eq &= planes[b];
        else { gt |= eq & planes[b]; eq &= ~planes[b]; }
    }
    return gt;
}

// The count in one lane.
inline int sliced_lane(const uint32_t* planes, int B, int lane) {
    int v = 0;
    for (int b = 0; b < B; ++b) v |= (int)((planes[b] >> lane) & 1u) << b;
    return v;
}

// Number of bits needed to hold counts up to max_count.
inline int bits_for(long max_count) {
    int b = 1;
    while ((1L << b) <= max_count) ++b;
    return b;
}

// ---------------------------------------------------------------- thresholds
// Work with any layer that has per-output thresholds: theta(i) and set_theta(i, t).

// Error-driven (like a bias update): active outputs that should be on get a
// lower threshold, ones that should be off a higher one. 1 in 4, step 2.
template <typename Layer>
void nudge_thresholds(Layer& layer, const ErrorSignal& err, Rng& rng) {
    for (int i = 0; i < err.active.n; ++i)
        if (err.active.get(i) && rng.below(4) == 0)
            layer.set_theta(i, layer.theta(i) + (err.target.get(i) ? -2 : 2));
}

// Homeostatic (replaces batch norm): keep each unit firing about half the
// time. Fired -> raise its threshold, silent -> lower it. 1 in 8 units.
// Without this, hidden units die and every input gets the same code.
template <typename Layer>
void balance_thresholds(Layer& layer, const BitVec& fired, Rng& rng) {
    for (int i = 0; i < fired.n; ++i)
        if (rng.below(8) == 0)
            layer.set_theta(i, layer.theta(i) + (fired.get(i) ? 1 : -1));
}

// ---------------------------------------------------------------- loss and loop

// Hamming (XOR) loss: every output bit is pushed toward the target bit.
inline Votes hamming_votes(const BitVec& target) {
    Votes v(target.n);
    for (int i = 0; i < target.n; ++i) v[i] = target.get(i) ? 1 : -1;
    return v;
}

// One training step with any loss: `loss` receives the network's output and
// returns the votes on it.
template <typename Loss>
void train_step_with(const std::vector<Trainable*>& layers, const BitVec& x, Loss loss, Rng& rng) {
    BitVec h = x;
    for (Trainable* layer : layers) h = layer->forward_train(h);
    Votes v = loss(h);
    for (int l = (int)layers.size() - 1; l >= 0; --l)
        v = layers[l]->backward(v, rng);
}

// One training step with the Hamming loss toward `target`.
inline void train_step(const std::vector<Trainable*>& layers,
                       const BitVec& x, const BitVec& target, Rng& rng) {
    train_step_with(layers, x, [&](const BitVec&) { return hamming_votes(target); }, rng);
}

}  // namespace binnet
