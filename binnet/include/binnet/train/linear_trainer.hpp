#pragma once
// Training for BinaryLinear: the only part that knows how a linear layer works.
// Everything reusable (optimizer, thresholds, error selection, loop) is in
// binary_train.hpp. A new layer type needs its own version of this file.

#include "binnet/binary_linear.hpp"
#include "binnet/train/binary_train.hpp"
#include "binnet/train/thread_pool.hpp"

#include <cassert>
#include <cmath>
#include <vector>

namespace binnet {

enum class ThresholdRule {
    Balance,       // hidden layers: keep units firing ~50% of the time
    ErrorDriven,   // output layer: move thresholds toward the targets
};

struct LinearTrainConfig {
    int    lr_shift     = 4;     // each nudge reaches a weight with probability 1/2^4
    double window_scale = 2.0;   // train outputs within window_scale * sqrt(fan-in) of the threshold
    bool   train_wrong  = false; // also train wrong outputs far from the threshold (output layer)
    bool   surrogate    = false; // hidden layers: pick neurons to train with probability
                                 // f(vote) * sech²(pre / W) instead of the hard window
    ThresholdRule thresholds = ThresholdRule::Balance;
    int    ternary      = 0;     // 0: binary weights. d = 1 .. 7: ternary, a weight is zero while
                                 // its counter is within 2^(7-d) of its flip point (binary_train.hpp,
                                 // CounterOptimizer::active_mask); smaller d = wider dead zone
    ThreadPool* pool = nullptr;  // train on several CPU cores; nullptr = one thread.
                                 // With a pool, results are identical for any number
                                 // of threads (but differ from the one-thread path).
};

class LinearTrainer : public Trainable {
public:
    // `layer` must already have its starting weights (e.g. layer.randomize()).
    LinearTrainer(BinaryLinear& layer, const LinearTrainConfig& cfg)
        : layer_(layer), cfg_(cfg),
          in_(layer.in()), out_(layer.out()), wpr_(layer.words_per_row()),
          wpo_((layer.out() + 31) / 32),
          window_((int)std::lround(cfg.window_scale * std::sqrt((double)layer.in()))),
          surrogate_scale_(surrogate_scale(window_)),
          opt_(layer.row(0), (size_t)layer.out() * layer.words_per_row(), cfg.lr_shift),
          transposed_((size_t)in_ * wpo_, 0u),
          pre_(out_) {
        for (int i = 0; i < out_; ++i)
            for (int j = 0; j < in_; ++j)
                if (layer_.get_weight(i, j)) flip_transposed(i, j);
        if (cfg_.ternary > 0) {
            assert(cfg_.ternary < CounterOptimizer::K);
            layer_.enable_ternary();
            opt_.set_start_distance(1u << (CounterOptimizer::K - 1 - cfg_.ternary));
            tmask_.assign((size_t)in_ * wpo_, 0u);
            for (int i = 0; i < out_; ++i)
                for (int j = 0; j < in_; ++j)
                    if (layer_.weight_active(i, j)) tmask_[(size_t)j * wpo_ + (i >> 5)] ^= 1u << (i & 31);
        }
    }

    // Same result as layer.forward(x), but saves the input and pre-activations.
    BitVec forward_train(const BitVec& x) override {
        x_ = x;
        y_ = BitVec(out_);
        for_each_block(out_, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                pre_[i] = layer_.preact(i, x);
                if (pre_[i] >= 0) y_.set(i, true);
            }
        });
        return y_;
    }

    Votes backward(const Votes& votes_on_output, Rng& rng) override {
        // 1. Which outputs to train, and what they should be.
        ErrorSignal err = (cfg_.surrogate && !cfg_.train_wrong)
            ? select_active_surrogate(votes_on_output, pre_, surrogate_scale_, rng)
            : select_active(votes_on_output, pre_, window_, cfg_.train_wrong);

        // 2. Votes for the input, using the weights from the forward pass.
        Votes votes_on_input = input_votes(err);

        // 3. Each active row moves toward (target ? x : ~x).
        if (!cfg_.pool) {
            update_rows(0, out_, err, rng);
        } else {
            // Each block of 32 rows gets its own random numbers, made from the
            // block's position and the step number, not from which thread runs
            // it: so the result doesn't depend on the number of threads.
            if (!seeded_) { block_seed_ = (uint64_t)rng.next() << 32 | rng.next(); seeded_ = true; }
            ++step_;
            cfg_.pool->for_each_block(out_, 32, [&](int begin, int end) {
                Rng block_rng(mix64(block_seed_ ^ mix64(step_ * 0x9E3779B97F4A7C15ULL + (uint64_t)begin)));
                update_rows(begin, end, err, block_rng);
            });
        }

        // 4. Thresholds.
        if (cfg_.thresholds == ThresholdRule::ErrorDriven) 
            nudge_thresholds(layer_, err, rng);
        else                                               
            balance_thresholds(layer_, y_, rng);

        return votes_on_input;
    }

    // Change the learning rate during training (e.g. raise it every few epochs).
    void set_lr_shift(int s) { opt_.set_lr_shift(s); }

private:
    // Run fn(begin, end) over blocks of 32 rows: on every core if there is a
    // pool, otherwise as one block on this thread.
    template <typename F>
    void for_each_block(int n, F&& fn) const {
        if (cfg_.pool) cfg_.pool->for_each_block(n, 32, fn);
        else fn(0, n);
    }

    // Nudge the active rows in [begin, end) toward (target ? x : ~x).
    // Rows only touch their own weights, counters and (with blocks of 32 rows)
    // their own words of the column copy, so blocks can run at the same time.
    void update_rows(int begin, int end, const ErrorSignal& err, Rng& rng) {
        for (int i = begin; i < end; ++i) {
            if (!err.active.get(i)) continue;
            bool target = err.target.get(i);
            for (int k = 0; k < wpr_; ++k) {
                uint32_t want    = target ? x_.words[k] : ~x_.words[k];
                uint32_t allowed = (k == wpr_ - 1) ? tail_mask(in_) : ~0u;   // never touch padding
                uint32_t flipped = opt_.nudge((size_t)i * wpr_ + k, want, allowed, rng);
                while (flipped) {                     // keep the column copy in sync
                    int bit = ctz32(flipped);
                    flipped &= flipped - 1;
                    flip_transposed(i, k * 32 + bit);
                }
                if (cfg_.ternary > 0) update_mask(i, k);
            }
        }
    }

    // A well-mixed 64-bit hash (SplitMix64), used to seed per-block randomness.
    static uint64_t mix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    // Ternary: recompute the mask of word k of row i from its counters, and keep
    // the column copy of the mask in sync.
    void update_mask(int i, int k) {
        uint32_t old = layer_.mask_row(i)[k];
        layer_.set_mask_word(i, k, opt_.active_mask((size_t)i * wpr_ + k, cfg_.ternary));
        uint32_t changed = old ^ layer_.mask_row(i)[k];
        while (changed) {
            int j = k * 32 + ctz32(changed);
            changed &= changed - 1;
            tmask_[(size_t)j * wpo_ + (i >> 5)] ^= 1u << (i & 31);
        }
    }

    // vote_j = sum over active outputs i of (+1 if w_ij == target_i, else -1),
    // i.e. W^T times the +-1 error. Row j of transposed_ holds column j of W,
    // so 32 outputs are compared per XOR + popcount.
    Votes input_votes(const ErrorSignal& err) const {
        Votes votes(in_, 0);
        int num_active = 0;
        for (uint32_t w : err.active.words) num_active += popcount32(w);
        if (num_active == 0) return votes;
        for_each_block(in_, [&](int begin, int end) {
            for (int j = begin; j < end; ++j) {
                const uint32_t* col = &transposed_[(size_t)j * wpo_];
                int agree = 0;
                if (tmask_.empty()) {
                    for (int w = 0; w < wpo_; ++w)
                        agree += popcount32(~(col[w] ^ err.target.words[w]) & err.active.words[w]);
                    votes[j] = 2 * agree - num_active;
                } else {                          // ternary: zero weights pass no vote
                    const uint32_t* cm = &tmask_[(size_t)j * wpo_];
                    int n = 0;
                    for (int w = 0; w < wpo_; ++w) {
                        uint32_t a = err.active.words[w] & cm[w];
                        agree += popcount32(~(col[w] ^ err.target.words[w]) & a);
                        n += popcount32(a);
                    }
                    votes[j] = 2 * agree - n;
                }
            }
        });
        return votes;
    }

    void flip_transposed(int i, int j) { transposed_[(size_t)j * wpo_ + (i >> 5)] ^= 1u << (i & 31); }

    BinaryLinear& layer_;
    LinearTrainConfig cfg_;
    int in_, out_, wpr_, wpo_, window_;
    uint32_t surrogate_scale_;
    CounterOptimizer opt_;
    std::vector<uint32_t> transposed_;   // in_ rows of wpo_ words: column j of the weights
    std::vector<uint32_t> tmask_;        // ternary: column j of the mask (empty = binary)
    BitVec x_, y_;                       // last input and output
    std::vector<int> pre_;               // last pre-activations
    bool seeded_ = false;                // multi-core: per-block random numbers
    uint64_t block_seed_ = 0, step_ = 0;
};

}  // namespace binnet
