#pragma once
// Training for a BinaryLinear that is applied at many time steps with the same
// weights (the cell and the output layer of a recurrent network).
//
// Like a convolution kernel, such a weight gets a vote at every step, and one
// step's vote is mostly noise. So votes are added up instead of applied: every
// time row i is trained (at any step of any sequence), each of its weight bits
// counts whether it should be 1 (target ? input bit : ~input bit). After
// `batch` sequences, each weight is nudged once toward the majority, and the
// counts restart. The counting is bit-sliced: 32 weights per operation.
//
// Use: for each sequence, begin_sequence(); forward_step(x) for t = 0, 1, ...;
// then backward_step(t, votes, rng) for t = T-1 down to 0 (any order works);
// then end_sequence(rng). Weights only change in end_sequence, so every
// backward_step sees the weights its forward step used.
//
// With `immediate`, there is no batching: each trained row is nudged at once,
// like LinearTrainer does for an ordinary layer. Then later backward steps of
// the same sequence see the updated weights.
//
// Sparse (sparse = lambda > 0, batched only). Like ISTA / regularized dual
// averaging for an L1 penalty, applied to the batch-averaged vote. Per weight,
// with S = (votes for 1) - (votes for 0) and n votes in the batch:
//     S >  lambda * n   ->  counter one step up
//     S < -lambda * n   ->  counter one step down
//     otherwise         ->  one step toward zero, stopping at zero (no crossing)
// Zero is an exact state: the counter's two centre values (127, 128 for K = 8);
// a weight at zero is inactive (ternary). A weight is therefore zero whenever its
// averaged vote stays within +-lambda, the lasso optimality condition. Leaving
// zero always takes exactly one strong batch (from the "wrong" centre value, two
// steps are taken). Weights start one step outside zero, i.e. all active.
//
// Averaged votes (rda = lambda >= 0, batched only). In the spirit of regularized
// dual averaging: decide each weight from a low-noise average of its votes
// instead of from one batch. Per weight, with g = S / n the batch's average vote
// (-1 .. +1; 0 if the row got no votes):
//     avg += (g - avg) / 2^rda_shift          exponential moving average
//     weight = 0 if |avg| <= lambda, else sign(avg)
// A batch's g has noise of about 1/sqrt(n); averaging over ~2^rda_shift batches
// shrinks it, so a weight with a steady lean above lambda turns on and a pure-
// noise weight stays at zero. The averages replace the counters for this layer.
// They start at +-0.5 (the initial weight's sign), so every weight starts
// active and weak ones are pruned. lambda = 0 gives a binary network again.
// The convergence guarantees of RDA need a convex problem; this is only its
// mechanism (threshold a well-averaged gradient), not its guarantee.
//
// Thresholds are updated at every backward step (Balance, ErrorDriven), or not
// at all (None).
//
// Deferred mode (set_deferred(true); binary weights, plain batched or immediate
// rule). For synchronized data-parallel training: several trainers on one layer,
// one per thread, each training its own sequences against frozen weights. Nothing
// changes the layer during backward steps: every trained row's votes are counted
// (as in batched mode, also for an immediate layer) and threshold changes are
// collected. At the end of a group of sequences, one trainer absorbs the others'
// counts (absorb) and applies them (apply_deferred); the others then copy its
// transposed weights (copy_transposed_from). All sums are of integers, so the
// result does not depend on how the sequences were split over the trainers.
// With set_deferred(true, G), the changes that are normally made at every step
// are averaged over the G sequences of a group: an immediate layer's counter
// takes |ups - downs| / G steps toward the winner (each with probability
// 1/2^lr_shift), and every threshold moves by its collected change / G (the
// remainder carries over). Summed instead, a group's many small changes would
// land at once with no feedback between them and overshoot (tested: thresholds
// swing between always and never firing). A batched layer keeps its counts and
// applies its usual majority rule when apply_deferred is told the batch is done.

#include "binnet/binary_linear.hpp"
#include "binnet/train/binary_train.hpp"
#include "binnet/train/thread_pool.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <istream>
#include <ostream>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace binnet {

enum class SharedThresholds { Balance, ErrorDriven, None };

struct SharedLinearConfig {
    int    lr_shift     = 0;     // each batch's nudge reaches a weight with probability 1/2^lr_shift
    double window_scale = 2.0;   // window / surrogate width: window_scale * sqrt(fan-in)
    bool   surrogate    = true;  // pick neurons with f(vote) * sech²(pre / W), else hard window
    bool   train_wrong  = false; // output layer: also train wrong outputs far from the threshold
    SharedThresholds thresholds = SharedThresholds::Balance;
    int    batch        = 32;    // sequences per weight update
    bool   immediate    = false; // instead: nudge each trained row right away, each weight with
                                 // probability 1/2^lr_shift (like LinearTrainer; no batching)
    int    max_steps    = 1024;  // longest sequence (sizes the counters)
    int    ternary      = 0;     // 0: binary weights; d = 1 .. 7: ternary (see LinearTrainConfig)
    double sparse       = 0.0;   // lambda > 0: sparse ternary weights by a proximal (soft-
                                 // thresholding) rule on the batch-averaged votes; see below.
                                 // Implies ternary = 7 (zero = the two centre counter values).
    double rda          = -1.0;  // lambda >= 0: averaged-vote thresholding (see above); < 0 = off
    int    rda_shift    = 6;     // the average moves 1/2^rda_shift of the way per batch
    // weight_max > 0 (immediate mode, binary weights): the size of each vote on an output
    // counts. A trained output is updated with probability |vote| / weight_max (its weights
    // and threshold), and its share of the votes passed back to the inputs is scaled by
    // |vote|. With votes |v| = weight_max * P(wrong), this follows the cross-entropy
    // gradient in expectation instead of training every selected output alike. 0 = off.
    int    weight_max   = 0;
};

class SharedLinearTrainer {
public:
    SharedLinearTrainer(BinaryLinear& layer, const SharedLinearConfig& cfg)
        : L_(layer), cfg_(cfg), in_(layer.in()), out_(layer.out()), wpr_(layer.words_per_row()),
          wpo_((layer.out() + 31) / 32),
          window_((int)std::lround(cfg.window_scale * std::sqrt((double)layer.in()))),
          surrogate_scale_(surrogate_scale(window_)),
          opt_(layer.row(0), (size_t)layer.out() * layer.words_per_row(), cfg.lr_shift),
          transposed_((size_t)in_ * wpo_, 0u),
          B_(bits_for((long)cfg.max_steps * cfg.batch)),
          ones_((size_t)out_ * wpr_ * bits_for((long)cfg.max_steps * cfg.batch), 0u),
          n_(out_, 0) {
        for (int i = 0; i < out_; ++i)
            for (int j = 0; j < in_; ++j)
                if (L_.get_weight(i, j)) flip_transposed(i, j);
        if (cfg_.sparse > 0) {
            assert(!cfg_.immediate);
            cfg_.ternary = CounterOptimizer::K - 1;
        }
        if (cfg_.rda >= 0) {
            assert(!cfg_.immediate && cfg_.sparse <= 0 && cfg_.rda < 0.5);
            L_.enable_ternary();
            avg_.resize((size_t)out_ * wpr_ * 32);
            for (int i = 0; i < out_; ++i)
                for (int j = 0; j < wpr_ * 32; ++j)
                    avg_[(size_t)i * wpr_ * 32 + j] = (j < in_ && L_.get_weight(i, j)) ? AVG_ONE / 2 : -AVG_ONE / 2;
            tmask_.assign((size_t)in_ * wpo_, 0u);
            for (int i = 0; i < out_; ++i)
                for (int j = 0; j < in_; ++j) tmask_[(size_t)j * wpo_ + (i >> 5)] ^= 1u << (i & 31);
        } else if (cfg_.ternary > 0) {
            L_.enable_ternary();
            opt_.set_start_distance(1u << (CounterOptimizer::K - 1 - cfg_.ternary));
            tmask_.assign((size_t)in_ * wpo_, 0u);
            for (int i = 0; i < out_; ++i)
                for (int j = 0; j < in_; ++j)
                    if (L_.weight_active(i, j)) tmask_[(size_t)j * wpo_ + (i >> 5)] ^= 1u << (i & 31);
        }
    }

    // Steps are stored in slots that are reused from sequence to sequence, so a step
    // allocates nothing once the slots have their room. The returned output stays
    // valid until this trainer's next forward_step.
    void begin_sequence() {
        nsteps_ = 0;
        if (deferred_) open_record();
    }

    const BitVec& forward_step(const BitVec& x) { return forward_step(x, nullptr, 0); }
    // With a shortcut (a binary residual, see BinaryLinear::forward_skip_into): output
    // i also gets +s or -s from bit i of *skip. The stored pre-activations include it,
    // so training picks the outputs that are close to flipping with the shortcut. The
    // shortcut's own votes (straight to the skip source) are the caller's to pass on.
    const BitVec& forward_step(const BitVec& x, const BitVec* skip, int s) { return forward_step(x, skip, s, nullptr, nullptr); }
    // With inputs that count as 0 (their bit set in *zero; see BinaryLinear::
    // preact_masked): they add nothing to the pre-activations, and the step's record
    // keeps random bits there (from *fill), so the weights on them get votes that
    // cancel out on average. (Recorded as they are, a fixed pattern such as all zeros
    // would train those weights into a bias that favours the pattern.)
    const BitVec& forward_step(const BitVec& x, const BitVec* skip, int s, const BitVec* zero, Rng* fill) {
        if (nsteps_ == (int)xs_.size()) { xs_.emplace_back(); ys_.emplace_back(); pres_.emplace_back(); }
        xs_[nsteps_] = x;
        std::vector<int>& pre = pres_[nsteps_];
        BitVec& y = ys_[nsteps_];
        pre.resize(out_);
        y.reset(out_);
        auto rows = [&](int r0, int r1) {                   // blocks of 64 rows: each owns its words of y
            for (int i = r0; i < r1; ++i) {
                pre[i] = (zero ? L_.preact_masked(i, x, *zero) : L_.preact(i, x)) + (skip ? (skip->get(i) ? s : -s) : 0);
                if (pre[i] >= 0) y.set(i, true);
            }
        };
        if (pool_ && out_ >= 128) pool_->for_each_block(out_, 64, rows);
        else rows(0, out_);
        if (zero && fill)
            for (int k = 0; k < wpr_; ++k)
                if (const uint32_t z = zero->words[k]) xs_[nsteps_].words[k] = (x.words[k] & ~z) | (fill->next() & z);
        ++nsteps_;
        return y;
    }

    const BitVec& output(int t) const { return ys_[t]; }
    const std::vector<int>& preacts(int t) const { return pres_[t]; }
    int steps() const { return nsteps_; }          // forward steps so far in this sequence
    const ErrorSignal& last_error() const { return err_; }   // the outputs the last backward_step trained, and their targets

    // Train step t with these votes on its output; returns the votes for its input
    // (valid until this trainer's next backward_step).
    // With want_input false, the input votes are not computed (the input is data).
    const Votes& backward_step(int t, const Votes& votes_on_output, Rng& rng, bool want_input = true) {
        assert(t < nsteps_);
        ErrorSignal& err = err_;
        if (cfg_.surrogate && !cfg_.train_wrong) select_active_surrogate_into(err, votes_on_output, pres_[t], surrogate_scale_, rng);
        else select_active_into(err, votes_on_output, pres_[t], window_, cfg_.train_wrong);
        Votes& votes_on_input = vin_;
        if (cfg_.weight_max > 0) {
            assert(cfg_.immediate && cfg_.ternary == 0);
            // Votes back to the inputs, each output weighted by the size of its vote:
            // input j gets sum_i |v_i| (+1 if w_ij == target_i, else -1) over the active
            // outputs i. Computed per bit-plane k of |v_i| with the transposed weights,
            // sum_k 2^k (2 * agreeing - outputs in plane k): the same integers as summing
            // output by output, with popcounts instead of a loop over every weight.
            votes_on_input.assign(in_, 0);
            int maxmag = 0, nact = 0;
            for (int w = 0; w < wpo_; ++w)
                for (uint32_t act = err.active.words[w]; act; act &= act - 1) {
                    maxmag = std::max(maxmag, std::abs(votes_on_output[w * 32 + ctz32(act)]));
                    ++nact;
                }
            if (!dense_src().empty() && (long)maxmag * nact <= 32767) {
                // Deferred mode: the weights are frozen, and dense_ holds them as +-1.
                // vote_j = sum over active i of s_i * w_ij with s_i = +-|v_i| (the sign of
                // the target): the same integers, 16 inputs per instruction.
                dense_input_votes(err, votes_on_output, votes_on_input);
            } else {
            int K = 0;
            while ((1 << K) <= maxmag) ++K;
            std::vector<uint32_t> planes((size_t)K * wpo_, 0);
            std::vector<int> in_plane(K, 0);
            for (int w = 0; w < wpo_; ++w)
                for (uint32_t act = err.active.words[w]; act; act &= act - 1) {
                    const int i = w * 32 + ctz32(act);
                    const int mag = std::abs(votes_on_output[i]);
                    for (int k = 0; k < K; ++k)
                        if ((mag >> k) & 1) planes[(size_t)k * wpo_ + w] |= 1u << (i & 31);
                }
            for (int k = 0; k < K; ++k)
                for (int w = 0; w < wpo_; ++w) in_plane[k] += popcount32(planes[(size_t)k * wpo_ + w]);
            const uint32_t* tg = err.target.words.data();
            for (int j = 0; j < in_; ++j) {
                const uint32_t* col = tcol(j);
                long v = 0;
                for (int k = 0; k < K; ++k) {
                    if (!in_plane[k]) continue;
                    const uint32_t* pl = &planes[(size_t)k * wpo_];
                    int agree = 0;
                    for (int w = 0; w < wpo_; ++w) agree += popcount32(~(col[w] ^ tg[w]) & pl[w]);
                    v += (long)(2 * agree - in_plane[k]) * (1L << k);
                }
                votes_on_input[j] = (int)v;
            }
            }
            // Update an output with probability |vote| / weight_max.
            for (int w = 0; w < wpo_; ++w) {
                uint32_t act = err.active.words[w];
                while (act) {
                    const int i = w * 32 + ctz32(act);
                    act &= act - 1;
                    const int mag = std::min(cfg_.weight_max, std::abs(votes_on_output[i]));
                    if ((int)(rng.next() % (uint32_t)cfg_.weight_max) >= mag)
                        err.active.words[w] &= ~(1u << (i & 31));
                }
            }
        } else if (want_input) input_votes(err, votes_on_input);
        else votes_on_input.assign(in_, 0);

        const BitVec& x = xs_[t];
        if (cfg_.immediate && !deferred_) {
            for (int w = 0; w < wpo_; ++w) {
                uint32_t act = err.active.words[w];
                while (act) {
                    int i = w * 32 + ctz32(act);
                    act &= act - 1;
                    const bool target = err.target.get(i);
                    for (int k = 0; k < wpr_; ++k) {
                        uint32_t want = target ? x.words[k] : ~x.words[k];
                        uint32_t flipped = opt_.nudge((size_t)i * wpr_ + k, want,
                                                      k == wpr_ - 1 ? tail_mask(in_) : ~0u, rng);
                        while (flipped) {
                            int bit = ctz32(flipped);
                            flipped &= flipped - 1;
                            flip_transposed(i, k * 32 + bit);
                        }
                        if (cfg_.ternary > 0) update_mask(i, k);
                    }
                    ++trained_;
                }
            }
        }
        if (deferred_) {
            // Only note which rows were trained at this position, and toward which
            // target, in this sequence's record; the per-weight counts are made at the
            // batch end (see apply_deferred_rows). A row trained twice at one position
            // goes to a further page of the record.
            assert(t < cfg_.max_steps);
            const uint64_t bit = 1ull << (t & 63);
            SeqRec& r = recs_[nrecs_];
            const size_t half = (size_t)out_ * npw_;
            for (int w = 0; w < wpo_; ++w)
                for (uint32_t act = err.active.words[w]; act; act &= act - 1) {
                    const int i = w * 32 + ctz32(act);
                    const bool target = err.target.get(i);
                    const size_t at = (size_t)i * npw_ + (t >> 6);
                    for (int pg = 0; ; ++pg) {
                        if (pg == r.pages) { r.masks.resize((size_t)(pg + 1) * 2 * half, 0); ++r.pages; }
                        uint64_t* base = &r.masks[(size_t)pg * 2 * half];
                        if ((base[at] | base[half + at]) & bit) continue;
                        base[(target ? 0 : half) + at] |= bit;
                        break;
                    }
                    seq_any_ = true;
                    ++n_[i];
                    ++trained_;
                }
        }
        for (int w = 0; w < wpo_ && !cfg_.immediate && !deferred_; ++w) {
            uint32_t act = err.active.words[w];
            while (act) {
                int i = w * 32 + ctz32(act);
                act &= act - 1;
                const bool target = err.target.get(i);
                uint32_t* planes = &ones_[(size_t)i * wpr_ * B_];
                for (int k = 0; k < wpr_; ++k)
                    sliced_add(planes + (size_t)k * B_, B_, target ? x.words[k] : ~x.words[k]);
                ++n_[i];
                ++trained_;
            }
        }

        if (deferred_) {                          // the same draws, collected instead of applied
            if (cfg_.thresholds == SharedThresholds::ErrorDriven) {
                for (int i = 0; i < err.active.n; ++i)
                    if (err.active.get(i) && rng.below(4) == 0) theta_acc_[i] += err.target.get(i) ? -2 : 2;
            } else if (cfg_.thresholds == SharedThresholds::Balance) {
                for (int i = 0; i < out_; ++i)
                    if (rng.below(8) == 0) theta_acc_[i] += ys_[t].get(i) ? 1 : -1;
            }
        } else if (cfg_.thresholds == SharedThresholds::ErrorDriven) nudge_thresholds(L_, err, rng);
        else if (cfg_.thresholds == SharedThresholds::Balance) balance_thresholds(L_, ys_[t], rng);
        return votes_on_input;
    }

    // Call after the backward steps of each sequence. Every `batch` sequences,
    // each weight moves once toward the majority of its counted votes.
    void end_sequence(Rng& rng) {
        if (deferred_) { close_record(); return; }
        if (cfg_.immediate || ++sequences_ % cfg_.batch != 0) return;
        if (cfg_.sparse > 0) { end_batch_sparse(rng); return; }
        if (cfg_.rda >= 0) { end_batch_rda(); return; }
        apply_batch(rng);
    }

    // ---- deferred mode (see the top of the file) ----
    // Split the forward step and the input votes of each step over a pool's threads
    // (for one sample at a time; the results are the same with any number of threads).
    void set_pool(ThreadPool* p) { pool_ = p; }

    void set_deferred(bool d, int per = 1) {
        assert(!d || (cfg_.ternary == 0 && cfg_.sparse <= 0 && cfg_.rda < 0));
        deferred_ = d;
        per_ = std::max(1, per);
        theta_acc_.assign(out_, 0);
        build_dense();
        // Per sequence, a record of the positions each row was trained at (toward 1,
        // toward 0) and of the positions where each input was 1; counts are made from
        // the records at the batch end, 16-bit per weight, rows padded to whole words.
        cw_ = wpr_ * 32;
        npw_ = (cfg_.max_steps + 63) / 64;
        assert((long)cfg_.max_steps * cfg_.batch < 32768);   // counts fit signed 16-bit compares
        nrecs_ = 0;
        if (d) { ones_.clear(); ones_.shrink_to_fit(); }
    }
    // Read the transposed and +-1 copies of m (which trains the same layer) instead of
    // keeping own copies: within a batch the weights are frozen, so all threads can
    // share one copy (less memory, less cache traffic). m applies the updates.
    void share_from(const SharedLinearTrainer& m) {
        src_ = &m;
        transposed_.clear(); transposed_.shrink_to_fit();
        dense_.clear(); dense_.shrink_to_fit();
    }
    int outputs() const { return out_; }
    // Add another trainer's collected counts and threshold changes to this one's,
    // and clear them there. Both must train the same layer with the same config.
    // absorb_rows does rows [r0, r1) only, so several threads can share the work;
    // absorb_stats then adds the diagnostics counter (once per trainer pair).
    void absorb_rows(SharedLinearTrainer& o, int r0, int r1) {
        for (int i = r0; i < r1; ++i) {
            if (o.theta_acc_[i]) { theta_acc_[i] += o.theta_acc_[i]; o.theta_acc_[i] = 0; }
            if (!o.n_[i]) continue;
            n_[i] += o.n_[i]; o.n_[i] = 0;
            assert(n_[i] < 32768);
        }
    }
    void absorb_stats(SharedLinearTrainer& o) { trained_ += o.trained_; o.trained_ = 0; }

    // Apply what was collected to rows [r0, r1): thresholds always; the weights of an
    // immediate layer always, of a batched layer when batch_done. r0 and r1 must be
    // multiples of 32 (or r1 = out_), so that threads working on different ranges
    // never share a word of the transposed copy. Row i draws from its own generator,
    // seeded by (seed, i): any split of the rows over threads gives the same result.
    // The counts come from the sequence records of all the trainers in all[0 .. nall)
    // (this one and the ones whose rows were absorbed), summed for these rows only.
    void apply_deferred_rows(bool batch_done, uint64_t seed, int r0, int r1,
                             SharedLinearTrainer* const* all, int nall) {
        assert(r0 % 32 == 0 && (r1 % 32 == 0 || r1 == out_));
        const bool rule = cfg_.immediate || batch_done;
        std::vector<uint16_t> cnt;
        if (rule) {
            cnt.assign((size_t)(r1 - r0) * cw_, 0);
            count_rows(all, nall, r0, r1, cnt.data());
        }
        for (int i = r0; i < r1; ++i) {
            // Thresholds move by the collected change / per_ (rounded toward zero; the
            // remainder carries over to the next group).
            Rng rr(row_seed(seed, i));
            if (theta_acc_[i]) {
                const int d = theta_acc_[i] / per_;
                if (d) {
                    if (!theta_scaled_ || (int)(rr.next() & 255u) < (int)theta_rate_) L_.set_theta(i, L_.theta(i) + d);
                    theta_acc_[i] -= d * per_;
                }
            }
            if (!rule) continue;
            const uint16_t* row = &cnt[(size_t)(i - r0) * cw_];
            if (cfg_.immediate) apply_net_steps_row(i, row, rr);
            else apply_batch_row(i, row, rr);
        }
        build_dense_rows(r0, r1);
    }
    // After every row range of every layer is applied: drop the batch's records.
    void end_batch(bool batch_done) { if (cfg_.immediate || batch_done) nrecs_ = 0; }
    void apply_deferred(bool batch_done, Rng& rng) {
        const uint64_t seed = ((uint64_t)rng.next() << 32) | rng.next();
        SharedLinearTrainer* self = this;
        apply_deferred_rows(batch_done, seed, 0, out_, &self, 1);
        end_batch(batch_done);
    }
    void copy_transposed_from(const SharedLinearTrainer& m) { transposed_ = m.transposed_; dense_ = m.dense_; }

private:
    // Deferred mode with weighted votes: the weights as +-1 int16, row-major, each
    // row padded to a multiple of 16 inputs (rebuilt after every update).
    void build_dense() {
        if (!deferred_ || cfg_.weight_max <= 0) { dense_.clear(); return; }
        inpad_ = (in_ + 15) & ~15;
        dense_.assign((size_t)out_ * inpad_, 0);
        build_dense_rows(0, out_);
    }
    void build_dense_rows(int r0, int r1) {
        if (dense_.empty()) return;
        for (int i = r0; i < r1; ++i) {
            const uint32_t* r = L_.row(i);
            int16_t* d = &dense_[(size_t)i * inpad_];
            for (int j = 0; j < in_; ++j) d[j] = ((r[j >> 5] >> (j & 31)) & 1u) ? 1 : -1;
        }
    }
    static uint64_t row_seed(uint64_t seed, int i) {       // splitmix64 of (seed, row)
        uint64_t x = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    void dense_input_votes(const ErrorSignal& err, const Votes& vo, Votes& out) {
        const std::vector<int16_t>& dense = dense_src();
        const int inpad = src_ ? src_->inpad_ : inpad_;
        std::vector<int16_t>& acc = acc16_;
        acc.assign((size_t)inpad, 0);
        for (int w = 0; w < wpo_; ++w)
            for (uint32_t act = err.active.words[w]; act; act &= act - 1) {
                const int i = w * 32 + ctz32(act);
                const int16_t sv = (int16_t)(err.target.get(i) ? std::abs(vo[i]) : -std::abs(vo[i]));
                const int16_t* r = &dense[(size_t)i * inpad];
#if defined(__AVX2__)
                const __m256i s = _mm256_set1_epi16(sv);
                for (int j = 0; j < inpad; j += 16) {
                    __m256i a = _mm256_loadu_si256((const __m256i*)&acc[j]);
                    a = _mm256_add_epi16(a, _mm256_sign_epi16(s, _mm256_loadu_si256((const __m256i*)&r[j])));
                    _mm256_storeu_si256((__m256i*)&acc[j], a);
                }
#else
                for (int j = 0; j < inpad; ++j) acc[j] = (int16_t)(acc[j] + sv * r[j]);
#endif
            }
        for (int j = 0; j < in_; ++j) out[j] = acc[j];
    }

    // Batched rule: each weight moves once toward the majority of its counted votes.
    void apply_batch(Rng& rng) {
        for (int i = 0; i < out_; ++i) {
            const long n = n_[i];
            uint32_t* planes = &ones_[(size_t)i * wpr_ * B_];
            if (n > 0) {
                for (int k = 0; k < wpr_; ++k) {
                    const uint32_t* pl = planes + (size_t)k * B_;
                    uint32_t up   = sliced_greater(pl, B_, n / 2);             // 2 * ones > n
                    uint32_t down = ~sliced_greater(pl, B_, (n - 1) / 2);      // 2 * ones < n
                    uint32_t allowed = (up | down) & (k == wpr_ - 1 ? tail_mask(in_) : ~0u);
                    if (!allowed) continue;
                    uint32_t flipped = opt_.nudge((size_t)i * wpr_ + k, up, allowed, rng);
                    while (flipped) {
                        int bit = ctz32(flipped);
                        flipped &= flipped - 1;
                        flip_transposed(i, k * 32 + bit);
                    }
                    if (cfg_.ternary > 0) update_mask(i, k);
                }
            }
            std::fill(planes, planes + (size_t)wpr_ * B_, 0u);
            n_[i] = 0;
        }
    }

    // Deferred immediate rule: with u votes for 1 and n - u for 0, the counter takes
    // |2u - n| / per_ steps (rounded down) toward the winner, each with probability
    // 1/2^lr_shift.
    void apply_net_steps(Rng& rng) {
        for (int i = 0; i < out_; ++i) {
            const long n = n_[i];
            if (!n) continue;
            uint32_t* planes = &ones_[(size_t)i * wpr_ * B_];
            for (int k = 0; k < wpr_; ++k) {
                const uint32_t* pl = planes + (size_t)k * B_;
                const uint32_t lanes = k == wpr_ - 1 ? tail_mask(in_) : ~0u;
                for (long r0 = 1; ; ++r0) {
                    const long r = r0 * per_;              // step r0 needs |2u - n| >= r0 * per_
                    if (r > n) break;
                    const uint32_t up = sliced_greater(pl, B_, (n + r - 1) / 2) & lanes;          // 2u - n >= r
                    const uint32_t down = n - r >= 0 ? ~sliced_greater(pl, B_, (n - r) / 2) & lanes : 0u;   // 2u - n <= -r
                    if (!(up | down)) break;
                    uint32_t flipped = opt_.nudge((size_t)i * wpr_ + k, up, up | down, rng);
                    while (flipped) {
                        const int bit = ctz32(flipped);
                        flipped &= flipped - 1;
                        flip_transposed(i, k * 32 + bit);
                    }
                }
            }
            std::fill(planes, planes + (size_t)wpr_ * B_, 0u);
            n_[i] = 0;
        }
    }

    // Deferred mode: a sequence's record (see set_deferred).
    struct SeqRec {
        std::vector<uint64_t> xt;       // per input, the positions where it was 1 (npw_ words)
        std::vector<uint32_t> xs;       // per position, the inputs (wpr_ words)
        std::vector<uint64_t> masks;    // pages of [toward-1 rows | toward-0 rows], npw_ words per row
        int pages = 0;
    };
    void open_record() {
        if (nrecs_ == (int)recs_.size()) recs_.emplace_back();
        SeqRec& r = recs_[nrecs_];
        r.masks.assign((size_t)2 * out_ * npw_, 0);
        r.pages = 1;
        seq_any_ = false;
    }
    // End of a sequence: keep its record (if any row was trained), with the inputs
    // transposed to per-input masks of positions.
    void close_record() {
        if (!seq_any_) return;
        SeqRec& r = recs_[nrecs_];
        r.xt.assign((size_t)in_ * npw_, 0);
        r.xs.resize((size_t)nsteps_ * wpr_);
        for (int t = 0; t < nsteps_; ++t) std::copy(xs_[t].words.begin(), xs_[t].words.end(), r.xs.begin() + (size_t)t * wpr_);
        for (int t = 0; t < nsteps_; ++t) {
            const uint64_t bit = 1ull << (t & 63);
            const int tw = t >> 6;
            const uint32_t* xw = xs_[t].words.data();
            for (int k = 0; k < wpr_; ++k)
                for (uint32_t m = xw[k]; m; m &= m - 1) {
                    const int j = k * 32 + ctz32(m);
                    if (j < in_) r.xt[(size_t)j * npw_ + tw] |= bit;
                }
        }
        ++nrecs_;
        seq_any_ = false;
    }
    // Counts for rows [r0, r1) into cnt (row stride cw_), from every record of the
    // trainers all[0 .. nall). For input j, row i's count (positions where input j
    // equalled the target) is popcount(toward-1 & xt_j) + popcount(toward-0 & ~xt_j):
    // the same counts as adding them position by position. The rows' counts (a few
    // hundred KB) stay in cache while one record at a time streams by.
    void count_rows(SharedLinearTrainer* const* all, int nall, int r0, int r1, uint16_t* cnt) const {
        const size_t half = (size_t)out_ * npw_;
        for (int a = 0; a < nall; ++a)
            for (int q = 0; q < all[a]->nrecs_; ++q) {
                const SeqRec& r = all[a]->recs_[q];
                const uint64_t* xt = r.xt.data();
                for (int pg = 0; pg < r.pages; ++pg) {
                    const uint64_t* base = &r.masks[(size_t)pg * 2 * half];
                    for (int i = r0; i < r1; ++i) {
                        const uint64_t* a1 = base + (size_t)i * npw_;
                        const uint64_t* a0 = base + half + (size_t)i * npw_;
                        uint64_t any = 0;
                        int n0 = 0;
                        for (int w = 0; w < npw_; ++w) { any |= a1[w] | a0[w]; n0 += popcount64(a0[w]); }
                        if (!any) continue;
                        uint16_t* row = cnt + (size_t)(i - r0) * cw_;
                        int k = 0;
                        for (int w = 0; w < npw_; ++w) k += popcount64(a1[w] | a0[w]);
                        if (k <= kFewPositions) {              // few positions: add their inputs directly
                            add_positions(row, a1, a0, n0, r.xs.data());
                            continue;
                        }
                        if (npw_ == 2) {                       // the usual window: up to 128 positions
                            const uint64_t p1a = a1[0], p1b = a1[1], p0a = a0[0], p0b = a0[1];
                            for (int j = 0; j < in_; ++j) {
                                const uint64_t* xj = xt + (size_t)j * 2;
                                row[j] = (uint16_t)(row[j] + n0 + popcount64(p1a & xj[0]) + popcount64(p1b & xj[1])
                                                           - popcount64(p0a & xj[0]) - popcount64(p0b & xj[1]));
                            }
                        } else {
                            for (int j = 0; j < in_; ++j) {
                                const uint64_t* xj = xt + (size_t)j * npw_;
                                int c = n0;
                                for (int w = 0; w < npw_; ++w) c += popcount64(a1[w] & xj[w]) - popcount64(a0[w] & xj[w]);
                                row[j] = (uint16_t)(row[j] + c);
                            }
                        }
                    }
                }
            }
    }

    // A row trained at few positions of a sequence: its counts are n0 + (inputs at the
    // toward-1 positions) - (inputs at the toward-0 positions), added position by
    // position, 16 inputs per instruction with AVX2 (cheaper than the per-input
    // popcounts over all positions when there are few). Same counts either way; the
    // 16-bit lanes may wrap in between, but the totals are below 32768.
    static constexpr int kFewPositions = 16;
    void add_positions(uint16_t* row, const uint64_t* a1, const uint64_t* a0, int n0, const uint32_t* xs) const {
        for (int j = 0; j < cw_; ++j) row[j] = (uint16_t)(row[j] + n0);
        for (int side = 0; side < 2; ++side) {
            const uint64_t* a = side == 0 ? a1 : a0;
            for (int w = 0; w < npw_; ++w)
                for (uint64_t m = a[w]; m; m &= m - 1) {
                    const int t = w * 64 + ctz64(m);
                    const uint32_t* x = xs + (size_t)t * wpr_;
#if defined(__AVX2__)
                    const __m256i bits = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, (short)0x8000);
                    for (int q = 0; q < wpr_; ++q) {
                        if (!x[q]) continue;
                        for (int hlf = 0; hlf < 2; ++hlf) {
                            const uint32_t c = (x[q] >> (16 * hlf)) & 0xFFFFu;
                            if (!c) continue;
                            // lanes whose input bit is 1 become -1 (all ones)
                            const __m256i on = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)c), bits), bits);
                            uint16_t* rp = row + q * 32 + 16 * hlf;
                            const __m256i cur = _mm256_loadu_si256((const __m256i*)rp);
                            _mm256_storeu_si256((__m256i*)rp, side == 0 ? _mm256_sub_epi16(cur, on) : _mm256_add_epi16(cur, on));
                        }
                    }
#else
                    for (int q = 0; q < wpr_; ++q)
                        for (uint32_t b = x[q]; b; b &= b - 1) {
                            uint16_t& v = row[q * 32 + ctz32(b)];
                            v = (uint16_t)(side == 0 ? v + 1 : v - 1);
                        }
#endif
                }
        }
    }

    // Bit b set where c[b] > thr, for 32 counts (thr in -1 .. 32767; the counts stay
    // below 32768, see set_deferred). 16 comparisons per instruction with AVX2.
    static uint32_t gt_mask32(const uint16_t* c, int thr) {   // (c need not be aligned)
#if defined(__AVX2__)
        const __m256i t = _mm256_set1_epi16((short)thr);
        const __m256i a = _mm256_cmpgt_epi16(_mm256_loadu_si256((const __m256i*)c), t);
        const __m256i b = _mm256_cmpgt_epi16(_mm256_loadu_si256((const __m256i*)(c + 16)), t);
        // packs gives bytes a0-7 b0-7 a8-15 b8-15; the permute puts them in order.
        return (uint32_t)_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(a, b), 0xD8));
#else
        uint32_t m = 0;
        for (int b = 0; b < 32; ++b) if ((int)c[b] > thr) m |= 1u << b;
        return m;
#endif
    }

    // The batched rule on row i's integer counts (deferred mode): the same comparisons
    // and nudges as apply_batch.
    void apply_batch_row(int i, const uint16_t* row, Rng& rng) {
        {
            const long n = n_[i];
            if (n <= 0) return;
            for (int k = 0; k < wpr_; ++k) {
                const uint32_t up = gt_mask32(row + k * 32, (int)(n / 2));            // 2c > n
                const uint32_t down = ~gt_mask32(row + k * 32, (int)((n - 1) / 2));  // 2c < n
                const uint32_t allowed = (up | down) & (k == wpr_ - 1 ? tail_mask(in_) : ~0u);
                if (!allowed) continue;
                uint32_t flipped = opt_.nudge((size_t)i * wpr_ + k, up, allowed, rng);
                while (flipped) {
                    const int bit = ctz32(flipped);
                    flipped &= flipped - 1;
                    flip_transposed(i, k * 32 + bit);
                }
            }
            n_[i] = 0;
        }
    }

    // The deferred immediate rule on row i's integer counts: |2u - n| / per_ steps toward the
    // winner, each with probability 1/2^lr_shift; the fraction is one more step at random.
    void apply_net_steps_row(int i, const uint16_t* row, Rng& rng) {
        {
            const long n = n_[i];
            if (!n) return;
            for (int k = 0; k < wpr_; ++k) {
                const uint32_t lanes = k == wpr_ - 1 ? tail_mask(in_) : ~0u;
                for (long r0 = 1; ; ++r0) {
                    const long r = r0 * per_;
                    if (r > n) break;
                    // 2u - n >= r  <=>  u > (n + r - 1) / 2;   2u - n <= -r  <=>  not u > (n - r) / 2
                    const uint32_t up = gt_mask32(row + k * 32, (int)((n + r - 1) / 2)) & lanes;
                    const uint32_t down = ~gt_mask32(row + k * 32, (int)((n - r) / 2)) & lanes;
                    if (!(up | down)) break;
                    uint32_t flipped = opt_.nudge((size_t)i * wpr_ + k, up, up | down, rng);
                    while (flipped) {
                        const int bit = ctz32(flipped);
                        flipped &= flipped - 1;
                        flip_transposed(i, k * 32 + bit);
                    }
                }
                // The remainder of |2u - n| / per_ is one more step with probability remainder / per_,
                // so the expected number of steps is exactly |2u - n| / per_. (Rounding down instead
                // dropped every net count below per_ each batch: a bias against rare rows and weak
                // signals, worth 0.03-0.06 bits/char on a frozen-feature output layer.)
                if (per_ > 1) {
                    uint32_t eu = 0, ed = 0;
                    for (int l = 0; l < 32; ++l) {
                        if (!((lanes >> l) & 1u)) continue;
                        const long net = 2L * row[k * 32 + l] - n, a = net < 0 ? -net : net, rem = a % per_;
                        if (rem && (long)rng.below((uint32_t)per_) < rem) { if (net > 0) eu |= 1u << l; else ed |= 1u << l; }
                    }
                    if (eu | ed) {
                        uint32_t flipped = opt_.nudge((size_t)i * wpr_ + k, eu, eu | ed, rng);
                        while (flipped) { const int bit = ctz32(flipped); flipped &= flipped - 1; flip_transposed(i, k * 32 + bit); }
                    }
                }
            }
            n_[i] = 0;
        }
    }

public:
    void set_lr_shift(int s) { opt_.set_lr_shift(s); }
    void set_rate(uint32_t p256) { opt_.set_rate(p256); theta_rate_ = p256; }   // probability p256/256 per counter step
    // Scale threshold moves by the step-size factor too (deferred mode): a move is made with
    // probability rate (the p256 of set_rate, before the lr shift), so thresholds settle as the
    // schedule takes the steps to zero instead of drifting on their own.
    void scale_thresholds(bool on, uint32_t p256_unshifted) { theta_scaled_ = on; theta_rate_ = p256_unshifted; }

    // Averaged votes, one per weight bit (rda only; AVG_ONE = +1), for diagnostics.
    const std::vector<int32_t>& averages() const { return avg_; }
    static constexpr int32_t avg_one() { return AVG_ONE; }

    // Neurons trained since the last call (for diagnostics).
    long take_trained() { long t = trained_; trained_ = 0; return t; }

    // Save / restore everything that carries over between sequences (counters,
    // pending batch votes, the transposed weights, averages), so a run can stop
    // and continue exactly where it was. The layer's weights and thresholds are
    // saved separately (they belong to the model). Call between sequences.
    void save_state(std::ostream& o) const {
        io_write(o, opt_.low_planes()); io_write(o, transposed_); io_write(o, tmask_);
        io_write(o, ones_); io_write(o, n_); io_write(o, avg_);
        o.write((const char*)&sequences_, sizeof sequences_); o.write((const char*)&trained_, sizeof trained_);
    }
    bool load_state(std::istream& i) {
        bool ok = io_read(i, opt_.low_planes()) && io_read(i, transposed_) && io_read(i, tmask_) &&
                  io_read(i, ones_) && io_read(i, n_) && io_read(i, avg_);
        i.read((char*)&sequences_, sizeof sequences_); i.read((char*)&trained_, sizeof trained_);
        return ok && (bool)i;
    }

    // When several trainers drive one layer lock-free from different threads
    // (each with its own counters), a trainer's transposed weight copy only sees
    // its own flips and drifts from the layer. Call this between sequences to
    // rebuild it from the layer's current weights. Binary weights only.
    void resync_from_layer() {
        assert(cfg_.ternary == 0 && cfg_.sparse <= 0 && cfg_.rda < 0);
        for (auto& w : transposed_) w = 0u;
        for (int i = 0; i < out_; ++i)
            for (int j = 0; j < in_; ++j)
                if (L_.get_weight(i, j)) flip_transposed(i, j);
    }

    template <typename T> static void io_write(std::ostream& o, const std::vector<T>& v) {
        const uint64_t n = v.size();
        o.write((const char*)&n, sizeof n);
        o.write((const char*)v.data(), (std::streamsize)(n * sizeof(T)));
    }
    // Reads into v, which must already have the saved size (the same configuration).
    template <typename T> static bool io_read(std::istream& i, std::vector<T>& v) {
        uint64_t n = 0;
        i.read((char*)&n, sizeof n);
        if (!i || n != v.size()) return false;
        i.read((char*)v.data(), (std::streamsize)(n * sizeof(T)));
        return (bool)i;
    }

private:
    // vote_j = sum over active outputs i of (+1 if w_ij == target_i, else -1).
    void input_votes(const ErrorSignal& err, Votes& votes) const {
        votes.assign(in_, 0);
        int num_active = 0;
        for (uint32_t w : err.active.words) num_active += popcount32(w);
        if (num_active == 0) return;
#if defined(__AVX2__)
        // Few active outputs (the usual case: most positions train 4-32 of them): add
        // each active row's +-1 per input, 16 inputs per instruction, instead of a
        // popcount over all outputs for every input. The same integers.
        if (tmask_.empty() && num_active * 10 < out_ * 3) {
            std::vector<int16_t>& acc = acc16b_;
            acc.assign((size_t)wpr_ * 32, 0);
            auto words = [&](int k0, int k1) {              // input words [k0, k1)
                const __m256i lanes = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, (short)0x8000);
                const __m256i one = _mm256_set1_epi16(1);
                for (int w = 0; w < wpo_; ++w)
                    for (uint32_t act = err.active.words[w]; act; act &= act - 1) {
                        const int i = w * 32 + ctz32(act);
                        const __m256i sv = _mm256_set1_epi16(err.target.get(i) ? 1 : -1);
                        const uint32_t* r = L_.row(i);
                        for (int k = k0; k < k1; ++k)
                            for (int hlf = 0; hlf < 2; ++hlf) {
                                const __m256i bits = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)(r[k] >> (16 * hlf))), lanes), lanes);
                                // weight 1: +sv (agrees with target 1), weight 0: -sv
                                const __m256i sg = _mm256_or_si256(_mm256_andnot_si256(bits, _mm256_set1_epi16(-1)), one);
                                int16_t* a16 = &acc[(size_t)k * 32 + 16 * hlf];
                                _mm256_storeu_si256((__m256i*)a16, _mm256_add_epi16(_mm256_loadu_si256((const __m256i*)a16), _mm256_sign_epi16(sv, sg)));
                            }
                    }
                for (int j = k0 * 32; j < std::min(in_, k1 * 32); ++j) votes[j] = acc[j];
            };
            if (pool_ && wpr_ >= 8) pool_->for_each_block(wpr_, 4, words);
            else words(0, wpr_);
            return;
        }
#endif
        auto inputs = [&](int j0, int j1) {
        for (int j = j0; j < j1; ++j) {
            const uint32_t* col = tcol(j);
            int agree = 0;
            if (tmask_.empty()) {
                agree = xnor_and_popcount(col, err.target.words.data(), err.active.words.data(), wpo_);
                votes[j] = 2 * agree - num_active;
            } else {                              // ternary: zero weights pass no vote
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
        };
        if (pool_ && in_ >= 256) pool_->for_each_block(in_, 64, inputs);
        else inputs(0, in_);
    }

    void flip_transposed(int i, int j) { transposed_[(size_t)j * wpo_ + (i >> 5)] ^= 1u << (i & 31); }

    void end_batch_sparse(Rng& rng) {
        const double lam = cfg_.sparse;
        for (int i = 0; i < out_; ++i) {
            const long n = n_[i];
            uint32_t* planes = &ones_[(size_t)i * wpr_ * B_];
            // up: ones > n(1 + lambda)/2;  down: ones < n(1 - lambda)/2
            const long thr_up = (long)std::floor(n * (1.0 + lam) / 2.0);
            const long thr_dn = (long)std::ceil(n * (1.0 - lam) / 2.0) - 1;
            for (int k = 0; k < wpr_; ++k) {
                const uint32_t valid = k == wpr_ - 1 ? tail_mask(in_) : ~0u;
                const uint32_t* pl = planes + (size_t)k * B_;
                uint32_t up = 0, down = 0;
                if (n > 0) {
                    up = sliced_greater(pl, B_, thr_up) & valid;
                    down = ~sliced_greater(pl, B_, thr_dn) & valid & ~up;
                }
                uint32_t lanes = cfg_.lr_shift > 0 ? rng.sparse_mask(cfg_.lr_shift) : ~0u;
                const size_t idx = (size_t)i * wpr_ + k;
                const uint32_t sign = L_.row(i)[k];
                const uint32_t act = L_.mask_row(i)[k];
                const uint32_t shrink = valid & ~(up | down);
                uint32_t step_up = (up | (shrink & ~sign & act)) & lanes;
                uint32_t step_dn = (down | (shrink & sign & act)) & lanes;
                // at zero on the wrong centre value: one extra step
                uint32_t extra_up = up & ~act & ~sign & lanes, extra_dn = down & ~act & sign & lanes;
                uint32_t flipped = opt_.step(idx, step_up, step_dn) ^ opt_.step(idx, extra_up, extra_dn);
                while (flipped) {
                    int bit = ctz32(flipped);
                    flipped &= flipped - 1;
                    flip_transposed(i, k * 32 + bit);
                }
                update_mask(i, k);
            }
            std::fill(planes, planes + (size_t)wpr_ * B_, 0u);
            n_[i] = 0;
        }
    }

    // The averaged-vote rule (rda), applied at the end of a batch.
    void end_batch_rda() {
        const int64_t thr = (int64_t)std::llround(cfg_.rda * AVG_ONE);
        const int32_t div = 1 << cfg_.rda_shift;
        for (int i = 0; i < out_; ++i) {
            const long n = n_[i];
            uint32_t* planes = &ones_[(size_t)i * wpr_ * B_];
            for (int k = 0; k < wpr_; ++k) {
                const uint32_t valid = k == wpr_ - 1 ? tail_mask(in_) : ~0u;
                const uint32_t* pl = planes + (size_t)k * B_;
                int32_t* a = &avg_[((size_t)i * wpr_ + k) * 32];
                uint32_t sign = L_.row(i)[k], mask = 0;
                for (int lane = 0; lane < 32; ++lane) {
                    if (!((valid >> lane) & 1u)) continue;
                    int32_t g = n > 0 ? (int32_t)(((int64_t)2 * sliced_lane(pl, B_, lane) - n) * AVG_ONE / n) : 0;
                    a[lane] += (g - a[lane]) / div;              // truncates toward zero
                    if (a[lane] > 0) sign |= 1u << lane;
                    else if (a[lane] < 0) sign &= ~(1u << lane);  // 0: keep the old sign (weight is zero)
                    if (std::llabs((int64_t)a[lane]) > thr) mask |= 1u << lane;
                }
                uint32_t flipped = L_.row(i)[k] ^ sign;
                L_.row(i)[k] = sign;
                while (flipped) {
                    int bit = ctz32(flipped);
                    flipped &= flipped - 1;
                    flip_transposed(i, k * 32 + bit);
                }
                apply_mask(i, k, mask);
            }
            std::fill(planes, planes + (size_t)wpr_ * B_, 0u);
            n_[i] = 0;
        }
    }

    void update_mask(int i, int k) { apply_mask(i, k, opt_.active_mask((size_t)i * wpr_ + k, cfg_.ternary)); }

    void apply_mask(int i, int k, uint32_t m) {
        uint32_t old = L_.mask_row(i)[k];
        L_.set_mask_word(i, k, m);
        uint32_t changed = old ^ L_.mask_row(i)[k];
        while (changed) {
            int j = k * 32 + ctz32(changed);
            changed &= changed - 1;
            tmask_[(size_t)j * wpo_ + (i >> 5)] ^= 1u << (i & 31);
        }
    }

    BinaryLinear& L_;
    SharedLinearConfig cfg_;
    int in_, out_, wpr_, wpo_, window_;
    uint32_t surrogate_scale_;
    CounterOptimizer opt_;
    std::vector<uint32_t> transposed_;      // column j of the weights, for input votes
    std::vector<uint32_t> tmask_;           // ternary: column j of the mask (empty = binary)
    int B_;                                 // bits per count
    std::vector<uint32_t> ones_;            // per row, per word: B bit-sliced counts of "want 1"
    std::vector<long> n_;                   // per row: times trained in this batch
    std::vector<BitVec> xs_, ys_;           // per step of the current sequence (slots reused)
    std::vector<std::vector<int>> pres_;
    int nsteps_ = 0;                        // steps of the current sequence
    ErrorSignal err_;                       // reused by backward_step
    Votes vin_;                             // backward_step's result
    std::vector<int16_t> acc16_;            // dense_input_votes' accumulators
    mutable std::vector<int16_t> acc16b_;   // input_votes' accumulators (few active outputs)
    long sequences_ = 0, trained_ = 0;
    bool deferred_ = false;
    std::vector<int16_t> dense_;            // deferred + weight_max: the weights as +-1 (see build_dense)
    std::vector<SeqRec> recs_;              // deferred: this batch's sequence records (storage reused)
    int nrecs_ = 0;
    int cw_ = 0, npw_ = 0;
    bool seq_any_ = false;
    const SharedLinearTrainer* src_ = nullptr;   // share_from: read its transposed / +-1 copies
    const uint32_t* tcol(int j) const { return &(src_ ? src_->transposed_ : transposed_)[(size_t)j * wpo_]; }
    const std::vector<int16_t>& dense_src() const { return src_ ? src_->dense_ : dense_; }
    int inpad_ = 0;
    int per_ = 1;                           // deferred: sequences to average the step changes over
    std::vector<int> theta_acc_;            // deferred: collected threshold changes
    bool theta_scaled_ = false;
    uint32_t theta_rate_ = 256;
    static constexpr int32_t AVG_ONE = 1 << 20;   // fixed point: an average vote of +1
    std::vector<int32_t> avg_;              // rda: averaged vote per weight bit (AVG_ONE = +1)
    ThreadPool* pool_ = nullptr;                  // set_pool: one sample's work split over threads
};

}  // namespace binnet
