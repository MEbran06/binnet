#pragma once
// LinearCore: a binary linear map (BinaryLinear) together with everything that
// trains it, for the layers built on it (Linear, Classifier, and the parts of
// attention and convolution). Not a Module itself: the layer that owns it
// forwards the training hooks.
//
// Training uses SharedLinearTrainer in deferred mode, one trainer per worker
// thread: within a batch the weights are frozen, every worker only collects its
// samples' votes, and at the batch end the collected votes are added up and
// applied. All sums are of integers, so the result is the same for any number of
// threads and any split of the samples over them. With one sample per batch there
// is one trainer, and it splits each step's work over the Trainer's threads.
//
// Three training rules:
//   Hidden      a hidden layer: each weight moves once per batch toward the majority
//               of its votes; neurons near their threshold are the ones trained
//               (surrogate); thresholds keep each neuron firing about half the time.
//   Softmax     a softmax output layer: every output with a vote is trained, with
//               probability |vote| / 64, at once (averaged over the batch); its
//               thresholds follow the errors; votes back are weighted by their size.
//   Perceptron  a classifier's output bits: outputs that are wrong, or right but close
//               to their threshold, are trained at once (averaged over the batch);
//               thresholds follow the errors.
//
// Every step happens with probability (the schedule's factor) x (the run's lr), and
// x 1/2 for softmax outputs (as in v1's transformer);
// threshold moves are scaled by the schedule's factor, so they settle as it falls.

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "binnet/binary_linear.hpp"
#include "binnet/nn/module.hpp"
#include "binnet/nn/tensor.hpp"
#include "binnet/train/shared_linear_trainer.hpp"

namespace binnet {

enum class Rule { Hidden, Softmax, Perceptron };

// DIAGNOSTIC: target propagation for hidden layers (instead of votes through W^T).
// Each hidden layer f gets a decoder g (a binary linear map from its output back to
// its input), trained at every step to rebuild the input x from the output y. To pass
// the training signal down, the outputs the layer's rule trained are set to their
// targets (y -> y*), and the input target is
//     xor:   x* = x ^ g(y) ^ g(y*)                        (difference target propagation)
//     blend: x* = g(y*) where it differs from x, taken for each bit with probability
//            blend_pct / 100, else x
// The input gets votes +-m on the bits where x* differs from x (toward x*), m =
// isqrt(number of outputs trained). Set by the program before training.
struct DiagTargetProp {
    enum Mode { Off, Xor, Blend, None } mode = Off;   // None: control, the input gets no votes at all
    int blend_pct = 60;
};
inline DiagTargetProp& diag_target_prop() { static DiagTargetProp d; return d; }

class LinearCore {
public:
    LinearCore(int in, int out, Rule rule) : W(in, out), rule_(rule) {}

    BinaryLinear W;

    int in() const { return W.in(); }
    int out() const { return W.out(); }

    void reset(uint64_t seed) {
        W.randomize((uint32_t)(seed ^ (seed >> 32)));
        for (int i = 0; i < W.out(); ++i) W.set_theta(i, 0);
    }

    // ---- forward ----
    // y[t] = sign(W x[t] - theta). While training, records a tape node whose
    // backward pass trains the weights and passes votes on to x. If pre is given,
    // it gets the integer pre-activations (the output layer's scores).
    Tensor forward(const Tensor& x, std::vector<std::vector<int>>* pre = nullptr) {
        assert(x.n == in());
        const int T = x.T();
        Tensor y(T, out());
        if (pre) pre->assign(T, std::vector<int>(out()));
        Tape* tp = current_tape();
        if (tp && tp->counting) counted_ += T;
        const bool masked = !x.zero.empty();
        if (!tp || tp->counting || tw_.empty()) {
            for (int t = 0; t < T; ++t) {
                if (masked) W.forward_masked_into(x[t], x.zero[t], nullptr, 0, y[t]);
                else W.forward_into(x[t], y[t]);
                if (pre) for (int i = 0; i < out(); ++i) (*pre)[t][i] = masked ? W.preact_masked(i, x[t], x.zero[t]) : W.preact(i, x[t]);
            }
            return y;
        }
        const int w = tp->worker;
        SharedLinearTrainer& tr = *tw_[w];
        const int base = tr.steps();
        for (int t = 0; t < T; ++t) {
            y[t] = masked ? tr.forward_step(x[t], nullptr, 0, &x.zero[t], &tp->rng) : tr.forward_step(x[t]);
            if (pre) (*pre)[t] = tr.preacts(base + t);
        }
        const int xn = x.node;
        if (!dw_.empty() && xn >= 0) {                     // DIAG target propagation
            std::vector<BitVec> xs(x.v), ys(y.v);
            y.node = tp->record(T, out(), [this, w, base, T, xn, xs, ys](Tape& tape, std::vector<Votes>& g) {
                SharedLinearTrainer& tr = *tw_[w];
                for (int t = T - 1; t >= 0; --t) {
                    bool any = false;
                    for (int v : g[t]) if (v) { any = true; break; }
                    if (!any) continue;
                    tr.backward_step(base + t, g[t], tape.rng, false);
                    if (diag_target_prop().mode == DiagTargetProp::None) continue;
                    const Votes* vin = target_votes(w, xs[t], ys[t], tr.last_error(), tape.rng);
                    if (vin) tape.add(xn, t, *vin);
                }
            });
            return y;
        }
        y.node = tp->record(T, out(), [this, w, base, T, xn](Tape& tape, std::vector<Votes>& g) {
            SharedLinearTrainer& tr = *tw_[w];
            for (int t = T - 1; t >= 0; --t) {
                bool any = false;
                for (int v : g[t]) if (v) { any = true; break; }
                if (!any) continue;
                const Votes& vin = tr.backward_step(base + t, g[t], tape.rng, xn >= 0);
                if (xn >= 0) tape.add(xn, t, vin);
            }
        });
        return y;
    }

    // ---- training hooks (the owning layer forwards these) ----
    void train_begin(const TrainSetup& s) {
        tw_.clear(); all_.clear();
        if (counted_ == 0) return;                          // not used by the model
        SharedLinearConfig c;
        c.batch = s.batch;
        c.max_steps = counted_;
        if (rule_ == Rule::Softmax) {
            c.lr_shift = 1; c.train_wrong = true; c.surrogate = false; c.immediate = true;
            c.thresholds = SharedThresholds::ErrorDriven; c.weight_max = 64; c.window_scale = 1e6;
        } else if (rule_ == Rule::Perceptron) {
            c.lr_shift = 0; c.train_wrong = true; c.surrogate = false; c.immediate = true;
            c.thresholds = SharedThresholds::ErrorDriven;
        }
        lr_shift_ = c.lr_shift;
        lr_ = s.lr;
        for (int w = 0; w < s.workers; ++w) {
            tw_.push_back(std::make_unique<SharedLinearTrainer>(W, c));
            tw_.back()->set_deferred(true, s.batch);
            if (w > 0) tw_.back()->share_from(*tw_[0]);
            if (s.pool) tw_.back()->set_pool(s.pool);
            all_.push_back(tw_.back().get());
        }
        dw_.clear(); dall_.clear();
        dvin_.assign(s.workers, Votes());
        if (diag_target_prop().mode != DiagTargetProp::Off && rule_ == Rule::Hidden) {
            if (!D_) D_ = std::make_unique<BinaryLinear>(out(), in());
            D_->randomize(0xD3C0DE5u ^ (uint32_t)in() ^ ((uint32_t)out() << 16));
            for (int i = 0; i < in(); ++i) D_->set_theta(i, 0);
            SharedLinearConfig d;                           // the decoder: a perceptron toward x
            d.batch = s.batch; d.max_steps = counted_;
            d.lr_shift = 0; d.train_wrong = true; d.surrogate = false; d.immediate = true;
            d.thresholds = SharedThresholds::ErrorDriven;
            for (int w = 0; w < s.workers; ++w) {
                dw_.push_back(std::make_unique<SharedLinearTrainer>(*D_, d));
                dw_.back()->set_deferred(true, s.batch);
                if (w > 0) dw_.back()->share_from(*dw_[0]);
                if (s.pool) dw_.back()->set_pool(s.pool);
                dall_.push_back(dw_.back().get());
            }
        }
    }
    void set_rate(double rate) {
        const uint32_t p = (uint32_t)std::lround(256.0 * rate * lr_ / (1 << lr_shift_));
        const uint32_t pt = (uint32_t)std::lround(256.0 * rate);
        for (auto& t : tw_) { t->set_rate(p); t->scale_thresholds(true, pt); }
        const uint32_t pd = (uint32_t)std::lround(256.0 * rate * lr_);
        for (auto& t : dw_) { t->set_rate(pd); t->scale_thresholds(true, pt); }
    }
    void sample_begin(int w) {
        if (!tw_.empty()) tw_[w]->begin_sequence();
        if (!dw_.empty()) dw_[w]->begin_sequence();
    }
    void sample_end(int w, Rng& rng) {
        if (!tw_.empty()) tw_[w]->end_sequence(rng);
        if (!dw_.empty()) dw_[w]->end_sequence(rng);
    }
    int merge_tasks() const { return tw_.empty() ? 0 : (out() + 63) / 64 + (dw_.empty() ? 0 : (in() + 63) / 64); }
    void merge(int task, uint64_t seed) {
        const int mt = (out() + 63) / 64;
        if (task >= mt) {                                  // the decoder's rows
            const int r0 = (task - mt) * 64, r1 = std::min(in(), r0 + 64);
            SharedLinearTrainer* m = dw_[0].get();
            for (size_t w = 1; w < dw_.size(); ++w) m->absorb_rows(*dw_[w], r0, r1);
            m->apply_deferred_rows(true, seed ^ 0xDEC0DE, r0, r1, dall_.data(), (int)dall_.size());
            return;
        }
        const int r0 = task * 64, r1 = std::min(out(), r0 + 64);
        SharedLinearTrainer* m = tw_[0].get();
        for (size_t w = 1; w < tw_.size(); ++w) m->absorb_rows(*tw_[w], r0, r1);
        m->apply_deferred_rows(true, seed, r0, r1, all_.data(), (int)all_.size());
    }
    void batch_end() {
        if (tw_.empty()) return;
        for (size_t w = 1; w < tw_.size(); ++w) tw_[0]->absorb_stats(*tw_[w]);
        for (auto& t : tw_) t->end_batch(true);
        if (!dw_.empty()) {
            for (size_t w = 1; w < dw_.size(); ++w) dw_[0]->absorb_stats(*dw_[w]);
            for (auto& t : dw_) t->end_batch(true);
        }
    }
    void train_end() { tw_.clear(); all_.clear(); dw_.clear(); dall_.clear(); counted_ = 0; }
    // DIAG: how often the decoder rebuilds an input bit right (since the last call).
    double diag_decoder_accuracy() { double a = dec_n_ ? (double)dec_ok_ / dec_n_ : 0; dec_ok_ = dec_n_ = 0; return a; }
    bool training() const { return !tw_.empty(); }

    // ---- saving ----
    void save(Writer& wr, const std::string& p) const {
        wr.put(p + "w", DType::U32, {(uint32_t)out(), (uint32_t)in()}, W.weights(), (size_t)out() * W.words_per_row());
        wr.put(p + "theta", DType::I16, {(uint32_t)out()}, W.thetas(), (size_t)out());
    }
    bool load(Reader& rd, const std::string& p) {
        std::vector<uint32_t> w((size_t)out() * W.words_per_row());
        std::vector<int16_t> th(out());
        if (!rd.get(p + "w", DType::U32, {(uint32_t)out(), (uint32_t)in()}, w.data(), w.size())) return false;
        if (!rd.get(p + "theta", DType::I16, {(uint32_t)out()}, th.data(), th.size())) return false;
        for (int i = 0; i < out(); ++i) {
            std::copy(&w[(size_t)i * W.words_per_row()], &w[(size_t)(i + 1) * W.words_per_row()], W.row(i));
            W.set_theta(i, th[i]);
        }
        return true;
    }
    long bits() const { return (long)in() * out() + 16L * out(); }

private:
    // DIAG target propagation at one position: train the decoder on (y -> x), and
    // return the votes on x toward its target (nullptr if no output wants to change).
    const Votes* target_votes(int w, const BitVec& x, const BitVec& y, const ErrorSignal& err, Rng& rng) {
        SharedLinearTrainer& dt = *dw_[w];
        BitVec gy = dt.forward_step(y);                    // g(y), recorded for the decoder's training
        Votes dv(in());
        long ok = 0;
        for (int j = 0; j < in(); ++j) { dv[j] = x.get(j) ? 1 : -1; ok += x.get(j) == gy.get(j); }
        dec_ok_ += ok; dec_n_ += in();                     // (racy across workers: diagnostic only)
        dt.backward_step(dt.steps() - 1, dv, rng, false);
        BitVec ys = y;                                     // y*: the trained outputs at their targets
        int nact = 0, nflip = 0;
        for (size_t k = 0; k < ys.words.size(); ++k) {
            const uint32_t a = err.active.words[k];
            nact += popcount32(a);
            const uint32_t f = a & (err.target.words[k] ^ y.words[k]);
            nflip += popcount32(f);
            ys.words[k] ^= f;
        }
        if (!nflip) return nullptr;
        BitVec gs(in());
        D_->forward_into(ys, gs);                          // g(y*)
        int m = 1;
        while ((m + 1) * (m + 1) <= nact) ++m;
        Votes& v = dvin_[w];
        v.assign(in(), 0);
        const DiagTargetProp& cfg = diag_target_prop();
        for (int j = 0; j < in(); ++j) {
            bool tgt;
            if (cfg.mode == DiagTargetProp::Xor) tgt = x.get(j) ^ gy.get(j) ^ gs.get(j);
            else tgt = (gs.get(j) != x.get(j) && (int)rng.below(100) < cfg.blend_pct) ? gs.get(j) : x.get(j);
            if (tgt != x.get(j)) v[j] = tgt ? m : -m;
        }
        return &v;
    }

    Rule rule_;
    std::unique_ptr<BinaryLinear> D_;                      // DIAG decoder (training only, not saved)
    std::vector<std::unique_ptr<SharedLinearTrainer>> dw_;
    std::vector<SharedLinearTrainer*> dall_;
    std::vector<Votes> dvin_;                             // per worker
    long dec_ok_ = 0, dec_n_ = 0;
    int counted_ = 0;      // forward positions per sample, from the Trainer's dry run
    int lr_shift_ = 0;
    double lr_ = 1.0;
    std::vector<std::unique_ptr<SharedLinearTrainer>> tw_;   // one per worker
    std::vector<SharedLinearTrainer*> all_;
};

}  // namespace binnet
