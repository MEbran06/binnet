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
    }
    void set_rate(double rate) {
        const uint32_t p = (uint32_t)std::lround(256.0 * rate * lr_ / (1 << lr_shift_));
        const uint32_t pt = (uint32_t)std::lround(256.0 * rate);
        for (auto& t : tw_) { t->set_rate(p); t->scale_thresholds(true, pt); }
    }
    void sample_begin(int w) { if (!tw_.empty()) tw_[w]->begin_sequence(); }
    void sample_end(int w, Rng& rng) { if (!tw_.empty()) tw_[w]->end_sequence(rng); }
    int merge_tasks() const { return tw_.empty() ? 0 : (out() + 63) / 64; }
    void merge(int task, uint64_t seed) {
        const int r0 = task * 64, r1 = std::min(out(), r0 + 64);
        SharedLinearTrainer* m = tw_[0].get();
        for (size_t w = 1; w < tw_.size(); ++w) m->absorb_rows(*tw_[w], r0, r1);
        m->apply_deferred_rows(true, seed, r0, r1, all_.data(), (int)all_.size());
    }
    void batch_end() {
        if (tw_.empty()) return;
        for (size_t w = 1; w < tw_.size(); ++w) tw_[0]->absorb_stats(*tw_[w]);
        for (auto& t : tw_) t->end_batch(true);
    }
    void train_end() { tw_.clear(); all_.clear(); counted_ = 0; }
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
    Rule rule_;
    int counted_ = 0;      // forward positions per sample, from the Trainer's dry run
    int lr_shift_ = 0;
    double lr_ = 1.0;
    std::vector<std::unique_ptr<SharedLinearTrainer>> tw_;   // one per worker
    std::vector<SharedLinearTrainer*> all_;
};

}  // namespace binnet
