#pragma once
// Softmax: an output layer that gives probabilities over `classes` classes at each
// position, trained for cross-entropy (the right head for language models).
//
// A binary linear map gives `bits` integer outputs y (its pre-activations). Each
// class has a code of `bits` bits (+-1); its score is
//     s_c = sum_b code_cb * y_b + bias_c
// and P(c) = softmax(s / temp), temp = sqrt(bits * in). Training minimizes the
// cross-entropy: the votes on y are 64 * (target's code bit - the bit's mean under
// P), the softmax gradient in integers, and the biases follow (target - P) as in
// softmax regression.
//
// The codes are random and fixed, or, for a language model built on an Embedding
// (Softmax(owner, in, emb)), learned: they start as the embedding's codes, each code
// bit adds up the votes (target - P_c) * y_b, and once every 1/rate batches its
// counter (-8 .. 7) steps toward their sign, as Embedding does (the embedding's fixed
// bits stay fixed). Learning does not change the embedding itself.
#include <algorithm>
#include <cmath>
#include <vector>

#include "binnet/nn/embedding.hpp"
#include "binnet/nn/fastmath.hpp"
#include "binnet/nn/head.hpp"
#include "binnet/nn/linear_core.hpp"

namespace binnet {

class Softmax : public Head {
public:
    Softmax(Module* owner, int in, int classes, int bits = 64)
        : Head(owner), core_(in, bits, Rule::Softmax), classes_(classes), dp_((bits + 15) & ~15),
          code16_((size_t)classes * dp_, 0), bias_(classes, 0), temp_(std::sqrt((double)bits * in)) {}
    // Learned codes that start as emb's (classes and bits from it).
    Softmax(Module* owner, int in, const Embedding& emb)
        : Head(owner), core_(in, emb.bits(), Rule::Softmax), classes_(emb.classes()), dp_((emb.bits() + 15) & ~15),
          emb_(&emb), fixed_(emb.fixed()), code16_((size_t)emb.classes() * dp_, 0),
          cnt_((size_t)emb.classes() * emb.bits(), 0), bias_(emb.classes(), 0), temp_(std::sqrt((double)emb.bits() * in)) {}

    Output operator()(const Tensor& h) {
        Output o;
        o.head = this;
        Tensor y = core_.forward(h, &o.y);
        o.node = y.node;
        return o;
    }

    int classes() const override { return classes_; }
    int bits() const { return core_.out(); }
    bool probabilistic() const override { return true; }
    double temperature() const override { return temp_ * read_temp_; }
    double read_temp() const override { return read_temp_; }
    void set_read_temp(double f) override { read_temp_ = f; }

    void scores(const std::vector<int>& y, std::vector<double>& s) const override {
        const int D = bits();
        s.resize(classes_);
        thread_local std::vector<int16_t> y16;
        y16.assign(dp_, 0);                                // |y| <= fan-in: 16 bits are enough
        for (int b = 0; b < D; ++b) y16[b] = (int16_t)std::max(-32768, std::min(32767, y[b]));
        for (int c = 0; c < classes_; ++c)
            s[c] = (double)dot16(&code16_[(size_t)c * dp_], y16.data(), dp_) + bias_[c] / 256.0;
    }

    // Training: put the cross-entropy's votes on the output for the positions with
    // a target (>= 0) and collect the biases' changes. Returns the loss in bits
    // (at the training temperature) summed over those positions.
    double loss(const Output& o, const std::vector<int>& targets) override {
        Tape* tp = current_tape();
        if (!tp || o.node < 0) return 0;
        const int D = bits();
        std::vector<int64_t>& bacc = bacc_[tp->worker];
        thread_local std::vector<double> s, p;
        thread_local std::vector<uint16_t> q, s1;
        p.resize(classes_); q.resize(classes_); s1.resize(dp_);
        Votes vy(D);
        double total = 0;
        for (int t = 0; t < o.T(); ++t) {
            const int lab = targets[t];
            if (lab < 0) continue;
            scores(o.y[t], s);
            double mx = s[0];
            for (double v : s) mx = std::max(mx, v);
            exp_shifted(s.data(), classes_, mx, temp_, p.data());
            double z = 0;
            for (int c = 0; c < classes_; ++c) z += p[c];
            for (int c = 0; c < classes_; ++c) p[c] /= z;
            total -= std::log2(std::max(p[lab], 1e-300));
            // The mean code under P in fixed point (q_c = P_c in units of 2^-15, all
            // sums < 2^16), so the votes are exact integers on any machine.
            long Q = 0;
            for (int c = 0; c < classes_; ++c) { q[c] = (uint16_t)iround(p[c] * 32768.0); Q += q[c]; }
            std::fill(s1.begin(), s1.end(), (uint16_t)0);
            for (int c = 0; c < classes_; ++c) if (q[c]) add_where_set(s1.data(), &code16_[(size_t)c * dp_], q[c], dp_);
            const int16_t* et = &code16_[(size_t)lab * dp_];
            for (int b = 0; b < D; ++b) {
                const long num = 64 * ((et[b] > 0 ? Q : 0) - (long)s1[b]);
                vy[b] = (int)(num >= 0 ? (2 * num + Q) / (2 * Q) : -((-2 * num + Q) / (2 * Q)));
            }
            tp->add(o.node, t, vy);
            for (int c = 0; c < classes_; ++c) {
                const double d = (c == lab ? 1.0 : 0.0) - p[c];
                if (std::fabs(d) >= 1e-4) bacc[c] += iround(256.0 * 0.02 * temp_ * d);
                if (emb_ && std::fabs(d) >= 1e-3) {      // the codes' votes: (target - P_c) * y
                    add_rounded32(&oacc_[tp->worker][(size_t)c * D], d, o.y[t].data(), D);
                    odirty_[tp->worker][c] = 1;
                }
            }
        }
        return total;
    }

    const char* kind() const override { return "softmax"; }
    void reset(uint64_t seed) override {
        core_.reset(seed);
        Rng g(mix64(seed ^ 0xC0DE5ull));
        const int D = bits();
        for (int c = 0; c < classes_; ++c)
            for (int b = 0; b < D; ++b) {
                const bool on = emb_ ? emb_->code(c).get(b) : (g.next() & 1);
                code16_[(size_t)c * dp_ + b] = on ? 1 : -1;
                if (emb_) cnt_[(size_t)c * D + b] = on ? 0 : -1;
            }
        std::fill(bias_.begin(), bias_.end(), 0);
        read_temp_ = 1.0;
    }
    void save_params(Writer& w, const std::string& p) const override {
        core_.save(w, p);
        const int D = bits();
        std::vector<int16_t> codes((size_t)classes_ * D);
        for (int c = 0; c < classes_; ++c) std::copy_n(&code16_[(size_t)c * dp_], D, &codes[(size_t)c * D]);
        w.put(p + "codes", DType::I16, {(uint32_t)classes_, (uint32_t)D}, codes.data(), codes.size());
        w.put(p + "bias", DType::I64, {(uint32_t)classes_}, bias_.data(), bias_.size());
        w.put(p + "read_temp", DType::F64, {1}, &read_temp_, 1);
    }
    bool load_params(Reader& r, const std::string& p) override {
        const int D = bits();
        std::vector<int16_t> codes((size_t)classes_ * D);
        if (!core_.load(r, p) ||
            !r.get(p + "codes", DType::I16, {(uint32_t)classes_, (uint32_t)D}, codes.data(), codes.size()) ||
            !r.get(p + "bias", DType::I64, {(uint32_t)classes_}, bias_.data(), bias_.size()) ||
            !r.get(p + "read_temp", DType::F64, {1}, &read_temp_, 1)) return false;
        for (int c = 0; c < classes_; ++c)
            for (int b = 0; b < D; ++b) {
                const bool on = codes[(size_t)c * D + b] > 0;
                code16_[(size_t)c * dp_ + b] = on ? 1 : -1;
                if (emb_) cnt_[(size_t)c * D + b] = on ? 0 : -1;
            }
        return true;
    }
    long param_bits() const override { return core_.bits() + (long)classes_ * bits() + 64L * classes_; }

    void train_begin(const TrainSetup& s) override {
        core_.train_begin(s);
        batch_ = s.batch;
        bacc_.assign(s.workers, std::vector<int64_t>(classes_, 0));
        if (emb_) {
            oacc_.assign(s.workers, std::vector<int32_t>((size_t)classes_ * bits(), 0));
            odirty_.assign(s.workers, std::vector<uint8_t>(classes_, 0));
            otot_.assign((size_t)classes_ * bits(), 0);
            ototdirty_.assign(classes_, 0);
        }
        credit_ = 0;
    }
    void set_rate(double r) override {
        core_.set_rate(r);
        credit_ += r;
        step_ = credit_ >= 1.0 - 1e-9;
        if (step_) credit_ -= 1.0;
    }
    void sample_begin(int w) override { core_.sample_begin(w); }
    void sample_end(int w, Rng& rng) override { core_.sample_end(w, rng); }
    int merge_tasks() const override { return core_.merge_tasks() + (emb_ && !oacc_.empty() ? (classes_ + 63) / 64 : 0); }
    void merge(int task, uint64_t seed) override {
        const int m = core_.merge_tasks();
        if (task < m) { core_.merge(task, seed); return; }
        merge_codes(task - m);
    }
    void batch_end(double rate) override {
        core_.batch_end();
        for (int c = 0; c < classes_; ++c) {               // the biases: the mean change per sample
            int64_t sum = 0;
            for (auto& a : bacc_) { sum += a[c]; a[c] = 0; }
            bias_[c] += iround((double)sum / batch_ * rate);
        }
    }
    void train_end() override {
        core_.train_end(); bacc_.clear(); oacc_.clear(); odirty_.clear(); otot_.clear(); ototdirty_.clear();
    }

private:
    // Classes [64 task, 64 task + 64): add the workers' code votes of this batch to the
    // totals; on a table step, move the counters.
    void merge_codes(int task) {
        const int D = bits(), c0 = task * 64, c1 = std::min(classes_, c0 + 64);
        for (size_t w = 0; w < oacc_.size(); ++w)
            for (int c = c0; c < c1; ++c) {
                if (!odirty_[w][c]) continue;
                int64_t* s0 = &otot_[(size_t)c * D];
                int32_t* sw = &oacc_[w][(size_t)c * D];
                for (int b = 0; b < D; ++b) { s0[b] += sw[b]; sw[b] = 0; }
                odirty_[w][c] = 0; ototdirty_[c] = 1;
            }
        if (!step_) return;
        for (int c = c0; c < c1; ++c) {
            if (!ototdirty_[c]) continue;
            for (int b = fixed_; b < D; ++b) {
                int64_t& s = otot_[(size_t)c * D + b];
                if (!s) continue;
                int8_t& k = cnt_[(size_t)c * D + b];
                k = (int8_t)std::max(-8, std::min(7, k + (s > 0 ? 1 : -1)));
                code16_[(size_t)c * dp_ + b] = k >= 0 ? 1 : -1;
                s = 0;
            }
            ototdirty_[c] = 0;
        }
    }

    LinearCore core_;
    int classes_;
    int dp_;                               // a code's length in code16_ (bits rounded up to 16)
    const Embedding* emb_ = nullptr;       // learned codes: where they start
    int fixed_ = 0;
    std::vector<int16_t> code16_;          // classes x dp_: +-1, then 0 padding
    std::vector<int8_t> cnt_;              // learned codes: a counter per code bit (classes x bits)
    std::vector<std::vector<int32_t>> oacc_;   // learned codes, per worker: this batch's votes
    std::vector<std::vector<uint8_t>> odirty_;
    std::vector<int64_t> otot_;            // learned codes: the votes since the last table step
    std::vector<uint8_t> ototdirty_;
    double credit_ = 0;
    bool step_ = false;
    std::vector<int64_t> bias_;            // in 1/256 score units
    double temp_;                          // training temperature
    double read_temp_ = 1.0;               // the temperature for predictions, x temp_ (set by the Trainer)
    int batch_ = 16;
    std::vector<std::vector<int64_t>> bacc_;   // per worker: collected bias changes
};

}  // namespace binnet
