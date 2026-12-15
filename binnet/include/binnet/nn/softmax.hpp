#pragma once
// Softmax: an output layer that gives probabilities over `classes` classes at each
// position, trained for cross-entropy (the right head for language models).
//
// A binary linear map gives `bits` integer outputs y (its pre-activations). Each
// class has a fixed random code of `bits` bits (+-1); its score is
//     s_c = sum_b code_cb * y_b + bias_c
// and P(c) = softmax(s / temp), temp = sqrt(bits * in). Training minimizes the
// cross-entropy: the votes on y are 64 * (target's code bit - the bit's mean under
// P), the softmax gradient in integers, and the biases follow
// (target - P) as in softmax regression.
//
#include <cmath>
#include <vector>

#include "binnet/nn/head.hpp"
#include "binnet/nn/linear_core.hpp"

namespace binnet {

class Softmax : public Head {
public:
    Softmax(Module* owner, int in, int classes, int bits = 64)
        : Head(owner), core_(in, bits, Rule::Softmax), classes_(classes),
          code16_((size_t)classes * bits, 1), bias_(classes, 0),
          temp_(std::sqrt((double)bits * in)) {}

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
        for (int c = 0; c < classes_; ++c) {
            const int16_t* e = &code16_[(size_t)c * D];
            long acc = 0;
            for (int b = 0; b < D; ++b) acc += (long)e[b] * y[b];
            s[c] = (double)acc + bias_[c] / 256.0;
        }
    }

    // Training: put the cross-entropy's votes on the output for the positions with
    // a target (>= 0) and collect the biases' changes. Returns the loss in bits
    // (at the training temperature) summed over those positions.
    double loss(const Output& o, const std::vector<int>& targets) override {
        Tape* tp = current_tape();
        if (!tp || o.node < 0) return 0;
        const int D = bits();
        std::vector<int64_t>& bacc = bacc_[tp->worker];
        std::vector<double> s, p(classes_);
        std::vector<int> q(classes_);
        std::vector<long> s1(D);
        Votes vy(D);
        double total = 0;
        for (int t = 0; t < o.T(); ++t) {
            const int lab = targets[t];
            if (lab < 0) continue;
            scores(o.y[t], s);
            double mx = s[0];
            for (double v : s) mx = std::max(mx, v);
            double z = 0;
            for (int c = 0; c < classes_; ++c) { p[c] = std::exp((s[c] - mx) / temp_); z += p[c]; }
            for (int c = 0; c < classes_; ++c) p[c] /= z;
            total -= std::log2(std::max(p[lab], 1e-300));
            // The mean code under P in fixed point (q_c = P_c in units of 2^-15), so the
            // votes are exact integers on any machine.
            long Q = 0;
            for (int c = 0; c < classes_; ++c) { q[c] = (int)std::lround(p[c] * 32768.0); Q += q[c]; }
            std::fill(s1.begin(), s1.end(), 0L);
            for (int c = 0; c < classes_; ++c) {
                if (!q[c]) continue;
                const int16_t* e = &code16_[(size_t)c * D];
                for (int b = 0; b < D; ++b) if (e[b] > 0) s1[b] += q[c];
            }
            const int16_t* et = &code16_[(size_t)lab * D];
            for (int b = 0; b < D; ++b) {
                const long num = 64 * ((et[b] > 0 ? Q : 0) - s1[b]);
                vy[b] = (int)(num >= 0 ? (2 * num + Q) / (2 * Q) : -((-2 * num + Q) / (2 * Q)));
            }
            tp->add(o.node, t, vy);
            for (int c = 0; c < classes_; ++c) {
                const double d = (c == lab ? 1.0 : 0.0) - p[c];
                if (std::fabs(d) >= 1e-4) bacc[c] += (int64_t)std::llround(256.0 * 0.02 * temp_ * d);
            }
        }
        return total;
    }

    const char* kind() const override { return "softmax"; }
    void reset(uint64_t seed) override {
        core_.reset(seed);
        Rng g(mix64(seed ^ 0xC0DE5ull));
        for (auto& v : code16_) v = (g.next() & 1) ? 1 : -1;
        std::fill(bias_.begin(), bias_.end(), 0);
        read_temp_ = 1.0;
    }
    void save_params(Writer& w, const std::string& p) const override {
        core_.save(w, p);
        w.put(p + "codes", DType::I16, {(uint32_t)classes_, (uint32_t)bits()}, code16_.data(), code16_.size());
        w.put(p + "bias", DType::I64, {(uint32_t)classes_}, bias_.data(), bias_.size());
        w.put(p + "read_temp", DType::F64, {1}, &read_temp_, 1);
    }
    bool load_params(Reader& r, const std::string& p) override {
        return core_.load(r, p) &&
               r.get(p + "codes", DType::I16, {(uint32_t)classes_, (uint32_t)bits()}, code16_.data(), code16_.size()) &&
               r.get(p + "bias", DType::I64, {(uint32_t)classes_}, bias_.data(), bias_.size()) &&
               r.get(p + "read_temp", DType::F64, {1}, &read_temp_, 1);
    }
    long param_bits() const override { return core_.bits() + (long)classes_ * bits() + 64L * classes_; }

    void train_begin(const TrainSetup& s) override {
        core_.train_begin(s);
        batch_ = s.batch;
        bacc_.assign(s.workers, std::vector<int64_t>(classes_, 0));
    }
    void set_rate(double r) override { core_.set_rate(r); }
    void sample_begin(int w) override { core_.sample_begin(w); }
    void sample_end(int w, Rng& rng) override { core_.sample_end(w, rng); }
    int merge_tasks() const override { return core_.merge_tasks(); }
    void merge(int task, uint64_t seed) override { core_.merge(task, seed); }
    void batch_end(double rate) override {
        core_.batch_end();
        for (int c = 0; c < classes_; ++c) {               // the biases: the mean change per sample
            int64_t sum = 0;
            for (auto& a : bacc_) { sum += a[c]; a[c] = 0; }
            bias_[c] += (int64_t)std::llround((double)sum / batch_ * rate);
        }
    }
    void train_end() override { core_.train_end(); bacc_.clear(); }

private:
    LinearCore core_;
    int classes_;
    std::vector<int16_t> code16_;          // classes x bits, +-1
    std::vector<int64_t> bias_;            // in 1/256 score units
    double temp_;                          // training temperature
    double read_temp_ = 1.0;               // the temperature for predictions, x temp_ (set by the Trainer)
    int batch_ = 16;
    std::vector<std::vector<int64_t>> bacc_;   // per worker: collected bias changes
};

}  // namespace binnet
