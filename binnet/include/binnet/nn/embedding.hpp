#pragma once
// Embedding: a learned code of `bits` bits for each of `classes` tokens.
//
// A sequence of token ids becomes a Tensor with one position per token. Every
// place a token's code is read votes on its bits; the votes are added up, and
// about once per batch (exactly: once every 1/rate batches, so the steps shrink
// with the schedule) each bit's small counter (-8 .. 7) steps toward the sign of
// its summed votes; the bit is the counter's sign. The first `fixed` bits never
// change: they keep every token's random starting code as an identity.

#include <algorithm>
#include <vector>

#include "binnet/nn/module.hpp"
#include "binnet/nn/tensor.hpp"

namespace binnet {

class Embedding : public Module {
public:
    Embedding(Module* owner, int classes, int bits, int fixed = 64)
        : Module(owner), classes_(classes), bits_(bits), fixed_(std::min(fixed, bits)),
          codes_(classes, BitVec(bits)), cnt_((size_t)classes * bits, 0) {}

    Tensor operator()(const std::vector<int>& tokens) {
        const int T = (int)tokens.size();
        Tensor y(T, bits_);
        for (int t = 0; t < T; ++t) y[t] = codes_[tokens[t]];
        Tape* tp = current_tape();
        if (tp && !tp->counting && !acc_.empty()) {
            const int w = tp->worker;
            y.node = tp->record(T, bits_, [this, w, tokens](Tape&, std::vector<Votes>& g) {
                Acc& a = acc_[w];
                for (size_t t = 0; t < tokens.size(); ++t) {
                    const int c = tokens[t];
                    int64_t* row = &a.sum[(size_t)c * bits_];
                    for (int b = fixed_; b < bits_; ++b) row[b] += g[t][b];
                    a.dirty[c] = 1;
                }
            });
        }
        return y;
    }

    const BitVec& code(int c) const { return codes_[c]; }
    int classes() const { return classes_; }
    int bits() const { return bits_; }
    int fixed() const { return fixed_; }

    const char* kind() const override { return "embedding"; }
    void reset(uint64_t seed) override {
        Rng g(mix64(seed));
        for (int c = 0; c < classes_; ++c) {
            codes_[c].reset(bits_);
            for (int b = 0; b < bits_; ++b) {
                const bool on = g.next() & 1;
                codes_[c].set(b, on);
                cnt_[(size_t)c * bits_ + b] = on ? 0 : -1;
            }
        }
    }
    void save_params(Writer& w, const std::string& p) const override {
        std::vector<uint32_t> words;
        for (const BitVec& c : codes_) words.insert(words.end(), c.words.begin(), c.words.end());
        w.put(p + "codes", DType::U32, {(uint32_t)classes_, (uint32_t)bits_}, words.data(), words.size());
    }
    bool load_params(Reader& r, const std::string& p) override {
        const size_t wpc = (size_t)(bits_ + 31) / 32;
        std::vector<uint32_t> words(wpc * classes_);
        if (!r.get(p + "codes", DType::U32, {(uint32_t)classes_, (uint32_t)bits_}, words.data(), words.size())) return false;
        for (int c = 0; c < classes_; ++c) {
            std::copy(&words[c * wpc], &words[(c + 1) * wpc], codes_[c].words.begin());
            for (int b = 0; b < bits_; ++b) cnt_[(size_t)c * bits_ + b] = codes_[c].get(b) ? 0 : -1;
        }
        return true;
    }
    long param_bits() const override { return (long)classes_ * bits_; }

    void train_begin(const TrainSetup& s) override {
        acc_.assign(s.workers, Acc{std::vector<int64_t>((size_t)classes_ * bits_, 0), std::vector<uint8_t>(classes_, 0)});
        credit_ = 0;
    }
    int merge_tasks() const override { return acc_.empty() ? 0 : (classes_ + 63) / 64; }
    // Add every worker's votes into worker 0's, and on a table step apply them (tokens [c0, c1)).
    void merge(int task, uint64_t) override {
        const int c0 = task * 64, c1 = std::min(classes_, c0 + 64);
        Acc& a0 = acc_[0];
        for (size_t w = 1; w < acc_.size(); ++w)
            for (int c = c0; c < c1; ++c) {
                if (!acc_[w].dirty[c]) continue;
                int64_t* s0 = &a0.sum[(size_t)c * bits_];
                int64_t* sw = &acc_[w].sum[(size_t)c * bits_];
                for (int b = 0; b < bits_; ++b) { s0[b] += sw[b]; sw[b] = 0; }
                acc_[w].dirty[c] = 0; a0.dirty[c] = 1;
            }
        if (!step_) return;
        for (int c = c0; c < c1; ++c) {
            if (!a0.dirty[c]) continue;
            for (int b = fixed_; b < bits_; ++b) {
                int64_t& s = a0.sum[(size_t)c * bits_ + b];
                if (!s) continue;
                int8_t& k = cnt_[(size_t)c * bits_ + b];
                k = (int8_t)std::max(-8, std::min(7, k + (s > 0 ? 1 : -1)));
                codes_[c].set(b, k >= 0);
                s = 0;
            }
            a0.dirty[c] = 0;
        }
    }
    void set_rate(double rate) override {   // decide before the batch's merge whether it is a table step
        credit_ += rate;
        step_ = credit_ >= 1.0 - 1e-9;
        if (step_) credit_ -= 1.0;
    }
    void train_end() override { acc_.clear(); }

private:
    struct Acc { std::vector<int64_t> sum; std::vector<uint8_t> dirty; };
    int classes_, bits_, fixed_;
    std::vector<BitVec> codes_;
    std::vector<int8_t> cnt_;
    std::vector<Acc> acc_;
    double credit_ = 0;
    bool step_ = false;
};

}  // namespace binnet
