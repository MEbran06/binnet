#pragma once
// Binary (XNOR-popcount) linear layer, bit-packed into 32-bit words.
// Bit = 1 means +1, bit = 0 means -1.
//
// Weight rows keep zero padding past `in`, like BitVec (see bitvec.hpp).
//
// Two modes:
//   owning (normal constructor): the layer stores its weights and thresholds
//     in its own vectors, and can be trained or changed.
//   view (BinaryLinear::view): the layer reads weights and thresholds stored
//     somewhere else, e.g. a model file in flash, without copying them. It is
//     read-only: randomize, set_weight, set_theta and the non-const row()
//     must not be used on it.
//
// Ternary weights (optional, owning mode): enable_ternary() adds a second
// bit-plane, the mask. Mask bit 1 = the weight is active (+1 or -1 from the
// weight bit), 0 = the weight is zero and ignored. Then
//
//     preact_i = active_i - 2 * popcount(mask & (w ^ x)) - theta_i
//
// where active_i is the number of active weights in row i: the +-1 dot product
// over the active weights only. One extra AND per word. Without
// enable_ternary() the layer is exactly the binary layer above.

#include <cassert>
#include <cstdint>
#include <cstddef>
#include <vector>
#include "binnet/bits.hpp"
#include "binnet/bitvec.hpp"
#include "binnet/nn.hpp"

namespace binnet {

class BinaryLinear : public NN<BitVec> {
public:
    using NN<BitVec>::operator();

    BinaryLinear(int in, int out)
        : in_(in), out_(out), wpr_((in + 31) / 32),
          W_((size_t)out * wpr_, 0u), theta_(out, 0) {}

    // A read-only layer over existing data. `weights` holds out * words_per_row
    // words (row-major, zero padding, same layout as an owning layer) and
    // `thetas` holds out thresholds. Both must stay valid while the layer is used.
    static BinaryLinear view(int in, int out, const uint32_t* weights, const int16_t* thetas) {
        BinaryLinear layer(in, out, ViewTag{});
        layer.ext_w_ = weights;
        layer.ext_theta_ = thetas;
        return layer;
    }

    bool is_view() const { return ext_w_ != nullptr; }

    int in()  const { return in_; }
    int out() const { return out_; }
    int words_per_row() const { return wpr_; }

    // Pre-activation of neuron i: (#agree - #disagree) - theta_i.
    // This is the +-1 dot product W_i . x, minus the threshold.
    int preact(int i, const BitVec& x) const {
        if (M_.empty()) return x * row(i) - theta(i);
        const uint32_t* w = row(i);
        const uint32_t* m = mask_row(i);
        int mism = 0;
        for (int k = 0; k < wpr_; ++k) mism += popcount32(m[k] & (w[k] ^ x.words[k]));
        return active_[i] - 2 * mism - theta(i);
    }

    // ---- ternary weights (owning layers only) ----
    // Start with every weight active: the same outputs as the binary layer.
    void enable_ternary() {
        assert(!is_view());
        M_.assign(W_.size(), ~0u);
        active_.assign(out_, in_);
        for (int i = 0; i < out_; ++i) M_[(size_t)i * wpr_ + wpr_ - 1] = tail_mask(in_);
    }
    bool ternary() const { return !M_.empty(); }
    const uint32_t* mask_row(int i) const { return M_.data() + (size_t)i * wpr_; }
    // Replace mask word k of row i (padding bits are kept at 0).
    void set_mask_word(int i, int k, uint32_t m) {
        if (k == wpr_ - 1) m &= tail_mask(in_);
        uint32_t& old = M_[(size_t)i * wpr_ + k];
        active_[i] += popcount32(m) - popcount32(old);
        old = m;
    }
    int active(int i) const { return M_.empty() ? in_ : active_[i]; }
    bool weight_active(int i, int j) const { return M_.empty() || ((mask_row(i)[j >> 5] >> (j & 31)) & 1u); }

    // Hidden layer: binary output, bit i = (preact_i >= 0).
    BitVec forward(const BitVec& x) const override {
        BitVec y(out_);
        for (int i = 0; i < out_; ++i)
            if (preact(i, x) >= 0) y.set(i, true);
        return y;
    }

    // The same into an existing vector (no allocation once y has the room).
    void forward_into(const BitVec& x, BitVec& y) const {
        y.reset(out_);
        for (int i = 0; i < out_; ++i)
            if (preact(i, x) >= 0) y.set(i, true);
    }
    // With a shortcut (a binary residual): output i also gets +s if bit i of `skip`
    // is set and -s if not, so it keeps that bit unless the layer outvotes it.
    // `skip` needs at least out() bits (only the first out() are read).
    void forward_skip_into(const BitVec& x, const BitVec& skip, int s, BitVec& y) const {
        y.reset(out_);
        for (int i = 0; i < out_; ++i)
            if (preact(i, x) + (skip.get(i) ? s : -s) >= 0) y.set(i, true);
    }

    // Pre-activation with some inputs counting as 0 (their bit set in `zero`, which
    // has in() bits): they add nothing, as a float input of 0 would (used for gated
    // inputs that are off). Binary weights only.
    int preact_masked(int i, const BitVec& x, const BitVec& zero) const {
        assert(M_.empty());
        const uint32_t* w = row(i);
        int p = preact(i, x);
        for (int k = 0; k < wpr_; ++k) {
            const uint32_t z = zero.words[k];
            if (z) p -= popcount32(z) - 2 * popcount32(z & (w[k] ^ x.words[k]));
        }
        return p;
    }
    // forward_into / forward_skip_into (skip may be null) with inputs counting as 0.
    void forward_masked_into(const BitVec& x, const BitVec& zero, const BitVec* skip, int s, BitVec& y) const {
        y.reset(out_);
        for (int i = 0; i < out_; ++i)
            if (preact_masked(i, x, zero) + (skip ? (skip->get(i) ? s : -s) : 0) >= 0) y.set(i, true);
    }

    BitVec operator()(const uint8_t* img) const {
        return forward(pack_image(img, in_));
    }

    // Final layer: integer scores, so you can take an argmax.
    void scores(const BitVec& x, int* out) const {
        for (int i = 0; i < out_; ++i) out[i] = preact(i, x);
    }

    // Random +-1 weights (xorshift32), padding bits kept at 0. Owning layers only.
    void randomize(uint32_t seed = 0xFE397AB4u) {
        uint32_t s = seed ? seed : 1u;
        uint32_t tm = tail_mask(in_);
        for (int i = 0; i < out_; ++i) {
            uint32_t* w = row(i);
            for (int k = 0; k < wpr_; ++k) {
                s ^= s << 13; s ^= s >> 17; s ^= s << 5;
                w[k] = s;
            }
            w[wpr_ - 1] &= tm;
        }
    }

    // All weight words / all thresholds, wherever they live. The address is
    // worked out on every call (not stored), so copying an owning layer is safe.
    const uint32_t* weights() const { return ext_w_ ? ext_w_ : W_.data(); }
    const int16_t*  thetas()  const { return ext_theta_ ? ext_theta_ : theta_.data(); }

    const uint32_t* row(int i) const { return weights() + (size_t)i * wpr_; }
    uint32_t*       row(int i)       { assert(!is_view()); return W_.data() + (size_t)i * wpr_; }

    bool get_weight(int i, int j) const { return (row(i)[j >> 5] >> (j & 31)) & 1u; }
    void set_weight(int i, int j, bool v) {
        uint32_t m = 1u << (j & 31);
        if (v) row(i)[j >> 5] |= m; else row(i)[j >> 5] &= ~m;
    }

    int  theta(int i) const      { return thetas()[i]; }
    void set_theta(int i, int t) { assert(!is_view()); theta_[i] = (int16_t)t; }

private:
    struct ViewTag {};
    BinaryLinear(int in, int out, ViewTag) : in_(in), out_(out), wpr_((in + 31) / 32) {}

    int in_, out_, wpr_;
    std::vector<uint32_t> W_;          // owning mode: out_ rows x wpr_ words, row-major
    std::vector<int16_t>  theta_;      // owning mode: out_ thresholds
    const uint32_t* ext_w_     = nullptr;   // view mode: external weights
    const int16_t*  ext_theta_ = nullptr;   // view mode: external thresholds
    std::vector<uint32_t> M_;          // ternary: mask, same layout as W_ (empty = binary)
    std::vector<int>      active_;     // ternary: active weights per row
};

}  // namespace binnet
