#pragma once
// Binary (XNOR-popcount) 2D convolution, with optional OR (max) pooling.
// Bit = 1 means +1, bit = 0 means -1, as everywhere in binnet.
//
// Image layout ("channels last"): an image of h x w pixels with c channels is
// one BitVec. Every pixel owns wpp = ceil(c / 32) words, holding its c channel
// bits; pixels are stored row by row. Unused channel bits are always 0.
//   pixel (y, x), channel ch  ->  word (y * w + x) * wpp + ch / 32, bit ch % 32
// With 32 channels a pixel is exactly one word. A flattened image is just this
// BitVec, so a BinaryLinear can read a convolution's output directly.
//
// The layer: c_out kernels of k x k pixels x c_in channels, one threshold per
// kernel. Output pixel (y, x), channel j:
//
//     pre = sum over the k*k offsets that fall inside the image of
//           (+-1 dot product of kernel j's offset with the input pixel there)
//           - theta_j
//     out = pre >= 0
//
// "Same" size: the output has the same h x w as the input. Offsets that fall
// outside the image are skipped (they add 0), instead of being treated as -1.
//
// Pooling (pool = 2): the output is (h/2) x (w/2), and each output bit is the
// OR of the 2x2 bits it covers. OR of (pre >= 0) is (max pre >= 0), so this is
// exactly max-pooling of the pre-activations, followed by the sign.
//
// Residual (set_skip(s), only when c_in == c_out): the input bit of the same
// pixel and channel is added to the pre-activation before the sign:
//
//     pre = (sum above) - theta_j + (input bit j at (y, x) ? +s : -s)
//
// so a channel keeps its input value unless the convolution disagrees strongly
// enough. s is one integer for the whole layer; s = 0 means no residual.
// The shortcut can also come from an earlier image of the same shape instead of
// this layer's input (forward_with_skip): a ResNet block, where the shortcut
// skips two convolutions (residual_block.hpp).
//
// Cost: one XOR + popcount per kernel, per offset, per input word, per pixel.

#include <cassert>
#include <cstdint>
#include <cstddef>
#include <vector>
#include "binnet/bitvec.hpp"
#include "binnet/nn.hpp"

namespace binnet {

class BinaryConv2d : public NN<BitVec> {
public:
    using NN<BitVec>::operator();
    static constexpr int MAX_K = 7;

    BinaryConv2d(int h, int w, int c_in, int c_out, int k = 3, int pool = 1)
        : h_(h), w_(w), c_in_(c_in), c_out_(c_out), k_(k), pool_(pool),
          wpi_((c_in + 31) / 32), wpo_((c_out + 31) / 32), wpk_(k * k * ((c_in + 31) / 32)),
          W_((size_t)c_out * k * k * ((c_in + 31) / 32), 0u), theta_(c_out, 0) {
        assert(k >= 1 && k <= MAX_K && k % 2 == 1);
        assert(pool >= 1 && h % pool == 0 && w % pool == 0);
    }

    int in_h() const  { return h_; }
    int in_w() const  { return w_; }
    int in_c() const  { return c_in_; }
    int out_h() const { return h_ / pool_; }
    int out_w() const { return w_ / pool_; }
    int out_c() const { return c_out_; }
    int kernel_size() const { return k_; }
    int pool() const  { return pool_; }
    int in_words_per_pixel() const  { return wpi_; }
    int out_words_per_pixel() const { return wpo_; }
    int words_per_kernel() const    { return wpk_; }
    int in_bits() const  { return h_ * w_ * wpi_ * 32; }
    int out_bits() const { return out_h() * out_w() * wpo_ * 32; }
    int fan_in() const   { return k_ * k_ * c_in_; }

    // Kernel j: k*k offsets (row by row), each wpi words of channel bits.
    const uint32_t* kernel(int j) const { return W_.data() + (size_t)j * wpk_; }
    uint32_t*       kernel(int j)       { return W_.data() + (size_t)j * wpk_; }
    const uint32_t* weights() const { return W_.data(); }
    uint32_t*       weights()       { return W_.data(); }
    size_t num_weight_words() const { return W_.size(); }

    // Weight of kernel j at offset (dy, dx), input channel ch.
    bool get_weight(int j, int dy, int dx, int ch) const {
        return (kernel(j)[(dy * k_ + dx) * wpi_ + (ch >> 5)] >> (ch & 31)) & 1u;
    }
    void set_weight(int j, int dy, int dx, int ch, bool v) {
        uint32_t& word = kernel(j)[(dy * k_ + dx) * wpi_ + (ch >> 5)];
        uint32_t m = 1u << (ch & 31);
        if (v) word |= m; else word &= ~m;
    }

    // Residual weight (0 = none). Needs in_c() == out_c().
    int  skip() const { return skip_; }
    void set_skip(int s) { assert(s == 0 || c_in_ == c_out_); skip_ = s; }

    int  theta(int j) const      { return theta_[j]; }
    void set_theta(int j, int t) { theta_[j] = (int16_t)t; }
    const int16_t* thetas() const { return theta_.data(); }

    // Mask of the real channel bits in input word `wi` of a pixel.
    uint32_t channel_mask(int wi) const { return wi == wpi_ - 1 ? tail_mask(c_in_) : ~0u; }

    // Random +-1 weights (xorshift32); unused channel bits stay 0.
    void randomize(uint32_t seed = 0x2545F491u) {
        uint32_t s = seed ? seed : 1u;
        for (size_t i = 0; i < W_.size(); ++i) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            W_[i] = s & channel_mask((int)(i % wpi_));
        }
    }

    // Pre-activations of every kernel at input position (y, x), before pooling.
    // out must have room for out_c() ints.
    // `skip_src`: where the residual bits come from (default: `in` itself).
    void preacts_at(const BitVec& in, int y, int x, int* out, const BitVec* skip_src = nullptr) const {
        const int r = k_ / 2;
        const uint32_t* src[MAX_K * MAX_K];
        int off[MAX_K * MAX_K];
        int cnt = 0;
        for (int dy = 0; dy < k_; ++dy) {
            int iy = y + dy - r;
            if (iy < 0 || iy >= h_) continue;
            for (int dx = 0; dx < k_; ++dx) {
                int ix = x + dx - r;
                if (ix < 0 || ix >= w_) continue;
                src[cnt] = &in.words[((size_t)iy * w_ + ix) * wpi_];
                off[cnt] = (dy * k_ + dx) * wpi_;
                ++cnt;
            }
        }
        const int n = cnt * c_in_;
        for (int j = 0; j < c_out_; ++j) {
            const uint32_t* K = kernel(j);
            int mism = 0;
            for (int t = 0; t < cnt; ++t)
                for (int wi = 0; wi < wpi_; ++wi)
                    mism += popcount32(K[off[t] + wi] ^ src[t][wi]);
            out[j] = n - 2 * mism - theta_[j];
        }
        if (skip_) {
            const uint32_t* self = &(skip_src ? *skip_src : in).words[((size_t)y * w_ + x) * wpi_];
            for (int j = 0; j < c_out_; ++j)
                out[j] += ((self[j >> 5] >> (j & 31)) & 1u) ? skip_ : -skip_;
        }
    }

    BitVec forward(const BitVec& in) const override { return forward_with_skip(in, nullptr); }

    // Forward with the residual bits taken from `skip_src` (same shape as `in`).
    BitVec forward_with_skip(const BitVec& in, const BitVec* skip_src) const {
        BitVec y(out_bits());
        std::vector<int> pre(c_out_);
        for (int oy = 0; oy < out_h(); ++oy)
            for (int ox = 0; ox < out_w(); ++ox) {
                uint32_t* dst = &y.words[((size_t)oy * out_w() + ox) * wpo_];
                for (int py = 0; py < pool_; ++py)
                    for (int px = 0; px < pool_; ++px) {
                        preacts_at(in, oy * pool_ + py, ox * pool_ + px, pre.data(), skip_src);
                        for (int j = 0; j < c_out_; ++j)
                            if (pre[j] >= 0) dst[j >> 5] |= 1u << (j & 31);
                    }
            }
        return y;
    }

private:
    int h_, w_, c_in_, c_out_, k_, pool_, wpi_, wpo_, wpk_;
    int skip_ = 0;                   // residual weight, 0 = no residual
    std::vector<uint32_t> W_;        // c_out kernels x wpk words
    std::vector<int16_t>  theta_;    // one threshold per kernel
};

}  // namespace binnet
