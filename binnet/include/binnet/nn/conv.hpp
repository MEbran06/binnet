#pragma once
// Convolution for images.
//
// An image is a Tensor with one position per pixel (row by row) and the pixel's
// channels as its bits. A convolution is a binary linear map applied to every
// pixel's k x k neighbourhood, with the same weights everywhere:
//
//     Conv(owner, h, w, c_in, c_out, k = 3, pool = 1)
//
// Neighbours that fall outside the image count as 0 (neither +1 nor -1). With
// pool = 2, each 2 x 2 block of output pixels becomes one: a channel fires if it
// fires anywhere in the block, which is max-pooling of the pre-activations
// followed by the sign; votes go to the block's pixel with the largest
// pre-activation.
//
// flatten(x) turns all positions into one, for a Linear layer after the convolutions.
// pixels(img, npix, bits) reads an image packed one pixel per word group
// (thermometer_pixels in bitvec.hpp, load_mnist(..., per_pixel = true)).

#include <vector>

#include "binnet/nn/linear_core.hpp"

namespace binnet {

// The k x k neighbourhood of every pixel, as one bit vector per pixel:
// bit ((dy * k) + dx) * n + c is channel c of the pixel at offset (dy - k/2, dx - k/2).
inline Tensor patches(const Tensor& x, int h, int w, int k) {
    assert(x.T() == h * w && k % 2 == 1);
    const int n = x.n, r = k / 2, T = h * w, m = k * k * n;
    Tensor y(T, m);
    y.zero.assign(T, BitVec(m));
    for (int yy = 0; yy < h; ++yy)
        for (int xx = 0; xx < w; ++xx) {
            const int t = yy * w + xx;
            for (int dy = 0; dy < k; ++dy)
                for (int dx = 0; dx < k; ++dx) {
                    const int sy = yy + dy - r, sx = xx + dx - r, at = (dy * k + dx) * n;
                    if (sy < 0 || sy >= h || sx < 0 || sx >= w) {
                        for (int c = 0; c < n; ++c) y.zero[t].set(at + c, true);
                        continue;
                    }
                    const BitVec& src = x[sy * w + sx];
                    for (int c = 0; c < n; ++c) if (src.get(c)) y[t].set(at + c, true);
                }
        }
    Tape* tp = current_tape();
    if (tp && !tp->counting && x.node >= 0) {
        const int xn = x.node;
        y.node = tp->record(T, m, [=](Tape& tape, std::vector<Votes>& g) {
            for (int yy = 0; yy < h; ++yy)
                for (int xx = 0; xx < w; ++xx)
                    for (int dy = 0; dy < k; ++dy)
                        for (int dx = 0; dx < k; ++dx) {
                            const int sy = yy + dy - r, sx = xx + dx - r;
                            if (sy < 0 || sy >= h || sx < 0 || sx >= w) continue;
                            tape.add(xn, sy * w + sx, g[yy * w + xx].data() + (dy * k + dx) * n, n);
                        }
        });
    }
    return y;
}

// 2 x 2 max-pooling of bits whose pre-activations are known: channel c of a block
// fires if it fires at any of the 4 pixels; its votes go to the pixel with the
// largest pre-activation.
inline Tensor maxpool2(const Tensor& x, const std::vector<std::vector<int>>& pre, int h, int w) {
    assert(h % 2 == 0 && w % 2 == 0 && x.T() == h * w);
    const int n = x.n, H = h / 2, Wd = w / 2, T = H * Wd;
    Tensor y(T, n);
    std::vector<int> arg((size_t)T * n);
    for (int Y = 0; Y < H; ++Y)
        for (int X = 0; X < Wd; ++X)
            for (int c = 0; c < n; ++c) {
                int best = -1, bp = 0;
                bool on = false;
                for (int q = 0; q < 4; ++q) {
                    const int t = (2 * Y + q / 2) * w + 2 * X + q % 2;
                    on |= x[t].get(c);
                    if (best < 0 || pre[t][c] > bp) { best = t; bp = pre[t][c]; }
                }
                if (on) y[Y * Wd + X].set(c, true);
                arg[(size_t)(Y * Wd + X) * n + c] = best;
            }
    Tape* tp = current_tape();
    if (tp && !tp->counting && x.node >= 0) {
        const int xn = x.node;
        y.node = tp->record(T, n, [xn, n, T, arg = std::move(arg)](Tape& tape, std::vector<Votes>& g) {
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < n; ++c) {
                    const int v = g[t][c];
                    if (v) { int one = v; tape.add(xn, arg[(size_t)t * n + c], &one, 1, c); }
                }
        });
    }
    return y;
}

// All positions as one: bit t * n + i of the result is bit i of position t.
inline Tensor flatten(const Tensor& x) {
    const int T = x.T(), n = x.n;
    Tensor y(1, T * n);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < n; ++i) if (x[t].get(i)) y[0].set(t * n + i, true);
    Tape* tp = current_tape();
    if (tp && !tp->counting && x.node >= 0) {
        const int xn = x.node;
        y.node = tp->record(1, T * n, [=](Tape& tape, std::vector<Votes>& g) {
            for (int t = 0; t < T; ++t) tape.add(xn, t, g[0].data() + (size_t)t * n, n);
        });
    }
    return y;
}

// An image packed with `bits` channel bits per pixel, ceil(bits / 32) words per pixel.
inline Tensor pixels(const BitVec& img, int npix, int bits) {
    const int wpp = (bits + 31) / 32;
    Tensor x(npix, bits);
    for (int p = 0; p < npix; ++p)
        for (int b = 0; b < bits; ++b)
            if ((img.words[(size_t)p * wpp + (b >> 5)] >> (b & 31)) & 1u) x[p].set(b, true);
    return x;
}

class Conv : public Module {
public:
    Conv(Module* owner, int h, int w, int c_in, int c_out, int k = 3, int pool = 1)
        : Module(owner), core_(k * k * c_in, c_out, Rule::Hidden), h_(h), w_(w), k_(k), pool_(pool) {
        assert(pool == 1 || pool == 2);
    }

    // x: h * w positions of c_in bits. Returns (h / pool) * (w / pool) positions of c_out bits.
    Tensor operator()(const Tensor& x) {
        Tensor p = patches(x, h_, w_, k_);
        if (pool_ == 1) return core_.forward(p);
        std::vector<std::vector<int>> pre;
        Tensor y = core_.forward(p, &pre);
        return maxpool2(y, pre, h_, w_);
    }

    int out_h() const { return h_ / pool_; }
    int out_w() const { return w_ / pool_; }
    int channels() const { return core_.out(); }
    BinaryLinear& weights() { return core_.W; }   // row j: kernel j, input bit ((dy * k) + dx) * c_in + c

    const char* kind() const override { return "conv"; }
    void reset(uint64_t seed) override { core_.reset(seed); }
    void save_params(Writer& w, const std::string& p) const override { core_.save(w, p); }
    bool load_params(Reader& r, const std::string& p) override { return core_.load(r, p); }
    long param_bits() const override { return core_.bits(); }

    void train_begin(const TrainSetup& s) override { core_.train_begin(s); }
    void set_rate(double r) override { core_.set_rate(r); }
    void sample_begin(int w) override { core_.sample_begin(w); }
    void sample_end(int w, Rng& rng) override { core_.sample_end(w, rng); }
    int merge_tasks() const override { return core_.merge_tasks(); }
    void merge(int task, uint64_t seed) override { core_.merge(task, seed); }
    void batch_end(double) override { core_.batch_end(); }
    void train_end() override { core_.train_end(); }

private:
    LinearCore core_;
    int h_, w_, k_, pool_;
};

}  // namespace binnet
