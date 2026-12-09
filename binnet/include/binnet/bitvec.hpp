#pragma once
// Packed bit vectors. Bit = 1 means +1, bit = 0 means -1.
//
// Invariant: padding bits past `n` in the last word are always 0. Dot
// products count mismatches with XOR, and 0 ^ 0 = 0, so padding never
// affects the result.

#include <cstdint>
#include <cstddef>
#include <vector>

#include "binnet/bits.hpp"

namespace binnet {

struct BitVec {
    int n = 0;                      // number of valid bits
    std::vector<uint32_t> words;    // ceil(n / 32) words

    BitVec() = default;
    explicit BitVec(int n_) : n(n_), words((n_ + 31) / 32, 0u) {}

    int  num_words() const { return (int)words.size(); }
    // All bits 0 and length n_, keeping the allocated words when they suffice.
    void reset(int n_) {
        n = n_;
        words.assign((size_t)(n_ + 31) / 32, 0u);
    }
    bool get(int i) const  { return (words[i >> 5] >> (i & 31)) & 1u; }
    void set(int i, bool v) {
        uint32_t m = 1u << (i & 31);
        if (v) words[i >> 5] |= m; else words[i >> 5] &= ~m;
    }

    // +-1 dot product of this vector with n packed bits starting at 'a'.
    // 'a' must have at least num_words() words, with zero padding in the last one.
    int binary_dot(const uint32_t* a) const {
        return n - 2 * xor_popcount(a, words.data(), num_words());
    }

    // Same, with another BitVec of the same length.
    int binary_dot(const BitVec& other) const {
        return binary_dot(other.words.data());
    }

    // syntax sugar for convenience
    int operator*(const uint32_t* a) const { return binary_dot(a); }
    int operator*(const BitVec& a) const   { return binary_dot(a); }
};

// Pack an 8-bit image (e.g. 28x28 MNIST) into bits by thresholding.
inline BitVec pack_image(const uint8_t* px, int n, uint8_t thresh = 127) {
    BitVec x(n);
    for (int i = 0; i < n; ++i)
        if (px[i] > thresh) x.set(i, true); // turn on bit at position
    return x;
}

// Thermometer code: `levels` thresholded copies of the image, one after another.
// Copy k has a 1 wherever pixel >= 256*(k+1)/(levels+1), so a brighter pixel
// turns on more copies and the number of 1s for a pixel is its brightness level.
//   levels = 1: one copy at 128, the same as pack_image (pixel > 127)
//   levels = 3: copies at 64, 128, 192 -> 3*n bits
inline BitVec thermometer_image(const uint8_t* px, int n, int levels) {
    BitVec x(levels * n);
    for (int k = 0; k < levels; ++k) {
        int t = 256 * (k + 1) / (levels + 1);
        for (int i = 0; i < n; ++i)
            if (px[i] >= t) x.set(k * n + i, true);
    }
    return x;
}

// Thermometer code laid out per pixel, for convolution layers (binary_conv.hpp).
// `px` holds npix pixels of `channels` bytes each, interleaved (R G B R G B ...
// for a color image, one byte per pixel for MNIST). Every pixel gets its own
// ceil(channels * levels / 32) words, holding bit ch * levels + k for color
// channel ch and level k, with the same cut-points as thermometer_image.
// Unused bits at the end of each pixel are 0.
//   MNIST, levels 3:   3 bits per pixel, 1 word per pixel
//   CIFAR, levels 3:   9 bits per pixel (RRRGGGBBB), 1 word per pixel
inline BitVec thermometer_pixels(const uint8_t* px, int npix, int channels, int levels) {
    const int bits = channels * levels, wpp = (bits + 31) / 32;
    BitVec x(npix * wpp * 32);
    for (int i = 0; i < npix; ++i)
        for (int ch = 0; ch < channels; ++ch)
            for (int k = 0; k < levels; ++k)
                if (px[i * channels + ch] >= 256 * (k + 1) / (levels + 1)) {
                    int b = ch * levels + k;
                    x.words[(size_t)i * wpp + (b >> 5)] |= 1u << (b & 31);
                }
    return x;
}

// Mask of the valid bits in the last word of an n-bit vector.
inline uint32_t tail_mask(int n) {
    int r = n & 31;
    return r ? ((1u << r) - 1u) : 0xFFFFFFFFu;
}

}  // namespace binnet
