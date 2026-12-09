#pragma once
// A ResNet-style residual block: two convolutions, and a shortcut that skips
// both of them.
//
//     h   = a(x)                                   first convolution
//     out = b(h), with x's bit added to b's pre-activation
//
// so b's output channel j is sign(conv(h)_j - theta_j + (x_j ? +s : -s)).
// a and b need the same number of channels as x; b may pool (the shortcut is
// added before pooling) and b.skip() must be set (s > 0).

#include "binnet/binary_conv.hpp"

namespace binnet {

inline BitVec residual_block_forward(const BinaryConv2d& a, const BinaryConv2d& b, const BitVec& x) {
    BitVec h = a(x);
    return b.forward_with_skip(h, &x);
}

}  // namespace binnet
