#pragma once
// Classification with a repetition code.
//
// Each class owns a block of BITS_PER_CLASS consecutive output bits:
//   class 0 -> bits 0-3, class 1 -> bits 4-7, ... (10 classes -> 40 outputs)
//
// Training: the target for label c is all ones in block c and zeros
// everywhere else, and the network is trained with the normal Hamming loss
// on all bits (hamming_votes + train_step). No error correction here, so
// every wrong bit still gets a vote to fix it.
//
// Prediction: the class whose block has the most 1s, which is the same as
// the nearest valid code by Hamming distance. Ties in the count are broken
// by reading each block as a hex digit and taking the larger one. If two
// blocks are bit-for-bit identical, the model is "confused".

#include "binnet/bitvec.hpp"

#include <vector>

namespace binnet {

constexpr int BITS_PER_CLASS = 4;
static_assert(32 % BITS_PER_CLASS == 0, "blocks must not straddle 32-bit words");

// Target code for a label.
inline BitVec class_code(int label, int num_classes) {
    BitVec code(num_classes * BITS_PER_CLASS);
    for (int b = 0; b < BITS_PER_CLASS; ++b) code.set(label * BITS_PER_CLASS + b, true);
    return code;
}

// Block c as a number (one hex digit). The block's first bit is the lowest bit
// of the digit, so its last bit counts most in a tie.
inline uint32_t class_block(const BitVec& out, int c) {
    int first = c * BITS_PER_CLASS;
    return (out.words[first >> 5] >> (first & 31)) & ((1u << BITS_PER_CLASS) - 1u);
}

// Balanced loss for class codes. The plain Hamming loss pushes 36 of the 40
// bits toward 0 on every image, so "all off" becomes a safe answer. Here the
// correct block is always pushed on, but other bits are only pushed off when
// they are wrongly on, so a bit that is correctly off is left alone.
// Returns the same type as Votes in binary_train.hpp, without depending on the
// training code, so this header can also be used for inference on the ESP32.
inline std::vector<int> class_votes(const BitVec& output, int label) {
    std::vector<int> v(output.n, 0);
    for (int i = 0; i < output.n; ++i) {
        if (i / BITS_PER_CLASS == label) v[i] = +1;   // correct block: on
        else if (output.get(i))          v[i] = -1;   // wrong block, bit fired: off
    }
    return v;
}

// Predicted class, using the output layer's pre-activations (BinaryLinear::scores)
// when the bits alone can't decide: all blocks empty, or identical winning blocks.
// Then the block with the largest summed pre-activation wins.
inline int decode_class_scored(const BitVec& out, const int* scores, int num_classes);

// Predicted class. Sets *confused when the winning block is identical to
// another block (same bits), so no rule can tell them apart.
inline int decode_class(const BitVec& out, int num_classes, bool* confused = nullptr) {
    int best = 0, best_count = -1;
    uint32_t best_value = 0;
    bool tie = false;
    for (int c = 0; c < num_classes; ++c) {
        uint32_t value = class_block(out, c);
        int count = popcount32(value);
        if (count > best_count || (count == best_count && value > best_value)) {
            best = c; best_count = count; best_value = value; tie = false;   // new leader
        } else if (count == best_count && value == best_value) {
            tie = true;                                                     // identical to the leader
        }
    }
    if (confused) *confused = tie;
    return best;
}

inline int decode_class_scored(const BitVec& out, const int* scores, int num_classes) {
    bool confused;
    int pred = decode_class(out, num_classes, &confused);
    if (!confused) return pred;
    // Among the blocks tied with the winner, take the largest summed pre-activation.
    int count = popcount32(class_block(out, pred));
    uint32_t value = class_block(out, pred);
    long best_sum = 0; int best = -1;
    for (int c = 0; c < num_classes; ++c) {
        uint32_t v = class_block(out, c);
        if (popcount32(v) != count || v != value) continue;
        long sum = 0;
        for (int b = 0; b < BITS_PER_CLASS; ++b) sum += scores[c * BITS_PER_CLASS + b];
        if (best < 0 || sum > best_sum) { best = c; best_sum = sum; }
    }
    return best;
}

}  // namespace binnet
