#pragma once
// Binary recurrent cells. The state h is N bits (N a multiple of 32); the input
// x is any number of bits. Each step reads [h_{t-1}, x_t]: the state first, so
// that the only unused bits are at the very end of a row (where training
// already masks them).
//
// BinaryRNN (Elman):   h_t = sign(W [h_{t-1}, x_t] - theta)
//
// BinaryGRU (a minimal gated unit, all bits):
//     z_t  = sign(Wz [h_{t-1}, x_t] - theta_z)      gate: 1 = keep the old bit
//     c_t  = sign(Wc [h_{t-1}, x_t] - theta_c)      candidate
//     h_t  = (z_t & h_{t-1}) | (~z_t & c_t)         a multiplexer, 32 bits per operation
//
// A kept bit carries its value (and, in training, its votes) unchanged from
// one step to the next: a shortcut through time, like a residual connection.
//
// BinaryLSTM (no output gate; the cell is a small integer accumulator):
//     f_t = sign(Wf [h_{t-1}, x_t] - theta_f)      forget gate: 1 = keep the cell
//     i_t = sign(Wi [h_{t-1}, x_t] - theta_i)      input gate:  1 = write
//     g_t = sign(Wg [h_{t-1}, x_t] - theta_g)      candidate:   what to write (+1 / -1)
//     c_t = clamp((f_t ? c_{t-1} : 0) + (i_t ? (g_t ? +1 : -1) : 0), -cmax, +cmax)
//     h_t = c_t > 0                                state bit (a cell at 0 reads as -1)
// The cell can build up evidence over several steps and hold it while f = 1.

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#include "binnet/binary_linear.hpp"
#include "binnet/bitvec.hpp"

namespace binnet {

// [h, x] as one vector: h's words, then x's bits starting at the next word.
inline BitVec concat_state(const BitVec& h, const BitVec& x) {
    assert(h.n % 32 == 0);
    BitVec v(h.n + x.n);
    std::copy(h.words.begin(), h.words.end(), v.words.begin());
    std::copy(x.words.begin(), x.words.end(), v.words.begin() + h.words.size());
    return v;
}

// The same into an existing vector (no allocation once v has the room).
inline void concat_into(BitVec& v, const BitVec& h, const BitVec& x) {
    assert(h.n % 32 == 0);
    v.reset(h.n + x.n);
    std::copy(h.words.begin(), h.words.end(), v.words.begin());
    std::copy(x.words.begin(), x.words.end(), v.words.begin() + h.words.size());
}

struct BinaryRNN {
    BinaryLinear cell;   // in: hidden + input bits, out: hidden
    int hidden, input;

    BinaryRNN(int hidden_bits, int input_bits)
        : cell(hidden_bits + input_bits, hidden_bits), hidden(hidden_bits), input(input_bits) {
        assert(hidden_bits % 32 == 0);
    }
    BitVec step(const BitVec& h, const BitVec& x) const { return cell(concat_state(h, x)); }
};

struct BinaryGRU {
    BinaryLinear gate, cand;
    int hidden, input;

    BinaryGRU(int hidden_bits, int input_bits)
        : gate(hidden_bits + input_bits, hidden_bits), cand(hidden_bits + input_bits, hidden_bits),
          hidden(hidden_bits), input(input_bits) {
        assert(hidden_bits % 32 == 0);
    }
    BitVec step(const BitVec& h, const BitVec& x) const {
        BitVec hx = concat_state(h, x);
        BitVec z = gate(hx), c = cand(hx), out(hidden);
        for (size_t w = 0; w < out.words.size(); ++w)
            out.words[w] = (z.words[w] & h.words[w]) | (~z.words[w] & c.words[w]);
        return out;
    }
};

struct BinaryLSTM {
    BinaryLinear forget, ingate, cand;
    int hidden, input, cmax;

    BinaryLSTM(int hidden_bits, int input_bits, int cell_max = 7)
        : forget(hidden_bits + input_bits, hidden_bits), ingate(hidden_bits + input_bits, hidden_bits),
          cand(hidden_bits + input_bits, hidden_bits), hidden(hidden_bits), input(input_bits), cmax(cell_max) {
        assert(hidden_bits % 32 == 0 && cell_max >= 1 && cell_max <= 127);
    }

    // The cell update for one unit.
    static int next_cell(int c_prev, bool f, bool i, bool g, int cmax) {
        int c = f ? c_prev : 0;
        if (i) c += g ? 1 : -1;
        return c > cmax ? cmax : (c < -cmax ? -cmax : c);
    }

    // One step: h (hidden bits) and c (one counter per unit) are the state.
    void step(BitVec& h, std::vector<int8_t>& c, const BitVec& x) const {
        BitVec hx = concat_state(h, x);
        BitVec f = forget(hx), i = ingate(hx), g = cand(hx), nh(hidden);
        for (int j = 0; j < hidden; ++j) {
            c[j] = (int8_t)next_cell(c[j], f.get(j), i.get(j), g.get(j), cmax);
            if (c[j] > 0) nh.set(j, true);
        }
        h = nh;
    }
};

}  // namespace binnet
