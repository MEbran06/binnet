#pragma once
// Tensors and the tape: binnet's autograd.
//
// A Tensor is a sequence of bit vectors: T positions of n bits each (an image is
// one position; a text window is one position per token). Bit = 1 means +1.
//
// While a model trains, every operation that makes a Tensor records a node on
// the current thread's Tape, with a function that passes votes back to the
// node's inputs. Votes are binnet's gradients: integers, one per output bit,
// whose sign says which way the bit should move and whose size says how much.
// The loss puts votes on the model's output; Tape::backward then visits the
// nodes in reverse and each one turns the votes on its output into votes on its
// inputs (and trains its weights on the way). A model's forward() therefore says
// everything: nobody writes a backward pass by hand.
//
// Outside training there is no tape, nothing is recorded and forward() is plain
// inference.

#include <cassert>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "binnet/bitvec.hpp"
#include "binnet/train/binary_train.hpp"   // Votes, Rng

namespace binnet {

struct Tensor {
    std::vector<BitVec> v;   // v[t]: the n bits at position t
    int n = 0;               // bits per position
    int node = -1;           // its node on the tape while training (-1: nothing to train through)
    std::vector<BitVec> zero;   // optional: bits that count as 0, not +-1 (e.g. outside an image)

    Tensor() = default;
    Tensor(int positions, int bits) : v(positions, BitVec(bits)), n(bits) {}
    explicit Tensor(const BitVec& x) : v(1, x), n(x.n) {}
    explicit Tensor(std::vector<BitVec> xs) : v(std::move(xs)), n(v.empty() ? 0 : v[0].n) {}

    int T() const { return (int)v.size(); }
    const BitVec& operator[](int t) const { return v[t]; }
    BitVec& operator[](int t) { return v[t]; }
};

// One training or test sample: the model's input, and the class wanted at each
// position of its output (-1: no target there). units (optional) is how many
// units the targets cover, e.g. characters of text, for bits per character.
template <class In>
struct Example {
    In input;
    std::vector<int> target;
    double units = 0;
};

class Tape {
public:
    using Backward = std::function<void(Tape&, std::vector<Votes>&)>;

    int worker = 0;          // which training worker (thread) this tape belongs to
    Rng rng{1};              // this sample's random stream (seeded by the trainer)
    bool counting = false;   // a dry run: layers only count how often they are used

    // Record an operation whose output has T positions of n bits. `bw` gets the
    // votes on that output and passes votes on to the operation's inputs.
    int record(int T, int n, Backward bw) {
        nodes_.push_back(Node{T, n, {}, std::move(bw)});
        return (int)nodes_.size() - 1;
    }

    // The votes on a node's output (zero until something adds to them).
    std::vector<Votes>& grad(int node) {
        Node& nd = nodes_[node];
        if (nd.grad.empty()) nd.grad.assign(nd.T, Votes(nd.n, 0));
        return nd.grad;
    }
    // Add votes v[0 .. len) to bits [at, at + len) of a node's position t.
    void add(int node, int t, const int* v, int len, int at = 0) {
        if (node < 0) return;
        Votes& g = grad(node)[t];
        assert(at + len <= (int)g.size());
        for (int i = 0; i < len; ++i) g[at + i] += v[i];
    }
    void add(int node, int t, const Votes& v) { add(node, t, v.data(), (int)v.size()); }

    // Visit the nodes from last to first; each node with votes passes them on.
    void backward() {
        for (int i = (int)nodes_.size() - 1; i >= 0; --i) {
            Node& nd = nodes_[i];
            if (nd.grad.empty() || !nd.bw) continue;
            bool any = false;
            for (const Votes& g : nd.grad) { for (int x : g) if (x) { any = true; break; } if (any) break; }
            if (any) nd.bw(*this, nd.grad);
        }
    }
    void clear() { nodes_.clear(); aux_losses.clear(); }
    int size() const { return (int)nodes_.size(); }

    // Extra losses of this sample (see aux_loss in head.hpp): each puts votes on its
    // own output from the sample's targets; the Trainer runs them after the main loss.
    std::vector<std::function<void(const std::vector<int>&)>> aux_losses;

private:
    struct Node {
        int T, n;
        std::vector<Votes> grad;
        Backward bw;
    };
    std::vector<Node> nodes_;
};

// The tape that operations on this thread record on (nullptr: not training).
inline Tape*& current_tape() {
    thread_local Tape* tape = nullptr;
    return tape;
}

// Makes `tape` this thread's tape for as long as it lives.
class TapeScope {
public:
    explicit TapeScope(Tape* tape) : prev_(current_tape()) { current_tape() = tape; }
    ~TapeScope() { current_tape() = prev_; }
    TapeScope(const TapeScope&) = delete;
    TapeScope& operator=(const TapeScope&) = delete;
private:
    Tape* prev_;
};

}  // namespace binnet
