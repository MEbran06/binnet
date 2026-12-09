#pragma once
// The tree output shared by the text models (train_rnn, train_transformer):
// stochastic output neurons (BitTable: majority of m random inputs) and the
// Huffman tree of such neurons that gives every symbol an exact probability.

#include "binnet/train/binary_train.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

using binnet::Rng;
using binnet::Votes;

// Stochastic output bits (loss=bitsample). A binary neuron with fan-in n and
// pre-activation pre = (#agree - #disagree) - theta has a fraction
//     p = (pre + n) / (2n)        (clamped to [0, 1])
// of agreeing inputs (the threshold counted as extra disagreeing inputs). Pick
// m inputs at random, with replacement, and fire if most of them agree (a tie:
// a coin flip). The bit is then 1 with probability
//     q(pre) = P(Binomial(m, p) > m/2) + P(= m/2) / 2.
// m is the temperature: m = 1 is the agreement fraction itself (close to a coin
// flip), large m approaches the deterministic sign neuron. On a device this is a
// random index and an XNOR per draw; here we draw the bit from q directly (the
// same distribution).
//
// The 64 bits are independent. Over the 65 codes, keeping only draws that land
// exactly on a code, character c has probability
//     P(c) proportional to  prod_b (code_c[b] ? q_b : 1 - q_b)
// which is a softmax over the codes with per-bit log-odds as the scores. That is
// the distribution bits/char is measured on.
//
// Training: draw every output bit; vote each bit by (true bit - drawn bit):
// +1 if the true code has a 1 and the draw gave 0, -1 for the opposite, 0 when
// the draw got it right. On average that is (true bit - q_b), the per-bit
// log-loss gradient: every bit gets its own signal every step.
struct BitTable {
    int n = 0, m = 0;
    std::vector<double> q;   // q[pre + n] for pre in [-n, n]
    void build(int fan_in, int draws) {
        n = fan_in; m = draws;
        q.assign(2 * n + 1, 0.0);
        for (int pre = -n; pre <= n; ++pre) {
            const double p = (double)(pre + n) / (2.0 * n);
            double s = 0;
            if (p <= 0) s = 0;
            else if (p >= 1) s = 1;
            else {
                const double lp = std::log(p), lq = std::log1p(-p);
                for (int a = 0; a <= m; ++a) {
                    if (2 * a < m) continue;
                    const double lpmf = std::lgamma(m + 1.0) - std::lgamma(a + 1.0) - std::lgamma(m - a + 1.0) + a * lp + (m - a) * lq;
                    s += (2 * a == m ? 0.5 : 1.0) * std::exp(lpmf);
                }
            }
            q[pre + n] = std::min(1.0, std::max(0.0, s));
        }
    }
    double operator()(int pre) const { return q[std::min(n, std::max(-n, pre)) + n]; }
};
static BitTable g_bits;

// ---------------------------------------------------------------- tree output
// out=tree: the next character is chosen by a walk down a binary tree, one
// stochastic decision per internal node (a hierarchical softmax). The tree is a
// Huffman tree on the training text's character counts: C characters are its
// leaves, its C - 1 internal nodes are the C - 1 output neurons. At a node, the
// neuron firing means "go right", with probability q(pre) from the stochastic
// neuron above (majority of m random inputs). So
//     P(char) = product over the nodes on its path of q (right) or 1 - q (left)
// which is exactly normalized (the chain rule), and can say "a or e" (one
// 50/50 node), unlike independent output bits.
// Training: on the true character's path only, draw each node's decision; vote
// the node toward the true branch when the draw went the other way (true branch
// minus drawn branch). On average that is the gradient of -log P(char), because
// log P(char) is the sum of its nodes' log-probabilities.
struct TreeStep { int node; bool right; };
static std::vector<std::vector<TreeStep>> g_paths;   // per character: root to leaf
static std::vector<int> g_child[2];                  // per node: child (>= 0 node, < 0 leaf -1 - char)
static int g_root = 0;

static void build_tree(const std::vector<long>& counts) {
    const int C = (int)counts.size();
    // Items: leaves are -1 - c, internal nodes are their index. Min-heap by count.
    std::vector<std::pair<long, int>> heap;
    for (int c = 0; c < C; ++c) heap.push_back({counts[c] + 1, -1 - c});   // +1: unseen characters still get a leaf
    auto cmp = [](const std::pair<long, int>& a, const std::pair<long, int>& b) { return a > b; };
    std::make_heap(heap.begin(), heap.end(), cmp);
    g_child[0].clear(); g_child[1].clear();
    while (heap.size() > 1) {
        std::pop_heap(heap.begin(), heap.end(), cmp); auto a = heap.back(); heap.pop_back();
        std::pop_heap(heap.begin(), heap.end(), cmp); auto b = heap.back(); heap.pop_back();
        const int node = (int)g_child[0].size();
        g_child[0].push_back(a.second); g_child[1].push_back(b.second);
        heap.push_back({a.first + b.first, node}); std::push_heap(heap.begin(), heap.end(), cmp);
    }
    g_root = heap[0].second;
    g_paths.assign(C, {});
    std::vector<TreeStep> path;
    std::function<void(int)> walk = [&](int item) {
        if (item < 0) { g_paths[-1 - item] = path; return; }
        for (int r = 0; r < 2; ++r) { path.push_back({item, r == 1}); walk(g_child[r][item]); path.pop_back(); }
    };
    walk(g_root);
}

static double tree_logp(const std::vector<int>& pre, int c, const BitTable& tab) {
    double lp = 0;
    for (const TreeStep& s : g_paths[c]) {
        const double q = std::min(1.0 - 1e-12, std::max(1e-12, tab(pre[s.node])));
        lp += s.right ? std::log(q) : std::log1p(-q);
    }
    return lp;
}

static int tree_predict(const std::vector<int>& pre, int classes, std::vector<long>* class_sum) {
    if (!class_sum && classes > 256) {
        // Many classes (tokens): the same argmax by a depth-first walk that skips
        // any subtree whose path so far is already no better than the best leaf
        // (every further decision only lowers the log-probability).
        int arg = 0; double best = -1e300;
        std::function<void(int, double)> dfs = [&](int item, double lp) {
            if (item < 0) {
                const int c = -1 - item;
                if (lp > best || (lp == best && c < arg)) { best = lp; arg = c; }
                return;
            }
            if (lp <= best) return;
            const double q = std::min(1.0 - 1e-12, std::max(1e-12, g_bits(pre[item])));
            const double lr = lp + std::log(q), ll = lp + std::log1p(-q);
            if (lr >= ll) { dfs(g_child[1][item], lr); dfs(g_child[0][item], ll); }
            else          { dfs(g_child[0][item], ll); dfs(g_child[1][item], lr); }
        };
        dfs(g_root, 0.0);
        return arg;
    }
    int arg = 0; double best = -1e300;
    for (int c = 0; c < classes; ++c) {
        const double lp = tree_logp(pre, c, g_bits);
        if (class_sum) (*class_sum)[c] = std::lround(lp * 1000);   // log-probability in 1/1000 nats
        if (lp > best) { best = lp; arg = c; }
    }
    return arg;
}

static bool g_tree_exact = false;   // treeloss=exact: expected votes instead of one draw

static Votes tree_votes(const std::vector<int>& pre, int classes, int label, Rng& rng) {
    Votes v(classes - 1, 0);
    for (const TreeStep& s : g_paths[label]) {
        if (g_tree_exact) {
            const double q = g_bits(pre[s.node]);              // P(this node fires 1)
            const double miss = s.right ? 1.0 - q : q;         // P(drawing the wrong branch)
            const int mag = (int)std::lround(32.0 * miss);
            if (mag) v[s.node] = s.right ? mag : -mag;
        } else {
            const bool drawn = rng.next() / 4294967296.0 < g_bits(pre[s.node]);
            if (drawn != s.right) v[s.node] = s.right ? 1 : -1;
        }
    }
    return v;
}

// Characters per symbol (tok=bpe); empty = every symbol is one character.
static std::vector<int> g_sym_len;

// Bits per character: with tokens, the bits of each predicted token are divided
// by the characters it covers, so results compare with the character models.
static double tree_bpc(const std::vector<std::vector<int>>& pres, const std::vector<int>& labels, const BitTable& tab) {
    double ce = 0, nch = 0;
    for (size_t i = 0; i < pres.size(); ++i) {
        ce -= tree_logp(pres[i], labels[i], tab);
        nch += g_sym_len.empty() ? 1 : g_sym_len[labels[i]];
    }
    return ce / nch / std::log(2.0);
}

// Walk the tree with random draws: one sample of the next character.
static int tree_sample(const std::vector<int>& pre, Rng& rng) {
    int item = g_root;
    while (item >= 0) item = g_child[rng.next() / 4294967296.0 < g_bits(pre[item]) ? 1 : 0][item];
    return -1 - item;
}
