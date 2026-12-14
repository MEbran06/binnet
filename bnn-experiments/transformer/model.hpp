#pragma once
// The binary transformer for inference: its file format, its forward pass, and the
// BPE tokenizer. train_transformer writes model files with save_model();
// generate (and later an ESP32 port) reads them with load_model() and runs
// forward() / scores(). Inference is integers and bits, apart from the softmax
// used for sampling.
//
// File layout (little-endian; see save_model for the exact order):
//   "BTF1", version, configuration, read-out and training temperatures,
//   tokenizer (base characters, then merges in the order they were learned),
//   token embeddings (input), token output codes (scoring), token biases,
//   learned distance scores, per block the two shortcut weights (version 3;
//   version 2 files have none and load with no shortcuts), per block whether its
//   heads are gated (version 4; older files have no gates), per block whether
//   its mixing layer also reads the previous position's input (version 5: token shift),
//   layers: per block q/k/v per head, the mixing layer, the gate layer (gated
//   blocks only), the block MLP pair
//   (every block but the last), then the last MLP layer and the output layer.
//   Each layer: inputs, outputs, packed weights (rows of whole 32-bit words),
//   16-bit thresholds.

#include "binnet/binary_linear.hpp"
#include "binnet/bits.hpp"
#include "binnet/recurrent.hpp"            // concat_into

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace tfm {

using binnet::BinaryLinear;
using binnet::BitVec;

// ---------------------------------------------------------------- BPE tokens
// Text is cut into chunks (a word with its leading space, or one other character);
// merges never cross chunks. Token ids: the base characters first, then one token
// per merge, in the order the merges were learned (a merge's id is its rank).
struct Bpe {
    std::vector<std::string> str;                       // token -> its characters
    std::map<std::pair<int,int>, std::pair<int,int>> merge;   // pair -> (rank, new token)
    std::map<std::string, std::vector<int>> memo;
    std::vector<int> char_id;                           // byte -> base token (-1: none)
    std::vector<std::pair<int,int>> merges;             // in learning order (for saving)

    static std::vector<std::string> chunks(const std::string& t, size_t a, size_t b) {
        std::vector<std::string> out;
        auto letter = [](unsigned char c) { return std::isalpha(c) || c == '\''; };
        size_t i = a;
        while (i < b) {
            size_t j = i;
            if (t[i] == ' ' && i + 1 < b && letter(t[i + 1])) j = i + 1;
            if (letter(t[j])) { while (j < b && letter(t[j])) ++j; }
            else j = i + 1;
            out.push_back(t.substr(i, j - i));
            i = j;
        }
        return out;
    }

    void set_chars(const std::vector<char>& chars) {
        char_id.assign(256, -1);
        str.clear(); merge.clear(); merges.clear(); memo.clear();
        for (size_t c = 0; c < chars.size(); ++c) { char_id[(unsigned char)chars[c]] = (int)c; str.push_back(std::string(1, chars[c])); }
    }
    void add_merge(int a, int b) {
        const int nt = (int)str.size();
        merge[{a, b}] = {nt, nt};
        merges.push_back({a, b});
        str.push_back(str[a] + str[b]);
    }

    void learn(const std::string& t, size_t train_end, const std::vector<char>& chars, int vocab) {
        set_chars(chars);
        std::map<std::string, long> freq;
        for (auto& c : chunks(t, 0, train_end)) ++freq[c];
        std::vector<std::vector<int>> words; std::vector<long> wf;
        for (auto& kv : freq) {
            std::vector<int> w;
            for (unsigned char c : kv.first) w.push_back(char_id[c]);
            words.push_back(w); wf.push_back(kv.second);
        }
        while ((int)str.size() < vocab) {
            std::map<std::pair<int,int>, long> pc;
            for (size_t w = 0; w < words.size(); ++w)
                for (size_t i = 0; i + 1 < words[w].size(); ++i) pc[{words[w][i], words[w][i + 1]}] += wf[w];
            if (pc.empty()) break;
            std::pair<int,int> bestp{-1, -1}; long bestc = 0;
            for (auto& kv : pc) if (kv.second > bestc) { bestc = kv.second; bestp = kv.first; }
            if (bestc < 2) break;
            const int nt = (int)str.size();
            add_merge(bestp.first, bestp.second);
            for (auto& w : words) {
                std::vector<int> o; o.reserve(w.size());
                for (size_t i = 0; i < w.size(); ++i)
                    if (i + 1 < w.size() && w[i] == bestp.first && w[i + 1] == bestp.second) { o.push_back(nt); ++i; }
                    else o.push_back(w[i]);
                w.swap(o);
            }
        }
    }

    // Apply the merges in the order they were learned. Bytes that are not base
    // characters are skipped (counted in *unknown if given).
    const std::vector<int>& encode_chunk(const std::string& c, long* unknown = nullptr) {
        auto it = memo.find(c);
        if (it != memo.end()) return it->second;
        std::vector<int> w;
        for (unsigned char ch : c) {
            if (char_id[ch] >= 0) w.push_back(char_id[ch]);
            else if (unknown) ++*unknown;
        }
        for (;;) {
            int best = INT_MAX; size_t at = 0;
            for (size_t i = 0; i + 1 < w.size(); ++i) {
                auto m = merge.find({w[i], w[i + 1]});
                if (m != merge.end() && m->second.first < best) { best = m->second.first; at = i; }
            }
            if (best == INT_MAX) break;
            const std::pair<int,int> p{w[at], w[at + 1]};
            std::vector<int> o;
            for (size_t i = 0; i < w.size(); ++i)
                if (i + 1 < w.size() && w[i] == p.first && w[i + 1] == p.second) { o.push_back(best); ++i; }
                else o.push_back(w[i]);
            w.swap(o);
        }
        return memo[c] = w;
    }
    void encode(const std::string& t, size_t a, size_t b, std::vector<int>& out, long* unknown = nullptr) {
        for (auto& c : chunks(t, a, b)) for (int x : encode_chunk(c, unknown)) out.push_back(x);
    }
};

// ---------------------------------------------------------------- the model
struct Model {
    // configuration
    int classes = 0, D = 0;          // tokens; bits per token code (= the output's integers)
    int dm = 0, ad = 0, nh = 0, nblk = 0, omlp = 0;
    bool headout = false;            // the output also reads the last block's head outputs (version 7)
    int S = 0, warm = 0, atau = 0, wlev = 0;
    double read_temp = 1.0, train_temp = 1.0;
    Bpe bpe;
    std::vector<BitVec> emb;                                 // token codes read by the blocks, D bits each
    std::vector<BitVec> ocode;                               // token codes the output scores against, D bits each
    std::vector<int64_t> obias;                              // per token, 1/256 score units
    std::vector<std::vector<std::vector<int>>> rel;          // [block][head][distance], 1/8 units
    struct Block { std::vector<BinaryLinear> Wq, Wk, Wv; BinaryLinear H, F1, F2; bool mlp = false;
                   int sH = 0, sF = 0;                       // shortcut weights (0 = none): H keeps the block's input stream, F2 keeps H's output
                   bool gated = false; BinaryLinear G{1, 1};  // gates: bit h of G(x_t) on = head h's output is used at t; off = its bits count as 0 in H
                   bool tshift = false;                      // token shift: H reads [x_t ; heads ; x_{t-1}]
                   uint32_t tied = 0, bind = 0; };           // per head (bit h): q and k from Wq (self masked); binding head (version 6)
    std::vector<Block> b;
    BinaryLinear mlp{1, 1}, out{1, 1};
    std::vector<int16_t> code16;                             // prepare(): the output codes as +-1, D per token

    int dh() const { return ad / nh; }
    void prepare() {
        code16.assign((size_t)classes * D, 0);
        for (int c = 0; c < classes; ++c)
            for (int b = 0; b < D; ++b) code16[(size_t)c * D + b] = ocode[c].get(b) ? 1 : -1;
    }
    int xin(int l) const { return l == 0 ? D : dm + D; }
};

// ---- file helpers
namespace io {
inline void w32(std::ofstream& f, int32_t v) { f.write((const char*)&v, 4); }
inline void w64(std::ofstream& f, int64_t v) { f.write((const char*)&v, 8); }
inline void wf64(std::ofstream& f, double v) { f.write((const char*)&v, 8); }
inline bool r32(std::ifstream& f, int32_t& v) { return (bool)f.read((char*)&v, 4); }
inline bool r64(std::ifstream& f, int64_t& v) { return (bool)f.read((char*)&v, 8); }
inline bool rf64(std::ifstream& f, double& v) { return (bool)f.read((char*)&v, 8); }
inline void wlayer(std::ofstream& f, const BinaryLinear& L) {
    w32(f, L.in()); w32(f, L.out());
    f.write((const char*)L.weights(), (std::streamsize)((size_t)L.out() * L.words_per_row() * 4));
    f.write((const char*)L.thetas(), (std::streamsize)((size_t)L.out() * 2));
}
inline bool rlayer(std::ifstream& f, BinaryLinear& L) {
    int32_t in = 0, out = 0;
    if (!r32(f, in) || !r32(f, out) || in <= 0 || out <= 0 || in > (1 << 24) || out > (1 << 24)) return false;
    L = BinaryLinear(in, out);
    const int wpr = L.words_per_row();
    std::vector<uint32_t> w((size_t)out * wpr);
    std::vector<int16_t> th(out);
    if (!f.read((char*)w.data(), (std::streamsize)(w.size() * 4))) return false;
    if (!f.read((char*)th.data(), (std::streamsize)(th.size() * 2))) return false;
    for (int i = 0; i < out; ++i) {
        std::copy(&w[(size_t)i * wpr], &w[(size_t)(i + 1) * wpr], L.row(i));
        L.set_theta(i, th[i]);
    }
    return true;
}
}  // namespace io

inline bool save_model(const std::string& path, const Model& m) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write("BTF1", 4);
    io::w32(f, 7);                                       // version (2: separate output codes; 3: shortcuts; 4: gates; 5: token shift; 6: tied / binding heads; 7: head shortcut to the output)
    for (int v : {m.classes, m.D, m.dm, m.ad, m.nh, m.nblk, m.omlp, m.S, m.warm, m.atau, m.wlev}) io::w32(f, v);
    io::wf64(f, m.read_temp); io::wf64(f, m.train_temp);
    // tokenizer: base characters (as bytes), then the merges
    std::vector<char> chars(m.bpe.str.size() - m.bpe.merges.size());
    for (int c = 0; c < 256; ++c) if (m.bpe.char_id[c] >= 0) chars[m.bpe.char_id[c]] = (char)c;
    io::w32(f, (int)chars.size());
    f.write(chars.data(), (std::streamsize)chars.size());
    io::w32(f, (int)m.bpe.merges.size());
    for (auto& p : m.bpe.merges) { io::w32(f, p.first); io::w32(f, p.second); }
    for (int c = 0; c < m.classes; ++c) f.write((const char*)m.emb[c].words.data(), (std::streamsize)(m.emb[c].words.size() * 4));
    for (int c = 0; c < m.classes; ++c) f.write((const char*)m.ocode[c].words.data(), (std::streamsize)(m.ocode[c].words.size() * 4));
    for (int c = 0; c < m.classes; ++c) io::w64(f, m.obias[c]);
    for (int l = 0; l < m.nblk; ++l) for (int h = 0; h < m.nh; ++h) for (int d = 0; d < m.S; ++d) io::w32(f, m.rel[l][h][d]);
    for (int l = 0; l < m.nblk; ++l) { io::w32(f, m.b[l].sH); io::w32(f, m.b[l].sF); }
    for (int l = 0; l < m.nblk; ++l) io::w32(f, m.b[l].gated ? 1 : 0);
    for (int l = 0; l < m.nblk; ++l) io::w32(f, m.b[l].tshift ? 1 : 0);
    for (int l = 0; l < m.nblk; ++l) { io::w32(f, (int32_t)m.b[l].tied); io::w32(f, (int32_t)m.b[l].bind); }
    io::w32(f, m.headout ? 1 : 0);
    for (int l = 0; l < m.nblk; ++l) {
        const Model::Block& B = m.b[l];
        for (int h = 0; h < m.nh; ++h) { io::wlayer(f, B.Wq[h]); io::wlayer(f, B.Wk[h]); io::wlayer(f, B.Wv[h]); }
        io::wlayer(f, B.H);
        if (B.gated) io::wlayer(f, B.G);
        if (B.mlp) { io::wlayer(f, B.F1); io::wlayer(f, B.F2); }
    }
    if (m.omlp) io::wlayer(f, m.mlp);
    io::wlayer(f, m.out);
    return (bool)f;
}

inline bool load_model(const std::string& path, Model& m, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    char magic[4];
    int32_t ver = 0;
    if (!f.read(magic, 4) || std::string(magic, 4) != "BTF1" || !io::r32(f, ver)) { err = "not a binary transformer model file (BTF1)"; return false; }
    if (ver < 2 || ver > 7) { err = "model file from an older train_transformer (version " + std::to_string(ver) + "); retrain it"; return false; }
    int32_t v[11];
    for (int i = 0; i < 11; ++i) if (!io::r32(f, v[i])) { err = "truncated header"; return false; }
    m.classes = v[0]; m.D = v[1]; m.dm = v[2]; m.ad = v[3]; m.nh = v[4]; m.nblk = v[5]; m.omlp = v[6];
    m.S = v[7]; m.warm = v[8]; m.atau = v[9]; m.wlev = v[10];
    if (!io::rf64(f, m.read_temp) || !io::rf64(f, m.train_temp)) { err = "truncated header"; return false; }
    int32_t nchars = 0, nmerges = 0;
    if (!io::r32(f, nchars) || nchars <= 0 || nchars > 256) { err = "bad tokenizer"; return false; }
    std::vector<char> chars(nchars);
    if (!f.read(chars.data(), nchars)) { err = "bad tokenizer"; return false; }
    m.bpe.set_chars(chars);
    if (!io::r32(f, nmerges) || nmerges < 0 || nchars + nmerges != m.classes) { err = "bad tokenizer"; return false; }
    for (int i = 0; i < nmerges; ++i) {
        int32_t a = 0, b = 0;
        if (!io::r32(f, a) || !io::r32(f, b) || a < 0 || b < 0 || a >= nchars + i || b >= nchars + i) { err = "bad tokenizer"; return false; }
        m.bpe.add_merge(a, b);
    }
    m.emb.assign(m.classes, BitVec(m.D));
    for (int c = 0; c < m.classes; ++c)
        if (!f.read((char*)m.emb[c].words.data(), (std::streamsize)(m.emb[c].words.size() * 4))) { err = "truncated embeddings"; return false; }
    m.ocode.assign(m.classes, BitVec(m.D));
    for (int c = 0; c < m.classes; ++c)
        if (!f.read((char*)m.ocode[c].words.data(), (std::streamsize)(m.ocode[c].words.size() * 4))) { err = "truncated output codes"; return false; }
    m.obias.assign(m.classes, 0);
    for (int c = 0; c < m.classes; ++c) if (!io::r64(f, m.obias[c])) { err = "truncated biases"; return false; }
    m.rel.assign(m.nblk, std::vector<std::vector<int>>(m.nh, std::vector<int>(m.S, 0)));
    for (int l = 0; l < m.nblk; ++l) for (int h = 0; h < m.nh; ++h) for (int d = 0; d < m.S; ++d) {
        int32_t x = 0;
        if (!io::r32(f, x)) { err = "truncated distance scores"; return false; }
        m.rel[l][h][d] = x;
    }
    m.b.assign(m.nblk, Model::Block{{}, {}, {}, BinaryLinear(1, 1), BinaryLinear(1, 1), BinaryLinear(1, 1), false, 0, 0});
    if (ver >= 3)
        for (int l = 0; l < m.nblk; ++l) {
            int32_t a = 0, b = 0;
            if (!io::r32(f, a) || !io::r32(f, b) || a < 0 || b < 0) { err = "truncated shortcut weights"; return false; }
            m.b[l].sH = a; m.b[l].sF = b;
        }
    if (ver >= 4)
        for (int l = 0; l < m.nblk; ++l) {
            int32_t g = 0;
            if (!io::r32(f, g)) { err = "truncated gate flags"; return false; }
            m.b[l].gated = g != 0;
        }
    if (ver >= 5)
        for (int l = 0; l < m.nblk; ++l) {
            int32_t ts = 0;
            if (!io::r32(f, ts)) { err = "truncated token-shift flags"; return false; }
            m.b[l].tshift = ts != 0;
        }
    if (ver >= 6)
        for (int l = 0; l < m.nblk; ++l) {
            int32_t a = 0, b = 0;
            if (!io::r32(f, a) || !io::r32(f, b)) { err = "truncated head kinds"; return false; }
            m.b[l].tied = (uint32_t)a; m.b[l].bind = (uint32_t)b;
        }
    if (ver >= 7) { int32_t a = 0; if (!io::r32(f, a)) { err = "truncated head shortcut"; return false; } m.headout = a != 0; }
    for (int l = 0; l < m.nblk; ++l) {
        Model::Block& B = m.b[l];
        B.Wq.assign(m.nh, BinaryLinear(1, 1)); B.Wk = B.Wq; B.Wv = B.Wq;
        for (int h = 0; h < m.nh; ++h)
            if (!io::rlayer(f, B.Wq[h]) || !io::rlayer(f, B.Wk[h]) || !io::rlayer(f, B.Wv[h])) { err = "truncated layers"; return false; }
        if (!io::rlayer(f, B.H)) { err = "truncated layers"; return false; }
        if (B.gated && (!io::rlayer(f, B.G) || B.G.out() != m.nh)) { err = "truncated layers"; return false; }
        B.mlp = m.omlp > 0 && l < m.nblk - 1;
        if (B.mlp && (!io::rlayer(f, B.F1) || !io::rlayer(f, B.F2))) { err = "truncated layers"; return false; }
    }
    if (m.omlp && !io::rlayer(f, m.mlp)) { err = "truncated layers"; return false; }
    if (!io::rlayer(f, m.out)) { err = "truncated layers"; return false; }
    if (m.out.out() != m.D) { err = "only out=codes models can be loaded"; return false; }
    m.prepare();
    return true;
}

// ---------------------------------------------------------------- inference
// Buffers kept between calls (one per thread).
struct Scratch {
    std::vector<BitVec> x, q, k, v, g;                       // g: the block's gate bits per position
    std::vector<std::vector<BitVec>> ah;
    BitVec heads, cat, cat1, xprev, xcur, hb, mm, u, cat2, f2, zero, cat3;   // zero: gated inputs that count as 0; xprev: block input at t-1
    std::vector<int> s, acc;
};

// One head over n positions (causal): scores q_t . k_u + rel[t - u] / 8, a
// shift-based softmax (weight 2^(wlev-1-e) for e = (best - score) / atau < wlev),
// and the weighted majority of the values. In a gated block (w.g set by forward), a
// position whose gate for this head is off outputs all zeros and skips the work.
inline void attend(const Model& m, int l, int h, int n, Scratch& w, std::vector<BitVec>& a) {
    const int d = m.dh();
    const int* rel = m.rel[l][h].data();
    const bool gated = m.b[l].gated;
    const bool tied = (m.b[l].tied >> h) & 1;              // q and k from one layer: a position does not read itself (but at t = 0)
    w.s.resize(n); w.acc.resize(d);
    for (int t = 0; t < n; ++t) {
        if (gated && !w.g[t].get(h)) { a[t].reset(d); continue; }
        int smax = INT_MIN;
        for (int u = 0; u <= t; ++u) {
            w.s[u] = d - 2 * binnet::xor_popcount(w.q[t].words.data(), w.k[u].words.data(), (int)w.q[t].words.size()) + (rel[t - u] >> 3);
            if (tied && u == t && t > 0) w.s[u] = INT_MIN / 2;
            smax = std::max(smax, w.s[u]);
        }
        std::fill(w.acc.begin(), w.acc.end(), 0);
        for (int u = 0; u <= t; ++u) {
            if (tied && u == t && t > 0) continue;
            const int e = (smax - w.s[u]) / m.atau;
            if (e >= m.wlev) continue;
            const int wt = 1 << (m.wlev - 1 - e);
            for (int b = 0; b < d; ++b) w.acc[b] += w.v[u].get(b) ? wt : -wt;
        }
        a[t].reset(d);
        for (int b = 0; b < d; ++b) if (w.acc[b] >= 0) a[t].set(b, true);
    }
}

// A binding head (bit h of the block's bind mask): no q/k/v. Each token's code is
// dh bits of its embedding (slice h). At position u the pair (token u-1, token u) is
// bound by XOR; the head reads at t by XOR-ing each earlier pair with the code of
// token t-1 and taking the weighted majority over u <= t-1, weights halving every
// btau positions back (wlev levels). A pair whose first token equals token t-1
// gives exactly its second token's code; the others give noise.
constexpr int kBindTau = 8;
inline void bind_attend(const Model& m, const std::vector<int>& cs, int h, int n, std::vector<int>& acc, std::vector<BitVec>& a) {
    const int d = m.dh(), off = (h * d) % m.D;
    acc.resize(d);
    auto bit = [&](int u, int b) { return m.emb[cs[u]].get(off + b); };
    for (int t = 0; t < n; ++t) {
        a[t].reset(d);
        if (t < 2) continue;
        std::fill(acc.begin(), acc.end(), 0);
        for (int u = t - 1; u >= 1; --u) {
            const int e = (t - 1 - u) / kBindTau;
            if (e >= m.wlev) break;
            const int wt = 1 << (m.wlev - 1 - e);
            for (int b = 0; b < d; ++b) acc[b] += (bit(u, b) ^ bit(u - 1, b) ^ bit(t - 1, b)) ? wt : -wt;
        }
        for (int b = 0; b < d; ++b) if (acc[b] >= 0) a[t].set(b, true);
    }
}
// The heads' outputs at t side by side (ad bits), from w.ah.
inline void join_heads(const Model& m, const Scratch& w, int t, BitVec& out) {
    const int dh = m.dh();
    out.reset(m.ad);
    for (int h = 0; h < m.nh; ++h) for (int b = 0; b < dh; ++b) if (w.ah[h][t].get(b)) out.set(h * dh + b, true);
}
// One head of block l at every position: q/k/v (k from Wq in a tied head) and attend,
// or the binding head.
inline void head_forward(const Model& m, int l, int h, const std::vector<int>& cs, int n, Scratch& w, std::vector<BitVec>& a) {
    const Model::Block& B = m.b[l];
    if ((B.bind >> h) & 1) { bind_attend(m, cs, h, n, w.acc, a); return; }
    const bool tied = (B.tied >> h) & 1;
    for (int t = 0; t < n; ++t) {                            // a gated-off position needs no query
        if (!B.gated || w.g[t].get(h) || tied) B.Wq[h].forward_into(w.x[t], w.q[t]);
        if (tied) w.k[t] = w.q[t]; else B.Wk[h].forward_into(w.x[t], w.k[t]);
        B.Wv[h].forward_into(w.x[t], w.v[t]);
    }
    attend(m, l, h, n, w, a);
}

// The output's integers y (D of them) at every position of the window cs (any
// length up to S; positions only see earlier ones).
inline void forward(const Model& m, const std::vector<int>& cs, std::vector<std::vector<int>>& y, Scratch& w) {
    const int n = (int)cs.size(), dh = m.dh();
    for (auto* z : {&w.x, &w.q, &w.k, &w.v, &w.g}) z->resize(n);
    w.ah.resize(m.nh);
    for (auto& z : w.ah) z.resize(n);
    for (int t = 0; t < n; ++t) w.x[t] = m.emb[cs[t]];
    for (int l = 0; l < m.nblk; ++l) {
        const Model::Block& B = m.b[l];
        if (B.gated) for (int t = 0; t < n; ++t) B.G.forward_into(w.x[t], w.g[t]);
        for (int h = 0; h < m.nh; ++h) head_forward(m, l, h, cs, n, w, w.ah[h]);
        for (int t = 0; t < n; ++t) {
            if (t > 0) std::swap(w.xprev, w.xcur);           // w.x[t] is overwritten below: keep x_{t-1}
            w.xcur = w.x[t];
            if (m.nh == 1) w.heads = w.ah[0][t];
            else {
                w.heads.reset(m.ad);
                for (int h = 0; h < m.nh; ++h)
                    for (int b = 0; b < dh; ++b) if (w.ah[h][t].get(b)) w.heads.set(h * dh + b, true);
            }
            if (B.tshift) {                                   // [x_t ; heads ; x_{t-1}] (x_0 itself at t = 0)
                binnet::concat_into(w.cat1, w.x[t], w.heads);
                binnet::concat_into(w.cat, w.cat1, t > 0 ? w.xprev : w.xcur);
            } else binnet::concat_into(w.cat, w.x[t], w.heads);
            if (B.gated) {                                    // an off head's bits count as 0 (add nothing)
                w.zero.reset(m.xin(l) * (B.tshift ? 2 : 1) + m.ad);
                for (int h = 0; h < m.nh; ++h)
                    if (!w.g[t].get(h)) for (int b = 0; b < dh; ++b) w.zero.set(m.xin(l) + h * dh + b, true);
                B.H.forward_masked_into(w.cat, w.zero, B.sH ? &w.x[t] : nullptr, B.sH, w.hb);
            } else if (B.sH) B.H.forward_skip_into(w.cat, w.x[t], B.sH, w.hb);    // keeps the block's input stream
            else B.H.forward_into(w.cat, w.hb);
            if (!B.mlp) { binnet::concat_into(w.x[t], w.hb, m.emb[cs[t]]); continue; }
            binnet::concat_into(w.mm, w.hb, m.emb[cs[t]]);
            B.F1.forward_into(w.mm, w.u);
            binnet::concat_into(w.cat2, w.u, w.mm);
            if (B.sF) B.F2.forward_skip_into(w.cat2, w.mm, B.sF, w.f2);   // keeps H's output
            else B.F2.forward_into(w.cat2, w.f2);
            binnet::concat_into(w.x[t], w.f2, m.emb[cs[t]]);
        }
    }
    y.resize(n);
    for (int t = 0; t < n; ++t) {
        y[t].resize(m.D);
        const BitVec* in = &w.x[t];
        if (m.omlp) { m.mlp.forward_into(w.x[t], w.u); binnet::concat_into(w.cat2, w.u, w.x[t]); in = &w.cat2; }
        if (m.headout) { BitVec hd; join_heads(m, w, t, hd); binnet::concat_into(w.cat3, *in, hd); in = &w.cat3; }
        for (int b = 0; b < m.D; ++b) y[t][b] = m.out.preact(b, *in);
    }
}

// Every token's score for output y: s_c = sum_b y_b * (+1 if bit b of c's code is
// set, else -1) + bias_c. (Integers; the bias is in 1/256 units.)
inline void scores(const Model& m, const std::vector<int>& y, std::vector<double>& s) {
    s.resize(m.classes);
    for (int c = 0; c < m.classes; ++c) {
        const int16_t* e = &m.code16[(size_t)c * m.D];
        long acc = 0;
        for (int b = 0; b < m.D; ++b) acc += (long)e[b] * y[b];
        s[c] = (double)acc + m.obias[c] / 256.0;
    }
}

}  // namespace tfm
