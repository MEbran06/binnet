#pragma once
// Attention: causal self-attention from binary parts.
//
//     Attention(owner, in, heads, head_bits, max_len)
//
// Per head and position t (which sees positions u <= t):
//   q_t, k_t, v_t   = sign(W x_t): head_bits each, from three binary linear maps
//   s(t, u)         = q_t . k_u (+-1 dot product) + rel[t - u] / 8, a learned score per distance
//   w_u             = 2^(7 - e), e = (s_max - s(t, u)) / tau; positions with e >= 8 get 0
//                     (a softmax in powers of two; tau = 8 sqrt(head_bits / 256))
//   a_t             = the bitwise weighted majority of the v_u
// The output is the heads' a_t side by side: heads * head_bits bits per position.
//
// Training: votes on a bit of a_t count by how close its majority was (sech^2 of the
// weighted sum), go to the attended values in proportion to their weights, and give
// each attended position u a score vote w_u (alignment_u - mean alignment), the
// softmax gradient: the distance scores add these up (one step per table step by
// the sign), and q and k get them / 128.

#include <climits>
#include <cmath>
#include <memory>
#include <vector>

#include "binnet/nn/linear_core.hpp"

namespace binnet {

class Attention : public Module {
public:
    Attention(Module* owner, int in, int heads, int head_bits, int max_len)
        : Module(owner), in_(in), nh_(heads), dh_(head_bits), S_(max_len),
          tau_(std::max(1, (int)std::lround(8.0 * std::sqrt((double)head_bits / 256)))),
          rel_(heads, std::vector<int>(max_len, 0)) {
        for (int h = 0; h < heads; ++h)
            for (int j = 0; j < 3; ++j) cores_.push_back(std::make_unique<LinearCore>(in, head_bits, Rule::Hidden));
    }

    Tensor operator()(const Tensor& x) {
        assert(x.n == in_ && x.T() <= S_);
        const int T = x.T();
        Tape* tp = current_tape();
        const bool train = tp && !tp->counting && cores_[0]->training();
        Tensor y(T, nh_ * dh_);
        auto st = std::make_shared<Saved>();
        st->T = T;
        st->heads.resize(nh_);
        std::vector<int> s(T), acc(dh_);
        for (int h = 0; h < nh_; ++h) {
            Head& H = st->heads[h];
            Tensor q = projection(h, 0).forward(x), k = projection(h, 1).forward(x), v = projection(h, 2).forward(x);
            const int* rel = rel_[h].data();
            if (train) { H.rows.resize(T); H.acc.resize(T); }
            for (int t = 0; t < T; ++t) {
                int smax = INT_MIN;
                for (int u = 0; u <= t; ++u) {
                    s[u] = dh_ - 2 * xor_popcount(q[t].words.data(), k[u].words.data(), q[t].num_words()) + (rel[t - u] >> 3);
                    smax = std::max(smax, s[u]);
                }
                std::fill(acc.begin(), acc.end(), 0);
                for (int u = 0; u <= t; ++u) {
                    const int e = (smax - s[u]) / tau_;
                    if (e >= WLEV) continue;
                    const int w = 1 << (WLEV - 1 - e);
                    if (train) H.rows[t].push_back({u, w});
                    for (int b = 0; b < dh_; ++b) acc[b] += v[u].get(b) ? w : -w;
                }
                for (int b = 0; b < dh_; ++b) if (acc[b] >= 0) y[t].set(h * dh_ + b, true);
                if (train) H.acc[t] = acc;
            }
            if (train) { H.q = std::move(q); H.k = std::move(k); H.v = std::move(v); }
        }
        if (!train) return y;
        const int w = tp->worker;
        y.node = tp->record(T, nh_ * dh_, [this, w, st](Tape& tape, std::vector<Votes>& g) { backward(tape, w, *st, g); });
        return y;
    }

    int heads() const { return nh_; }
    int head_bits() const { return dh_; }
    int tau() const { return tau_; }
    int& rel(int h, int d) { return rel_[h][d]; }          // distance score, 1/8 units
    LinearCore& projection(int h, int j) { return *cores_[h * 3 + j]; }   // j: 0 q, 1 k, 2 v

    const char* kind() const override { return "attention"; }
    void reset(uint64_t seed) override {
        for (size_t i = 0; i < cores_.size(); ++i) cores_[i]->reset(mix64(seed + 977 * (i + 1)));
        for (auto& r : rel_) std::fill(r.begin(), r.end(), 0);
    }
    void save_params(Writer& w, const std::string& p) const override {
        for (int h = 0; h < nh_; ++h)
            for (int j = 0; j < 3; ++j) cores_[h * 3 + j]->save(w, p + "head" + std::to_string(h) + "." + "qkv"[j] + ".");
        std::vector<int32_t> r;
        for (auto& v : rel_) r.insert(r.end(), v.begin(), v.end());
        w.put(p + "rel", DType::I32, {(uint32_t)nh_, (uint32_t)S_}, r.data(), r.size());
    }
    bool load_params(Reader& rd, const std::string& p) override {
        for (int h = 0; h < nh_; ++h)
            for (int j = 0; j < 3; ++j)
                if (!cores_[h * 3 + j]->load(rd, p + "head" + std::to_string(h) + "." + "qkv"[j] + ".")) return false;
        std::vector<int32_t> r((size_t)nh_ * S_);
        if (!rd.get(p + "rel", DType::I32, {(uint32_t)nh_, (uint32_t)S_}, r.data(), r.size())) return false;
        for (int h = 0; h < nh_; ++h) std::copy(&r[(size_t)h * S_], &r[(size_t)(h + 1) * S_], rel_[h].begin());
        return true;
    }
    long param_bits() const override {
        long n = 32L * nh_ * S_;
        for (auto& c : cores_) n += c->bits();
        return n;
    }

    void train_begin(const TrainSetup& s) override {
        for (auto& c : cores_) c->train_begin(s);
        racc_.assign(s.workers, std::vector<int64_t>((size_t)nh_ * S_, 0));
        credit_ = 0;
    }
    void set_rate(double r) override {
        for (auto& c : cores_) c->set_rate(r);
        credit_ += r;
        step_ = credit_ >= 1.0 - 1e-9;
        if (step_) credit_ -= 1.0;
    }
    void sample_begin(int w) override { for (auto& c : cores_) c->sample_begin(w); }
    void sample_end(int w, Rng& rng) override { for (auto& c : cores_) c->sample_end(w, rng); }
    int merge_tasks() const override {
        int n = 1;                                    // the last task: the distance scores
        for (auto& c : cores_) n += c->merge_tasks();
        return n;
    }
    void merge(int task, uint64_t seed) override {
        for (size_t i = 0; i < cores_.size(); ++i) {
            const int m = cores_[i]->merge_tasks();
            if (task < m) { cores_[i]->merge(task, mix64(seed + 0x9E37ull * (i + 1))); return; }
            task -= m;
        }
        std::vector<int64_t>& a0 = racc_[0];          // distance scores: sum every worker's votes;
        for (size_t w = 1; w < racc_.size(); ++w)     // on a table step, one step by their sign
            for (size_t i = 0; i < a0.size(); ++i) { a0[i] += racc_[w][i]; racc_[w][i] = 0; }
        if (!step_) return;
        for (int h = 0; h < nh_; ++h)
            for (int d = 0; d < S_; ++d) {
                int64_t& a = a0[(size_t)h * S_ + d];
                if (!a) continue;
                rel_[h][d] = std::max(-512, std::min(512, rel_[h][d] + (a > 0 ? 1 : -1)));
                a = 0;
            }
    }
    void batch_end(double) override { for (auto& c : cores_) c->batch_end(); }
    void train_end() override { for (auto& c : cores_) c->train_end(); racc_.clear(); }

private:
    static constexpr int WLEV = 8;
    struct Head {
        Tensor q, k, v;
        std::vector<std::vector<std::pair<int, int>>> rows;   // per t: attended (u, weight)
        std::vector<std::vector<int>> acc;                    // per t: the weighted sums
    };
    struct Saved { int T = 0; std::vector<Head> heads; };


    // x / 2^k rounded to nearest, the same both ways.
    static int64_t rdiv2(int64_t x, int k) {
        const int64_t half = (int64_t)1 << (k - 1);
        return x >= 0 ? (x + half) >> k : -((-x + half) >> k);
    }

    void backward(Tape& tape, int w, Saved& st, std::vector<Votes>& g) {
        const int T = st.T, d = dh_;
        std::vector<int64_t>& racc = racc_[w];
        for (int h = 0; h < nh_; ++h) {
            Head& H = st.heads[h];
            std::vector<std::vector<int64_t>> q64(T), k64(T), v64(T);
            std::vector<int64_t> kneg(T, 0), gd(d, 0), alw;
            std::vector<std::pair<int, int>> nz;
            for (int t = 0; t < T; ++t) {
                const auto& rows = H.rows[t];
                if (rows.empty()) continue;
                // A bit of a_t can only change if its weighted majority is close:
                // count each vote by sech^2(acc / sqrt(sum of w^2)).
                int64_t w2 = 0;
                for (auto& uw : rows) w2 += (int64_t)uw.second * uw.second;
                const uint32_t gs = surrogate_scale(std::max(1, (int)std::lround(std::sqrt((double)w2))));
                nz.clear();
                for (int b = 0; b < d; ++b) {
                    const int vb = g[t][h * d + b];
                    if (!vb) continue;
                    const int gv = (int)rdiv2((int64_t)vb * surrogate_g(H.acc[t][b], gs), 12);
                    if (gv) nz.push_back({b, gv});
                }
                if (nz.empty()) continue;
                int64_t G = 0;
                for (auto& bv : nz) G += bv.second;
                alw.resize(rows.size());
                int64_t wsum = 0, waln = 0;
                for (size_t j = 0; j < rows.size(); ++j) {
                    const int u = rows[j].first, wt = rows[j].second;
                    int64_t on = 0;
                    for (auto& bv : nz) if (H.v[u].get(bv.first)) on += bv.second;
                    const int64_t a2 = 2 * on - G;           // how well v_u matches the votes
                    alw[j] = a2; wsum += wt; waln += (int64_t)wt * a2;
                    if (v64[u].empty()) v64[u].assign(d, 0);
                    for (auto& bv : nz) v64[u][bv.first] += rdiv2((int64_t)bv.second * wt, 4);
                }
                const int64_t mean = wsum ? waln / wsum : 0;
                for (size_t j = 0; j < rows.size(); ++j) {
                    const int u = rows[j].first;
                    // ~ p_u (a_u - mean): the distance scores sum it unscaled; q and k get it / 128.
                    const int64_t raw = (int64_t)rows[j].second * (alw[j] - mean);
                    if (!raw) continue;
                    racc[(size_t)h * S_ + (t - u)] += raw;
                    const int64_t sv = rdiv2(raw, 7);
                    if (!sv) continue;
                    if (q64[t].empty()) q64[t].assign(d, 0);
                    if (k64[u].empty()) k64[u].assign(d, 0);
                    for (int i = 0; i < d; ++i) {
                        q64[t][i] += H.k[u].get(i) ? sv : -sv;
                        k64[u][i] += H.q[t].get(i) ? sv : -sv;
                    }
                }
            }
            auto send = [&](const std::vector<std::vector<int64_t>>& a64, int node) {
                if (node < 0) return;
                Votes v(d);
                for (int t = 0; t < T; ++t) {
                    if (a64[t].empty()) continue;
                    for (int i = 0; i < d; ++i) v[i] = (int)std::max<int64_t>(-(1 << 30), std::min<int64_t>(1 << 30, a64[t][i]));
                    tape.add(node, t, v);
                }
            };
            send(q64, H.q.node); send(k64, H.k.node); send(v64, H.v.node);
        }
        (void)w;
    }

    int in_, nh_, dh_, S_, tau_;
    std::vector<std::unique_ptr<LinearCore>> cores_;   // per head: q, k, v
    std::vector<std::vector<int>> rel_;                // [head][distance], 1/8 score units
    std::vector<std::vector<int64_t>> racc_;           // per worker: the distance scores' votes
    double credit_ = 0;
    bool step_ = false;
};

}  // namespace binnet
