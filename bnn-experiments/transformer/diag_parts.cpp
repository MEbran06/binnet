// Diagnostic (optional; may be removed later): what the parts of a model saved by
// train_transformer save=FILE contribute. Read-only; it never changes the model.
//
// Build: from bnn-experiments/
//   g++ -std=c++17 -O3 -march=native -I../binnet/include transformer/diag_parts.cpp -o diag_parts
// Run:
//   ./diag_parts model=FILE data=FILE [all=1]
//
// 1. Ablations: a part's output replaced by each bit's most common value (measured on
//    the validation text), and how much worse the validation loss gets, per kind of
//    predicted token. A part the model relies on costs a lot when removed.
// 2. Attention heads: each head's own ablation, how far back it looks, how many
//    positions it spreads over, whether position (the learned distance scores) or
//    content (q . k) decides where it looks, and what is at the positions it reads.
// With all=1 also (about a minute more):
// 3. The exact split of the output scores into the output layer's inputs (last MLP,
//    last block's output, the current token's code) plus thresholds and biases: how
//    hard each pushes the right token above the average token.
// 4. The last MLP's most influential neurons: when they fire and what they push.
#include "model.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace binnet;

struct Abl {                              // which parts are replaced by constants
    std::vector<bool> attn, f1;           // per block
    std::vector<std::vector<bool>> head;  // per block, per head
    bool lastmlp = false, code_out = false, hb_out = false;
};
struct Consts {                           // each bit's most common value
    std::vector<BitVec> heads, f1;        // per block
    BitVec lastmlp, code, hb;
};
struct Trace {                            // per position, what the output layer read
    std::vector<BitVec> mlp, x;           // last MLP output, last x = [block out; code]
    std::vector<std::vector<BitVec>> heads, f1;   // per block, per position
};

// Called after each head's attention, with its q, k, v and output in w.
using HeadHook = std::function<void(int l, int h, const tfm::Scratch& w)>;

static void forward(const tfm::Model& m, const std::vector<int>& cs, const Abl& ab, const Consts* K,
                    tfm::Scratch& w, Trace& tr, std::vector<std::vector<int>>& y, const HeadHook* hook = nullptr) {
    const int n = (int)cs.size(), dh = m.dh();
    for (auto* z : {&w.x, &w.q, &w.k, &w.v, &w.g}) z->resize(n);
    w.ah.resize(m.nh);
    for (auto& z : w.ah) z.resize(n);
    tr.heads.assign(m.nblk, std::vector<BitVec>(n)); tr.f1.assign(m.nblk, std::vector<BitVec>(n));
    for (int t = 0; t < n; ++t) w.x[t] = m.emb[cs[t]];
    for (int l = 0; l < m.nblk; ++l) {
        const tfm::Model::Block& B = m.b[l];
        if (B.gated) for (int t = 0; t < n; ++t) B.G.forward_into(w.x[t], w.g[t]);
        for (int h = 0; h < m.nh; ++h) {
            tfm::head_forward(m, l, h, cs, n, w, w.ah[h]);
            if (hook && !((B.bind >> h) & 1)) (*hook)(l, h, w);
        }
        for (int t = 0; t < n; ++t) {
            if (t > 0) std::swap(w.xprev, w.xcur);       // w.x[t] is overwritten below: keep x_{t-1}
            w.xcur = w.x[t];
            w.heads.reset(m.ad);
            for (int h = 0; h < m.nh; ++h)
                for (int b = 0; b < dh; ++b) if (w.ah[h][t].get(b)) w.heads.set(h * dh + b, true);
            if (ab.attn[l]) w.heads = K->heads[l];
            for (int h = 0; h < m.nh; ++h)
                if (ab.head[l][h]) for (int b = h * dh; b < (h + 1) * dh; ++b) w.heads.set(b, K->heads[l].get(b));
            tr.heads[l][t] = w.heads;
            if (B.tshift) {                               // token shift: [x_t ; heads ; x_{t-1}]
                concat_into(w.cat1, w.x[t], w.heads);
                concat_into(w.cat, w.cat1, t > 0 ? w.xprev : w.xcur);
            } else concat_into(w.cat, w.x[t], w.heads);
            if (B.gated) {                                // gates: an off head's bits count as 0
                w.zero.reset(m.xin(l) * (B.tshift ? 2 : 1) + m.ad);
                for (int h = 0; h < m.nh; ++h)
                    if (!w.g[t].get(h)) for (int b = 0; b < dh; ++b) w.zero.set(m.xin(l) + h * dh + b, true);
                B.H.forward_masked_into(w.cat, w.zero, B.sH ? &w.x[t] : nullptr, B.sH, w.hb);
            } else if (B.sH) B.H.forward_skip_into(w.cat, w.x[t], B.sH, w.hb);    // shortcut: keeps the input stream
            else B.H.forward_into(w.cat, w.hb);
            if (!B.mlp) { concat_into(w.x[t], w.hb, m.emb[cs[t]]); continue; }
            concat_into(w.mm, w.hb, m.emb[cs[t]]);
            B.F1.forward_into(w.mm, w.u);
            if (ab.f1[l]) w.u = K->f1[l];
            tr.f1[l][t] = w.u;
            concat_into(w.cat2, w.u, w.mm);
            if (B.sF) B.F2.forward_skip_into(w.cat2, w.mm, B.sF, w.f2);   // shortcut: keeps H's output
            else B.F2.forward_into(w.cat2, w.f2);
            concat_into(w.x[t], w.f2, m.emb[cs[t]]);
        }
    }
    y.resize(n); tr.mlp.resize(n); tr.x.resize(n);
    BitVec xo;
    for (int t = 0; t < n; ++t) {
        y[t].resize(m.D);
        m.mlp.forward_into(w.x[t], w.u);
        if (ab.lastmlp) w.u = K->lastmlp;
        tr.mlp[t] = w.u; tr.x[t] = w.x[t];
        xo = w.x[t];
        if (ab.hb_out) for (int b = 0; b < m.dm; ++b) xo.set(b, K->hb.get(b));
        if (ab.code_out) for (int b = 0; b < m.D; ++b) xo.set(m.dm + b, K->code.get(b));
        concat_into(w.cat2, w.u, xo);
        const BitVec* in = &w.cat2;
        if (m.headout) { BitVec hd; tfm::join_heads(m, w, t, hd); concat_into(w.cat3, w.cat2, hd); in = &w.cat3; }
        for (int b = 0; b < m.D; ++b) y[t][b] = m.out.preact(b, *in);
    }
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i < argc; ++i) { std::string s = argv[i]; auto e = s.find('='); opt[s.substr(0, e)] = s.substr(e + 1); }
    tfm::Model m; std::string err;
    if (!tfm::load_model(opt["model"], m, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (!m.omlp) { fprintf(stderr, "needs a model with a last MLP\n"); return 1; }
    std::ifstream f(opt["data"], std::ios::binary); std::stringstream ss; ss << f.rdbuf(); const std::string text = ss.str();
    const size_t tr_c = text.size() * 9 / 10, va_c = text.size() * 95 / 100;
    std::vector<int> va; m.bpe.encode(text, tr_c, va_c, va);
    const int C = m.classes, D = m.D, OM = m.omlp, dm = m.dm;
    const double T = m.read_temp;
    auto letter = [](char ch) { return std::isalpha((unsigned char)ch) || ch == '\''; };
    auto kind = [&](int a, int b) {
        const std::string& sa = m.bpe.str[a]; const std::string& sb = m.bpe.str[b];
        if (sa.back() == '\n') return 2;
        if (letter(sa.back()) && letter(sb[0])) return 0;
        if (letter(sb[0]) || (sb.size() > 1 && sb[0] == ' ' && letter(sb[1]))) return 1;
        return 3;
    };
    const char* kname[4] = {"inside a word", "start of a word", "after a line break", "other"};
    std::vector<size_t> bases;
    for (size_t b = 0; b + m.S + 1 <= va.size(); b += m.S) bases.push_back(b);

    tfm::Scratch w; Trace tr; std::vector<std::vector<int>> y; std::vector<double> sc;
    Abl none; none.attn.assign(m.nblk, false); none.f1.assign(m.nblk, false);
    none.head.assign(m.nblk, std::vector<bool>(m.nh, false));
    std::vector<int> win(m.S);

    // ---- most common value of each ablatable bit (validation text)
    Consts K;
    {
        std::vector<std::vector<long>> ch(m.nblk, std::vector<long>(m.ad)), cf(m.nblk, std::vector<long>(OM));
        std::vector<long> cm(OM), cc(D), chb(dm); long np = 0;
        for (size_t base : bases) {
            for (int p = 0; p < m.S; ++p) win[p] = va[base + p];
            forward(m, win, none, nullptr, w, tr, y);
            for (int p = m.warm; p < m.S; ++p) {
                ++np;
                for (int l = 0; l < m.nblk; ++l) {
                    for (int b = 0; b < m.ad; ++b) ch[l][b] += tr.heads[l][p].get(b);
                    if (m.b[l].mlp) for (int b = 0; b < OM; ++b) cf[l][b] += tr.f1[l][p].get(b);
                }
                for (int b = 0; b < OM; ++b) cm[b] += tr.mlp[p].get(b);
                for (int b = 0; b < dm; ++b) chb[b] += tr.x[p].get(b);
                for (int b = 0; b < D; ++b) cc[b] += tr.x[p].get(dm + b);
            }
        }
        auto maj = [&](const std::vector<long>& c) { BitVec v((int)c.size()); for (size_t b = 0; b < c.size(); ++b) v.set((int)b, 2 * c[b] >= np); return v; };
        for (int l = 0; l < m.nblk; ++l) { K.heads.push_back(maj(ch[l])); K.f1.push_back(maj(cf[l])); }
        K.lastmlp = maj(cm); K.code = maj(cc); K.hb = maj(chb);
    }

    // ---- loss per kind, with a given ablation
    auto run = [&](const Abl& ab, double* bits, double* nch) {
        for (int k = 0; k < 4; ++k) bits[k] = nch[k] = 0;
        for (size_t base : bases) {
            for (int p = 0; p < m.S; ++p) win[p] = va[base + p];
            forward(m, win, ab, &K, w, tr, y);
            for (int p = m.warm; p < m.S; ++p) {
                const int prev = va[base + p], lab = va[base + p + 1], k = kind(prev, lab);
                tfm::scores(m, y[p], sc);
                double mx = sc[0]; for (double v : sc) mx = std::max(mx, v);
                double z = 0; for (double v : sc) z += std::exp((v - mx) / T);
                bits[k] -= ((sc[lab] - mx) / T - std::log(z)) / std::log(2.0);
                nch[k] += m.bpe.str[lab].size();
            }
        }
    };
    double b0[4], n0[4]; run(none, b0, n0);
    double tch = n0[0] + n0[1] + n0[2] + n0[3], tb0 = b0[0] + b0[1] + b0[2] + b0[3];
    printf("model: %d block(s), %d-bit codes, last MLP of %d; shortcuts:", m.nblk, D, OM);
    bool anys = false;
    for (int l = 0; l < m.nblk; ++l) { if (m.b[l].sH || m.b[l].sF) anys = true; printf(" %d/%d", m.b[l].sH, m.b[l].sF); }
    printf("%s; validation %.3f bits/char\n", anys ? " (mixing/MLP per block)" : " none", tb0 / tch);
    printf("   by kind of next token: in-word %.3f, word start %.3f, after a line break %.3f, other %.3f\n\n",
           b0[0] / n0[0], b0[1] / n0[1], b0[2] / n0[2], b0[3] / n0[3]);
    const bool all = opt.count("all") && opt["all"] == "1";

    // ---- 1. ablations
    {
        printf("1. ablations (each bit fixed at its most common value): how much worse, in bits/char\n");
        printf("   %-44s %8s %8s %8s %8s | %8s\n", "part replaced", "in-word", "w-start", "after-nl", "other", "all");
        auto report = [&](const char* name, const Abl& ab) {
            double b[4], n[4]; run(ab, b, n);
            printf("   %-44s", name);
            double tb = 0;
            for (int k = 0; k < 4; ++k) { printf(" %+8.3f", (b[k] - b0[k]) / n0[k]); tb += b[k]; }
            printf(" | %+8.3f\n", (tb - tb0) / tch);
        };
        for (int l = 0; l < m.nblk; ++l) {
            Abl a = none; a.attn[l] = true;
            std::string s = "attention of block " + std::to_string(l + 1); report(s.c_str(), a);
            if (m.b[l].mlp) { Abl a2 = none; a2.f1[l] = true; std::string s2 = "MLP of block " + std::to_string(l + 1); report(s2.c_str(), a2); }
        }
        { Abl a = none; a.lastmlp = true; report("last MLP (before the output layer)", a); }
        { Abl a = none; a.hb_out = true; report("last block's output, direct path to output", a); }
        { Abl a = none; a.code_out = true; report("current token's code, direct path to output", a); }
        printf("   (share of characters: in-word %.0f%%, word start %.0f%%, after a line break %.0f%%, other %.0f%%)\n\n",
               100 * n0[0] / tch, 100 * n0[1] / tch, 100 * n0[2] / tch, 100 * n0[3] / tch);
    }

    // ---- 2. attention heads
    {
        const int NB = 7;                                    // distance buckets
        const char* bname[NB] = {"0", "1", "2", "3-7", "8-15", "16-31", "32+"};
        auto bucket = [](int d) { return d < 3 ? d : d < 8 ? 3 : d < 16 ? 4 : d < 32 ? 5 : 6; };
        struct HS {
            double n = 0, all = 0, dist = 0, eff = 0, ovl_pos = 0, ovl_qk = 0, spread_qk = 0, spread_pos = 0;
            double w_lab = 0, p_lab = 0, w_same = 0, p_same = 0, w_ind = 0, p_ind = 0;
            double bk[7] = {0};
            std::vector<long> on, von;
        };
        std::vector<std::vector<HS>> hs(m.nblk, std::vector<HS>(m.nh));
        const int dh = m.dh();
        for (auto& r : hs) for (auto& x : r) { x.on.assign(dh, 0); x.von.assign(dh, 0); }
        size_t cur_base = 0;
        std::vector<int> sf, sp, sq; std::vector<double> pf, pp, pq;
        // weights of the shift-based softmax for scores s[0..t], normalized
        auto weights = [&](const std::vector<int>& s, int t, std::vector<double>& p) {
            int mx = INT_MIN; for (int u = 0; u <= t; ++u) mx = std::max(mx, s[u]);
            double z = 0; p.assign(t + 1, 0);
            for (int u = 0; u <= t; ++u) { const int e = (mx - s[u]) / m.atau; if (e < m.wlev) { p[u] = double(1 << (m.wlev - 1 - e)); z += p[u]; } }
            for (int u = 0; u <= t; ++u) p[u] /= z;
        };
        HeadHook hook = [&](int l, int h, const tfm::Scratch& w) {
            const int* rel = m.rel[l][h].data();
            HS& H = hs[l][h];
            sf.resize(m.S); sp.resize(m.S); sq.resize(m.S);
            for (int t = m.warm; t < m.S; ++t) {
                H.all += 1;
                for (int b = 0; b < dh; ++b) H.von[b] += w.v[t].get(b);   // values: at every position (any can be read)
                if (m.b[l].gated && !w.g[t].get(h)) continue;     // gated off: not used here
                int qmin = INT_MAX, qmax = INT_MIN, rmin = INT_MAX, rmax = INT_MIN;
                for (int u = 0; u <= t; ++u) {
                    const int qk = dh - 2 * xor_popcount(w.q[t].words.data(), w.k[u].words.data(), (int)w.q[t].words.size());
                    const int r = rel[t - u] >> 3;
                    sf[u] = qk + r; sp[u] = r; sq[u] = qk;
                    qmin = std::min(qmin, qk); qmax = std::max(qmax, qk); rmin = std::min(rmin, r); rmax = std::max(rmax, r);
                }
                weights(sf, t, pf); weights(sp, t, pp); weights(sq, t, pq);
                const int cur = va[cur_base + t], lab = va[cur_base + t + 1];
                double sq2 = 0, op = 0, oq = 0;
                for (int u = 0; u <= t; ++u) {
                    const double p = pf[u];
                    H.dist += p * (t - u); H.bk[bucket(t - u)] += p; sq2 += p * p;
                    op += std::min(p, pp[u]); oq += std::min(p, pq[u]);
                    const int tok = va[cur_base + u];
                    if (tok == lab) { H.w_lab += p; H.p_lab += pp[u]; }
                    if (u < t && tok == cur) { H.w_same += p; H.p_same += pp[u]; }
                    if (u >= 1 && va[cur_base + u - 1] == cur && u - 1 < t) { H.w_ind += p; H.p_ind += pp[u]; }
                }
                H.eff += 1 / sq2; H.ovl_pos += op; H.ovl_qk += oq;
                H.spread_qk += qmax - qmin; H.spread_pos += rmax - rmin;
                for (int b = 0; b < dh; ++b) H.on[b] += w.ah[h][t].get(b);
                H.n += 1;
            }
        };
        for (size_t base : bases) {
            for (int p = 0; p < m.S; ++p) win[p] = va[base + p];
            cur_base = base;
            forward(m, win, none, nullptr, w, tr, y, &hook);
        }
        printf("2. attention heads (a head's weights: shift-based softmax over the scores q.k + distance score;\n"
               "   scores within %d of the best get a weight, halving every %d)\n", m.atau * m.wlev, m.atau);
        bool anyg = false; for (int l = 0; l < m.nblk; ++l) anyg |= m.b[l].gated;
        if (anyg) printf("   (gated model: b and c are over the positions where the head's gate is on, apart from the values)\n");
        printf("   a) each head alone ablated: how much worse, in bits/char%s\n", anyg ? "; gate: share of positions on" : "");
        printf("   head   in-word  w-start after-nl    other |      all%s\n", anyg ? " |  gate" : "");
        for (int l = 0; l < m.nblk; ++l) for (int h = 0; h < m.nh; ++h) {
            Abl a = none; a.head[l][h] = true;
            double b[4], nn[4]; run(a, b, nn);
            printf("   %d.%d  ", l + 1, h + 1);
            double tb = 0;
            for (int k = 0; k < 4; ++k) { printf(" %+8.3f", (b[k] - b0[k]) / n0[k]); tb += b[k]; }
            printf(" | %+8.3f", (tb - tb0) / tch);
            if (anyg) printf(" | %4.0f%%", 100 * hs[l][h].n / std::max(1.0, hs[l][h].all));
            printf("\n");
        }
        printf("\n   b) where each head looks: share of its weight by distance back, mean distance, effective number of\n"
               "      positions read (1 / sum of squared weights), and how much of its weighting it keeps with only the\n"
               "      distance scores or only q.k (overlap of the two weightings)\n");
        printf("   head ");
        for (int k = 0; k < NB; ++k) printf(" %5s", bname[k]);
        printf(" |  mean  eff. | distance-only  q.k-only\n");
        for (int l = 0; l < m.nblk; ++l) for (int h = 0; h < m.nh; ++h) {
            const HS& H = hs[l][h];
            printf("   %d.%d  ", l + 1, h + 1);
            for (int k = 0; k < NB; ++k) printf(" %4.0f%%", 100 * H.bk[k] / std::max(1.0, H.n));
            printf(" | %5.1f %5.1f |        %5.0f%%  %7.0f%%\n", H.dist / std::max(1.0, H.n), H.eff / std::max(1.0, H.n), 100 * H.ovl_pos / std::max(1.0, H.n), 100 * H.ovl_qk / std::max(1.0, H.n));
        }
        printf("\n   c) what is at the positions it reads (weight on them; in brackets with distance-only weights), and how\n"
               "      constant its values and outputs are (average over bits of how often a bit has its most common value)\n");
        printf("   head   next token  | earlier copy of  | token after an earlier | values  output\n");
        printf("                      | current token    | copy of current token  |\n");
        for (int l = 0; l < m.nblk; ++l) for (int h = 0; h < m.nh; ++h) {
            const HS& H = hs[l][h];
            double cst = 0, vst = 0;
            for (int b = 0; b < dh; ++b) { const double r = H.on[b] / std::max(1.0, H.n), v = H.von[b] / std::max(1.0, H.all); cst += std::max(r, 1 - r); vst += std::max(v, 1 - v); }
            printf("   %d.%d   %4.1f%% (%4.1f%%) |  %4.1f%% (%4.1f%%)  |    %4.1f%% (%4.1f%%)       |  %4.0f%%   %4.0f%%\n", l + 1, h + 1,
                   100 * H.w_lab / std::max(1.0, H.n), 100 * H.p_lab / std::max(1.0, H.n), 100 * H.w_same / std::max(1.0, H.n), 100 * H.p_same / std::max(1.0, H.n),
                   100 * H.w_ind / std::max(1.0, H.n), 100 * H.p_ind / std::max(1.0, H.n), 100 * vst / dh, 100 * cst / dh);
        }
        printf("\n");
    }

    if (all) {
    // ---- 3. exact split of the scores at the output layer
    // s_c = sum_b y_b e_cb + bias_c, y_b = sum over the output layer's inputs of (+1 if
    // the input bit agrees with the weight, else -1) - theta_b. Per group G of inputs,
    // S_c^G = sum_b y_b^G e_cb; reported: S_lab^G minus the mean over all tokens, / T
    // (nats of push toward the right token, before the softmax normalizes).
    {
        const int pin = OM + dm + D;
        std::vector<int> grp(pin);
        for (int j = 0; j < pin; ++j) grp[j] = j < OM ? 0 : j < OM + dm ? 1 : 2;
        const char* gname[5] = {"last MLP", "last block's output", "current token's code", "thresholds", "token biases"};
        double acc[4][5] = {{0}}; long cnt[4] = {0}; double maxerr = 0;
        if (pin % 32 || OM % 32 || dm % 32) { fprintf(stderr, "sizes must be multiples of 32\n"); return 1; }
        std::vector<double> mean_e(D, 0);                       // mean over tokens of e_cb
        for (int c = 0; c < C; ++c) for (int b = 0; b < D; ++b) mean_e[b] += m.code16[(size_t)c * D + b];
        for (int b = 0; b < D; ++b) mean_e[b] /= C;
        double mean_bias = 0; for (int c = 0; c < C; ++c) mean_bias += m.obias[c] / 256.0; mean_bias /= C;
        BitVec cat;
        for (size_t base : bases) {
            for (int p = 0; p < m.S; ++p) win[p] = va[base + p];
            forward(m, win, none, nullptr, w, tr, y);
            for (int p = m.warm; p < m.S; ++p) {
                const int prev = va[base + p], lab = va[base + p + 1], k = kind(prev, lab);
                concat_into(cat, tr.mlp[p], tr.x[p]);
                double yg[3][1];
                double sG[5] = {0, 0, 0, 0, 0};
                for (int b = 0; b < D; ++b) {
                    const uint32_t* r = m.out.row(b);
                    int part[3] = {0, 0, 0};
                    for (int q = 0; q < pin / 32; ++q)
                        part[grp[q * 32]] += 32 - 2 * __builtin_popcount(r[q] ^ cat.words[q]);
                    const double de = m.code16[(size_t)lab * D + b] - mean_e[b];
                    for (int g = 0; g < 3; ++g) sG[g] += part[g] * de;
                    sG[3] += -m.out.theta(b) * de;
                }
                sG[4] = m.obias[lab] / 256.0 - mean_bias;
                (void)yg;
                {   // check: the parts add up to the right token's score minus the mean score
                    tfm::scores(m, y[p], sc);
                    double ms = 0; for (double v : sc) ms += v; ms /= C;
                    const double tot = sG[0] + sG[1] + sG[2] + sG[3] + sG[4];
                    maxerr = std::max(maxerr, std::fabs(tot - (sc[lab] - ms)));
                }
                for (int g = 0; g < 5; ++g) acc[k][g] += sG[g] / T;
                ++cnt[k];
            }
        }
        printf("3. push toward the right token, by the output layer's inputs (nats above the average token; parts add up to within %.2g):\n", maxerr);
        printf("   %-20s", "predicted token is");
        for (int g = 0; g < 5; ++g) printf(" %13s", gname[g]);
        printf("\n");
        for (int k = 0; k < 4; ++k) {
            printf("   %-20s", kname[k]);
            for (int g = 0; g < 5; ++g) printf(" %13.2f", acc[k][g] / std::max(1L, cnt[k]));
            printf("\n");
        }
        printf("\n");
    }

    // ---- 4. the last MLP's neurons: effect on scores, when they fire
    {
        // P[j][c]: neuron j on (vs its weight-agreeing contribution) adds P[j][c] to s_c,
        // off subtracts it: P[j][c] = sum_b w_bj e_cb (w as +-1).
        std::vector<std::vector<int>> P(OM, std::vector<int>(C, 0));
        for (int b = 0; b < D; ++b) {
            const uint32_t* r = m.out.row(b);
            for (int j = 0; j < OM; ++j) {
                const int wj = ((r[j >> 5] >> (j & 31)) & 1u) ? 1 : -1;
                for (int c = 0; c < C; ++c) P[j][c] += wj * m.code16[(size_t)c * D + b];
            }
        }
        // Influence: loss change when neuron j is fixed at its most common value, on a
        // sample of positions (exact: only the scores' P_j part changes).
        struct Pos { std::vector<double> s; int lab, prev, cur; BitVec u; int k; };
        std::vector<Pos> sample;
        for (size_t bi = 0; bi < bases.size() && sample.size() < 1000; bi += 1) {
            const size_t base = bases[bi];
            for (int p = 0; p < m.S; ++p) win[p] = va[base + p];
            forward(m, win, none, nullptr, w, tr, y);
            for (int p = m.warm; p < m.S; p += 4) {
                Pos q; tfm::scores(m, y[p], q.s); q.lab = va[base + p + 1]; q.prev = va[base + p]; q.cur = va[base + p];
                q.u = tr.mlp[p]; q.k = kind(q.prev, q.lab); sample.push_back(std::move(q));
            }
        }
        std::vector<double> infl(OM, 0);
        std::vector<double> sv(C);
        for (int j = 0; j < OM; ++j) {
            const int kv = K.lastmlp.get(j) ? 1 : -1;
            double d = 0;
            for (const Pos& q : sample) {
                const int xv = q.u.get(j) ? 1 : -1;
                if (xv == kv) continue;
                // switching x_j from xv to kv changes s_c by (kv - xv) * P[j][c]
                double mx = -1e300, mx0 = -1e300;
                for (int c = 0; c < C; ++c) { sv[c] = q.s[c] + (kv - xv) * P[j][c]; mx = std::max(mx, sv[c]); mx0 = std::max(mx0, q.s[c]); }
                double z = 0, z0 = 0;
                for (int c = 0; c < C; ++c) { z += std::exp((sv[c] - mx) / T); z0 += std::exp((q.s[c] - mx0) / T); }
                const double l1 = -((sv[q.lab] - mx) / T - std::log(z)), l0 = -((q.s[q.lab] - mx0) / T - std::log(z0));
                d += (l1 - l0) / std::log(2.0);
            }
            infl[j] = d;
        }
        std::vector<int> order(OM); for (int j = 0; j < OM; ++j) order[j] = j;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return infl[a] > infl[b]; });
        double tot = 0; for (double v : infl) tot += std::max(0.0, v);
        double top20 = 0; for (int i = 0; i < 20; ++i) top20 += std::max(0.0, infl[order[i]]);
        printf("4. the last MLP's %d neurons: the 20 most influential carry %.0f%% of the total influence\n", OM, 100 * top20 / std::max(1e-9, tot));
        // activation statistics on all validation positions
        std::vector<long> on(OM, 0), onk(OM * 4, 0), nk(4, 0); long npos = 0;
        std::vector<std::map<int, long>> oncur(OM);
        std::map<int, long> curcount;
        for (size_t base : bases) {
            for (int p = 0; p < m.S; ++p) win[p] = va[base + p];
            forward(m, win, none, nullptr, w, tr, y);
            for (int p = m.warm; p < m.S; ++p) {
                const int prev = va[base + p], lab = va[base + p + 1], k = kind(prev, lab);
                ++npos; ++nk[k]; ++curcount[prev];
                for (int j : std::vector<int>(order.begin(), order.begin() + 12))
                    if (tr.mlp[p].get(j)) { ++on[j]; ++onk[j * 4 + k]; ++oncur[j][prev]; }
            }
        }
        auto tokstr = [&](int c) { std::string s = m.bpe.str[c]; std::string o = "'"; for (char ch : s) { if (ch == '\n') o += "\\n"; else o += ch; } return o + "'"; };
        for (int i = 0; i < 12; ++i) {
            const int j = order[i];
            const double rate = (double)on[j] / npos;
            printf("\n   neuron %4d: influence %.1f bits over the sample; on at %.0f%% of positions\n", j, infl[j], 100 * rate);
            printf("     on, by kind of next token:");
            for (int k = 0; k < 4; ++k) printf(" %s %.0f%%", kname[k], 100.0 * onk[j * 4 + k] / std::max(1L, nk[k]));
            printf("\n");
            // current tokens with the most unusual firing (seen >= 20 times)
            std::vector<std::pair<double, int>> lift;
            for (auto& kv : curcount) if (kv.second >= 20) {
                const double r = (double)oncur[j][kv.first] / kv.second;
                lift.push_back({r, kv.first});
            }
            std::sort(lift.begin(), lift.end());
            const bool mostly_on = rate > 0.5;
            printf("     %s after:", mostly_on ? "off most often" : "on most often");
            for (int q = 0; q < 6 && q < (int)lift.size(); ++q) {
                const auto& L = mostly_on ? lift[q] : lift[lift.size() - 1 - q];
                printf(" %s (%.0f%%)", tokstr(L.second).c_str(), 100 * L.first);
            }
            printf("\n");
            std::vector<int> cs2(C); for (int c = 0; c < C; ++c) cs2[c] = c;
            std::sort(cs2.begin(), cs2.end(), [&](int a, int b) { return P[j][a] > P[j][b]; });
            printf("     when on, pushes up:");
            for (int q = 0; q < 8; ++q) printf(" %s", tokstr(cs2[q]).c_str());
            printf("\n     and down:");
            for (int q = 0; q < 8; ++q) printf(" %s", tokstr(cs2[C - 1 - q]).c_str());
            printf("\n");
        }
    }
    }
    return 0;
}
