// A binary transformer for next-token prediction, trained with votes.
//
// Build: from bnn-experiments/
//   g++ -std=c++17 -O2 -march=native -Wall -Wextra -I../binnet/include transformer/train_transformer.cpp -o train_transformer -lpthread
// Run:
//   ./train_transformer                       (the defaults below: Tiny Shakespeare, 15 epochs)
//   ./train_transformer threads=6 epochs=4
//
// The model (fixed design; the options below only change its size and rates):
//   - tokens: BPE learned on the training text (merges never cross words);
//     bits are reported per character so results compare with character models
//   - learned token embeddings: each token's code is a row of a table trained by
//     votes; the first 64 bits stay at their random start (identity)
//   - attention: per head, binary q/k/v (XNOR-popcount scores) plus a learned
//     score per head and distance (relative positions); shift-based softmax
//     (powers of two); the weighted majority of the values; then a mixing layer
//     that reads [block input ; heads]. No position codes on the inputs.
//   - each block ends with a feed-forward MLP: a binary hidden layer of omlp
//     neurons reading [mixing output ; token code], then a layer back to `hidden`
//     bits that also reads the MLP's input (a skip connection). In the last block,
//     the output layer below plays that second layer's part.
//   - output (out=codes): the last block's MLP hidden layer, then a layer whose integer
//     outputs y score every token against its code: s_c = sum_b +-y_b + bias_c,
//     softmax over all tokens. Each token has its own output code, separate from
//     its input embedding (one table for both did much worse).
//     out=tree instead: the Huffman tree of stochastic neurons (exact votes,
//     weighted by size, m = 128), kept for comparison
//   - training: each batch of `batch` sequences is trained against frozen weights,
//     split over `threads` threads; at the batch's end all votes are added up and
//     applied at once. Every sequence has its own random stream, so the result is
//     the same for any number of threads. Changes that layers normally make at
//     every step (the output layer, thresholds, output biases) are averaged per
//     sequence over the batch.
//   - step-size schedule (sched=, see binnet/train/schedule.hpp): every learned part
//     (weights, output layer, token biases, embeddings, distance scores) moves by a
//     factor between 1 (full steps) and 0 that the schedule sets batch by batch.
//     sched=linear: 1 - b/B at batch b of the run's B batches, a straight line from
//     full steps to none over exactly `epochs` epochs. sched=wsd: full steps while
//     validation improves; after `patience` epochs without a new best (or when only
//     a fifth of `epochs` is left) a linear cooldown to zero over a quarter as many
//     epochs as the full-step phase took, then the run ends: `epochs` is only the
//     maximum. The weights' counters move with probability (factor / 2^lr) in
//     1/256 units, so the smallest real step is 1/256 of a full one.
//
// Options (defaults in brackets):
//   data=FILE     text file; split 90% train / 5% validation / 5% test [data/tinyshakespeare.txt]
//   epochs=N      epochs (sched=linear), or the most epochs (sched=wsd) [15]
//   sched=S       step-size schedule: linear (decay to zero over the run) | wsd
//                 (full steps until validation stalls, then a cooldown) [linear]
//   patience=P    sched=wsd: epochs without a new best before the cooldown [4]
//   resid=S       shortcuts around each block's two halves, the binary version of a
//                 residual stream (as in the CNN's residual layers): the mixing
//                 layer's output bit j also gets +-s from bit j of the block's input
//                 stream, and the block MLP's output bit j +-s from bit j of the mixing
//                 layer's output, s = S * sqrt(fan-in); every vote on such an output
//                 also goes straight down to that bit, rescaled to the size of the
//                 votes the layer itself sends there. 0 = no shortcuts [0]
//   gate=1        a gate per head (as in gated attention, Qiu et al., NeurIPS 2025):
//                 a binary layer reading the block's input gives one bit per head and
//                 position; off, the head's bits count as 0 in the mixing layer (add
//                 nothing, as a float 0 would; at inference its attention is skipped).
//                 Without gates, heads that had nothing useful to read put most of
//                 their weight on newlines and commas, and their majority vote output
//                 became almost constant, erasing the rest. The gate's threshold
//                 follows its votes (it may settle at mostly off); its vote is how much
//                 the mixing layer prefers the head's +-1 bits to nothing. An off
//                 head's q/k/v get no votes there, and the mixing layer's weights on
//                 it get votes that cancel out on average. (An all-zeros pattern
//                 instead, a real input, trained those weights into a bias that made
//                 off look better: on the small text every first-block gate died.) [0]
//   hidden=N      bits per position between layers (multiple of 32) [512]
//   heads=H       attention heads [4]
//   adim=D        q/k/v bits over all heads (multiple of heads) [256]
//   blocks=L      transformer blocks (attention, mixing, MLP) [2]
//   ebits=N       bits per token code (embedding and output code) [512]
//   vocab=N       BPE tokens [2048]
//   out=codes|tree  output [codes]
//   omlp=N        hidden neurons of each block's MLP (out=codes; 0 = no MLPs) [1024]
//   threads=N     threads that split each batch [1]
//   batch=N       sequences per weight update [16]
//   lr=S          a batch's majority moves a weight with probability 1/2^S [0]
//   olr=S         output layer: each vote moves a counter with probability 1/2^S [1]
//                 (both are the starting rates; see the schedule above)
//   seed=N        [1]
//   sample=N      tokens of generated text at the end [500]
//   save=FILE     write the best model (by validation) to FILE at the end, for
//                 generate (transformer/generate.cpp); out=codes only
//
// Diagnostics (optional, for experiments only; may be removed later):
//   diag_seqs=N   train only N sequences per epoch instead of all of the text
//                 (quick tests; the results are not comparable with full runs)
//   diag_noattn=1 attention output fixed at 0 (the model sees only the current token)
//   diag_attn=N   after each epoch, report where the heads of the first block look,
//                 over N validation windows [0 = off]
//   diag_time=1   after each epoch, print where the training time went

#include "binnet/binary_linear.hpp"
#include "binnet/recurrent.hpp"            // concat_state
#include "binnet/train/shared_linear_trainer.hpp"
#include "binnet/train/thread_pool.hpp"
#include "../common/tree_output.hpp"
#include "model.hpp"                                    // model files, tokenizer
#include "binnet/train/schedule.hpp"                    // step-size schedules (sched=)

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

using namespace binnet;

// ---------------------------------------------------------------- BPE tokens 
//
// Byte-pair encoding learned on the training text only. The text is first cut
// into chunks: a run of letters/apostrophes with the space before it (" thou"),
// or any other single character (punctuation, newline, a lone space). Merges
// never cross chunks. Starting from the characters, the most frequent adjacent
// pair (ties: the smaller pair) becomes a new token, until there are `vocab`.
using tfm::Bpe;                                         // the BPE tokenizer (model.hpp)

// out[c] = exp((s[c] - mx) / t) for c < n. With AVX2, 4 at a time by Cephes' method (within
// about 2 ulp of std::exp, the inputs computed with the same division): MinGW's std::exp
// costs ~47 ns, which made the softmax over 2048 tokens 16% of the training time.
#if defined(__AVX2__)
// exp(x) for 4 doubles at once with AVX2: Cephes' method (x = n ln2 + r, Pade form on r,
// 2^n through the exponent bits). Within about 1 ulp of std::exp; x below -708 gives 0.
static inline __m256d exp4(__m256d x) {
    const __m256d lo = _mm256_set1_pd(-708.0);
    const __m256d under = _mm256_cmp_pd(x, lo, _CMP_LT_OQ);
    x = _mm256_max_pd(x, lo);
    const __m256d n = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634073599)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_sub_pd(x, _mm256_mul_pd(n, _mm256_set1_pd(6.93145751953125E-1)));
    r = _mm256_sub_pd(r, _mm256_mul_pd(n, _mm256_set1_pd(1.42860682030941723212E-6)));
    const __m256d xx = _mm256_mul_pd(r, r);
    __m256d p = _mm256_set1_pd(1.26177193074810590878E-4);
    p = _mm256_add_pd(_mm256_mul_pd(p, xx), _mm256_set1_pd(3.02994407707441961300E-2));
    p = _mm256_add_pd(_mm256_mul_pd(p, xx), _mm256_set1_pd(9.99999999999999999910E-1));
    p = _mm256_mul_pd(p, r);
    __m256d q = _mm256_set1_pd(3.00198505138664455042E-6);
    q = _mm256_add_pd(_mm256_mul_pd(q, xx), _mm256_set1_pd(2.52448340349684104192E-3));
    q = _mm256_add_pd(_mm256_mul_pd(q, xx), _mm256_set1_pd(2.27265548208155028766E-1));
    q = _mm256_add_pd(_mm256_mul_pd(q, xx), _mm256_set1_pd(2.00000000000000000009E0));
    __m256d e = _mm256_div_pd(p, _mm256_sub_pd(q, p));
    e = _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_add_pd(e, e));
    const __m128i n32 = _mm256_cvtpd_epi32(n);
    const __m256i sh = _mm256_slli_epi64(_mm256_cvtepi32_epi64(n32), 52);
    e = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(e), sh));
    return _mm256_andnot_pd(under, e);
}
#endif
static void exp_shifted(const double* s, int n, double mx, double t, double* out) {
    int c = 0;
#if defined(__AVX2__)
    const __m256d m = _mm256_set1_pd(mx), tt = _mm256_set1_pd(t);
    for (; c + 4 <= n; c += 4)
        _mm256_storeu_pd(out + c, exp4(_mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(s + c), m), tt)));
#endif
    for (; c < n; ++c) out[c] = std::exp((s[c] - mx) / t);
}

// std::lround without the library call, for the hot loops: rounds half away from zero
// exactly like lround (x - trunc(x) is exact for |x| < 2^52). MinGW's lround is a slow
// software routine; trunc compiles to one instruction.
static inline int64_t iround(double x) {
    const double r = std::trunc(x);
    return (int64_t)r + (std::fabs(x - r) >= 0.5 ? (x < 0 ? -1 : 1) : 0);
}

// ea[b] += iround(d * y[b]) for b < n: the same rounding as iround, 4 at a time.
static void add_rounded(int64_t* ea, double d, const int* y, int n) {
    int b = 0;
#if defined(__AVX2__)
    const __m256d dd = _mm256_set1_pd(d), half = _mm256_set1_pd(0.5), zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0), mone = _mm256_set1_pd(-1.0), sign = _mm256_set1_pd(-0.0);
    for (; b + 4 <= n; b += 4) {
        const __m256d x = _mm256_mul_pd(dd, _mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i*)(y + b))));
        const __m256d r = _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __m256d far = _mm256_cmp_pd(_mm256_andnot_pd(sign, _mm256_sub_pd(x, r)), half, _CMP_GE_OQ);
        const __m256d step = _mm256_blendv_pd(one, mone, _mm256_cmp_pd(x, zero, _CMP_LT_OQ));
        const __m256d v = _mm256_add_pd(r, _mm256_and_pd(far, step));
        const __m256i v64 = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(v));
        _mm256_storeu_si256((__m256i*)(ea + b), _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(ea + b)), v64));
    }
#endif
    for (; b < n; ++b) ea[b] += iround(d * y[b]);
}
// The same into 32-bit accumulators (a set's votes of one batch; half the memory traffic).
static void add_rounded32(int32_t* ea, double d, const int* y, int n) {
    int b = 0;
#if defined(__AVX2__)
    const __m256d dd = _mm256_set1_pd(d), half = _mm256_set1_pd(0.5), zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0), mone = _mm256_set1_pd(-1.0), sign = _mm256_set1_pd(-0.0);
    for (; b + 4 <= n; b += 4) {
        const __m256d x = _mm256_mul_pd(dd, _mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i*)(y + b))));
        const __m256d r = _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __m256d far = _mm256_cmp_pd(_mm256_andnot_pd(sign, _mm256_sub_pd(x, r)), half, _CMP_GE_OQ);
        const __m256d step = _mm256_blendv_pd(one, mone, _mm256_cmp_pd(x, zero, _CMP_LT_OQ));
        const __m128i v = _mm256_cvttpd_epi32(_mm256_add_pd(r, _mm256_and_pd(far, step)));
        _mm_storeu_si128((__m128i*)(ea + b), _mm_add_epi32(_mm_loadu_si128((const __m128i*)(ea + b)), v));
    }
#endif
    for (; b < n; ++b) ea[b] += (int32_t)iround(d * y[b]);
}

// Dot product of n int16 values (n a multiple of 16).
static int32_t dot16(const int16_t* a, const int16_t* b, int n) {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 16)
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(a + i)), _mm256_loadu_si256((const __m256i*)(b + i))));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
#else
    int32_t t = 0;
    for (int i = 0; i < n; ++i) t += (int32_t)a[i] * b[i];
    return t;
#endif
}

// Random codes, one per token, half the bits on: the embeddings' starting point.
static std::vector<BitVec> random_codes(int symbols, int bits, uint32_t seed) {
    std::vector<BitVec> v;
    Rng r(seed);
    for (int c = 0; c < symbols; ++c) {
        BitVec x(bits);
        for (int b = 0; b < bits; ++b) x.set(b, r.next() & 1u);
        v.push_back(x);
    }
    return v;
}

int main(int argc, char** argv) {
    // ---------------------------------------------------------------- options
    static const char* const known[] = {"data", "epochs", "sched", "patience", "resid", "gate", "hidden", "heads", "adim", "blocks", "ebits", "vocab", "out", "omlp",
                                        "threads", "batch", "lr", "olr", "seed", "sample", "save",
                                        "diag_seqs", "diag_noattn", "diag_attn", "diag_time", "diag_atau", "diag_memo", "diag_tieqk", "diag_bind", "diag_hthr0", "diag_headout"};
    std::map<std::string, std::string> opt;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        size_t eq = s.find('=');
        if (eq == std::string::npos) { fprintf(stderr, "expected key=value, got %s\n", s.c_str()); return 1; }
        const std::string key = s.substr(0, eq);
        if (std::find_if(std::begin(known), std::end(known), [&](const char* k) { return key == k; }) == std::end(known)) {
            fprintf(stderr, "unknown option %s (see the top of train_transformer.cpp)\n", key.c_str()); return 1;
        }
        opt[key] = s.substr(eq + 1);
    }
    auto get = [&](const char* k, const std::string& def) { auto it = opt.find(k); return it == opt.end() ? def : it->second; };
    auto geti = [&](const char* k, int def) { return std::stoi(get(k, std::to_string(def))); };
    const int hidden = geti("hidden", 512), epochs = geti("epochs", 15);
    const uint32_t seed = (uint32_t)geti("seed", 1);
    if (hidden % 32) { fprintf(stderr, "hidden must be a multiple of 32\n"); return 1; }
    const std::string outk = get("out", "codes");
    if (outk != "codes" && outk != "tree") { fprintf(stderr, "out must be codes or tree\n"); return 1; }
    if (outk == "tree" && opt.count("save")) { fprintf(stderr, "save= needs out=codes\n"); return 1; }
    if (get("sched", "linear") != "linear" && get("sched", "linear") != "wsd") { fprintf(stderr, "sched must be linear or wsd\n"); return 1; }
    const bool tree_out = outk == "tree";
    const int T = 64, warm = 16;                             // positions with a loss per window, and before them
    Rng rng(seed * 7919u + 13);

    // ---------------------------------------------------------------- data and tokens
    std::string text;
    {
        std::ifstream f(get("data", "data/tinyshakespeare.txt"), std::ios::binary);
        if (!f) { fprintf(stderr, "cannot open data file\n"); return 1; }
        std::stringstream ss; ss << f.rdbuf(); text = ss.str();
    }
    std::vector<int> vocab_of(256, -1);
    std::vector<char> chars;
    for (unsigned char c : text) vocab_of[c] = 0;
    for (int c = 0; c < 256; ++c) if (vocab_of[c] >= 0) { vocab_of[c] = (int)chars.size(); chars.push_back((char)c); }
    size_t tr_end = text.size() * 9 / 10, va_end = text.size() * 95 / 100;
    // The token sequence; the splits stay on the same character boundaries.
    std::vector<int> seq;
    std::vector<std::string> sym_str;
    int classes = 0;
    Bpe bp;                                                    // the tokenizer (kept for save=)
    {
        const auto t0 = std::chrono::steady_clock::now();
        bp.learn(text, tr_end, chars, geti("vocab", 2048));
        const size_t tr_c = tr_end, va_c = va_end;
        bp.encode(text, 0, tr_c, seq); tr_end = seq.size();
        bp.encode(text, tr_c, va_c, seq); va_end = seq.size();
        bp.encode(text, va_c, text.size(), seq);
        sym_str = bp.str;
        classes = (int)sym_str.size();
        g_sym_len.resize(classes);
        for (int c = 0; c < classes; ++c) g_sym_len[c] = (int)sym_str[c].size();
        printf("tokens: BPE, %d tokens learned from the training text in %.0fs; %.2f characters per token "
               "(train %zu, val %zu, test %zu tokens)\n", classes,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               (double)text.size() / seq.size(), tr_end, va_end - tr_end, seq.size() - va_end);
    }
    // Counting baselines on the validation tokens, in bits per character: token
    // frequencies alone, and the previous token (counts backed off to the
    // frequencies: P(b|a) = (n(a,b) + P(b)) / (n(a) + 1)).
    {
        std::vector<double> uni(classes, 0.5); double un = 0.5 * classes;
        std::map<std::pair<int,int>, long> bi; std::vector<long> na(classes, 0);
        for (size_t i = 0; i < tr_end; ++i) { uni[seq[i]] += 1; un += 1; if (i + 1 < tr_end) { ++bi[{seq[i], seq[i + 1]}]; ++na[seq[i]]; } }
        double b0 = 0, b1 = 0, nch = 0;
        for (size_t i = tr_end; i + 1 < va_end; ++i) {
            const int a = seq[i], b = seq[i + 1];
            const double pu = uni[b] / un;
            auto it = bi.find({a, b});
            const double pb = ((it == bi.end() ? 0 : it->second) + pu) / (na[a] + 1.0);
            b0 -= std::log2(pu); b1 -= std::log2(pb); nch += g_sym_len[b];
        }
        printf("counting baselines (validation, bits/char): no context %.3f, previous token %.3f\n", b0 / nch, b1 / nch);
    }
    auto code = [&](size_t i) { return seq[i]; };

    if (tree_out) {
        std::vector<long> counts(classes, 0);
        for (size_t i = 0; i < tr_end; ++i) ++counts[code(i)];
        build_tree(counts);
        double depth = 0;
        for (int c = 0; c < classes; ++c) depth += (double)counts[c] / tr_end * g_paths[c].size();
        g_tree_exact = true;
        printf("output: Huffman tree, %d nodes (neurons), %.2f decisions per token on average, exact path votes weighted by size\n",
               classes - 1, depth);
    }
    const int input_bits = geti("ebits", 512);
    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };

    // ---------------------------------------------------------------- the transformer
    //
    // Self-attention from binary parts only, per position t of a window of
    // S = warm + T tokens (causal: t sees positions 0..t):
    //   x_t     = token code (learned embedding)                    (first block)
    //   q,k,v   = sign(Wq x), sign(Wk x), sign(Wv x)                binary vectors per head
    //   s(t,u)  = q_t . k_u + rel[t - u]                            XNOR-popcount + learned distance score
    //   w_u     = 2^(wlev-1 - (s_max - s_u) / atau), 0 when under   a shift-based softmax
    //   a_t[b]  = sign( sum_u w_u * (2 v_u[b] - 1) )                weighted majority of values
    //   h_t     = sign(H [x_t ; a_t])                               the block output
    //   the next block, and the output, read [h_t ; token code].
    // Training (no BPTT, every position in parallel): the output's votes at t >= warm
    // go back through H; votes on a_t go to the attended values v_u in proportion to
    // w_u, and the scores get the softmax gradient p_u * (alignment_u - mean), which
    // trains q, k and the distance scores.
    const bool codes_out = !tree_out;
    const int ad = geti("adim", 256), nblk = std::max(1, geti("blocks", 2));
    const int nh = std::max(1, geti("heads", 4));
    if (ad % nh) { fprintf(stderr, "adim must be a multiple of heads\n"); return 1; }
    const int dh = ad / nh;                                    // q/k/v bits per head
    // Scores of random dh-bit vectors spread like sqrt(dh), so the attention
    // temperature shrinks with the head size: 8 at 256 bits.
    // diag_atau=N: diagnostic override of the attention softmax step (weights halve every N score points)
    // diag_tieqk=N: heads 0..N-1 of every block take q and k from one layer (Wq), and a
    // position does not read itself. diag_bind=N: the last N heads of every block are
    // binding heads (model.hpp, bind_attend): no q/k/v, the pair (token u-1, token u)
    // bound by XOR of fixed token codes, read with the code of token t-1.
    const uint32_t tiemask = (uint32_t)((1u << std::max(0, std::min(nh, geti("diag_tieqk", 0)))) - 1);
    const int nbind = std::max(0, std::min(nh, geti("diag_bind", 0)));
    const uint32_t bindmask = (uint32_t)(((1u << nbind) - 1) << (nh - nbind));
    if (tiemask & bindmask) { fprintf(stderr, "diag_tieqk and diag_bind overlap: %d heads\n", nh); return 1; }
    if (tiemask) printf("diag_tieqk: heads 1..%d of every block take q and k from one layer\n", __builtin_popcount(tiemask));
    if (bindmask) printf("diag_bind: heads %d..%d of every block are binding heads\n", nh - nbind + 1, nh);
    auto tied_h = [&](int h) { return (tiemask >> h) & 1; };
    auto bind_h = [&](int h) { return (bindmask >> h) & 1; };
    const int atau = opt.count("diag_atau") ? std::max(1, geti("diag_atau", 4))
                                           : std::max(1, (int)std::lround(8.0 * std::sqrt((double)dh / 256)));
    const int wlev = 8;                                        // attention weight levels: 2^7 .. 2^0
    const bool aoff = geti("diag_noattn", 0) != 0;            // diagnostic: attention output fixed at 0
    // Learned token embeddings. Each token's code (input_bits bits, starting from a
    // random code) is a row of a table trained like weights: every place the code is
    // read (q/k/v/mixing of each block, the output) votes on its bits; each bit has a
    // saturating counter that steps toward the batch's summed vote, and the bit flips
    // when the counter crosses zero. The first embfix bits stay at their random start.
    const int embfix = std::min(64, input_bits);
    const int adiag = std::max(0, geti("diag_attn", 0));       // diagnostic: attention report windows
    const int prof = geti("diag_time", 0);                     // diagnostic: where the training time goes
    // diag_memo=1: memorisation test. Reports the training loss at its own best temperature and keeps
    // the last epoch's model rather than the best on validation (on random text, validation never improves).
    const bool memo = geti("diag_memo", 0) != 0;
    const int dm = hidden, S = warm + T;
    const int ofan = dm + input_bits;                          // the tree reads [h ; token code]
    const int mtrain = 128;                                    // the tree's training m (temperature)
    // out=codes: the last layer outputs D = input_bits integers y (its pre-activations,
    // not their signs). Token c scores s_c = sum_b y_b * (+1 if bit b of c's code is
    // set, else -1) + bias_c, and P(c) = softmax(s / otemp) over all tokens. The codes
    // are the output codes (separate from the embeddings). Training follows the
    // cross-entropy gradient: y_b is pushed toward (the true token's bit - the
    // probability-weighted mean bit), each code by (1[true] - P_c) * y_b, each bias by
    // (1[true] - P_c). omlp=N puts a hidden layer of N binary neurons before it, and
    // the last layer reads [mlp ; h ; token code]. The read-out temperature is chosen
    // on validation.
    const int omlp = codes_out ? std::max(0, geti("omlp", 1024)) : 0;
    // diag_headout=1: the output layer also reads the last block's head outputs (a shortcut
    // around H and the MLPs, like a residual stream for the heads); its votes on them join
    // the votes on the heads from H.
    const bool headout = codes_out && omlp && geti("diag_headout", 0);
    const int D = input_bits, pin = omlp + dm + input_bits + (headout ? ad : 0);
    const double otemp = std::sqrt((double)D * pin), oblr = 0.02;
    std::vector<double> temps;                                 // read-out temperatures tried; [6] = training
    for (double f : {0.125, 0.177, 0.25, 0.354, 0.5, 0.707, 1.0, 1.414, 2.0}) temps.push_back(f * otemp);
    auto xin = [&](int l) { return l == 0 ? input_bits : dm + input_bits; };
    // Token shift: the mixing layer H of block l reads [x_t ; heads ; x_{t-1}], the block's
    // input at this position and at the one before (RWKV's token shift). Attention then need
    // not spend a head on the previous position, and that position arrives whole.
    auto hin = [&](int l) { return 2 * xin(l) + ad; };
    const double resid = std::max(0.0, std::stod(get("resid", "0")));
    const bool gate = geti("gate", 0) != 0;
    g_bits.build(ofan, mtrain);

    // Each head has its own q/k/v layers (dh outputs each).
    // bmlp(l): block l has its own MLP pair F1, F2 (every block but the last, whose MLP
    // is model.mlp with the output layer as its second layer).
    auto bmlp = [&](int l) { return omlp > 0 && l < nblk - 1; };
    struct ABlock { std::vector<BinaryLinear> Wq, Wk, Wv; BinaryLinear H, F1, F2;
                    int sH = 0, sF = 0;          // shortcut weights (resid=): H keeps the input stream, F2 keeps H's output
                    BinaryLinear G = BinaryLinear(1, 1); };   // gate=1: one bit per head from the block's input
    struct ANet { std::vector<ABlock> b; BinaryLinear out; std::vector<std::vector<std::vector<int>>> rel; std::vector<BitVec> emb;
                  BinaryLinear mlp; std::vector<int64_t> obias;
                  std::vector<int16_t> ecode;      // the output codes as +-1, Dp per token (rebuilt when they change)
                  std::vector<BitVec> ocode; };    // out=codes: the output codes (separate from emb)
    ANet model{{}, codes_out ? BinaryLinear(pin, D) : BinaryLinear(ofan, classes - 1), {}, {},
               omlp ? BinaryLinear(dm + input_bits, omlp) : BinaryLinear(1, 1), {}, {}, {}};
    for (int l = 0; l < nblk; ++l) {
        ABlock blk{{}, {}, {}, BinaryLinear(hin(l), dm),
                   bmlp(l) ? BinaryLinear(dm + input_bits, omlp) : BinaryLinear(1, 1),
                   bmlp(l) ? BinaryLinear(omlp + dm + input_bits, dm) : BinaryLinear(1, 1)};
        for (int h = 0; h < nh; ++h) {
            const uint32_t hs = (uint32_t)h * 1000;
            blk.Wq.emplace_back(xin(l), dh); blk.Wq.back().randomize(seed * 11 + l * 4 + 1 + hs);
            blk.Wk.emplace_back(xin(l), dh); blk.Wk.back().randomize(seed * 11 + l * 4 + 2 + hs);
            blk.Wv.emplace_back(xin(l), dh); blk.Wv.back().randomize(seed * 11 + l * 4 + 3 + hs);
        }
        blk.H.randomize(seed * 11 + l * 4 + 4);
        // Shortcuts (resid=S): the stream is the block's first dm input bits (the
        // previous block's output, or for the first block the token code, which needs
        // input_bits == dm); the MLP's shortcut is H's output.
        if (resid > 0) {
            if (l > 0 || input_bits == dm) blk.sH = (int)std::lround(resid * std::sqrt((double)hin(l)));
            if (bmlp(l)) blk.sF = (int)std::lround(resid * std::sqrt((double)(omlp + dm + input_bits)));
        }
        if (bmlp(l)) { blk.F1.randomize(seed * 13 + l * 8 + 1); blk.F2.randomize(seed * 13 + l * 8 + 2); }
        if (gate) { blk.G = BinaryLinear(xin(l), nh); blk.G.randomize(seed * 19 + l * 8 + 5); }   // thresholds 0: about half on
        model.b.push_back(std::move(blk));
    }
    model.out.randomize(seed * 5 + 4);
    // Learned relative-position scores (T5-style): each head adds rel[t - u] (integers,
    // in 1/8 score units, within +-64 units) to its scores; an entry moves one step by the
    // sign of the summed score votes of all pairs at its distance (see apply_rel).
    model.rel.assign(nblk, std::vector<std::vector<int>>(nh, std::vector<int>(S, 0)));
    if (omlp) model.mlp.randomize(seed * 17 + 3);
    if (codes_out) model.obias.assign(classes, 0);             // fixed point: 1/256 score units
    const std::vector<BitVec> rcodes = random_codes(classes, input_bits, seed * 31 + 7);
    model.emb = rcodes;
    // out=codes: tokens are scored against their own output codes, separate from the
    // embeddings the blocks read. Both start as the same random codes; the output codes
    // then learn only from the output's votes, the embeddings only from the blocks'.
    // (One shared table did much worse: 2.533 vs 2.387 bits/char on validation at
    // vocab=2048 ebits=512 blocks=2, mostly inside words.)
    const bool untie = codes_out;
    if (untie) model.ocode = rcodes;
    auto ocod = [&](const ANet& N, int c) -> const BitVec& { return untie ? N.ocode[c] : N.emb[c]; };
    const int Dp = (D + 15) & ~15;                             // a code's length in ecode
    auto build_codes_range = [&](ANet& N, int c0, int c1) {       // tokens [c0, c1); ecode sized
        for (int c = c0; c < c1; ++c)
            for (int b = 0; b < D; ++b) N.ecode[(size_t)c * Dp + b] = ocod(N, c).get(b) ? 1 : -1;
    };
    auto build_codes = [&](ANet& N) {
        N.ecode.assign((size_t)classes * Dp, 0);
        build_codes_range(N, 0, classes);
    };
    build_codes(model);
    std::vector<int8_t> ecnt((size_t)classes * input_bits);    // embedding counters: bit = counter >= 0
    for (int c = 0; c < classes; ++c)
        for (int b = 0; b < input_bits; ++b) ecnt[(size_t)c * input_bits + b] = model.emb[c].get(b) ? 0 : -1;
    std::vector<int8_t> ocnt;                                  // the output codes' counters
    if (untie) ocnt = ecnt;
    auto tokc = [&](const ANet& N, int c) -> const BitVec& { return N.emb[c]; };
    long params = 0;
    for (int l = 0; l < nblk; ++l) {
        params += 3L * xin(l) * ad + (long)hin(l) * dm;
        if (bmlp(l)) params += (long)(dm + input_bits) * omlp + (long)(omlp + dm + input_bits) * dm;
        if (gate) params += (long)xin(l) * nh;
    }
    params += codes_out ? (long)pin * D + (long)omlp * (dm + input_bits) : (long)ofan * (classes - 1);
    printf("attention: %d block(s), %d head(s) of %d bits (q/k/v %d bits in all), mixing %d, tau %d, learned relative-position scores, "
           "learned token embeddings of %d bits (%d fixed)%s | %.0fK weights (%.0f KB)\n",
           nblk, nh, dh, ad, dm, atau, input_bits, embfix, aoff ? " | DIAGNOSTIC: attention off" : "", params / 1000.0, params / 8192.0);

    const int nthreads = std::max(1, geti("threads", 1));
    SharedLinearConfig sc; sc.lr_shift = geti("lr", 0); sc.batch = std::max(1, geti("batch", 16)); sc.max_steps = S;
    const int batch = sc.batch;
    SharedLinearConfig so = sc; so.train_wrong = true; so.surrogate = false;
    so.thresholds = SharedThresholds::ErrorDriven; so.immediate = true; so.lr_shift = geti("olr", 1);
    // The tree's votes count by their size, 32 * P(wrong branch): a node is trained with
    // probability P(wrong branch) and its votes back are scaled by it (cross-entropy).
    so.weight_max = 32;
    // The gates: like a hidden layer, but each threshold moves the way the gate's votes
    // push it (as the output layer's do), not toward firing half the time: a gate that
    // helps most when it is mostly off can settle there.
    // diag_hthr0=1: the hidden layers' thresholds stay at 0 (no balancing). Balancing sets
    // each neuron's threshold by its firing over all positions; at a rare kind of position
    // (a query) the inputs can then push most neurons far from it, so they carry nothing there.
    if (geti("diag_hthr0", 0)) { sc.thresholds = SharedThresholds::None; printf("diag_hthr0: hidden thresholds fixed at 0\n"); }
    SharedLinearConfig sg = sc; sg.thresholds = SharedThresholds::ErrorDriven;
    SharedLinearConfig sco = so;                               // out=codes: integer outputs; every voted output
    if (codes_out) { sco.window_scale = 1e6; sco.weight_max = 64; }   // trains, with probability |vote|/64
    if (headout) printf("diag_headout: the output layer also reads the last block's %d head bits\n", ad);
    if (codes_out)
        printf("output: every token scored against its learned %s %d-bit code%s, per-token biases, training temperature %.0f\n",
               "(separate from the embeddings)", D, omlp ? (", MLP of " + std::to_string(omlp) + " hidden neurons in every block").c_str() : "", otemp);
    // Training sets: one per thread, each with its own trainers (vote counts, the
    // layers' transposed weights) and collected embedding / distance / bias votes.
    // Within a batch the weights are frozen; at its end every set's votes are added
    // up slot by slot and applied once (see the epoch loop).
    using TrainerPtr = std::unique_ptr<SharedLinearTrainer>;
    using Seq = std::vector<BitVec>;
    // Buffers a training sequence needs, kept from sequence to sequence (one set per
    // thread), so a sequence allocates almost nothing once they have their room.
    struct Scratch {
        std::vector<Seq> X, GB;                                    // [block][position]; GB: gate bits
        std::vector<std::vector<Seq>> Q, K, V, AH;                  // [block][head][position]
        std::vector<std::vector<std::vector<std::vector<int>>>> ACC;
        std::vector<std::vector<std::vector<std::vector<std::pair<int,int>>>>> W;
        std::vector<Votes> vh, vx, va, vq, vk, vv, vhd;             // [position]; vhd: the output's votes on the top heads
        std::vector<std::vector<Votes>> vxh;                        // [head][position]
        std::vector<std::vector<int64_t>> q64, k64;                 // [position]
        std::vector<std::pair<int,int>> nz;
        std::vector<int64_t> alw, gd, qtmp, kneg;                   // attention routing (see train_seq)
        std::vector<uint32_t> nzw;
        std::vector<Rng> hrs;
        BitVec heads, cat, cat1, m, cat2, zm, cat3;
        Votes vy, rest, vu, vm, vg;
        std::vector<double> sb, pb;
        std::vector<uint16_t> qv, s1;
        std::vector<int16_t> yv;
        std::vector<int> as, aacc;                                  // attention: scores, weighted sums
    };
    struct TrainSet { std::vector<std::vector<TrainerPtr>> tq, tk, tv; std::vector<TrainerPtr> th, tf1, tf2, tg; TrainerPtr tout, tmlp;
                      std::vector<std::vector<std::vector<int64_t>>> racc; std::vector<int64_t> eacc, obacc, oacc;   // oacc: the output codes' votes
                      std::vector<int32_t> oacc32;             // this set's output-code votes of the batch (sequence phase)
                      std::vector<uint8_t> edirty, odirty, onz;  // rows that may be nonzero: eacc, oacc32, oacc
                      Scratch sc;
                      double pt[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long pn = 0; };   // diag_time timers
    std::vector<TrainSet> sets(nthreads);
    for (auto& ts : sets) {
        ts.tq.resize(nblk); ts.tk.resize(nblk); ts.tv.resize(nblk);
        for (int l = 0; l < nblk; ++l) {
            for (int h = 0; h < nh; ++h) {
                ts.tq[l].emplace_back(new SharedLinearTrainer(model.b[l].Wq[h], sc));
                ts.tk[l].emplace_back(new SharedLinearTrainer(model.b[l].Wk[h], sc));
                ts.tv[l].emplace_back(new SharedLinearTrainer(model.b[l].Wv[h], sc));
            }
            ts.th.emplace_back(new SharedLinearTrainer(model.b[l].H, sc));
            if (gate) ts.tg.emplace_back(new SharedLinearTrainer(model.b[l].G, sg));
            if (bmlp(l)) {
                ts.tf1.emplace_back(new SharedLinearTrainer(model.b[l].F1, sc));
                ts.tf2.emplace_back(new SharedLinearTrainer(model.b[l].F2, sc));
            }
        }
        ts.tout.reset(new SharedLinearTrainer(model.out, codes_out ? sco : so));
        if (omlp) ts.tmlp.reset(new SharedLinearTrainer(model.mlp, sc));
        ts.racc.assign(nblk, std::vector<std::vector<int64_t>>(nh, std::vector<int64_t>(S, 0)));
        ts.eacc.assign((size_t)classes * input_bits, 0);
        if (untie && &ts == &sets[0]) ts.oacc.assign((size_t)classes * input_bits, 0);   // only set 0 keeps the int64 totals
        ts.edirty.assign(classes, 0); ts.odirty.assign(classes, 0); ts.onz.assign(classes, 0);
        if (untie) ts.oacc32.assign((size_t)classes * input_bits, 0);
        if (codes_out) ts.obacc.assign(classes, 0);
        Scratch& w = ts.sc;
        w.X.assign(nblk + 1, Seq(S)); w.GB.assign(nblk, Seq(S));
        w.Q.assign(nblk, std::vector<Seq>(nh, Seq(S))); w.K = w.Q; w.V = w.Q; w.AH = w.Q;
        w.ACC.assign(nblk, std::vector<std::vector<std::vector<int>>>(nh, std::vector<std::vector<int>>(S)));
        w.W.assign(nblk, std::vector<std::vector<std::vector<std::pair<int,int>>>>(nh, std::vector<std::vector<std::pair<int,int>>>(S)));
        for (auto* v : {&w.vh, &w.vx, &w.va, &w.vq, &w.vk, &w.vv, &w.vhd}) v->assign(S, Votes());
        w.vxh.assign(nh, std::vector<Votes>(S));
        w.q64.assign(S, {}); w.k64.assign(S, {});
        w.pb.assign(classes, 0.0); w.qv.assign(classes, 0); w.s1.assign((size_t)Dp, 0);
    }
    // Every trainer of a set, in a fixed order (the batch end merges them slot by slot).
    auto trainers_of = [&](TrainSet& ts) {
        std::vector<SharedLinearTrainer*> v;
        for (int l = 0; l < nblk; ++l) {
            for (int h = 0; h < nh; ++h) { v.push_back(ts.tq[l][h].get()); v.push_back(ts.tk[l][h].get()); v.push_back(ts.tv[l][h].get()); }
            v.push_back(ts.th[l].get());
            if (gate) v.push_back(ts.tg[l].get());
            if (bmlp(l)) { v.push_back(ts.tf1[l].get()); v.push_back(ts.tf2[l].get()); }
        }
        v.push_back(ts.tout.get());
        if (ts.tmlp) v.push_back(ts.tmlp.get());
        return v;
    };
    for (auto& ts : sets) for (auto* tr : trainers_of(ts)) tr->set_deferred(true, batch);
    // A gate's threshold is one number for every position, and its votes are mostly
    // noise (positive about half the time): it moves by the batch's mean change per
    // position, not per sequence. (Per sequence it took steps of ~10 against a gate
    // pre-activation spread of ~32, wandered, and left gates stuck at 0% or 100%.)
    if (gate) for (auto& ts : sets) for (auto& g : ts.tg) g->set_deferred(true, batch * T);
    if (resid > 0) {
        printf("shortcuts (resid=%g): mixing layers keep the block's input stream with weight", resid);
        for (int l = 0; l < nblk; ++l) printf(" %d", model.b[l].sH);
        printf("; block MLPs keep the mixing layer's output with weight");
        for (int l = 0; l < nblk; ++l) if (bmlp(l)) printf(" %d", model.b[l].sF);
        printf("%s\n", input_bits == dm ? "" : " (none for block 1: ebits differs from hidden)");
    }
    if (gate) printf("gates: one per head and position, from the block's input (%d gate bits per block); off = its bits count as 0 in the mixing layer\n", nh);
    printf("training: batches of %d sequences split over %d thread(s); weights frozen within a batch, all votes applied at its end\n",
           batch, nthreads);

    // x / 2^k rounded to nearest, the same both ways. (Votes were scaled with shifts,
    // x >> k, which round -0.3 to -1 but +0.3 to 0: about -0.5 per vote. On the
    // distance scores' votes that was 3x their true sum and pushed every score down;
    // on the head bits' and the values' votes it pushed toward 0 bits.)
    auto rdiv2 = [](int64_t x, int k) -> int64_t {
        const int64_t h = (int64_t)1 << (k - 1);
        return x >= 0 ? (x + h) >> k : -((-x + h) >> k);
    };
    auto hamm = [](const BitVec& a, const BitVec& b) { return xor_popcount(a.words.data(), b.words.data(), (int)a.words.size()); };
    // One head over one window: d-bit q/k/v; wrow[t] = attended (u, w).
    auto attn_mix = [&](const std::vector<BitVec>& q, const std::vector<BitVec>& k,
                        const std::vector<BitVec>& v, int n, int d, const int* rel, std::vector<BitVec>& a,
                        std::vector<std::vector<std::pair<int,int>>>* wrow, std::vector<std::vector<int>>* accout,
                        std::vector<int>& s, std::vector<int>& acc, bool selfmask = false) {
        if (aoff) { for (int t = 0; t < n; ++t) { a[t].reset(d); if (wrow) (*wrow)[t].clear(); if (accout) (*accout)[t].assign(d, 0); } return; }
        s.resize(n);
        acc.resize(d);
        for (int t = 0; t < n; ++t) {
            int smax = INT32_MIN;
            const int umax = t;
            for (int u = 0; u <= umax; ++u) {
                s[u] = d - 2 * hamm(q[t], k[u]);
                if (rel) s[u] += __atomic_load_n(&rel[t - u], __ATOMIC_RELAXED) >> 3;
                if (selfmask && u == t && t > 0) s[u] = INT32_MIN / 2;
                smax = std::max(smax, s[u]);
            }
            std::fill(acc.begin(), acc.end(), 0);
            if (wrow) (*wrow)[t].clear();
            for (int u = 0; u <= umax; ++u) {
                if (selfmask && u == t && t > 0) continue;
                const int e = (smax - s[u]) / atau;
                if (e >= wlev) continue;
                const int w = 1 << (wlev - 1 - e);
                if (wrow) (*wrow)[t].push_back({u, w});
                for (int b = 0; b < d; ++b) acc[b] += v[u].get(b) ? w : -w;
            }
            a[t].reset(d);
            for (int b = 0; b < d; ++b) if (acc[b] >= 0) a[t].set(b, true);
            if (accout) (*accout)[t] = acc;
        }
    };
    // A binding head (diag_bind; the same as model.hpp's bind_attend): token codes are
    // dh bits of the embedding, slice h.
    auto bind_mix = [&](const ANet& N, const std::vector<int>& cs, int h, int n, std::vector<BitVec>& a, std::vector<int>& acc) {
        const int off = (h * dh) % D;
        acc.resize(dh);
        auto bit = [&](int u, int b) { return N.emb[cs[u]].get(off + b); };
        for (int t = 0; t < n; ++t) {
            a[t].reset(dh);
            if (t < 2) continue;
            std::fill(acc.begin(), acc.end(), 0);
            for (int u = t - 1; u >= 1; --u) {
                const int e = (t - 1 - u) / tfm::kBindTau;
                if (e >= wlev) break;
                const int wt = 1 << (wlev - 1 - e);
                for (int b = 0; b < dh; ++b) acc[b] += (bit(u, b) ^ bit(u - 1, b) ^ bit(t - 1, b)) ? wt : -wt;
            }
            for (int b = 0; b < dh; ++b) if (acc[b] >= 0) a[t].set(b, true);
        }
    };
    // The heads' outputs side by side: ad bits.
    auto join_heads = [&](BitVec& a, const std::vector<std::vector<BitVec>>& ah, int t) {
        if (nh == 1) { a = ah[0][t]; return; }
        a.reset(ad);
        for (int h = 0; h < nh; ++h)
            for (int b = 0; b < dh; ++b) if (ah[h][t].get(b)) a.set(h * dh + b, true);
    };
    // Gates: the heads whose gate bit is off output all zeros (a), and the mixing
    // layer's inputs from them count as 0 (z, over [block input ; heads], xin bits first).
    auto gate_heads = [&](BitVec& a, BitVec& z, int xinl, const BitVec& g) {
        z.reset(2 * xinl + ad);                                  // [x_t ; heads ; x_{t-1}]: only heads are masked
        for (int h = 0; h < nh; ++h)
            if (!g.get(h)) for (int b = h * dh; b < (h + 1) * dh; ++b) { a.set(b, false); z.set(xinl + b, true); }
    };
    // f(h) for every head, one after another (the threads already split the batch).
    auto run_heads = [&](const std::function<void(int)>& f) { for (int h = 0; h < nh; ++h) f(h); };
    // Plain forward (for evaluation and sampling): out preacts per position.
    auto relp = [](const ANet& N, int l, int h) -> const int* { return N.rel[l][h].data(); };
    // Buffers for fwd, kept by each caller from window to window.
    struct FwdScratch { Seq x, q, k, v, g; std::vector<Seq> ah; BitVec heads, cat, cat1, xprev, xcur, hb, m, u, cat2, f2, zm, cat3; std::vector<int> as, aacc;
                        std::vector<long> gon; long gn = 0; };   // gates: positions on, per block and head; positions seen
    auto fwd = [&](const ANet& N, const std::vector<int>& cs, std::vector<std::vector<int>>& opre, FwdScratch& f) {
        const int n = (int)cs.size();
        for (Seq* z : {&f.x, &f.q, &f.k, &f.v, &f.g}) z->resize(n);
        f.ah.resize(nh);
        for (auto& z : f.ah) z.resize(n);
        for (int t = 0; t < n; ++t) f.x[t] = tokc(N, cs[t]);
        if (gate) { f.gon.resize((size_t)nblk * nh, 0); f.gn += n; }
        for (int l = 0; l < nblk; ++l) {
            if (gate)
                for (int t = 0; t < n; ++t) {
                    N.b[l].G.forward_into(f.x[t], f.g[t]);
                    for (int h = 0; h < nh; ++h) f.gon[(size_t)l * nh + h] += f.g[t].get(h);
                }
            for (int h = 0; h < nh; ++h) {
                if (bind_h(h)) { bind_mix(N, cs, h, n, f.ah[h], f.aacc); continue; }
                for (int t = 0; t < n; ++t) {
                    N.b[l].Wq[h].forward_into(f.x[t], f.q[t]);
                    if (tied_h(h)) f.k[t] = f.q[t]; else N.b[l].Wk[h].forward_into(f.x[t], f.k[t]);
                    N.b[l].Wv[h].forward_into(f.x[t], f.v[t]);
                }
                attn_mix(f.q, f.k, f.v, n, dh, relp(N, l, h), f.ah[h], nullptr, nullptr, f.as, f.aacc, tied_h(h));
            }
            for (int t = 0; t < n; ++t) {
                if (t > 0) std::swap(f.xprev, f.xcur);             // f.xprev: block input at t-1 (at t = 0, x_0 itself)
                f.xcur = f.x[t];
                join_heads(f.heads, f.ah, t);
                if (gate) gate_heads(f.heads, f.zm, xin(l), f.g[t]);
                concat_into(f.cat1, f.x[t], f.heads);
                concat_into(f.cat, f.cat1, t > 0 ? f.xprev : f.xcur);
                if (gate) N.b[l].H.forward_masked_into(f.cat, f.zm, N.b[l].sH ? &f.x[t] : nullptr, N.b[l].sH, f.hb);
                else if (N.b[l].sH) N.b[l].H.forward_skip_into(f.cat, f.x[t], N.b[l].sH, f.hb);
                else N.b[l].H.forward_into(f.cat, f.hb);
                if (!bmlp(l)) { concat_into(f.x[t], f.hb, tokc(N, cs[t])); continue; }
                concat_into(f.m, f.hb, tokc(N, cs[t]));         // the block's MLP, with a skip around it
                N.b[l].F1.forward_into(f.m, f.u);
                concat_into(f.cat2, f.u, f.m);
                if (N.b[l].sF) N.b[l].F2.forward_skip_into(f.cat2, f.m, N.b[l].sF, f.f2);
                else N.b[l].F2.forward_into(f.cat2, f.f2);
                concat_into(f.x[t], f.f2, tokc(N, cs[t]));
            }
        }
        const int nout = codes_out ? D : classes - 1;
        opre.resize(n);
        for (int t = 0; t < n; ++t) {
            opre[t].resize(nout);
            const BitVec* in = &f.x[t];
            if (omlp) { N.mlp.forward_into(f.x[t], f.u); concat_into(f.cat2, f.u, f.x[t]); in = &f.cat2; }
            if (headout) { join_heads(f.heads, f.ah, t); concat_into(f.cat3, *in, f.heads); in = &f.cat3; }
            for (int b = 0; b < nout; ++b) opre[t][b] = N.out.preact(b, *in);
        }
    };
    // out=codes: the score of every token for prediction y:
    // s_c = sum_b y_b * (+1 if bit b of c's code is set, else -1) + bias_c,
    // a dot product with the token's row of ecode, 16 values per instruction.
    auto score_all = [&](const ANet& N, const std::vector<int>& y, std::vector<double>& s, std::vector<int16_t>& yv) {
        yv.assign((size_t)Dp, 0);
        for (int b = 0; b < D; ++b) {
            if (y[b] > 32767 || y[b] < -32767) { fprintf(stderr, "output out of int16 range\n"); std::abort(); }
            yv[b] = (int16_t)y[b];
        }
        s.resize(classes);
        for (int c = 0; c < classes; ++c)
            s[c] = (double)dot16(&N.ecode[(size_t)c * Dp], yv.data(), Dp) + (N.obias.empty() ? 0.0 : N.obias[c] / 256.0);
    };
    // s1_b = sum of q_c over the tokens c whose code has bit b set (b < Dp), in 16-bit
    // lanes: the caller keeps the sum of all q_c below 2^16, so nothing overflows.
    auto mean_code = [&](const ANet& N, const uint16_t* q, uint16_t* s1) {
        std::fill(s1, s1 + Dp, (uint16_t)0);
        for (int c = 0; c < classes; ++c) {
            if (!q[c]) continue;
            const int16_t* e = &N.ecode[(size_t)c * Dp];
#if defined(__AVX2__)
            const __m256i qq = _mm256_set1_epi16((short)q[c]), zero = _mm256_setzero_si256();
            for (int b = 0; b < Dp; b += 16) {
                const __m256i set = _mm256_cmpgt_epi16(_mm256_loadu_si256((const __m256i*)(e + b)), zero);
                const __m256i a = _mm256_loadu_si256((const __m256i*)(s1 + b));
                _mm256_storeu_si256((__m256i*)(s1 + b), _mm256_add_epi16(a, _mm256_and_si256(set, qq)));
            }
#else
            for (int b = 0; b < Dp; ++b) if (e[b] > 0) s1[b] = (uint16_t)(s1[b] + q[c]);
#endif
        }
    };
    // Accuracy and bits/char at every read-out temperature on [from, to).
    struct CodesEval { double acc; std::vector<double> bpc; std::vector<double> gate_on; };   // gate_on: share of positions, per block and head
    auto eval_codes = [&](const ANet& N, size_t from, size_t to) {
        std::vector<size_t> bases;
        for (size_t base = from; base + S + 1 <= to; base += S) bases.push_back(base);
        const int nw = (int)bases.size(), K = (int)temps.size();
        std::atomic<int> next{0};
        std::mutex mu;
        long ok = 0, n = 0; double nch = 0; std::vector<double> bits(K, 0.0);
        std::vector<long> gon((size_t)nblk * nh, 0); long gn = 0;
        auto work = [&] {
            std::vector<int> cs2(S);
            std::vector<std::vector<int>> opre;
            std::vector<double> sb, ex;
            std::vector<int16_t> yv;
            FwdScratch fs;
            long myok = 0, myn = 0; double mych = 0; std::vector<double> mybits(K, 0.0);
            for (int wi; (wi = next.fetch_add(1)) < nw; ) {
                for (int p = 0; p < S; ++p) cs2[p] = code(bases[wi] + p);
                fwd(N, cs2, opre, fs);
                for (int p = warm; p < S; ++p) {
                    const int lab = code(bases[wi] + p + 1);
                    score_all(N, opre[p], sb, yv);
                    int arg = 0;
                    for (int c = 1; c < classes; ++c) if (sb[c] > sb[arg]) arg = c;
                    myok += arg == lab; ++myn;
                    mych += g_sym_len[lab];
                    for (int k = 0; k < K; ++k) {
                        double z = 0;
                        ex.resize(classes);
                        exp_shifted(sb.data(), classes, sb[arg], temps[k], ex.data());
                        for (int c = 0; c < classes; ++c) z += ex[c];
                        mybits[k] -= ((sb[lab] - sb[arg]) / temps[k] - std::log(z)) / std::log(2.0);
                    }
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            ok += myok; n += myn; nch += mych;
            for (int k = 0; k < K; ++k) bits[k] += mybits[k];
            for (size_t i = 0; i < fs.gon.size(); ++i) gon[i] += fs.gon[i];
            gn += fs.gn;
        };
        const int nthr = nthreads;
        if (nthr == 1) work();
        else {
            std::vector<std::thread> pool;
            for (int w = 0; w < nthr; ++w) pool.emplace_back(work);
            for (auto& t2 : pool) t2.join();
        }
        CodesEval r{100.0 * ok / std::max(1L, n), std::vector<double>(K), {}};
        for (int k = 0; k < K; ++k) r.bpc[k] = bits[k] / nch;
        if (gate) for (long g : gon) r.gate_on.push_back((double)g / std::max(1L, gn));
        return r;
    };
    // Accuracy on [from, to) in windows of S; predictions from position `warm` on.
    // Windows are independent, so with threads=N they are split over N threads;
    // the result is identical at any thread count.
    auto eval_set = [&](const ANet& N, size_t from, size_t to,
                        std::vector<std::vector<int>>* pres, std::vector<int>* labels) {
        std::vector<size_t> bases;
        for (size_t base = from; base + S + 1 <= to; base += S) bases.push_back(base);
        const int nw = (int)bases.size(), per = S - warm;
        if (pres) { pres->assign((size_t)nw * per, {}); labels->assign((size_t)nw * per, 0); }
        std::atomic<int> next{0}; std::atomic<long> ok{0};
        auto work = [&] {
            std::vector<int> cs2(S);
            std::vector<std::vector<int>> opre;
            FwdScratch fs;
            long myok = 0;
            for (int wi; (wi = next.fetch_add(1)) < nw; ) {
                const size_t base = bases[wi];
                for (int p = 0; p < S; ++p) cs2[p] = code(base + p);
                fwd(N, cs2, opre, fs);
                for (int p = warm; p < S; ++p) {
                    myok += tree_predict(opre[p], classes, nullptr) == code(base + p + 1);
                    if (pres) { (*pres)[(size_t)wi * per + p - warm] = opre[p]; (*labels)[(size_t)wi * per + p - warm] = code(base + p + 1); }
                }
            }
            ok.fetch_add(myok);
        };
        const int nthr = nthreads;
        if (nthr == 1) work();
        else {
            std::vector<std::thread> pool;
            for (int w = 0; w < nthr; ++w) pool.emplace_back(work);
            for (auto& t2 : pool) t2.join();
        }
        return 100.0 * ok.load() / ((long)nw * per);
    };
    auto best_m_of = [&](const std::vector<std::vector<int>>& pres, const std::vector<int>& labels) {
        std::pair<double,int> bm{1e30, mtrain};
        for (int mm : {1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,576}) {
            g_bits.build(ofan, mm);
            const double b = tree_bpc(pres, labels, g_bits);
            if (b < bm.first) bm = {b, mm};
        }
        g_bits.build(ofan, mtrain);
        return bm;
    };
    auto any = [](const Votes& v) { for (int x : v) if (x) return true; return false; };
    // Where do the heads of the first block look? Share of attention weight by
    // distance back, and the effective number of attended positions
    // (sum w)^2 / sum w^2, over the first `adiag` validation windows.
    auto attn_report = [&](const ANet& N) {
        const int nb = 7; const char* lab[nb] = {"0", "1", "2", "3", "4-7", "8-15", "16+"};
        auto bucket = [](int d) { return d < 4 ? d : d < 8 ? 4 : d < 16 ? 5 : 6; };
        std::vector<std::vector<double>> mass(nh, std::vector<double>(nb, 0.0));
        std::vector<double> eff(nh, 0.0); long cnt = 0;
        std::vector<BitVec> x(S), q(S), k(S), v(S), a(S);
        std::vector<std::vector<std::pair<int,int>>> wr(S);
        std::vector<int> as, aacc;
        for (int wi = 0; wi < adiag && tr_end + (size_t)(wi + 1) * S + 1 <= va_end; ++wi) {
            const size_t base = tr_end + (size_t)wi * S;
            for (int t = 0; t < S; ++t) x[t] = tokc(N, code(base + t));
            for (int h = 0; h < nh; ++h) {
                for (int t = 0; t < S; ++t) { q[t] = N.b[0].Wq[h](x[t]); k[t] = N.b[0].Wk[h](x[t]); v[t] = N.b[0].Wv[h](x[t]); }
                attn_mix(q, k, v, S, dh, relp(N, 0, h), a, &wr, nullptr, as, aacc);
                for (int t = warm; t < S; ++t) {
                    double sw = 0, sw2 = 0;
                    for (auto& uw : wr[t]) { sw += uw.second; sw2 += (double)uw.second * uw.second; }
                    if (sw <= 0) continue;
                    for (auto& uw : wr[t]) mass[h][bucket(t - uw.first)] += uw.second / sw;
                    eff[h] += sw * sw / sw2;
                }
            }
            cnt += S - warm;
        }
        if (!cnt) return;
        for (int h = 0; h < nh; ++h) {
            printf("    head %d looks back:", h);
            for (int i = 0; i < nb; ++i) printf(" %s:%2.0f%%", lab[i], 100.0 * mass[h][i] / cnt);
            printf(" | ~%.1f positions", eff[h] / cnt);
            printf(" | learned score by distance:");
            for (int d : {0, 1, 2, 3, 4, 8, 16, 32, 64}) if (d < S) printf(" %d:%+.0f", d, N.rel[0][h][d] / 8.0);
            printf("\n");
        }
    };

    // diag_time=1: seconds spent in each part of a training sequence.
    static const char* const kProfName[8] = {"forward", "score", "softmax", "mean code", "votes", "output backward", "network backward", "updates"};
    auto pnow = [] { return std::chrono::steady_clock::now(); };
    auto psec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    auto print_prof = [&](const double* pt, long n, const char* what) {
        double tot = 0; for (int i = 0; i < 8; ++i) tot += pt[i];
        printf("  time %s: %.1f ms/sequence over %ld sequences |", what, 1000.0 * tot / std::max(1L, n), n);
        for (int i = 0; i < 8; ++i) printf(" %s %.1f%s", kProfName[i], 1000.0 * pt[i] / std::max(1L, n), i < 7 ? "," : "");
        printf(" (ms/sequence)\n");
        fflush(stdout);
    };

    std::mutex relmu;
    // Batch-end updates of the embedding table and the relative-position scores
    // from a set's collected votes (which are then cleared).
    // apply_emb does tokens [c0, c1), so threads can share the table at the batch end
    // (nothing else reads or writes it then).
    auto apply_emb = [&](TrainSet& ts, int c0, int c1) {
        for (int c = c0; c < c1; ++c) {
            if (ts.edirty[c])
            for (int b = embfix; b < input_bits; ++b) {
                int64_t& a = ts.eacc[(size_t)c * input_bits + b];
                if (!a) continue;
                int8_t& k = ecnt[(size_t)c * input_bits + b];
                const bool was = k >= 0;
                k = (int8_t)std::max(-8, std::min(7, k + (a > 0 ? 1 : -1)));
                if ((k >= 0) != was) __atomic_fetch_xor(&model.emb[c].words[b >> 5], 1u << (b & 31), __ATOMIC_RELAXED);
                a = 0;
            }
            if (untie && ts.onz[c])                                // the output codes, by the same rule
                for (int b = embfix; b < input_bits; ++b) {
                    int64_t& a = ts.oacc[(size_t)c * input_bits + b];
                    if (!a) continue;
                    int8_t& k = ocnt[(size_t)c * input_bits + b];
                    const bool was = k >= 0;
                    k = (int8_t)std::max(-8, std::min(7, k + (a > 0 ? 1 : -1)));
                    if ((k >= 0) != was) model.ocode[c].words[b >> 5] ^= 1u << (b & 31);
                    a = 0;
                }
            ts.edirty[c] = 0; ts.onz[c] = 0;                       // (bits below embfix are never read)
        }
    };
    // A distance score moves one step (1/8 score unit) by the sign of its summed votes.
    // (Heads once locked onto their own position under this rule; the cause was the
    // votes' rounding toward -inf, since fixed by symmetric rounding. A step scaled by
    // the share of agreeing votes instead kept the scores near 0: no head learned to
    // read the previous token, and attention added a third as much.)
    auto apply_rel = [&](TrainSet& ts) {
        std::lock_guard<std::mutex> lk(relmu);
        for (int l = 0; l < nblk; ++l)
            for (int h = 0; h < nh; ++h)
                for (int d = 0; d < S; ++d) {
                    int64_t& a = ts.racc[l][h][d];
                    if (!a) continue;
                    int& b = model.rel[l][h][d];
                    __atomic_store_n(&b, std::max(-512, std::min(512, b + (a > 0 ? 1 : -1))), __ATOMIC_RELAXED);
                    a = 0;
                }
    };

    // One training sequence: forward every position, then route votes back.
    // Every buffer comes from the set's Scratch; vote vectors are cleared (empty =
    // no votes) rather than freed, so their room is reused by the next sequence.
    // The votes a shortcut carries down are added to the votes the layer itself sends
    // to the same bits, rescaled to the same mean size. Unscaled they were 50-200x
    // larger (votes from the output layer are weighted by size, a hidden layer's are
    // +-1 counts), so every block learned only what the output layer wanted from the
    // final stream and nothing of what the next block needed: the blocks became
    // redundant and each mattered less (resid=1, 3 blocks, 40 epochs: 2.341 vs 2.294).
    auto add_shortcut_votes = [&](Votes& dst, const Votes& src) {
        double ad = 0, as = 0;
        for (int i = 0; i < dm; ++i) { ad += std::abs((double)dst[i]); as += std::abs((double)src[i]); }
        if (as == 0) return;
        const double k = ad > 0 ? ad / as : dm / as;               // no own votes: +-1 units
        for (int i = 0; i < dm; ++i) dst[i] += (decltype(+dst[i]))std::lround(src[i] * k);
    };
    auto train_seq = [&](TrainSet& ts, const std::vector<int>& cs, const std::vector<int>& lab, Rng& trng) {
        auto pa = pnow();
        auto ptick = [&](int i) { if (!prof) return; const auto n2 = pnow(); ts.pt[i] += psec(pa, n2); pa = n2; };
        Scratch& w = ts.sc;
        // Each head draws from its own generator (with one head, the sequence's).
        w.hrs.clear();
        for (int h = 0; h < nh && nh > 1; ++h) w.hrs.emplace_back(((uint64_t)trng.next() << 32) | trng.next());
        auto hrng = [&](int h) -> Rng& { return nh == 1 ? trng : w.hrs[h]; };

        for (int l = 0; l < nblk; ++l) {
            for (int h = 0; h < nh; ++h) { ts.tq[l][h]->begin_sequence(); ts.tk[l][h]->begin_sequence(); ts.tv[l][h]->begin_sequence(); }
            ts.th[l]->begin_sequence();
            if (gate) ts.tg[l]->begin_sequence();
            if (bmlp(l)) { ts.tf1[l]->begin_sequence(); ts.tf2[l]->begin_sequence(); }
        }
        ts.tout->begin_sequence();
        if (ts.tmlp) ts.tmlp->begin_sequence();
        auto& X = w.X; auto& Q = w.Q; auto& K = w.K; auto& V = w.V; auto& AH = w.AH; auto& ACC = w.ACC; auto& W = w.W;
        for (int t = 0; t < S; ++t) X[0][t] = tokc(model, cs[t]);
        for (int l = 0; l < nblk; ++l) {
            run_heads([&](int h) {
                if (bind_h(h)) {                                 // nothing to train: no attended positions, no votes
                    bind_mix(model, cs, h, S, AH[l][h], w.aacc);
                    for (int t = 0; t < S; ++t) W[l][h][t].clear();
                    return;
                }
                for (int t = 0; t < S; ++t) {
                    Q[l][h][t] = ts.tq[l][h]->forward_step(X[l][t]);
                    K[l][h][t] = tied_h(h) ? Q[l][h][t] : ts.tk[l][h]->forward_step(X[l][t]);
                    V[l][h][t] = ts.tv[l][h]->forward_step(X[l][t]);
                }
                attn_mix(Q[l][h], K[l][h], V[l][h], S, dh, relp(model, l, h), AH[l][h], &W[l][h], &ACC[l][h], w.as, w.aacc, tied_h(h));
            });
            for (int t = 0; t < S; ++t) {
                join_heads(w.heads, AH[l], t);
                if (gate) { w.GB[l][t] = ts.tg[l]->forward_step(X[l][t]); gate_heads(w.heads, w.zm, xin(l), w.GB[l][t]); }
                concat_into(w.cat1, X[l][t], w.heads);
                concat_into(w.cat, w.cat1, X[l][t > 0 ? t - 1 : 0]);   // token shift
                const int sH = model.b[l].sH, sF = model.b[l].sF;
                const BitVec& hb = ts.th[l]->forward_step(w.cat, sH ? &X[l][t] : nullptr, sH, gate ? &w.zm : nullptr, &trng);
                if (!bmlp(l)) { concat_into(X[l + 1][t], hb, tokc(model, cs[t])); continue; }
                concat_into(w.m, hb, tokc(model, cs[t]));          // the block's MLP, with a skip around it
                concat_into(w.cat2, ts.tf1[l]->forward_step(w.m), w.m);
                concat_into(X[l + 1][t], ts.tf2[l]->forward_step(w.cat2, sF ? &w.m : nullptr, sF), tokc(model, cs[t]));
            }
        }
        for (int t = 0; t < S; ++t) {
            if (omlp) {
                concat_into(w.cat2, ts.tmlp->forward_step(X[nblk][t]), X[nblk][t]);
                if (headout) { join_heads(w.heads, AH[nblk - 1], t); concat_into(w.cat3, w.cat2, w.heads); ts.tout->forward_step(w.cat3); }
                else ts.tout->forward_step(w.cat2);
            }
            else ts.tout->forward_step(X[nblk][t]);
        }
        std::vector<double>& sb = w.sb;
        std::vector<double>& pb = w.pb;
        std::vector<uint16_t>& qv = w.qv;
        std::vector<uint16_t>& s1 = w.s1;
        ptick(0);

        std::vector<Votes>& vh = w.vh;                             // votes on h of the top block
        for (auto& v : vh) v.clear();
        if (headout) for (auto& v : w.vhd) v.clear();
        for (int t = S - 1; t >= warm; --t) {
            if (codes_out) {
                const std::vector<int>& y = ts.tout->preacts(t);
                ptick(5);                                          // the previous position's backward
                score_all(model, y, sb, w.yv);
                ptick(1);
                double mx = sb[0];
                for (double v : sb) mx = std::max(mx, v);
                double z = 0;
                exp_shifted(sb.data(), classes, mx, otemp, pb.data());
                for (int c = 0; c < classes; ++c) z += pb[c];
                for (int c = 0; c < classes; ++c) pb[c] /= z;
                ptick(2);
                // The mean code under the model, in fixed point: q_c = P_c in units of 2^-15,
                // Q = sum of q_c, s1_b = sum of q_c over the tokens whose bit b is set, so the
                // mean of bit b is s1_b / Q. All integers (s1_b <= Q < 2^16), exact on any machine.
                long Qs = 0;
                for (int c = 0; c < classes; ++c) { qv[c] = (uint16_t)iround(pb[c] * 32768.0); Qs += qv[c]; }
                mean_code(model, qv.data(), s1.data());
                ptick(3);
                const BitVec& et = ocod(model, lab[t]);
                Votes& vy = w.vy;                                  // 64 * (true bit - mean bit), rounded
                vy.resize(D);
                for (int b = 0; b < D; ++b) {
                    const long num = 64 * ((et.get(b) ? Qs : 0) - (long)s1[b]);
                    vy[b] = (int)(num >= 0 ? (2 * num + Qs) / (2 * Qs) : -((-2 * num + Qs) / (2 * Qs)));
                }
                for (int c = 0; c < classes; ++c) {
                    const double d = (c == lab[t] ? 1.0 : 0.0) - pb[c];
                    if (std::fabs(d) >= 1e-3) {                    // the output side's votes on the codes
                        if (untie) { add_rounded32(&ts.oacc32[(size_t)c * input_bits], d, y.data(), D); ts.odirty[c] = 1; }
                        else { add_rounded(&ts.eacc[(size_t)c * input_bits], d, y.data(), D); ts.edirty[c] = 1; }
                    }
                    if (std::fabs(d) >= 1e-4) ts.obacc[c] += iround(256.0 * oblr * otemp * d);
                }
                ptick(4);
                const Votes& vin = ts.tout->backward_step(t, vy, trng);
                Votes& rest = w.rest;
                rest.assign(vin.begin() + omlp, vin.begin() + omlp + dm + input_bits);
                if (headout) w.vhd[t].assign(vin.begin() + omlp + dm + input_bits, vin.end());
                if (omlp) {
                    w.vu.assign(vin.begin(), vin.begin() + omlp);
                    if (any(w.vu)) {
                        const Votes& v2 = ts.tmlp->backward_step(t, w.vu, trng);
                        for (size_t i = 0; i < rest.size(); ++i) rest[i] += v2[i];
                    }
                }
                vh[t].assign(rest.begin(), rest.begin() + dm);
                for (int b = 0; b < input_bits; ++b) ts.eacc[(size_t)cs[t] * input_bits + b] += rest[dm + b];
                continue;
            }
            const Votes vo = tree_votes(ts.tout->preacts(t), classes, lab[t], trng);
            const Votes& vin = ts.tout->backward_step(t, vo, trng);
            vh[t].assign(vin.begin(), vin.begin() + dm);
            for (int b = 0; b < input_bits; ++b) ts.eacc[(size_t)cs[t] * input_bits + b] += vin[dm + b];
        }
        ptick(5);
        for (int l = nblk - 1; l >= 0; --l) {
            std::vector<Votes>& vx = w.vx;
            std::vector<Votes>& va = w.va;
            for (int t = 0; t < S; ++t) { vx[t].clear(); va[t].clear(); }
            for (int t = 0; t < S; ++t) {
                if (vh[t].empty() || !any(vh[t])) continue;
                const Votes& vin = ts.th[l]->backward_step(t, vh[t], trng);
                if (vx[t].empty()) vx[t].assign(vin.begin(), vin.begin() + xin(l));
                else for (int i = 0; i < xin(l); ++i) vx[t][i] += vin[i];
                va[t].assign(vin.begin() + xin(l), vin.begin() + xin(l) + ad);
                {                                                  // token shift: votes on x_{t-1}
                    const int tp = t > 0 ? t - 1 : 0;
                    if (vx[tp].empty()) vx[tp].assign(xin(l), 0);
                    for (int i = 0; i < xin(l); ++i) vx[tp][i] += vin[xin(l) + ad + i];
                }
                if (model.b[l].sH) add_shortcut_votes(vx[t], vh[t]);   // the shortcut: straight to the input stream
                if (gate) {
                    // Gate h's vote: on, the head's bits add +-1 each to the mixing layer
                    // instead of nothing, so its vote is the sum of the votes on its bits,
                    // each with the sign of the bit attention gives (computed whether the
                    // gate is on or off: attention always runs in training). Its votes on
                    // the block input join the others.
                    Votes& vg = w.vg;
                    vg.assign(nh, 0);
                    bool gany = false;
                    for (int h = 0; h < nh; ++h) {
                        const BitVec& a = AH[l][h][t];
                        int sum = 0;
                        for (int b = 0; b < dh; ++b) sum += a.get(b) ? va[t][h * dh + b] : -va[t][h * dh + b];
                        vg[h] = sum; gany |= sum != 0;
                    }
                    if (gany) {
                        const Votes& gin = ts.tg[l]->backward_step(t, vg, trng);
                        for (int i = 0; i < xin(l); ++i) vx[t][i] += gin[i];
                    }
                }
            }
            if (headout && l == nblk - 1)                          // the output's votes on the heads (diag_headout)
                for (int t = 0; t < S; ++t) {
                    if (w.vhd[t].empty()) continue;
                    if (va[t].empty()) va[t].assign(ad, 0);
                    for (int i = 0; i < ad; ++i) va[t][i] += w.vhd[t][i];
                }
            // Each head routes the votes on its slice of a_t to its own q/k/v
            // and collects the votes on the block input in its own buffer.
            auto& vxh = w.vxh;
            for (auto& vv0 : vxh) for (auto& v : vv0) v.clear();
            run_heads([&](int h) {
                Rng& r = hrng(h);
                if (aoff) return;
                const Seq &Qh = Q[l][h], &Kh = K[l][h], &Vh = V[l][h];
                const auto& Wh = W[l][h];
                std::vector<Votes>& vq = w.vq;
                std::vector<Votes>& vk = w.vk;
                std::vector<Votes>& vv = w.vv;
                auto& q64 = w.q64;
                auto& k64 = w.k64;
                for (int t = 0; t < S; ++t) { vq[t].clear(); vk[t].clear(); vv[t].clear(); q64[t].clear(); k64[t].clear(); }
                // The same integer sums as bit-by-bit loops, over set bits only:
                //   a_u = sum over voted bits b of (v_u[b] ? g_b : -g_b) = 2 * (g over v_u's set bits) - G
                //   q_t[i] = sum over u of (k_u[i] ? s_u : -s_u) = 2 * (s_u over k_u's set bits) - sum s_u
                //   k_u[i] += (q_t[i] ? s : -s): 2s on q_t's set bits, and -s (kneg) applied at the end.
                auto& gd = w.gd; auto& qtmp = w.qtmp; auto& kneg = w.kneg; auto& nzw = w.nzw;
                gd.assign(dh, 0); kneg.assign(S, 0);
                const int dw = (dh + 31) / 32;
                for (int t = 0; t < S; ++t) {
                    if (va[t].empty() || Wh[t].empty()) continue;
                    if (gate && !w.GB[l][t].get(h)) continue;         // gated off: this output was not used
                    // A bit of a_t can only change if its weighted majority is close:
                    // count each vote by sech^2(acc / sqrt(sum w^2)).
                    const auto& acc = ACC[l][h][t];
                    int64_t w2 = 0;
                    for (auto& uw : Wh[t]) w2 += (int64_t)uw.second * uw.second;
                    const uint32_t gs = surrogate_scale(std::max(1, (int)std::lround(std::sqrt((double)w2))));
                    auto& nz = w.nz;                               // (bit, vote * flippability)
                    nz.clear();
                    for (int b = 0; b < dh; ++b) {
                        const int vb = va[t][h * dh + b];
                        if (!vb) continue;
                        const int gv = (int)rdiv2((int64_t)vb * surrogate_g(acc[b], gs), 12);
                        if (gv) nz.push_back({b, gv});
                    }
                    if (nz.empty()) continue;
                    nzw.assign(dw, 0u);
                    int64_t G = 0;
                    for (auto& bv : nz) { gd[bv.first] = bv.second; G += bv.second; nzw[bv.first >> 5] |= 1u << (bv.first & 31); }
                    auto& alw = w.alw;
                    alw.resize(Wh[t].size());
                    int64_t wsum = 0, waln = 0;
                    for (size_t j = 0; j < Wh[t].size(); ++j) {
                        const int u = Wh[t][j].first, wt = Wh[t][j].second;
                        int64_t on = 0;
                        for (int q = 0; q < dw; ++q)
                            for (uint32_t m = Vh[u].words[q] & nzw[q]; m; m &= m - 1) on += gd[q * 32 + __builtin_ctz(m)];
                        const int64_t a2 = 2 * on - G;
                        alw[j] = a2; wsum += wt; waln += (int64_t)wt * a2;
                        if (vv[u].empty()) vv[u].assign(dh, 0);
                        for (auto& bv : nz) vv[u][bv.first] += (int)rdiv2((int64_t)bv.second * wt, 4);
                    }
                    for (auto& bv : nz) gd[bv.first] = 0;
                    const int64_t mean = wsum ? waln / wsum : 0;
                    int64_t ssum = 0;
                    bool qany = false;
                    qtmp.assign(dh, 0);
                    for (size_t j = 0; j < Wh[t].size(); ++j) {
                        const int u = Wh[t][j].first;
                        // ~ p_u (a_u - mean). The distance scores sum it unscaled; q and k get it /128.
                        const int64_t raw = (int64_t)Wh[t][j].second * (alw[j] - mean);
                        if (!raw) continue;
                        ts.racc[l][h][t - u] += raw;
                        const int64_t sv = rdiv2(raw, 7);
                        if (!sv) continue;
                        qany = true;
                        ssum += sv;
                        for (int q = 0; q < dw; ++q)
                            for (uint32_t m = Kh[u].words[q]; m; m &= m - 1) qtmp[q * 32 + __builtin_ctz(m)] += sv;
                        if (k64[u].empty()) k64[u].assign(dh, 0);
                        kneg[u] += sv;
                        for (int q = 0; q < dw; ++q)
                            for (uint32_t m = Qh[t].words[q]; m; m &= m - 1) k64[u][q * 32 + __builtin_ctz(m)] += 2 * sv;
                    }
                    if (qany) {
                        q64[t].resize(dh);
                        for (int i = 0; i < dh; ++i) q64[t][i] = 2 * qtmp[i] - ssum;
                    }
                }
                for (int u = 0; u < S; ++u)
                    if (!k64[u].empty() && kneg[u]) for (int i = 0; i < dh; ++i) k64[u][i] -= kneg[u];
                auto to_votes = [](const std::vector<int64_t>& a64, Votes& v2) {
                    v2.resize(a64.size());
                    for (size_t i = 0; i < a64.size(); ++i) v2[i] = (int)std::max<int64_t>(-(1 << 30), std::min<int64_t>(1 << 30, a64[i]));
                };
                for (int t = 0; t < S; ++t) {
                    if (!q64[t].empty()) to_votes(q64[t], vq[t]);
                    if (!k64[t].empty()) to_votes(k64[t], vk[t]);
                }
                auto back_add = [&](SharedLinearTrainer& tr, int t, Votes& v2) {
                    if (v2.empty() || !any(v2)) return;
                    const Votes& vin = tr.backward_step(t, v2, r);
                    if (vxh[h][t].empty()) vxh[h][t].assign(xin(l), 0);
                    for (int i = 0; i < xin(l); ++i) vxh[h][t][i] += vin[i];
                };
                if (tied_h(h))                                  // k_t is q_t: its votes go to the one layer
                    for (int t = 0; t < S; ++t) {
                        if (vk[t].empty()) continue;
                        if (vq[t].empty()) vq[t].assign(dh, 0);
                        for (int i = 0; i < dh; ++i) vq[t][i] += vk[t][i];
                        vk[t].clear();
                    }
                for (int t = 0; t < S; ++t) {
                    back_add(*ts.tq[l][h], t, vq[t]); back_add(*ts.tk[l][h], t, vk[t]);
                    back_add(*ts.tv[l][h], t, vv[t]);
                }
            });
            for (int h = 0; h < nh; ++h)                        // merge, in head order
                for (int t = 0; t < S; ++t) {
                    if (vxh[h][t].empty()) continue;
                    if (vx[t].empty()) vx[t].assign(xin(l), 0);
                    for (int i = 0; i < xin(l); ++i) vx[t][i] += vxh[h][t][i];
                }
            for (int t = 0; t < S; ++t) {                      // the token-code part of this block's input
                if (vx[t].empty()) continue;
                const int off = l == 0 ? 0 : dm;
                for (int b = 0; b < input_bits; ++b) ts.eacc[(size_t)cs[t] * input_bits + b] += vx[t][off + b];
            }
            if (l > 0)
                for (int t = 0; t < S; ++t) {
                    if (vx[t].empty()) vh[t].clear();
                    else vh[t].assign(vx[t].begin(), vx[t].begin() + dm);
                    if (!bmlp(l - 1) || vh[t].empty() || !any(vh[t])) continue;
                    // Through the previous block's MLP: F2 reads [u ; m], F1 reads m = [h ; code].
                    const Votes& vin = ts.tf2[l - 1]->backward_step(t, vh[t], trng);
                    Votes& vm = w.vm;
                    vm.assign(vin.begin() + omlp, vin.end());
                    w.vu.assign(vin.begin(), vin.begin() + omlp);
                    if (any(w.vu)) {
                        const Votes& v1 = ts.tf1[l - 1]->backward_step(t, w.vu, trng);
                        for (size_t i = 0; i < vm.size(); ++i) vm[i] += v1[i];
                    }
                    if (model.b[l - 1].sF) add_shortcut_votes(vm, vh[t]);  // the shortcut: straight to H's output
                    for (int b = 0; b < input_bits; ++b) ts.eacc[(size_t)cs[t] * input_bits + b] += vm[dm + b];
                    vh[t].assign(vm.begin(), vm.begin() + dm);
                }
        }
        ptick(6);
        for (int l = 0; l < nblk; ++l) {
            for (int h = 0; h < nh; ++h) { ts.tq[l][h]->end_sequence(hrng(h)); ts.tk[l][h]->end_sequence(hrng(h)); ts.tv[l][h]->end_sequence(hrng(h)); }
            ts.th[l]->end_sequence(trng);
            if (gate) ts.tg[l]->end_sequence(trng);
            if (bmlp(l)) { ts.tf1[l]->end_sequence(trng); ts.tf2[l]->end_sequence(trng); }
        }
        ts.tout->end_sequence(trng);
        if (ts.tmlp) ts.tmlp->end_sequence(trng);
        if (prof) {
            ptick(7);
            ++ts.pn;
            if (&ts == &sets[0] && ts.pn == 50) print_prof(ts.pt, ts.pn, "for the first 50 sequences (one thread)");
        }
    };

    // Epochs.
    ANet best = model;
    double best_sel = -1e30; int best_epoch = 0;
    const long spe = opt.count("diag_seqs") ? std::max(1, geti("diag_seqs", 1)) : (long)(tr_end / T);
    if (opt.count("diag_seqs")) printf("DIAGNOSTIC: %ld training sequences per epoch instead of %ld\n", spe, (long)(tr_end / T));
    fflush(stdout);
    // A sequence's random stream depends only on (seed, epoch, its index), so which
    // thread trains it does not matter.
    auto mix = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31);
    };
    ThreadPool pool(nthreads);
    // The batch-end merge's tasks: every layer in row ranges of 64 (whole words of the
    // transposed copies, so tasks never share a word).
    std::vector<std::vector<SharedLinearTrainer*>> tw;
    for (auto& ts : sets) tw.push_back(trainers_of(ts));
    // The other sets read set 0's transposed and +-1 copies (frozen within a batch).
    for (int w = 1; w < nthreads; ++w)
        for (size_t j = 0; j < tw[0].size(); ++j) tw[w][j]->share_from(*tw[0][j]);
    std::vector<std::vector<SharedLinearTrainer*>> tslot(tw[0].size());   // [slot][set]
    for (size_t j = 0; j < tw[0].size(); ++j)
        for (int w = 0; w < nthreads; ++w) tslot[j].push_back(tw[w][j]);
    struct MergeTask { int slot, r0, r1; };
    std::vector<MergeTask> mtasks;
    for (size_t j = 0; j < tw[0].size(); ++j)
        for (int r0 = 0; r0 < tw[0][j]->outputs(); r0 += 64)
            mtasks.push_back({(int)j, r0, std::min(r0 + 64, tw[0][j]->outputs())});
    double longest = 0, last_end = 0;
    double bwall[4] = {0, 0, 0, 0};                            // diag_time: wall time of the batch phases
    double rate = 1.0;                                         // step-size schedule: this batch's factor
    double credit = 0.0;                                       // the tables step whenever this reaches 1
    const long bpe = (spe + batch - 1) / batch;                // batches per epoch
    const std::string schedk = get("sched", "linear");
    std::unique_ptr<Schedule> sched;
    if (schedk == "linear") sched = std::make_unique<LinearToZero>(bpe, epochs);
    else if (schedk == "wsd") sched = std::make_unique<StableCooldown>(bpe, epochs, geti("patience", 4));
    else { fprintf(stderr, "sched must be linear or wsd\n"); return 1; }
    // Each counter step happens with probability rate / 2^lr (in 1/256 units, at least 1).
    auto set_rates = [&] {
        const uint32_t pc = (uint32_t)std::lround(256.0 * rate / (1 << sc.lr_shift));
        const uint32_t po = (uint32_t)std::lround(256.0 * rate / (1 << so.lr_shift));
        for (auto& ts : sets) {
            for (int l = 0; l < nblk; ++l) {
                for (int h = 0; h < nh; ++h) { ts.tq[l][h]->set_rate(pc); ts.tk[l][h]->set_rate(pc); ts.tv[l][h]->set_rate(pc); }
                ts.th[l]->set_rate(pc);
                if (gate) ts.tg[l]->set_rate(pc);
                if (bmlp(l)) { ts.tf1[l]->set_rate(pc); ts.tf2[l]->set_rate(pc); }
            }
            ts.tout->set_rate(po);
            if (ts.tmlp) ts.tmlp->set_rate(pc);
        }
    };
    for (int e = 1; !sched->done(); ++e) {
        printf("  %s\n", sched->status().c_str());
        const double tr_t0 = elapsed();
        auto run_one = [&](TrainSet& ts, long s, std::vector<int>& cs2, std::vector<int>& lab2) {
            Rng srng(mix(((uint64_t)seed << 40) ^ ((uint64_t)e << 24) ^ (uint64_t)s));
            const size_t start = srng.below((uint32_t)(tr_end - S - 1));
            for (int p = 0; p < S; ++p) { cs2[p] = code(start + p); lab2[p] = code(start + p + 1); }
            for (int p = 0; p < S; ++p) ts.edirty[cs2[p]] = 1;   // the votes on its tokens' embeddings
            train_seq(ts, cs2, lab2, srng);
        };
        std::vector<std::vector<int>> csw(nthreads, std::vector<int>(S)), labw = csw;
        for (long done = 0; done < spe; ) {
            // One batch: its sequences split over the threads, against frozen weights.
            // Block w uses set w (one thread at a time) and takes the batch's next
            // sequence whenever it is free, so faster cores do more of them. Which set
            // trains which sequence does not change the result: the sets' votes are
            // added up at the batch's end. The pool's threads live for the whole run.
            const long g = std::min<long>(batch, spe - done);
            rate = sched->rate();                              // the schedule's factor for this batch
            sched->step();
            set_rates();
            const int nw = (int)std::min<long>(nthreads, g);
            const auto gb0 = pnow();
            std::atomic<long> next{0};
            pool.for_each_block(nw, 1, [&](int w, int) {
                for (long i; (i = next.fetch_add(1)) < g; ) run_one(sets[w], done + i, csw[w], labw[w]);
            });
            done += g;
            // Batch end, on all threads: (1) count every set's votes from its sequence
            // records and apply them, a range of rows of one layer per task; each row
            // draws from its own random stream (seeded by the batch, the layer and the
            // row), so the result does not depend on the threads; (2) the token tables,
            // a range of tokens per task. The other sets share set 0's updated copies.
            const auto gp0 = pnow();
            if (prof) bwall[0] += psec(gb0, gp0);
            const uint64_t bseed = mix(((uint64_t)seed << 40) ^ ((uint64_t)e << 24) ^ (uint64_t)done ^ 0xA5A5A5ull << 48);
            pool.for_each_block((int)mtasks.size(), 1, [&](int b0, int) {
                const MergeTask& mt = mtasks[b0];
                SharedLinearTrainer* m = tw[0][mt.slot];
                for (int w = 1; w < nthreads; ++w) m->absorb_rows(*tw[w][mt.slot], mt.r0, mt.r1);
                m->apply_deferred_rows(true, mix(bseed + 0x632BE59BD9B4E019ull * (uint64_t)(mt.slot + 1)), mt.r0, mt.r1,
                                       tslot[mt.slot].data(), nthreads);
            });
            const auto gp1 = pnow();
            if (prof) bwall[1] += psec(gp0, gp1);
            for (size_t j = 0; j < tw[0].size(); ++j) {
                for (int w = 1; w < nthreads; ++w) tw[0][j]->absorb_stats(*tw[w][j]);
                for (int w = 0; w < nthreads; ++w) tw[w][j]->end_batch(true);
            }
            for (int w = 1; w < nthreads; ++w) {
                for (int l = 0; l < nblk; ++l) for (int h = 0; h < nh; ++h) for (int d = 0; d < S; ++d) {
                    sets[0].racc[l][h][d] += sets[w].racc[l][h][d]; sets[w].racc[l][h][d] = 0;
                }
                if (codes_out) for (int c = 0; c < classes; ++c) { sets[0].obacc[c] += sets[w].obacc[c]; sets[w].obacc[c] = 0; }
            }
            if (codes_out)                                     // the biases: the mean change per sequence
                for (int c = 0; c < classes; ++c) { model.obias[c] += iround((double)sets[0].obacc[c] / batch * rate); sets[0].obacc[c] = 0; }
            const auto gp2 = pnow();
            if (prof) bwall[2] += psec(gp1, gp2);
            credit += rate;
            const bool tables = credit >= 1.0 - 1e-9;          // the tables: one step every 1/rate batches
            if (tables) credit -= 1.0;
            pool.for_each_block(classes, 64, [&](int c0, int c1) {
                for (int w = 1; w < nthreads; ++w)                 // embedding votes, added up per token range
                    for (int c = c0; c < c1; ++c) {                // (only the rows a set may have touched)
                        if (sets[w].edirty[c]) {
                            int64_t* a0 = &sets[0].eacc[(size_t)c * input_bits];
                            int64_t* aw = &sets[w].eacc[(size_t)c * input_bits];
                            for (int q = 0; q < input_bits; ++q) { a0[q] += aw[q]; aw[q] = 0; }
                            sets[w].edirty[c] = 0; sets[0].edirty[c] = 1;
                        }
                    }
                if (untie)                                         // output-code votes: every set's batch, set 0's too
                    for (int w = 0; w < nthreads; ++w)
                        for (int c = c0; c < c1; ++c) {
                            if (!sets[w].odirty[c]) continue;
                            int64_t* o0 = &sets[0].oacc[(size_t)c * input_bits];
                            int32_t* ow = &sets[w].oacc32[(size_t)c * input_bits];
                            for (int q = 0; q < input_bits; ++q) { o0[q] += ow[q]; ow[q] = 0; }
                            sets[w].odirty[c] = 0; sets[0].onz[c] = 1;
                        }
                if (tables) { apply_emb(sets[0], c0, c1); build_codes_range(model, c0, c1); }
            });
            if (tables) apply_rel(sets[0]);
            if (prof) { sets[0].pt[7] += psec(gp0, pnow()); bwall[3] += psec(gp2, pnow()); }
        }
        const double tr_t1 = elapsed();
        auto prof_epoch = [&](double ev_s) {
            if (!prof) return;
            double pt[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long n = 0;
            for (auto& ts : sets) { for (int i = 0; i < 8; ++i) { pt[i] += ts.pt[i]; ts.pt[i] = 0; } n += ts.pn; ts.pn = 0; }
            print_prof(pt, n, "this epoch (summed over threads)");
            printf("  epoch wall time: training %.0fs, evaluation %.0fs | training wall time: sequences %.1fs, batch end: layers %.1fs, other %.1fs, tables %.1fs\n",
                   tr_t1 - tr_t0, ev_s, bwall[0], bwall[1], bwall[2], bwall[3]);
            for (double& b : bwall) b = 0;
            fflush(stdout);
        };
        if (codes_out) {
            const auto ev = eval_codes(model, tr_end, va_end);
            int bk = 0;
            for (int k = 1; k < (int)temps.size(); ++k) if (ev.bpc[k] < ev.bpc[bk]) bk = k;
            const auto evt = eval_codes(model, 0, std::min<size_t>(50000, tr_end));
            const bool imp = memo || -ev.bpc[bk] > best_sel;
            if (imp) { best_sel = std::max(best_sel, -ev.bpc[bk]); best = model; best_epoch = e; }
            sched->epoch_end(ev.bpc[bk]);
            const double ep_len = elapsed() - last_end; last_end = elapsed(); longest = std::max(longest, ep_len);
            const long left = (long)(sched->epochs_left() * elapsed() / std::max(1, e));
            printf("epoch %2d: val %.2f%% | train %.2f%% | val %.3f bits/char (%.3f at the best temperature, %.3gx; train %.3f) | %.0fs | left ~%ldh%02ldm%s\n",
                   e, ev.acc, evt.acc, ev.bpc[6], ev.bpc[bk], temps[bk] / otemp, evt.bpc[bk], elapsed(), left / 3600, left % 3600 / 60, imp ? "  *best" : "");
            if (memo) {
                int tk = 0;
                for (int k = 1; k < (int)temps.size(); ++k) if (evt.bpc[k] < evt.bpc[tk]) tk = k;
                printf("  memo: training text (first 50000 tokens) %.4f bits/char at %.3gx the training temperature\n", evt.bpc[tk], temps[tk] / otemp);
            }
            if (gate) {
                printf("  gates on (share of validation positions), per block:");
                for (int l = 0; l < nblk; ++l) {
                    printf(" %s", l ? "|" : "");
                    for (int h = 0; h < nh; ++h) printf(" %.0f%%", 100 * ev.gate_on[(size_t)l * nh + h]);
                }
                printf("\n");
            }
            prof_epoch(elapsed() - tr_t1);
            if (adiag > 0 && !aoff) attn_report(model);
            fflush(stdout);
            continue;
        }
        std::vector<std::vector<int>> pres; std::vector<int> labels;
        const double va = eval_set(model, tr_end, va_end, &pres, &labels);
        std::vector<std::vector<int>> tpres; std::vector<int> tlabels;
        const double tr = eval_set(model, 0, std::min<size_t>(50000, tr_end), &tpres, &tlabels);
        const double own = tree_bpc(pres, labels, g_bits);
        const auto bm = best_m_of(pres, labels);
        g_bits.build(ofan, bm.second);                     // training text, at the same read-out m
        const double trbpc = tree_bpc(tpres, tlabels, g_bits);
        g_bits.build(ofan, mtrain);
        const bool imp = -bm.first > best_sel;
        if (imp) { best_sel = -bm.first; best = model; best_epoch = e; }
        sched->epoch_end(bm.first);
        const double ep_len = elapsed() - last_end; last_end = elapsed(); longest = std::max(longest, ep_len);
        const long left = (long)(sched->epochs_left() * elapsed() / std::max(1, e));
        printf("epoch %2d: val %.2f%% | train %.2f%% | val %.3f bits/char (%.3f at the best m = %d; train %.3f) | %.0fs | left ~%ldh%02ldm%s\n",
               e, va, tr, own, bm.first, bm.second, trbpc, elapsed(), left / 3600, left % 3600 / 60, imp ? "  *best" : "");
        prof_epoch(elapsed() - tr_t1);
        if (adiag > 0 && !aoff) attn_report(model);
        fflush(stdout);
    }

    // Final report on the best model.
    std::vector<std::vector<int>> pres; std::vector<int> labels;
    int read_m = mtrain, read_k = 6;
    if (codes_out) {
        const auto ev = eval_codes(best, tr_end, va_end);
        for (int k = 0; k < (int)temps.size(); ++k) if (ev.bpc[k] < ev.bpc[read_k]) read_k = k;
        printf("\nbest validation %.3f bits/char at epoch %d\nread-out temperature chosen on validation: %.0f (%.3gx the training temperature)\n",
               ev.bpc[read_k], best_epoch, temps[read_k], temps[read_k] / otemp);
        if (opt.count("save")) {
            tfm::Model sm;
            sm.classes = classes; sm.D = D; sm.dm = dm; sm.ad = ad; sm.nh = nh; sm.nblk = nblk; sm.omlp = omlp; sm.headout = headout;
            sm.S = S; sm.warm = warm; sm.atau = atau; sm.wlev = wlev;
            sm.read_temp = temps[read_k]; sm.train_temp = otemp;
            sm.bpe = bp;
            sm.emb = best.emb; sm.ocode = untie ? best.ocode : best.emb; sm.obias = best.obias; sm.rel = best.rel;
            for (int l = 0; l < nblk; ++l)
                sm.b.push_back({best.b[l].Wq, best.b[l].Wk, best.b[l].Wv, best.b[l].H, best.b[l].F1, best.b[l].F2, bmlp(l),
                                best.b[l].sH, best.b[l].sF, gate, best.b[l].G, true, tiemask, bindmask});
            sm.mlp = best.mlp; sm.out = best.out;
            const std::string path = get("save", "");
            if (tfm::save_model(path, sm)) printf("model saved to %s\n", path.c_str());
            else fprintf(stderr, "could not write %s\n", path.c_str());
        }
    } else {
        eval_set(best, tr_end, va_end, &pres, &labels);
        const auto bmv = best_m_of(pres, labels);
        read_m = bmv.second;
        printf("\nbest validation %.3f bits/char at epoch %d\nread-out m chosen on validation: %d\n", bmv.first, best_epoch, read_m);
    }
    // Learned embeddings: is the table a space where related tokens are close?
    // For the most frequent word tokens, their nearest tokens by Hamming distance
    // (random codes: every pair differs in about input_bits/2 bits).
    if (!best.emb.empty()) {
        std::vector<long> cnt(classes, 0);
        for (size_t i = 0; i < tr_end; ++i) ++cnt[code(i)];
        std::vector<int> order(classes);
        for (int c = 0; c < classes; ++c) order[c] = c;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        auto show = [&](int c) {
            std::string o = "'";
            for (char ch : sym_str[c]) o += ch == '\n' ? std::string("\\n") : std::string(1, ch);
            return o + "'";
        };
        const int lb = input_bits - embfix;                // learned bits; neighbours by these
        auto hd = [&](int a, int b) {
            int h = 0;
            for (int i = embfix; i < input_bits; ++i) h += best.emb[a].get(i) != best.emb[b].get(i);
            return h;
        };
        int changed = 0;
        for (int c = 0; c < classes; ++c)
            for (int b = embfix; b < input_bits; ++b) changed += best.emb[c].get(b) != rcodes[c].get(b);
        if (untie) {
            int och = 0, odiff = 0;
            for (int c = 0; c < classes; ++c)
                for (int b = embfix; b < input_bits; ++b) { och += best.ocode[c].get(b) != rcodes[c].get(b); odiff += best.ocode[c].get(b) != best.emb[c].get(b); }
            printf("\noutput codes: %.1f%% of the learned bits changed from the random start, %.1f%% differ from the token's embedding",
                   100.0 * och / ((double)classes * lb), 100.0 * odiff / ((double)classes * lb));
        }
        printf("\nlearned embeddings: %.1f%% of the learned bits changed from the random start; nearest tokens (learned bits apart, of %d):\n",
               100.0 * changed / ((double)classes * lb), lb);
        int shown = 0;
        for (int c : order) {
            bool word = false;
            for (char ch : sym_str[c]) if (std::isalpha((unsigned char)ch)) word = true;
            if (!word || sym_str[c].size() < 3) continue;
            std::vector<std::pair<int,int>> nb;
            for (int o = 0; o < classes; ++o) if (o != c) nb.push_back({hd(c, o), o});
            std::partial_sort(nb.begin(), nb.begin() + 6, nb.end());
            printf("  %-10s", show(c).c_str());
            for (int i = 0; i < 6; ++i) printf(" %s %d", show(nb[i].second).c_str(), nb[i].first);
            printf("\n");
            if (++shown == 20) break;
        }
    }
    if (codes_out) {
        const auto ev = eval_codes(best, va_end, seq.size());
        printf("  training temperature: TEST %.2f%%, %.3f bits/char\n  chosen temperature:   TEST %.2f%%, %.3f bits/char\n",
               ev.acc, ev.bpc[6], ev.acc, ev.bpc[read_k]);
    } else {
        const double test_acc12 = eval_set(best, va_end, seq.size(), &pres, &labels);
        const double test_own = tree_bpc(pres, labels, g_bits);
        g_bits.build(ofan, read_m);
        long ok = 0;
        for (size_t i = 0; i < pres.size(); ++i) ok += tree_predict(pres[i], classes, nullptr) == labels[i];
        const double test_accr = 100.0 * ok / pres.size(), test_bpcr = tree_bpc(pres, labels, g_bits);
        printf("  m = %3d: TEST %.2f%%, %.3f bits/char\n  m = %3d: TEST %.2f%%, %.3f bits/char\n",
               mtrain, test_acc12, test_own, read_m, test_accr, test_bpcr);
    }

    if (geti("sample", 0) > 0) {
        if (codes_out) printf("\n--- sample: random draws from the softmax at temperature %.0f (the first %d tokens are the prompt) ---\n", temps[read_k], S);
        else printf("\n--- sample: tree walk with random draws, m = %d (first %d chars are the prompt) ---\n", read_m, S);
        std::vector<int> ctx(S);
        for (int p = 0; p < S; ++p) ctx[p] = code(va_end + p);
        std::string outtxt; for (int p = 0; p < S; ++p) outtxt += sym_str[ctx[p]];
        std::vector<std::vector<int>> opre;
        FwdScratch fs;
        std::vector<int16_t> yv;
        for (int i = 0; i < geti("sample", 0); ++i) {
            fwd(best, ctx, opre, fs);
            int c = 0;
            if (codes_out) {
                std::vector<double> sb;
                score_all(best, opre.back(), sb, yv);
                double mx = sb[0];
                for (double v : sb) mx = std::max(mx, v);
                double z = 0;
                exp_shifted(sb.data(), classes, mx, temps[read_k], sb.data());
                for (double v : sb) z += v;
                double r = rng.next() / 4294967296.0 * z;
                for (c = 0; c < classes - 1 && (r -= sb[c]) > 0; ++c) {}
            } else c = tree_sample(opre.back(), rng);      // (opre already has the table applied)
            outtxt += sym_str[c];
            ctx.erase(ctx.begin()); ctx.push_back(c);
        }
        printf("%s\n---\n", outtxt.c_str());
    }
    return 0;
}
