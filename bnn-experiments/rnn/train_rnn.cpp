// Binary recurrent networks trained with votes (backpropagation through time).
//
// Build: from bnn-experiments/, see README.md
// Run:   ./train_rnn task=delay d=4
//        ./train_rnn task=text data=data/tinyshakespeare.txt hidden=512 epochs=20
//        ./train_rnn task=text data=data/tinyshakespeare.txt cell=window k=8 hidden=512
//
// Tasks:
//   delay   a stream of random symbols (0-9); at step t the network must output
//           the symbol it saw d steps earlier. Tests how far back in time the
//           training signal reaches (the "vanishing gradient" question).
//   text    next-character prediction. The text is split into train (first 90%),
//           validation (next 5%) and test (last 5%), in contiguous blocks.
//
// Options (defaults in brackets):
//   cell=rnn|gru|lstm|window  recurrent cell, or a fully connected network that sees
//                 only the last k characters (no memory beyond them) [rnn]
//   hidden=N      state bits (multiple of 32); hidden layer size for window [256]
//   epochs=N      [10]
//   batch=N       sequences per weight update [32]
//   lr=S          cell (and gate): each batch's nudge reaches a weight with
//                 probability 1/2^S [0]; 60 = frozen at random (a "reservoir")
//   cimm=0|1      cell updates right away instead of in batches (then lr ~3) [0]
//   olr=S         output layer learning rate [3]
//   oimm=0|1      output layer updates right away, like an ordinary layer [1]
//   bdiv=N        votes passed back through the cell to the previous state are
//                 divided by N (see recurrent_trainer.hpp) [4]
//   gth=error|balance|none  GRU gate thresholds: moved by its votes, kept firing
//                 about half the time, or fixed at their start [error]
//   oskip=0|1     the output layer also sees the current input symbol: it reads
//                 [state, x_t], so the state only has to carry the past [0]
//   cmax=C        LSTM: the cell counter runs from -C to +C [7]
//   fth=error|balance|none  LSTM forget-gate thresholds: moved by its votes, kept
//                 firing about half the time, or fixed at their start [error]
//   fkeep=K       LSTM forget gate starts at threshold -K * sqrt(fan-in): cells are
//                 mostly kept at first [1.0]
//   keep=K        GRU gate starts at threshold -K * sqrt(fan-in): most bits are
//                 kept at first [1.0]
//   seed=N        [1]
//   loss=sample   (with out=code) train the model to BE the distribution: each step
//                 draw one character from softmax(score / tau); if it isn't the true
//                 one, push the output bits where the two codes differ toward the
//                 true code. Model selection and reporting use bits per character.
//   tau=T         temperature for loss=sample [sqrt(output fan-in * obits)]
//   loss=bitsample (with out=code) stochastic output neurons: each output bit is the
//                 majority of m randomly picked inputs (a binomial draw); each step
//                 every bit is voted by (true bit - drawn bit). bits/char is measured
//                 on the code distribution these bits give (see BitTable)
//   ckpt=FILE     save the run after every epoch; if FILE exists, continue from it
//   stop_after=S  with ckpt: after an epoch, save and exit (code 3) if the next epoch
//                 and the final evaluation might not finish within S seconds
//   m=M           draws per output bit for loss=bitsample / per node for out=tree
//                 (the temperature) [12]
//   (the binary transformer is in transformer/train_transformer.cpp)
//   out=tree      the next character is a walk down a Huffman tree of stochastic
//                 neurons (one per internal node): exact probabilities, trained on
//                 the true path only; selection and reporting use bits/char
//   treeloss=draw|exact  with out=tree: vote on a path node only when one random
//                 draw disagrees with the true branch (draw, the default), or vote
//                 the expected gradient +-round(32*(1-q)) on every path node (exact):
//                 the same direction in expectation, but no draw noise, so the
//                 feedback into the recurrent state is denser and cleaner
//   loss=code|margin|softmax  class-code loss (push the right block on, every wrongly lit bit
//                 off), or multiclass margin loss on the block scores (push the
//                 right class up and only the best wrong class down, until the right
//                 one wins by `margin`), or sampled softmax (the label up, one class
//                 drawn from the model's own probabilities down: cross-entropy) [code]
//   margin=M      [0]
//   decode=bits|score  predict from the output bits (ties by score), or always the
//                 class with the highest score [score for text, bits for delay].
//                 With the class-code loss a block only lights up when its class
//                 is more likely than not, which is rare in text.
//   out=code|blocks  output a g_obits-bit code per symbol and pick the nearest code
//                 (Hamming loss), or 4 bits per symbol (class-code / margin /
//                 softmax losses) [code]
//   obits=N       bits of the output code [64]
//   ternary=D     ternary weights in every layer: 0 = binary; 1 .. 7 = a weight is zero
//                 while its counter is within 2^(7-D) of its flip point [0]
//   sparse=L      sparse ternary weights in batched layers (wbatch, the RNN cell): a
//                 weight is zero while its batch-averaged vote stays within +-L
//                 (proximal / soft-thresholding rule, shared_linear_trainer.hpp) [0]
//   rda=L         averaged-vote weights in batched layers (wbatch, the RNN cell): each
//                 weight is zero while the moving average of its batch votes stays
//                 within +-L, else the average's sign (shared_linear_trainer.hpp) [off]
//   rda_shift=S   the average moves 1/2^S of the way per batch [6]
//   input=dense|onehot  symbol codes: random dense patterns, or one-hot [dense]
//   ebits=N       bits per symbol with input=dense [64]
//   probe=0|1     after training, measure how big the votes on the state are,
//                 k steps before the only loss [1]
//   delay task:   d=N delay [8]; len=N steps with a loss per sequence [32];
//                 seqs=N sequences per epoch [2000]
//   text task:    data=FILE; T=N steps with a loss per sequence [64];
//                 warm=N steps before the first loss [16]; k=N window size [8];
//                 sample=N characters of generated text at the end [400];
//                 reset=0|1 evaluate like training: start from a zero state every
//                 warm+T characters and score after the first `warm` [1];
//                 tseqs=N training sequences per epoch [all of the text]

#include "binnet/binary_linear.hpp"
#include "binnet/class_code.hpp"
#include "binnet/recurrent.hpp"
#include "binnet/train/linear_trainer.hpp"
#include "binnet/train/recurrent_trainer.hpp"
#include "../common/tree_output.hpp"         // BitTable, the Huffman tree output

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

using namespace binnet;

// Input codes for symbols. One-hot leaves all but one bit at 0 (= -1) on every
// step, so a neuron's input is mostly a constant that every weight update shifts
// a lot. Dense random codes (each symbol a fixed random pattern, half the bits
// on) make every bit vary from symbol to symbol, like an embedding.
static std::vector<BitVec> g_codes;
static void make_codes(int symbols, int bits, bool dense, uint32_t seed) {
    g_codes.clear();
    Rng r(seed);
    for (int c = 0; c < symbols; ++c) {
        BitVec v(bits);
        if (!dense) v.set(c, true);
        else
            for (int b = 0; b < bits; ++b) v.set(b, r.next() & 1u);
        g_codes.push_back(v);
    }
}
static BitVec one_hot(int c, int) { return g_codes[c]; }

// A recurrent model: cell + output layer.
// Output as a code (out=code): the output layer has g_obits outputs, trained with
// the Hamming loss toward the next symbol's random code (its own code book,
// independent of the input codes). Prediction: the symbol whose code best
// matches the output, each bit weighted by its pre-activation:
//     score_c = sum over bits b of (code_c[b] ? +pre_b : -pre_b)
// Every output bit asks a roughly 50/50 question ("is the next symbol in this
// half of the alphabet?"), so no bit has to wait for one symbol to become
// more likely than not, as the 4-bits-per-class blocks do.
static bool g_out_code = false;
static int g_obits = 64;
static std::vector<BitVec> g_ocodes;
// Output as a binary tree (out=tree): see the tree section below.
static bool g_out_tree = false;
static int out_size(int classes) { return g_out_tree ? classes - 1 : g_out_code ? g_obits : classes * BITS_PER_CLASS; }
static int tree_predict(const std::vector<int>& pre, int classes, std::vector<long>* class_sum);

// The recurrent state: hidden bits, plus the cell counters for the LSTM.
struct RState {
    BitVec h;
    std::vector<int8_t> c;
};

struct RecModel {
    enum Kind { RNN, GRU, LSTM } kind;
    BinaryRNN rnn;
    BinaryGRU g;
    BinaryLSTM l;
    BinaryLinear out;
    bool skip;                    // the output layer reads [h, x]
    RecModel(Kind k, int hidden, int input, int classes, int cmax, bool out_skip)
        : kind(k), rnn(hidden, input), g(hidden, input), l(hidden, input, cmax),
          out(hidden + (out_skip ? input : 0), out_size(classes)), skip(out_skip) {}
    // What the output layer reads after a step that took input x.
    BitVec features(const RState& s, const BitVec& x) const { return skip ? concat_state(s.h, x) : s.h; }
    RState zero() const { return {BitVec(rnn.hidden), std::vector<int8_t>(rnn.hidden, 0)}; }
    void step(RState& s, const BitVec& x) const {
        if (kind == LSTM) l.step(s.h, s.c, x);
        else s.h = kind == GRU ? g.step(s.h, x) : rnn.step(s.h, x);
    }
    int hidden() const { return rnn.hidden; }

    // Weights and thresholds of every layer (for checkpoints).
    void save(std::ostream& o) const {
        for (const BinaryLinear* L : {&rnn.cell, &g.gate, &g.cand, &l.forget, &l.ingate, &l.cand, &out})
            for (int i = 0; i < L->out(); ++i) {
                o.write((const char*)L->row(i), (std::streamsize)(L->words_per_row() * sizeof(uint32_t)));
                const int16_t t = (int16_t)L->theta(i);
                o.write((const char*)&t, sizeof t);
            }
    }
    bool load(std::istream& is) {
        for (BinaryLinear* L : {&rnn.cell, &g.gate, &g.cand, &l.forget, &l.ingate, &l.cand, &out})
            for (int i = 0; i < L->out(); ++i) {
                is.read((char*)L->row(i), (std::streamsize)(L->words_per_row() * sizeof(uint32_t)));
                int16_t t = 0;
                is.read((char*)&t, sizeof t);
                L->set_theta(i, t);
            }
        return (bool)is;
    }
};

// Predicted class and the per-class score sums (for probabilities).
static int argmax_score(const std::vector<int>& scores, int classes);
static bool g_score_decode = false;   // loss=margin: predict the class with the highest score
static int predict(const BinaryLinear& out, const BitVec& h, int classes, std::vector<int>& scores, std::vector<long>* class_sum) {
    out.scores(h, scores.data());
    if (g_out_tree) return tree_predict(scores, classes, class_sum);
    if (g_out_code) {
        long best = 0; int arg = 0;
        for (int c = 0; c < classes; ++c) {
            long s = 0;
            const BitVec& code = g_ocodes[c];
            for (int b = 0; b < g_obits; ++b) s += code.get(b) ? scores[b] : -scores[b];
            if (class_sum) (*class_sum)[c] = s;
            if (c == 0 || s > best) { best = s; arg = c; }
        }
        return arg;
    }
    BitVec o = out(h);
    if (class_sum)
        for (int c = 0; c < classes; ++c) {
            long s = 0;
            for (int b = 0; b < BITS_PER_CLASS; ++b) s += scores[c * BITS_PER_CLASS + b];
            (*class_sum)[c] = s;
        }
    if (g_score_decode) return argmax_score(scores, classes);
    return decode_class_scored(o, scores.data(), classes);
}

// Multiclass margin loss on the class scores (sum of each block's pre-activations):
// if the label doesn't beat the best other class by `margin`, push the label's
// bits on and the rival's bits off; otherwise no votes.
static Votes margin_votes(const std::vector<int>& scores, int classes, int label, int margin) {
    long best = 0; int rival = -1;
    long s_label = 0;
    for (int c = 0; c < classes; ++c) {
        long s = 0;
        for (int b = 0; b < BITS_PER_CLASS; ++b) s += scores[c * BITS_PER_CLASS + b];
        if (c == label) s_label = s;
        else if (rival < 0 || s > best) { best = s; rival = c; }
    }
    Votes v(classes * BITS_PER_CLASS, 0);
    if (s_label > best + margin) return v;
    for (int b = 0; b < BITS_PER_CLASS; ++b) { v[label * BITS_PER_CLASS + b] = 1; v[rival * BITS_PER_CLASS + b] = -1; }
    return v;
}

// Sampled-softmax loss: the vote version of cross-entropy. The label's bits are
// pushed on; one class is drawn from softmax(score / tau) and, unless it is the
// label, its bits are pushed off. On average class c is pushed down in proportion
// to its probability p_c and the label up, which is the cross-entropy gradient
// (p_c - [c = label]). tau = the spread (standard deviation) of the class scores.
// One "measurement" of the model, for code outputs (loss=sample): draw one
// whole character from softmax(score / tau), where score is the code-match
// score used for prediction. If it is the true character, nothing changes
// (empty votes = no loss at this step). Otherwise the output bits where the two
// characters' codes differ are pushed toward the true character's code (and so
// away from the drawn one). On average this is the cross-entropy gradient,
// data minus model: it settles when the model draws each character as often as
// it follows the context.
static Votes sample_code_votes(const std::vector<int>& pre, int classes, int label, double tau, Rng& rng) {
    std::vector<double> s(classes);
    double mx = -1e300;
    for (int c = 0; c < classes; ++c) {
        long v = 0;
        const BitVec& code = g_ocodes[c];
        for (int b = 0; b < g_obits; ++b) v += code.get(b) ? pre[b] : -pre[b];
        s[c] = (double)v;
        mx = std::max(mx, s[c]);
    }
    double z = 0;
    for (double& v : s) { v = std::exp((v - mx) / tau); z += v; }
    double r = rng.next() / 4294967296.0 * z;
    int drawn = 0;
    while (drawn < classes - 1 && (r -= s[drawn]) > 0) ++drawn;
    if (drawn == label) return Votes();
    Votes v(g_obits, 0);
    const BitVec& want = g_ocodes[label];
    const BitVec& got = g_ocodes[drawn];
    for (int b = 0; b < g_obits; ++b)
        if (want.get(b) != got.get(b)) v[b] = want.get(b) ? 1 : -1;
    return v;
}

static Votes bitsample_votes(const std::vector<int>& pre, const BitVec& want, Rng& rng) {
    Votes v(g_obits, 0);
    for (int b = 0; b < g_obits; ++b) {
        const bool drawn = rng.next() / 4294967296.0 < g_bits(pre[b]);
        const bool t = want.get(b);
        if (t != drawn) v[b] = t ? 1 : -1;
    }
    return v;
}

// Bits per character of the code distribution above, over recorded output
// pre-activations, for a given table.
static double bit_bpc(const std::vector<std::vector<int>>& pres, const std::vector<int>& labels, int classes, const BitTable& tab) {
    double ce = 0;
    std::vector<double> lq1(g_obits), lq0(g_obits), s(classes);
    for (size_t i = 0; i < pres.size(); ++i) {
        for (int b = 0; b < g_obits; ++b) {
            const double q = std::min(1.0 - 1e-12, std::max(1e-12, tab(pres[i][b])));
            lq1[b] = std::log(q); lq0[b] = std::log1p(-q);
        }
        double mx = -1e300;
        for (int c = 0; c < classes; ++c) {
            double v = 0;
            const BitVec& code = g_ocodes[c];
            for (int b = 0; b < g_obits; ++b) v += code.get(b) ? lq1[b] : lq0[b];
            s[c] = v; mx = std::max(mx, v);
        }
        double z = 0;
        for (double v : s) z += std::exp(v - mx);
        ce += -(s[labels[i]] - mx - std::log(z));
    }
    return ce / pres.size() / std::log(2.0);
}

static Votes softmax_votes(const std::vector<int>& scores, int classes, int label, Rng& rng) {
    std::vector<double> s(classes);
    double mean = 0;
    for (int c = 0; c < classes; ++c) {
        long t = 0;
        for (int b = 0; b < BITS_PER_CLASS; ++b) t += scores[c * BITS_PER_CLASS + b];
        s[c] = (double)t; mean += s[c];
    }
    mean /= classes;
    double var = 0, mx = s[0];
    for (double v : s) { var += (v - mean) * (v - mean); mx = std::max(mx, v); }
    const double tau = std::max(1.0, std::sqrt(var / classes));
    double z = 0;
    for (double& v : s) { v = std::exp((v - mx) / tau); z += v; }
    double r = rng.next() / 4294967296.0 * z;
    int drawn = 0;
    while (drawn < classes - 1 && (r -= s[drawn]) > 0) ++drawn;
    Votes v(classes * BITS_PER_CLASS, 0);
    for (int b = 0; b < BITS_PER_CLASS; ++b) v[label * BITS_PER_CLASS + b] = 1;
    if (drawn != label)
        for (int b = 0; b < BITS_PER_CLASS; ++b) v[drawn * BITS_PER_CLASS + b] = -1;
    return v;
}

static int argmax_score(const std::vector<int>& scores, int classes) {
    long best = 0; int arg = 0;
    for (int c = 0; c < classes; ++c) {
        long s = 0;
        for (int b = 0; b < BITS_PER_CLASS; ++b) s += scores[c * BITS_PER_CLASS + b];
        if (c == 0 || s > best) { best = s; arg = c; }
    }
    return arg;
}

// Cross-entropy in bits per symbol of softmax(score / tau), for the best tau.
struct Calib { double bpc, tau; };
static Calib calibrate(const std::vector<std::vector<long>>& sums, const std::vector<int>& labels, double fixed_tau = 0) {
    Calib best{1e9, 1};
    std::vector<double> taus;
    if (fixed_tau > 0) taus.push_back(fixed_tau);
    else for (double t = 1; t < 2000; t *= 1.15) taus.push_back(t);
    for (double tau : taus) {
        double ce = 0;
        for (size_t i = 0; i < sums.size(); ++i) {
            long mx = *std::max_element(sums[i].begin(), sums[i].end());
            double z = 0;
            for (long s : sums[i]) z += std::exp((s - mx) / tau);
            ce += -((sums[i][labels[i]] - mx) / tau - std::log(z));
        }
        double bpc = ce / sums.size() / std::log(2.0);
        if (bpc < best.bpc) best = {bpc, tau};
    }
    return best;
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        size_t eq = s.find('=');
        if (eq == std::string::npos) { fprintf(stderr, "expected key=value, got %s\n", s.c_str()); return 1; }
        opt[s.substr(0, eq)] = s.substr(eq + 1);
    }
    auto get = [&](const char* k, const std::string& def) { auto it = opt.find(k); return it == opt.end() ? def : it->second; };
    auto geti = [&](const char* k, int def) { return std::stoi(get(k, std::to_string(def))); };
    const std::string task = get("task", "delay"), cell = get("cell", "rnn");
    const int hidden = geti("hidden", 256), epochs = geti("epochs", 10), batch = geti("batch", 32), lr = geti("lr", 0);
    const double keep = std::stod(get("keep", "1.0"));
    const uint32_t seed = (uint32_t)geti("seed", 1);
    const bool probe = geti("probe", 1) != 0;
    const bool margin_loss = get("loss", "code") == "margin";
    const bool softmax_loss = get("loss", "code") == "softmax";
    const bool bitsample_loss = get("loss", "code") == "bitsample";
    const bool tree_out = get("out", "code") == "tree";
    const bool sample_loss = get("loss", "code") == "sample" || bitsample_loss || tree_out;   // select on bits/char
    const int margin = geti("margin", 0);
    g_score_decode = margin_loss || softmax_loss || get("decode", task == "text" ? "score" : "bits") == "score";
    if (task != "delay" && task != "text") { fprintf(stderr, "task must be delay or text\n"); return 1; }
    if (cell == "attn") { fprintf(stderr, "the transformer moved to transformer/train_transformer.cpp\n"); return 1; }
    if (cell != "rnn" && cell != "gru" && cell != "lstm" && cell != "window") { fprintf(stderr, "cell must be rnn, gru, lstm or window\n"); return 1; }
    if (cell != "window" && hidden % 32) { fprintf(stderr, "hidden must be a multiple of 32\n"); return 1; }
    Rng rng(seed * 7919u + 13);

    // ---------------------------------------------------------------- data
    std::string text;
    std::vector<int> vocab_of(256, -1);
    std::vector<char> chars;
    int classes = 10, input_bits = 10;
    size_t tr_end = 0, va_end = 0;
    if (task == "text") {
        std::ifstream f(get("data", "data/tinyshakespeare.txt"), std::ios::binary);
        if (!f) { fprintf(stderr, "cannot open data file\n"); return 1; }
        std::stringstream ss; ss << f.rdbuf(); text = ss.str();
        for (unsigned char c : text) if (vocab_of[c] < 0) { vocab_of[c] = 0; }
        for (int c = 0; c < 256; ++c) if (vocab_of[c] >= 0) { vocab_of[c] = (int)chars.size(); chars.push_back((char)c); }
        classes = input_bits = (int)chars.size();
        tr_end = text.size() * 9 / 10; va_end = text.size() * 95 / 100;
    }
    // The symbol sequence: characters.
    std::vector<int> seq;
    std::vector<std::string> sym_str;
    if (task == "text") {
        seq.resize(text.size());
        for (size_t i = 0; i < text.size(); ++i) seq[i] = vocab_of[(unsigned char)text[i]];
        for (char c : chars) sym_str.push_back(std::string(1, c));
    }
    auto code = [&](size_t i) { return seq[i]; };

    const int d = geti("d", 8), len = geti("len", 32), seqs = geti("seqs", 2000);
    const int T = geti("T", 64), warm = geti("warm", 16), k = geti("k", 8);
    printf("loss %s | ", tree_out ? "tree walk (true branch minus drawn branch)" : bitsample_loss ? "per-bit stochastic neurons (true bit minus drawn bit)" : sample_loss ? "sampled measurement (data minus model)" : softmax_loss ? "sampled softmax"
                         : margin_loss ? "margin" : g_out_code ? "Hamming toward the code" : "class code");
    printf("task %s, cell %s, hidden %d, batch %d, cell lr 1/2^%d%s, output lr 1/2^%d%s",
           task.c_str(), cell.c_str(), hidden, batch, lr, geti("cimm", 0) ? " (immediate)" : " (batched)",
           geti("olr", 3), geti("oimm", 1) ? " (immediate)" : " (batched)");
    if (task == "delay") printf(", delay %d, %d steps with a loss per sequence", d, len);
    else printf(", %zu chars (%d distinct): %zu train / %zu val / %zu test, T %d, warm %d%s",
                text.size(), classes, tr_end, va_end - tr_end, text.size() - va_end, T, warm,
                cell == "window" ? (", window " + std::to_string(k)).c_str() : "");
    printf("\n");
    fflush(stdout);

    g_out_code = get("out", "code") == "code";
    g_out_tree = tree_out;
    if (tree_out) {
        if (task != "text" || cell == "window") { fprintf(stderr, "out=tree is for task=text with a recurrent cell\n"); return 1; }
        std::vector<long> counts(classes, 0);
        for (size_t i = 0; i < tr_end; ++i) ++counts[code(i)];
        build_tree(counts);
        double depth = 0;
        for (int c = 0; c < classes; ++c) depth += (double)counts[c] / tr_end * g_paths[c].size();
        size_t dmin = 99, dmax = 0;
        for (auto& p : g_paths) { dmin = std::min(dmin, p.size()); dmax = std::max(dmax, p.size()); }
        g_tree_exact = get("treeloss", "draw") == "exact";
        printf("output: Huffman tree, %d nodes (neurons), %zu to %zu decisions per character, %.2f on average%s\n",
               classes - 1, dmin, dmax, depth, g_tree_exact ? " | exact path votes" : "");
    }
    g_obits = geti("obits", 64);
    {
        Rng r(seed * 131 + 17);
        g_ocodes.clear();
        for (int c = 0; c < classes; ++c) {
            BitVec v(g_obits);
            for (int b = 0; b < g_obits; ++b) v.set(b, r.next() & 1u);
            g_ocodes.push_back(v);
        }
    }
    if (!tree_out) printf("output: %s\n", g_out_code ? ("a " + std::to_string(g_obits) + "-bit code per symbol, nearest code wins").c_str()
                                      : "4 bits per symbol");
    std::vector<int> scores(std::max(classes * BITS_PER_CLASS, g_obits));
    const bool dense = get("input", "dense") == "dense";
    if (dense) input_bits = geti("ebits", 64);
    make_codes(classes, input_bits, dense, seed * 31 + 7);
    printf("input: %s, %d bits per symbol | weights: %s\n", dense ? "dense random codes" : "one-hot", input_bits,
           std::stod(get("rda", "-1")) >= 0 ? ("averaged votes, lambda " + get("rda", "-1") + ", average over ~2^" + get("rda_shift", "6") + " batches").c_str()
           : std::stod(get("sparse", "0")) > 0 ? ("sparse ternary, lambda " + get("sparse", "0")).c_str()
           : geti("ternary", 0) ? ("ternary, dead zone +-" + std::to_string(1 << (7 - geti("ternary", 0)))).c_str() : "binary");
    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };

    // ---------------------------------------------------------------- window MLP (control)
    if (cell == "window") {
        if (task != "text") { fprintf(stderr, "cell=window is for task=text\n"); return 1; }
        const int in_bits = k * input_bits;
        BinaryLinear L1(in_bits, hidden), L2(hidden, out_size(classes));
        L1.randomize(seed * 3 + 1); L2.randomize(seed * 3 + 2);
        LinearTrainConfig hc, oc;
        hc.lr_shift = oc.lr_shift = geti("olr", 3); hc.surrogate = true;
        hc.ternary = oc.ternary = geti("ternary", 0);
        oc.train_wrong = true; oc.thresholds = ThresholdRule::ErrorDriven;
        LinearTrainer t1(L1, hc), t2(L2, oc);
        std::vector<Trainable*> layers{&t1, &t2};
        // wbatch=N: train both layers in batches of N examples instead (votes added
        // up, then one majority nudge per weight), with SharedLinearTrainer.
        const int wbatch = geti("wbatch", 0);
        SharedLinearConfig s1, s2;
        s1.batch = s2.batch = std::max(1, wbatch); s1.max_steps = s2.max_steps = 1;
        s1.lr_shift = s2.lr_shift = geti("lr", 0);
        s1.ternary = s2.ternary = geti("ternary", 0);
        s1.sparse = s2.sparse = std::stod(get("sparse", "0"));
        s1.rda = s2.rda = std::stod(get("rda", "-1"));
        s1.rda_shift = s2.rda_shift = geti("rda_shift", 6);
        s2.train_wrong = true; s2.surrogate = false; s2.thresholds = SharedThresholds::ErrorDriven;
        SharedLinearTrainer b1t(L1, s1), b2t(L2, s2);
        auto window = [&](size_t i) {             // the k characters before position i
            BitVec x(in_bits);
            for (int j = 0; j < k; ++j) {
                const BitVec& cj = g_codes[code(i - k + j)];
                for (int b = 0; b < input_bits; ++b) if (cj.get(b)) x.set(j * input_bits + b, true);
            }
            return x;
        };
        auto accuracy = [&](const BinaryLinear& a, const BinaryLinear& b, size_t from, size_t to) {
            long ok = 0, n = 0;
            for (size_t i = std::max(from, (size_t)k); i < to; ++i) {
                BitVec h = a(window(i));
                ok += predict(b, h, classes, scores, nullptr) == code(i); ++n;
            }
            return 100.0 * ok / n;
        };
        double best = -1;
        BinaryLinear b1 = L1, b2 = L2;
        for (int e = 1; e <= epochs; ++e) {
            const size_t samples = opt.count("tseqs") ? (size_t)geti("tseqs", 0) : tr_end;
            for (size_t s = 0; s < samples; ++s) {
                size_t i = k + rng.below((uint32_t)(tr_end - k));
                int label = code(i);
                BitVec x = window(i);
                if (wbatch > 0) {
                    b1t.begin_sequence(); b2t.begin_sequence();
                    BitVec h = b1t.forward_step(x);
                    BitVec o = b2t.forward_step(h);
                    Votes vo = g_out_code ? hamming_votes(g_ocodes[label]) : class_votes(o, label);
                    Votes vh = b2t.backward_step(0, vo, rng);
                    b1t.backward_step(0, vh, rng);
                    b1t.end_sequence(rng); b2t.end_sequence(rng);
                    continue;
                }
                train_step_with(layers, x, [&](const BitVec& o) {
                    if (g_out_code) return hamming_votes(g_ocodes[label]);
                    if (!margin_loss && !softmax_loss) return class_votes(o, label);
                    L2.scores(L1(x), scores.data());     // weights unchanged since the forward pass
                    return softmax_loss ? softmax_votes(scores, classes, label, rng)
                                        : margin_votes(scores, classes, label, margin);
                }, rng);
            }
            double va = accuracy(L1, L2, tr_end, va_end), tr = accuracy(L1, L2, 0, 50000);
            bool imp = va > best;
            if (imp) { best = va; b1 = L1; b2 = L2; }
            auto active_pct = [](const BinaryLinear& L) {
                long a = 0;
                for (int i = 0; i < L.out(); ++i) a += L.active(i);
                return 100.0 * a / ((double)L.out() * L.in());
            };
            printf("epoch %2d: val %.2f%% | train(50k) %.2f%% | active weights %.0f%%/%.0f%% | %.0fs%s\n", e, va, tr,
                   active_pct(L1), active_pct(L2), elapsed(), imp ? "  *best" : "");
            fflush(stdout);
        }
        printf("\nbest validation %.2f%%, TEST %.2f%%\n", best, accuracy(b1, b2, va_end, text.size()));
        return 0;
    }

    // ---------------------------------------------------------------- recurrent model
    RecModel model(cell == "gru" ? RecModel::GRU : cell == "lstm" ? RecModel::LSTM : RecModel::RNN,
                   hidden, input_bits, classes, geti("cmax", 7), geti("oskip", 0) != 0);
    model.rnn.cell.randomize(seed * 5 + 1);
    model.g.cand.randomize(seed * 5 + 2);
    model.g.gate.randomize(seed * 5 + 3);
    model.l.forget.randomize(seed * 5 + 5);
    model.l.ingate.randomize(seed * 5 + 6);
    model.l.cand.randomize(seed * 5 + 7);
    model.out.randomize(seed * 5 + 4);
    const int gate_theta = -(int)std::lround(keep * std::sqrt((double)(hidden + input_bits)));
    for (int i = 0; i < hidden; ++i) model.g.gate.set_theta(i, gate_theta);
    const int forget_theta = -(int)std::lround(std::stod(get("fkeep", "1.0")) * std::sqrt((double)(hidden + input_bits)));
    for (int i = 0; i < hidden; ++i) model.l.forget.set_theta(i, forget_theta);

    RecurrentTrainConfig cfg;
    const int steps_per_seq = task == "delay" ? d + len : warm + T;
    for (SharedLinearConfig* c : {&cfg.cell, &cfg.gate, &cfg.forget, &cfg.output}) {
        c->batch = batch; c->lr_shift = lr; c->max_steps = steps_per_seq;
        c->immediate = geti("cimm", 0) != 0;
        c->ternary = geti("ternary", 0);
        if (!c->immediate) c->sparse = std::stod(get("sparse", "0"));
        if (!c->immediate) { c->rda = std::stod(get("rda", "-1")); c->rda_shift = geti("rda_shift", 6); }
    }
    cfg.output.lr_shift = geti("olr", 3);
    cfg.back_div = geti("bdiv", 4);
    cfg.output_sees_input = model.skip;
    {
        const std::string g = get("gth", "error");
        cfg.gate.thresholds = g == "balance" ? SharedThresholds::Balance
                            : g == "none"    ? SharedThresholds::None : SharedThresholds::ErrorDriven;
        const std::string f = get("fth", "error");
        cfg.forget.thresholds = f == "balance" ? SharedThresholds::Balance
                              : f == "none"    ? SharedThresholds::None : SharedThresholds::ErrorDriven;
    }
    cfg.output.immediate = geti("oimm", 1) != 0;
    const double tau = opt.count("tau") ? std::stod(get("tau", "1"))
                                        : std::sqrt((double)model.out.in() * g_obits);
    if (sample_loss) {
        if ((!g_out_code && !tree_out) || task != "text") { fprintf(stderr, "loss=sample needs out=code and task=text\n"); return 1; }
        if (bitsample_loss || tree_out) {
            g_bits.build(model.out.in(), geti("m", 12));
            printf("stochastic output bits: majority of m = %d random inputs (fan-in %d)\n", g_bits.m, g_bits.n);
        } else printf("sampling temperature %.0f\n", tau);
    }
    // The model's own bits/char, and the best over the temperature knob.
    auto own_bpc = [&](const std::vector<std::vector<long>>& sums, const std::vector<std::vector<int>>& pres,
                       const std::vector<int>& labels) {
        return tree_out ? tree_bpc(pres, labels, g_bits)
             : bitsample_loss ? bit_bpc(pres, labels, classes, g_bits) : calibrate(sums, labels, tau).bpc;
    };
    auto best_m = [&](const std::vector<std::vector<int>>& pres, const std::vector<int>& labels) {
        std::pair<double, int> best{1e9, 0};
        BitTable t;
        for (int mm : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 576}) {
            t.build(g_bits.n, mm);
            best = std::min(best, {tree_out ? tree_bpc(pres, labels, t) : bit_bpc(pres, labels, classes, t), mm});
        }
        return best;
    };
    auto make_trainer = [&](RecModel& m) {
        return m.kind == RecModel::GRU  ? std::make_unique<RecurrentTrainer>(m.g, m.out, cfg)
             : m.kind == RecModel::LSTM ? std::make_unique<RecurrentTrainer>(m.l, m.out, cfg)
                                        : std::make_unique<RecurrentTrainer>(m.rnn, m.out, cfg);
    };
    auto trainer = make_trainer(model);

    // Evaluation.
    auto delay_accuracy = [&](const RecModel& m, int n_seq, uint32_t eval_seed) {
        Rng er(eval_seed);
        long ok = 0, n = 0;
        for (int s = 0; s < n_seq; ++s) {
            std::vector<int> sym(d + len);
            for (int& v : sym) v = (int)er.below(10);
            RState st = m.zero();
            for (int t = 0; t < d + len; ++t) {
                BitVec x = one_hot(sym[t], 10);
                m.step(st, x);
                if (t >= d) { ok += predict(m.out, m.features(st, x), 10, scores, nullptr) == sym[t - d]; ++n; }
            }
        }
        return 100.0 * ok / n;
    };
    // Text: run through [from, to) carrying the state; predict each next char.
    const bool eval_reset = geti("reset", 1) != 0;
    auto text_eval = [&](const RecModel& m, size_t from, size_t to, std::vector<std::vector<long>>* sums, std::vector<int>* labels,
                         std::vector<std::vector<int>>* pres = nullptr) {
        RState st = m.zero();
        long ok = 0, n = 0;
        std::vector<long> cs(classes);
        const size_t period = (size_t)(warm + T);
        for (size_t i = from; i + 1 < to; ++i) {
            const size_t phase = (i - from) % period;
            if (eval_reset && phase == 0) st = m.zero();
            BitVec x = one_hot(code(i), classes);
            m.step(st, x);
            if (eval_reset && (int)phase < warm) continue;
            int pred = predict(m.out, m.features(st, x), classes, scores, sums ? &cs : nullptr);
            ok += pred == code(i + 1); ++n;
            if (sums) { sums->push_back(cs); labels->push_back(code(i + 1)); }
            if (pres) pres->push_back(scores);
        }
        return 100.0 * ok / n;
    };

    // Training.
    RecModel best = model;
    double best_val = -1e30;          // selection score: accuracy, or minus bits/char with loss=sample
    int best_epoch = 0;
    const long seq_per_epoch = task == "delay" ? seqs : (opt.count("tseqs") ? geti("tseqs", 0) : (long)(tr_end / T));
    std::vector<BitVec> xs(steps_per_seq);
    std::vector<int> labels_seq(steps_per_seq);

    // Checkpoints (ckpt=FILE): after every epoch the whole run is saved (model,
    // best model, every layer's training state, random generator, epoch); a run
    // started with an existing FILE continues from it exactly. With
    // stop_after=SECONDS the run saves and exits (code 3) after an epoch when
    // another epoch would not fit in that time; start it again to continue.
    const std::string ckpt = get("ckpt", "");
    const int stop_after = geti("stop_after", 0);
    int e_start = 1;
    if (!ckpt.empty()) {
        if (geti("ternary", 0) || std::stod(get("sparse", "0")) > 0) { fprintf(stderr, "ckpt is not supported with ternary weights\n"); return 1; }
        std::ifstream ci(ckpt, std::ios::binary);
        if (ci) {
            int e_done = 0;
            ci.read((char*)&e_done, sizeof e_done);
            ci.read((char*)&rng.state, sizeof rng.state);
            ci.read((char*)&best_val, sizeof best_val);
            ci.read((char*)&best_epoch, sizeof best_epoch);
            if (!ci || !model.load(ci) || !best.load(ci) || !trainer->load_state(ci)) {
                fprintf(stderr, "checkpoint %s does not match this configuration\n", ckpt.c_str()); return 1;
            }
            e_start = e_done + 1;
            printf("resumed from %s after epoch %d (best so far: epoch %d)\n", ckpt.c_str(), e_done, best_epoch);
            fflush(stdout);
        }
    }
    auto save_ckpt = [&](int e_done) {
        const std::string tmp = ckpt + ".tmp";
        {
            std::ofstream co(tmp, std::ios::binary);
            co.write((const char*)&e_done, sizeof e_done);
            co.write((const char*)&rng.state, sizeof rng.state);
            co.write((const char*)&best_val, sizeof best_val);
            co.write((const char*)&best_epoch, sizeof best_epoch);
            model.save(co); best.save(co); trainer->save_state(co);
        }
        std::rename(tmp.c_str(), ckpt.c_str());
    };
    double last_epoch_end = 0, longest_epoch = 0;
    for (int e = e_start; e <= epochs; ++e) {
        for (long s = 0; s < seq_per_epoch; ++s) {
            int first_loss;
            if (task == "delay") {
                for (int t = 0; t < steps_per_seq; ++t) { labels_seq[t] = (int)rng.below(10); xs[t] = one_hot(labels_seq[t], 10); }
                first_loss = d;
            } else {
                size_t start = rng.below((uint32_t)(tr_end - steps_per_seq - 1));
                for (int t = 0; t < steps_per_seq; ++t) { xs[t] = one_hot(code(start + t), classes); labels_seq[t] = code(start + t + 1); }
                first_loss = warm;
            }
            trainer->train_sequence(xs, [&](int t, const BitVec& o) {
                if (t < first_loss) return Votes();
                int label = task == "delay" ? labels_seq[t - d] : labels_seq[t];
                if (sample_loss) {
                    model.out.scores(model.skip ? concat_state(trainer->state(t), xs[t]) : trainer->state(t), scores.data());
                    if (tree_out) return tree_votes(scores, classes, label, rng);
                    if (bitsample_loss) return bitsample_votes(scores, g_ocodes[label], rng);
                    return sample_code_votes(scores, classes, label, tau, rng);
                }
                if (g_out_code) return hamming_votes(g_ocodes[label]);
                if (!margin_loss && !softmax_loss) return class_votes(o, label);
                model.out.scores(model.skip ? concat_state(trainer->state(t), xs[t]) : trainer->state(t), scores.data());
                return softmax_loss ? softmax_votes(scores, classes, label, rng)
                                    : margin_votes(scores, classes, label, margin);
            }, rng);
        }
        double va, tr;
        std::string bpc_info;
        double select = 0;               // higher is better
        if (task == "delay") { va = delay_accuracy(model, 500, 777); tr = delay_accuracy(model, 200, 999 + e); select = va; }
        else {
            std::vector<std::vector<long>> sums; std::vector<int> labels;
            std::vector<std::vector<int>> pres;
            va = text_eval(model, tr_end, va_end, &sums, &labels, (bitsample_loss || tree_out) ? &pres : nullptr);
            tr = text_eval(model, 0, 50000, nullptr, nullptr);
            const double own = own_bpc(sums, pres, labels);
            Calib fit = calibrate(sums, labels);
            char buf[160];
            double tree_sel = 0;
            if (tree_out) {
                auto bm = best_m(pres, labels);
                tree_sel = -bm.first;   // tree: select on validation bits/char at the m chosen on validation
                snprintf(buf, sizeof buf, " | val %.3f bits/char (%.3f at the best m = %d)", own, bm.first, bm.second);
            } else if (bitsample_loss) {
                auto bm = best_m(pres, labels);
                snprintf(buf, sizeof buf, " | val %.3f bits/char (%.3f at the best m = %d; softmax fit %.3f)", own, bm.first, bm.second, fit.bpc);
            } else snprintf(buf, sizeof buf, " | val %.3f bits/char (%.3f at the best temperature)", own, fit.bpc);
            bpc_info = buf;
            select = tree_out ? tree_sel : sample_loss ? -own : va;
        }
        bool imp = select > best_val;
        if (imp) { best_val = select; best_epoch = e; best = model; }
        int left = (int)(elapsed() / (e - e_start + 1) * (epochs - e) / 60);
        std::string gate_info;
        if (model.kind != RecModel::RNN) {   // gate rates on a few training-like steps
            Rng gr(31337);
            long kept = 0, writes = 0, total = 0;
            RState st = model.zero();
            size_t pos = gr.below((uint32_t)(tr_end > 300 ? tr_end - 300 : 1));
            for (int t = 0; t < 200; ++t) {
                BitVec x = task == "delay" ? one_hot((int)gr.below(10), 10) : one_hot(code(pos + t), classes);
                BitVec hx = concat_state(st.h, x);
                BitVec z = model.kind == RecModel::GRU ? model.g.gate(hx) : model.l.forget(hx);
                for (uint32_t w : z.words) kept += popcount32(w);
                if (model.kind == RecModel::LSTM) { BitVec i = model.l.ingate(hx); for (uint32_t w : i.words) writes += popcount32(w); }
                total += hidden;
                model.step(st, x);
            }
            char buf[80];
            if (model.kind == RecModel::GRU) snprintf(buf, sizeof buf, " | gate keeps %.0f%%", 100.0 * kept / total);
            else snprintf(buf, sizeof buf, " | forget keeps %.0f%%, input writes %.0f%%", 100.0 * kept / total, 100.0 * writes / total);
            gate_info = buf;
        }
        printf("epoch %2d: val %.2f%% | train %.2f%%%s%s | %.0fs | left ~%dh%02dm%s\n",
               e, va, tr, bpc_info.c_str(), gate_info.c_str(), elapsed(), left / 60, left % 60, imp ? "  *best" : "");
        fflush(stdout);
        if (!ckpt.empty()) {
            save_ckpt(e);
            longest_epoch = std::max(longest_epoch, elapsed() - last_epoch_end);
            last_epoch_end = elapsed();
            if (stop_after > 0 && e < epochs && elapsed() + 1.15 * longest_epoch + 600 > stop_after) {
                printf("paused after epoch %d (checkpoint %s); run again to continue\n", e, ckpt.c_str());
                return 3;
            }
        }
    }

    if (sample_loss) printf("\nbest validation %.3f bits/char at epoch %d\n", -best_val, best_epoch);
    else printf("\nbest validation %.2f%% at epoch %d\n", best_val, best_epoch);
    if (task == "delay") {
        printf("TEST (fresh sequences) %.2f%%   (chance 10%%)\n", delay_accuracy(best, 1000, 4242));
    } else {
        std::vector<std::vector<long>> sums; std::vector<int> labels;
        double va = text_eval(best, tr_end, va_end, &sums, &labels);
        Calib c = calibrate(sums, labels);
        sums.clear(); labels.clear();
        double te = text_eval(best, va_end, text.size(), &sums, &labels);
        Calib ct = calibrate(sums, labels, c.tau);
        if (bitsample_loss || tree_out) {
            std::vector<std::vector<long>> s2; std::vector<int> l2; std::vector<std::vector<int>> pres;
            text_eval(best, va_end, text.size(), &s2, &l2, &pres);
            auto bm = best_m(pres, l2);
            printf("TEST bits/char of the model's own distribution (m = %d): %.3f  (best m = %d: %.3f)\n",
                   g_bits.m, tree_out ? tree_bpc(pres, l2, g_bits) : bit_bpc(pres, l2, classes, g_bits), bm.second, bm.first);
            if (tree_out) {
                // Read-out m chosen on validation; test accuracy and bits/char at it.
                const int train_m = g_bits.m;
                std::vector<std::vector<long>> s3; std::vector<int> l3; std::vector<std::vector<int>> vp;
                text_eval(best, tr_end, va_end, &s3, &l3, &vp);
                const int read_m = best_m(vp, l3).second;
                printf("read-out m chosen on validation: %d\n", read_m);
                for (int mm : {train_m, read_m}) {
                    g_bits.build(g_bits.n, mm);
                    std::vector<std::vector<long>> s4; std::vector<int> l4; std::vector<std::vector<int>> tp;
                    const double acc = text_eval(best, va_end, text.size(), &s4, &l4, &tp);
                    printf("  m = %3d: TEST %.2f%%, %.3f bits/char\n", mm, acc, tree_bpc(tp, l4, g_bits));
                }
                // g_bits stays at read_m: the sample below is drawn at it.
            }
        } else {
            Calib own = calibrate(sums, labels, tau);
            printf("TEST bits/char of the model's own distribution (temperature %.0f): %.3f\n", tau, own.bpc);
        }
        printf("validation %.2f%%, %.3f bits/char | TEST %.2f%%, %.3f bits/char (temperature %.0f fitted on validation)\n",
               va, c.bpc, te, ct.bpc, c.tau);

        // Generated text: start from the first line of the test text, then sample.
        const int n_sample = geti("sample", 400);
        if (n_sample > 0) {
            Rng sr(seed + 99);
            RState st = best.zero();
            std::string prompt = text.substr(va_end, 64);
            std::string outtxt = prompt;
            std::vector<long> cs(classes);
            int cur = 0;
            BitVec last_x;
            for (size_t i = 0; i < prompt.size(); ++i) { last_x = one_hot(vocab_of[(unsigned char)prompt[i]], classes); best.step(st, last_x); }
            if (bitsample_loss) {
                // As a device would: draw the 64 output bits, take the nearest code.
                RState st2 = st;
                BitVec x2 = last_x;
                std::string devtxt = prompt;
                for (int i = 0; i < n_sample; ++i) {
                    best.out.scores(best.features(st2, x2), scores.data());
                    BitVec drawn(g_obits);
                    for (int b = 0; b < g_obits; ++b) drawn.set(b, sr.next() / 4294967296.0 < g_bits(scores[b]));
                    int arg = 0, bestd = 1 << 30;
                    for (int c2 = 0; c2 < classes; ++c2) {
                        int dist = 0;
                        for (size_t w = 0; w < drawn.words.size(); ++w) dist += popcount32(drawn.words[w] ^ g_ocodes[c2].words[w]);
                        if (dist < bestd) { bestd = dist; arg = c2; }
                    }
                    devtxt += chars[arg];
                    x2 = one_hot(arg, classes);
                    best.step(st2, x2);
                }
                printf("\n--- sample, device style: draw the bits, nearest code ---\n%s\n---\n", devtxt.c_str());
            }
            if (tree_out) {   // walk the tree with random draws (what a device would do)
                for (int i = 0; i < n_sample; ++i) {
                    best.out.scores(best.features(st, last_x), scores.data());
                    cur = tree_sample(scores, sr);
                    outtxt += chars[cur];
                    last_x = one_hot(cur, classes);
                    best.step(st, last_x);
                }
                printf("\n--- sample: tree walk with random draws, m = %d ---\n%s\n---\n", g_bits.m, outtxt.c_str());
            }
            for (int i = 0; i < n_sample && !tree_out; ++i) {
                predict(best.out, best.features(st, last_x), classes, scores, &cs);
                long mx = *std::max_element(cs.begin(), cs.end());
                double z = 0; std::vector<double> p(classes);
                const double gen_tau = sample_loss ? tau : c.tau * 0.7;   // sample: the model's own distribution
                if (bitsample_loss) {   // the code distribution: per-bit log-odds summed over each code
                    std::vector<double> ls(classes);
                    double lm = -1e300;
                    for (int c2 = 0; c2 < classes; ++c2) {
                        double v = 0;
                        for (int b = 0; b < g_obits; ++b) {
                            const double q = std::min(1.0 - 1e-12, std::max(1e-12, g_bits(scores[b])));
                            v += g_ocodes[c2].get(b) ? std::log(q) : std::log1p(-q);
                        }
                        ls[c2] = v; lm = std::max(lm, v);
                    }
                    for (int c2 = 0; c2 < classes; ++c2) z += p[c2] = std::exp(ls[c2] - lm);
                } else
                for (int c2 = 0; c2 < classes; ++c2) z += p[c2] = std::exp((cs[c2] - mx) / gen_tau);
                double r = sr.next() / 4294967296.0 * z;
                for (cur = 0; cur < classes - 1 && (r -= p[cur]) > 0; ++cur) {}
                outtxt += chars[cur];
                last_x = one_hot(cur, classes);
                best.step(st, last_x);
            }
            if (!tree_out) printf(bitsample_loss ? "\n--- sample, exact: drawn from the code distribution ---\n%s\n---\n" : "\n--- sample (first 64 chars are the prompt) ---\n%s\n---\n", outtxt.c_str());
        }
    }

    // How far back do votes reach? One loss, at the last step only.
    if (probe) {
        const int P = 48;
        std::vector<double> profile(P, 0.0);
        RecModel copy = best;                       // training here must not touch the result
        auto ptr = make_trainer(copy);
        Rng pr(seed + 5);
        const int reps = 200;
        std::vector<BitVec> px(P);
        for (int r = 0; r < reps; ++r) {
            int last_label = 0;
            if (task == "delay") {
                std::vector<int> sym(P);
                for (int t = 0; t < P; ++t) { sym[t] = (int)pr.below(10); px[t] = one_hot(sym[t], 10); }
                last_label = sym[P - 1 - d];
            } else {
                size_t start = pr.below((uint32_t)(tr_end - P - 1));
                for (int t = 0; t < P; ++t) px[t] = one_hot(code(start + t), classes);
                last_label = code(start + P);
            }
            ptr->train_sequence(px, [&](int t, const BitVec& o) {
                if (t != P - 1) return Votes();
                return g_out_code ? hamming_votes(g_ocodes[last_label]) : class_votes(o, last_label);
            }, pr, &profile);
        }
        printf("\nvotes on the state, k steps before the only loss (mean |vote| per state bit):\n");
        for (int kk : {0, 1, 2, 4, 8, 16, 32, 47})
            printf("  k = %2d: %.3f\n", kk, profile[P - 1 - kk] / reps);
    }
    return 0;
}
