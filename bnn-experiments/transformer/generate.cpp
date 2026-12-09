// Generate text with a binary transformer saved by train_transformer save=FILE.
//
// Build: from bnn-experiments/
//   g++ -std=c++17 -O2 -march=native -Wall -Wextra -I../binnet/include transformer/generate.cpp -o generate -lpthread
// Run:
//   ./generate model=shakespeare.btf prompt="ROMEO:" tokens=300
//
// The prompt is cut into tokens with the model's own tokenizer; each new token is
// drawn from the softmax over all tokens' scores, given up to the last 80 tokens
// (the window the model was trained on), and printed as soon as it is drawn.
//
// Options (defaults in brackets):
//   model=FILE    the model file [required]
//   prompt=TEXT   text to continue; \n stands for a new line [a new line]
//   tokens=N      tokens to generate [300]
//   temp=X        sampling temperature, relative to the one chosen on validation
//                 during training; lower = safer and more repetitive, higher = more
//                 varied; 0 = always the most likely token [1]
//   seed=N        random seed; the same seed and prompt give the same text [from the clock]
//
// Diagnostics (optional; may be removed later):
//   diag_eval=FILE  score the model on the validation and test splits of FILE (the
//                   text it was trained on) instead of generating; the numbers must
//                   match what train_transformer printed for the same model
//   diag_compare=FILE  compare the model with the previous-token counter on the same
//                   validation predictions, split by where in the text each predicted
//                   token falls (inside a word, start of a word, after a line break, other)

#include "model.hpp"
#include "binnet/train/binary_train.hpp"       // Rng

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    static const char* const known[] = {"model", "prompt", "tokens", "temp", "seed", "diag_eval", "diag_compare"};
    std::map<std::string, std::string> opt;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        const size_t eq = s.find('=');
        if (eq == std::string::npos) { fprintf(stderr, "expected key=value, got %s\n", s.c_str()); return 1; }
        const std::string key = s.substr(0, eq);
        if (std::find_if(std::begin(known), std::end(known), [&](const char* k) { return key == k; }) == std::end(known)) {
            fprintf(stderr, "unknown option %s (see the top of generate.cpp)\n", key.c_str()); return 1;
        }
        opt[key] = s.substr(eq + 1);
    }
    if (!opt.count("model")) { fprintf(stderr, "usage: generate model=FILE prompt=TEXT [tokens=N temp=X seed=N]\n"); return 1; }

    tfm::Model m;
    std::string err;
    if (!tfm::load_model(opt["model"], m, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    tfm::Scratch w;
    std::vector<std::vector<int>> y;
    std::vector<double> sc;

    // ---- diagnostics: the validation and test scores, as train_transformer computes them
    if (opt.count("diag_eval")) {
        std::ifstream f(opt["diag_eval"], std::ios::binary);
        if (!f) { fprintf(stderr, "cannot open %s\n", opt["diag_eval"].c_str()); return 1; }
        std::stringstream ss; ss << f.rdbuf();
        const std::string text = ss.str();
        const size_t tr_c = text.size() * 9 / 10, va_c = text.size() * 95 / 100;
        auto score_split = [&](size_t a, size_t b, const char* name) {
            std::vector<int> tok;
            m.bpe.encode(text, a, b, tok);
            const double T = m.read_temp;
            long ok = 0, n = 0; double bits = 0, nch = 0;
            std::vector<int> win(m.S);
            for (size_t base = 0; base + m.S + 1 <= tok.size(); base += m.S) {
                for (int p = 0; p < m.S; ++p) win[p] = tok[base + p];
                tfm::forward(m, win, y, w);
                for (int p = m.warm; p < m.S; ++p) {
                    const int lab = tok[base + p + 1];
                    tfm::scores(m, y[p], sc);
                    int arg = 0;
                    for (int c = 1; c < m.classes; ++c) if (sc[c] > sc[arg]) arg = c;
                    ok += arg == lab; ++n;
                    double z = 0;
                    for (int c = 0; c < m.classes; ++c) z += std::exp((sc[c] - sc[arg]) / T);
                    bits -= ((sc[lab] - sc[arg]) / T - std::log(z)) / std::log(2.0);
                    nch += m.bpe.str[lab].size();
                }
            }
            printf("%s: %.2f%%, %.3f bits/char (%ld predictions)\n", name, 100.0 * ok / std::max(1L, n), bits / nch, n);
        };
        printf("model: %d tokens, %d block(s), %d head(s), read-out temperature %.0f\n", m.classes, m.nblk, m.nh, m.read_temp);
        score_split(tr_c, va_c, "validation");
        score_split(va_c, text.size(), "test");
        return 0;
    }

    // ---- diagnostics: where the model loses to the previous-token counter
    // The counter is train_transformer's baseline: counts of (token, next token) on the
    // training split, backed off to token frequencies. Both are scored on exactly the
    // predictions the validation score uses (positions warm..S-1 of each window), and
    // the predicted tokens are sorted by where they fall: inside a word (the previous
    // token ends in a letter and this one starts with one: the same word), the start
    // of a word (" word" or a word after punctuation), right after a line break (mostly
    // a speaker's name or a verse line's first word), and everything else (punctuation,
    // line breaks, lone spaces).
    if (opt.count("diag_compare")) {
        std::ifstream f(opt["diag_compare"], std::ios::binary);
        if (!f) { fprintf(stderr, "cannot open %s\n", opt["diag_compare"].c_str()); return 1; }
        std::stringstream ss; ss << f.rdbuf();
        const std::string text = ss.str();
        const size_t tr_c = text.size() * 9 / 10, va_c = text.size() * 95 / 100;
        const int C = m.classes;
        std::vector<int> tr, va;
        m.bpe.encode(text, 0, tr_c, tr);
        m.bpe.encode(text, tr_c, va_c, va);
        std::vector<double> uni(C, 0.5); double un = 0.5 * C;
        std::map<std::pair<int,int>, long> bi; std::vector<long> na(C, 0);
        for (size_t i = 0; i < tr.size(); ++i) {
            uni[tr[i]] += 1; un += 1;
            if (i + 1 < tr.size()) { ++bi[{tr[i], tr[i + 1]}]; ++na[tr[i]]; }
        }
        auto counter_bits = [&](int a, int b) {
            auto it = bi.find({a, b});
            return -std::log2(((it == bi.end() ? 0 : it->second) + uni[b] / un) / (na[a] + 1.0));
        };
        auto letter = [](char ch) { return std::isalpha((unsigned char)ch) || ch == '\''; };
        auto kind = [&](int a, int b) {
            const std::string& sa = m.bpe.str[a]; const std::string& sb = m.bpe.str[b];
            if (sa.back() == '\n') return 2;
            if (letter(sa.back()) && letter(sb[0])) return 0;
            if (letter(sb[0]) || (sb.size() > 1 && sb[0] == ' ' && letter(sb[1]))) return 1;
            return 3;
        };
        const char* kname[4] = {"inside a word", "start of a word", "after a line break", "other"};
        double mb[4] = {0, 0, 0, 0}, cb[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
        long cnt[4] = {0, 0, 0, 0}, mok[4] = {0, 0, 0, 0}, cok[4] = {0, 0, 0, 0}, mwin[4] = {0, 0, 0, 0};
        // the counter's most likely next token after each token (for its accuracy)
        std::vector<int> cbest(C, 0);
        for (int a = 0; a < C; ++a) {
            double best = 1e300;
            for (int b = 0; b < C; ++b) { const double v = counter_bits(a, b); if (v < best) { best = v; cbest[a] = b; } }
        }
        const double T = m.read_temp;
        std::vector<int> win(m.S);
        for (size_t base = 0; base + m.S + 1 <= va.size(); base += m.S) {
            for (int p = 0; p < m.S; ++p) win[p] = va[base + p];
            tfm::forward(m, win, y, w);
            for (int p = m.warm; p < m.S; ++p) {
                const int prev = va[base + p], lab = va[base + p + 1];
                tfm::scores(m, y[p], sc);
                int arg = 0;
                for (int c = 1; c < C; ++c) if (sc[c] > sc[arg]) arg = c;
                double z = 0;
                for (int c = 0; c < C; ++c) z += std::exp((sc[c] - sc[arg]) / T);
                const double bm = -((sc[lab] - sc[arg]) / T - std::log(z)) / std::log(2.0);
                const double bc = counter_bits(prev, lab);
                const int k = kind(prev, lab);
                mb[k] += bm; cb[k] += bc; ch[k] += m.bpe.str[lab].size(); ++cnt[k];
                mok[k] += arg == lab; cok[k] += cbest[prev] == lab; mwin[k] += bm < bc;
            }
        }
        double tm = 0, tc = 0, tch = 0; long tn = 0;
        for (int k = 0; k < 4; ++k) { tm += mb[k]; tc += cb[k]; tch += ch[k]; tn += cnt[k]; }
        printf("model: %d tokens, %d block(s), %d-bit codes; %ld validation predictions (the ones the validation score uses)\n",
               C, m.nblk, m.D, tn);
        printf("bits/char on these predictions: model %.3f, previous-token counter %.3f\n\n", tm / tch, tc / tch);
        printf("%-20s %8s %7s | %13s %13s | %9s %9s | %11s | %s\n", "predicted token is", "tokens", "chars",
               "model b/char", "counter b/ch", "model ok", "count ok", "model wins", "share of the model's excess");
        for (int k = 0; k < 4; ++k) {
            if (!cnt[k]) continue;
            printf("%-20s %8ld %6.1f%% | %13.3f %13.3f | %8.1f%% %8.1f%% | %10.1f%% | %+.3f bits/char\n", kname[k], cnt[k],
                   100.0 * ch[k] / tch, mb[k] / ch[k], cb[k] / ch[k], 100.0 * mok[k] / cnt[k], 100.0 * cok[k] / cnt[k],
                   100.0 * mwin[k] / cnt[k], (mb[k] - cb[k]) / tch);
        }
        printf("%-20s %8ld %6.1f%% | %13.3f %13.3f |                     |             | %+.3f bits/char\n", "all", tn, 100.0,
               tm / tch, tc / tch, (tm - tc) / tch);
        printf("\n(model wins: the share of predictions where the model gave the right token a higher\n"
               " probability than the counter did; the last column adds up to the total difference)\n");
        return 0;
    }

    // ---- generation
    std::string prompt = opt.count("prompt") ? opt["prompt"] : "\\n";
    for (size_t at; (at = prompt.find("\\n")) != std::string::npos; ) prompt.replace(at, 2, "\n");
    std::vector<int> ctx;
    long unknown = 0;
    m.bpe.encode(prompt, 0, prompt.size(), ctx, &unknown);
    if (unknown) fprintf(stderr, "(%ld character(s) of the prompt are not in the model's alphabet and were left out)\n", unknown);
    if (ctx.empty()) { fprintf(stderr, "the prompt has no usable characters\n"); return 1; }
    const int ntok = std::max(0, std::stoi(opt.count("tokens") ? opt["tokens"] : "300"));
    const double tmul = std::stod(opt.count("temp") ? opt["temp"] : "1");
    const uint64_t seed = opt.count("seed") ? (uint64_t)std::stoull(opt["seed"])
                                            : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    binnet::Rng rng(seed * 7919u + 13);

    for (int c : ctx) fputs(m.bpe.str[c].c_str(), stdout);
    fflush(stdout);
    std::vector<int> win;
    for (int i = 0; i < ntok; ++i) {
        const size_t from = ctx.size() > (size_t)m.S ? ctx.size() - m.S : 0;
        win.assign(ctx.begin() + from, ctx.end());
        tfm::forward(m, win, y, w);
        tfm::scores(m, y.back(), sc);
        int c = 0;
        for (int k = 1; k < m.classes; ++k) if (sc[k] > sc[c]) c = k;      // the most likely token
        if (tmul > 0) {                                                    // or a draw from the softmax
            const double T = m.read_temp * tmul, mx = sc[c];
            double z = 0;
            for (double& v : sc) { v = std::exp((v - mx) / T); z += v; }
            double r = rng.next() / 4294967296.0 * z;
            for (c = 0; c < m.classes - 1 && (r -= sc[c]) > 0; ++c) {}
        }
        ctx.push_back(c);
        fputs(m.bpe.str[c].c_str(), stdout);
        fflush(stdout);
    }
    printf("\n");
    return 0;
}
