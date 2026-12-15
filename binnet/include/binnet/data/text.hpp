#pragma once
// Text for language models: a BPE tokenizer and windows of tokens.
//
//     TextData d = TextData::load("data/tinyshakespeare.txt", 2048);   // 90% train, 5% val, 5% test
//     auto train = d.train(80, 16), val = d.val(80, 16);
//
// A window is `len` tokens; the target at position t is token t + 1, and only
// positions >= warm have one (the first ones see too little context). A window's
// units are its targets' characters, so the Trainer reports bits per character.
// train() has a window at every start (the Trainer draws samples_per_epoch of them
// at random); val() and test() have windows side by side.

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "binnet/nn/tensor.hpp"

namespace binnet {

// Byte-pair encoding. Text is cut into chunks (a word with its leading space, or one
// other character); merges never cross chunks. Token ids: the base characters first,
// then one per merge in the order they were learned.
class Bpe {
public:
    // The base characters are every byte in `text`; merges are learned from text[0, learn_end).
    void learn(const std::string& text, size_t learn_end, int vocab) {
        std::vector<bool> seen(256, false);
        for (unsigned char c : text) seen[c] = true;
        char_id_.assign(256, -1);
        str_.clear(); merge_.clear(); memo_.clear();
        for (int c = 0; c < 256; ++c)
            if (seen[c]) { char_id_[c] = (int)str_.size(); str_.push_back(std::string(1, (char)c)); }
        std::map<std::string, long> freq;
        for (auto& c : chunks(text, 0, learn_end)) ++freq[c];
        std::vector<std::vector<int>> words;
        std::vector<long> wf;
        for (auto& kv : freq) {
            std::vector<int> w;
            for (unsigned char c : kv.first) w.push_back(char_id_[c]);
            words.push_back(w); wf.push_back(kv.second);
        }
        while ((int)str_.size() < vocab) {
            std::map<std::pair<int, int>, long> pc;
            for (size_t w = 0; w < words.size(); ++w)
                for (size_t i = 0; i + 1 < words[w].size(); ++i) pc[{words[w][i], words[w][i + 1]}] += wf[w];
            std::pair<int, int> best{-1, -1};
            long bc = 0;
            for (auto& kv : pc) if (kv.second > bc) { bc = kv.second; best = kv.first; }
            if (bc < 2) break;
            const int nt = (int)str_.size();
            merge_[best] = nt;
            str_.push_back(str_[best.first] + str_[best.second]);
            for (auto& w : words) {
                std::vector<int> o;
                for (size_t i = 0; i < w.size(); ++i)
                    if (i + 1 < w.size() && w[i] == best.first && w[i + 1] == best.second) { o.push_back(nt); ++i; }
                    else o.push_back(w[i]);
                w.swap(o);
            }
        }
    }

    // Bytes that are not base characters are skipped.
    void encode(const std::string& t, size_t a, size_t b, std::vector<int>& out) {
        for (auto& c : chunks(t, a, b)) for (int x : encode_chunk(c)) out.push_back(x);
    }
    std::string decode(const std::vector<int>& toks) const {
        std::string s;
        for (int x : toks) s += str_[x];
        return s;
    }
    int vocab() const { return (int)str_.size(); }
    const std::string& str(int tok) const { return str_[tok]; }

private:
    static std::vector<std::string> chunks(const std::string& t, size_t a, size_t b) {
        std::vector<std::string> out;
        auto letter = [](unsigned char c) { return std::isalpha(c) || c == '\''; };
        for (size_t i = a; i < b;) {
            size_t j = i;
            if (t[i] == ' ' && i + 1 < b && letter(t[i + 1])) j = i + 1;
            if (letter(t[j])) { while (j < b && letter(t[j])) ++j; }
            else j = i + 1;
            out.push_back(t.substr(i, j - i));
            i = j;
        }
        return out;
    }
    // The merges in the order they were learned (a merge's token id is its rank).
    const std::vector<int>& encode_chunk(const std::string& c) {
        auto it = memo_.find(c);
        if (it != memo_.end()) return it->second;
        std::vector<int> w;
        for (unsigned char ch : c) if (char_id_[ch] >= 0) w.push_back(char_id_[ch]);
        for (;;) {
            int best = INT_MAX;
            size_t at = 0;
            for (size_t i = 0; i + 1 < w.size(); ++i) {
                auto m = merge_.find({w[i], w[i + 1]});
                if (m != merge_.end() && m->second < best) { best = m->second; at = i; }
            }
            if (best == INT_MAX) break;
            const std::pair<int, int> p{w[at], w[at + 1]};
            std::vector<int> o;
            for (size_t i = 0; i < w.size(); ++i)
                if (i + 1 < w.size() && w[i] == p.first && w[i + 1] == p.second) { o.push_back(best); ++i; }
                else o.push_back(w[i]);
            w.swap(o);
        }
        return memo_[c] = w;
    }

    std::vector<std::string> str_;
    std::map<std::pair<int, int>, int> merge_;
    std::map<std::string, std::vector<int>> memo_;
    std::vector<int> char_id_;
};

// Windows of `len` tokens from tokens [from, to) of a sequence.
class TokenWindows {
public:
    TokenWindows(const std::vector<int>* seq, const Bpe* bpe, size_t from, size_t to, int len, int warm, bool every_start)
        : seq_(seq), bpe_(bpe), len_(len), warm_(warm) {
        for (size_t s = from; s + len + 1 <= to; s += every_start ? 1 : len) starts_.push_back(s);
    }
    size_t size() const { return starts_.size(); }
    Example<std::vector<int>> get(size_t i) const {
        Example<std::vector<int>> ex;
        const size_t s = starts_[i];
        ex.input.assign(seq_->begin() + s, seq_->begin() + s + len_);
        ex.target.assign(len_, -1);
        for (int t = warm_; t < len_; ++t) {
            ex.target[t] = (*seq_)[s + t + 1];
            ex.units += (double)bpe_->str(ex.target[t]).size();
        }
        return ex;
    }

private:
    const std::vector<int>* seq_;
    const Bpe* bpe_;
    int len_, warm_;
    std::vector<size_t> starts_;
};

// A text file as tokens, split 90 / 5 / 5 (by characters) into train, val and test.
struct TextData {
    Bpe bpe;
    std::vector<int> tokens;
    size_t train_end = 0, val_end = 0;   // token indices of the splits

    static TextData load(const std::string& path, int vocab) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        const size_t a = text.size() * 9 / 10, b = text.size() * 95 / 100;
        TextData d;
        d.bpe.learn(text, a, vocab);
        d.bpe.encode(text, 0, a, d.tokens);   d.train_end = d.tokens.size();
        d.bpe.encode(text, a, b, d.tokens);   d.val_end = d.tokens.size();
        d.bpe.encode(text, b, text.size(), d.tokens);
        return d;
    }
    TokenWindows train(int len, int warm) const { return {&tokens, &bpe, 0, train_end, len, warm, true}; }
    TokenWindows val(int len, int warm) const { return {&tokens, &bpe, train_end, val_end, len, warm, false}; }
    TokenWindows test(int len, int warm) const { return {&tokens, &bpe, val_end, tokens.size(), len, warm, false}; }
    // Tokens per epoch / tokens per window: the windows a training epoch should draw.
    long windows_per_epoch(int len, int warm) const { return (long)train_end / (len - warm); }
};

}  // namespace binnet
