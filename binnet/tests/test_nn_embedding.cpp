// Embedding and learned output codes: the table steps (counters, credit, fixed
// bits), votes from every worker, saving; Softmax codes that start as the
// embedding's. And the text data: BPE round trip, windows, targets and units.
#include <cstdio>

#include "binnet/binnet.hpp"
#include "binnet/data/text.hpp"
#include "check.hpp"
using namespace binnet;

// One "sample" on worker w: look up tokens and put votes v on bit b of every position.
static void vote(Embedding& e, int w, const std::vector<int>& toks, int b, int v) {
    Tape tape;
    tape.worker = w;
    TapeScope scope(&tape);
    Tensor y = e(toks);
    for (int t = 0; t < y.T(); ++t) { Votes g(e.bits(), 0); g[b] = v; tape.add(y.node, t, g); }
    tape.backward();
}
static void batch(Embedding& e, double rate) {   // what the Trainer does around a batch: rate first, merge after
    e.set_rate(rate);
}
static void merge_all(Embedding& e) { for (int k = 0; k < e.merge_tasks(); ++k) e.merge(k, 0); }

int main() {
    // ---- the table step ----
    {
        Module root;
        Embedding e(&root, 100, 96, 32);
        root.init(1);
        CHECK(e.fixed() == 32 && e.merge_tasks() == 0);
        const BitVec c7 = e.code(7);
        TrainSetup s; s.workers = 2; s.batch = 2;
        e.train_begin(s);
        CHECK(e.merge_tasks() == 2);   // 100 tokens in pieces of 64
        int b_on = -1, b_off = -1;     // a bit of token 7 that is on, one that is off (both learnable)
        for (int b = 32; b < 96; ++b) { if (c7.get(b) && b_on < 0) b_on = b; if (!c7.get(b) && b_off < 0) b_off = b; }
        // rate 0.5: the first batch is no table step; votes wait for the next one
        batch(e, 0.5);
        vote(e, 0, {7}, b_off, +3);
        vote(e, 1, {7, 7}, b_on, -1);
        merge_all(e);
        CHECK(e.code(7).words == c7.words);
        batch(e, 0.5);                 // credit 1.0: a step. Off bit: counter -1 -> 0, the bit turns on;
        merge_all(e);                  // on bit: counter 0 -> -1, it turns off
        CHECK(e.code(7).get(b_off) && !e.code(7).get(b_on));
        // votes that cancel (+2 on worker 0, -2 on worker 1) move nothing
        const BitVec c7b = e.code(7);
        batch(e, 1.0);
        vote(e, 0, {7}, 40, +2);
        vote(e, 1, {7}, 40, -2);
        merge_all(e);
        CHECK(e.code(7).words == c7b.words);
        // fixed bits never change
        batch(e, 1.0);
        vote(e, 0, {7}, 3, c7.get(3) ? -100 : 100);
        merge_all(e);
        CHECK(e.code(7).get(3) == c7.get(3));
        // a counter saturates: 20 steps up, then one step down does not turn the bit off
        for (int i = 0; i < 20; ++i) { batch(e, 1.0); vote(e, 0, {9}, 50, +1); merge_all(e); }
        CHECK(e.code(9).get(50));
        batch(e, 1.0); vote(e, 0, {9}, 50, -1); merge_all(e);
        CHECK(e.code(9).get(50));
        e.train_end();
        // save / load
        Module root2;
        Embedding e2(&root2, 100, 96, 32);
        const auto bytes = root.to_bytes();
        CHECK(root2.from_bytes(bytes.data(), bytes.size()));
        int same = 0;
        for (int c = 0; c < 100; ++c) same += e2.code(c).words == e.code(c).words;
        CHECK(same == 100);
    }
    // ---- Softmax codes start as the embedding's, and are their own afterwards ----
    {
        struct LM : Module {
            Embedding emb{this, 40, 64, 16};
            Linear h{this, 64, 128};
            Softmax out{this, 128, emb};
            Output forward(const std::vector<int>& t) { return out(h(emb(t))); }
        };
        // a next-token task: token t+1 = (token t * 7 + 3) mod 40
        struct Chain {
            std::vector<std::vector<int>> s;
            Chain(int n, uint64_t seed) {
                Rng g(seed);
                for (int i = 0; i < n; ++i) { std::vector<int> v(9); v[0] = (int)g.below(40); for (int t = 1; t < 9; ++t) v[t] = (v[t - 1] * 7 + 3) % 40; s.push_back(v); }
            }
            size_t size() const { return s.size(); }
            Example<std::vector<int>> get(size_t i) const {
                Example<std::vector<int>> ex{std::vector<int>(s[i].begin(), s[i].end() - 1), std::vector<int>(s[i].begin() + 1, s[i].end()), 8};
                return ex;
            }
        };
        LM m;
        m.init(4);
        std::vector<double> sc;
        std::vector<int> y(64);
        // scores with y = the code of token 5 itself: token 5 scores highest (codes = embedding)
        for (int b = 0; b < 64; ++b) y[b] = m.emb.code(5).get(b) ? 1 : -1;
        m.out.scores(y, sc);
        int arg = 0;
        for (int c = 1; c < 40; ++c) if (sc[c] > sc[arg]) arg = c;
        CHECK(arg == 5);
        Chain train(2000, 1), val(300, 2);
        Trainer<LM> tr(m, TrainConfig().epochs(4).batch(16).threads(2).seed(2).quiet(true));
        tr.fit(train, &val);
        const Metrics r = tr.evaluate(val);
        printf("next token from the current one, 40 tokens: accuracy %.1f%%, %.3f bits/token\n", 100 * r.accuracy, r.bits_per_unit);
        CHECK(r.accuracy > 0.95);
        LM fresh;
        fresh.init(4);
        const auto bytes = m.to_bytes();
        CHECK(fresh.from_bytes(bytes.data(), bytes.size()));
        Trainer<LM> tf(fresh, TrainConfig().quiet(true));
        CHECK_NEAR(tf.evaluate(val).bits, r.bits, 1e-9);
    }
    // ---- text ----
    {
        std::string text;
        const char* words[] = {"the ", "king ", "and ", "queen ", "said ", "to ", "thee, ", "my ", "lord.\n"};
        Rng g(3);
        while (text.size() < 20000) text += words[g.below(9)];
        const char* path = "test_text.tmp";
        { FILE* f = fopen(path, "wb"); fwrite(text.data(), 1, text.size(), f); fclose(f); }
        TextData d = TextData::load(path, 40);
        std::remove(path);
        CHECK(d.bpe.vocab() <= 40 && d.bpe.vocab() > 20);
        CHECK(d.bpe.decode(d.tokens) == text);   // every byte is a base character: exact round trip
        CHECK(d.train_end < d.val_end && d.val_end < d.tokens.size());
        auto tr = d.train(10, 3), va = d.val(10, 3);
        CHECK(tr.size() == d.train_end - 10);   // every start s with s + 11 <= train_end
        CHECK(va.size() == (d.val_end - d.train_end - 1) / 10);
        auto ex = va.get(1);
        const size_t s0 = d.train_end + 10;
        double units = 0;
        bool ok = ex.input.size() == 10 && ex.target[0] == -1 && ex.target[2] == -1;
        for (int t = 0; t < 10; ++t) ok &= ex.input[t] == d.tokens[s0 + t];
        for (int t = 3; t < 10; ++t) { ok &= ex.target[t] == d.tokens[s0 + t + 1]; units += d.bpe.str(ex.target[t]).size(); }
        CHECK(ok);
        CHECK_NEAR(ex.units, units, 0);
        CHECK(d.windows_per_epoch(10, 3) == (long)d.train_end / 7);
    }
    return test_result("test_nn_embedding");
}
