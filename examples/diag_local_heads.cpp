// DIAG: a local training signal for the attention heads. Each block's head outputs
// get their own small softmax output that predicts the next token (aux_loss); its
// votes go straight into the heads, added to the votes that come back through H.
//   diag_local_heads <text file> <epochs> <threads> <local 0|1> [seed]
// Otherwise the model of examples/shakespeare.cpp. At the end it also measures the
// gain from far context: positions 72..79 of each validation window scored with the
// true tokens 0..63, and with tokens 0..63 taken from another window (so only the
// last 9..16 tokens are true); the difference is what tokens > 8 back are worth.
#include <binnet/binnet.hpp>
#include <binnet/data/text.hpp>
#include <cstdlib>
#include <memory>
using namespace binnet;

constexpr int VOCAB = 2048, CODE = 512, DM = 512, HEADS = 4, DH = 64, MLP_W = 1024, LEN = 80, WARM = 16;
static bool g_local = false;

struct Block : Module {
    Attention attn;
    Linear H;
    std::unique_ptr<Linear> f1, f2;
    std::unique_ptr<Softmax> local;   // the heads' own next-token output (64-bit fixed codes)
    Block(Module* owner, int in, bool mlp)
        : Module(owner), attn(this, in, HEADS, DH, LEN), H(this, 2 * in + HEADS * DH, DM) {
        if (mlp) { f1 = std::make_unique<Linear>(this, DM + CODE, MLP_W); f2 = std::make_unique<Linear>(this, MLP_W + DM + CODE, DM); }
        if (g_local) local = std::make_unique<Softmax>(this, HEADS * DH, VOCAB, 64);
    }
    Tensor operator()(const Tensor& x, const Tensor& e) {
        Tensor a = attn(x);
        if (local) aux_loss((*local)(a));
        Tensor h = H(concat(concat(x, a), shift(x, 1)));
        Tensor m = concat(h, e);
        if (!f1) return m;
        return concat((*f2)(concat((*f1)(m), m)), e);
    }
};

struct Model : Module {
    Embedding emb{this, VOCAB, CODE};
    Block b1{this, CODE, true};
    Block b2{this, DM + CODE, false};
    Linear mlp{this, DM + CODE, MLP_W};
    Softmax out{this, MLP_W + DM + CODE, emb};
    Output forward(const std::vector<int>& tokens) {
        Tensor e = emb(tokens);
        Tensor x = b2(b1(e, e), e);
        return out(concat(mlp(x), x));
    }
};

// Validation windows scored at positions 72..79 only; with swap, tokens 0..63 come from another window.
struct FarContext {
    const TokenWindows* w; const Bpe* bpe; bool swap;
    size_t size() const { return w->size(); }
    Example<std::vector<int>> get(size_t i) const {
        auto ex = w->get(i);
        if (swap) { auto o = w->get((i + size() / 2) % size()); for (int t = 0; t < 64; ++t) ex.input[t] = o.input[t]; }
        ex.units = 0;
        for (int t = 0; t < LEN; ++t)
            if (t < 72) ex.target[t] = -1;
            else ex.units += (double)bpe->str(ex.target[t]).size();
        return ex;
    }
};

int main(int argc, char** argv) {
    if (argc < 5) { printf("usage: %s <text file> <epochs> <threads> <local 0|1> [seed]\n", argv[0]); return 1; }
    g_local = atoi(argv[4]) != 0;
    TextData data = TextData::load(argv[1], VOCAB);
    auto train = data.train(LEN, WARM), val = data.val(LEN, WARM);
    printf("local head signal: %s\n", g_local ? "on" : "off");
    fflush(stdout);
    Model model;
    TrainConfig cfg;
    cfg.epochs(atoi(argv[2])).batch(16).lr(1.0).threads(atoi(argv[3]))
       .samples_per_epoch(data.windows_per_epoch(LEN, WARM)).seed(argc > 5 ? atoll(argv[5]) : 1);
    Trainer<Model> trainer(model, cfg);
    trainer.fit(train, &val);
    FarContext same{&val, &data.bpe, false}, swapped{&val, &data.bpe, true};
    const Metrics a = trainer.evaluate(same), b = trainer.evaluate(swapped);
    printf("far context: positions 72-79 %.4f bits/char with true tokens 0-63, %.4f with swapped ones: gain %.4f bits/char\n",
           a.bits_per_unit, b.bits_per_unit, b.bits_per_unit - a.bits_per_unit);
}
