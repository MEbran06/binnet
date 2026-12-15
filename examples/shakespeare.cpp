// A fully binary transformer on Tiny Shakespeare.
//   shakespeare <text file> [epochs] [threads]
// BPE tokens (2048), windows of 80 tokens with a loss on the last 64. Two blocks:
// attention (4 heads of 64 bits), a mixing layer H over [x_t, heads, x_{t-1}], and
// in the first block an MLP; every block also gets the token codes again. Keeps the
// epoch with the best bits/char on the validation text and reports the test text.
#include <binnet/binnet.hpp>
#include <binnet/data/text.hpp>
#include <cstdlib>
#include <memory>
using namespace binnet;

constexpr int VOCAB = 2048, CODE = 512, DM = 512, HEADS = 4, DH = 64, MLP_W = 1024, LEN = 80, WARM = 16;

struct Block : Module {
    Attention attn;
    Linear H;
    std::unique_ptr<Linear> f1, f2;   // the MLP (not in the last block)
    Block(Module* owner, int in, bool mlp)
        : Module(owner), attn(this, in, HEADS, DH, LEN), H(this, 2 * in + HEADS * DH, DM) {
        if (mlp) { f1 = std::make_unique<Linear>(this, DM + CODE, MLP_W); f2 = std::make_unique<Linear>(this, MLP_W + DM + CODE, DM); }
    }
    // The block's output, with the token codes e appended.
    Tensor operator()(const Tensor& x, const Tensor& e) {
        Tensor h = H(concat(concat(x, attn(x)), shift(x, 1)));
        Tensor m = concat(h, e);
        if (!f1) return m;
        return concat((*f2)(concat((*f1)(m), m)), e);
    }
};

struct Shakespeare : Module {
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

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s <text file> [epochs] [threads]\n", argv[0]); return 1; }
    TextData data = TextData::load(argv[1], VOCAB);
    auto train = data.train(LEN, WARM), val = data.val(LEN, WARM), test = data.test(LEN, WARM);
    printf("%d tokens: %zu for training, %zu validation windows\n", data.bpe.vocab(), (size_t)data.train_end, val.size());
    fflush(stdout);

    Shakespeare model;
    TrainConfig cfg;
    cfg.epochs(argc > 2 ? atoi(argv[2]) : 20).batch(16).lr(1.0)
       .samples_per_epoch(data.windows_per_epoch(LEN, WARM));
    if (argc > 3) cfg.threads(atoi(argv[3]));
    Trainer<Shakespeare> trainer(model, cfg);
    trainer.fit(train, &val);
    printf("test %.3f bits/char\n", trainer.evaluate(test).bits_per_unit);
    model.save("shakespeare.bnm");
}
