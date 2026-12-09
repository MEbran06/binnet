// Checks BinaryConv2d and ConvTrainer against slow, obvious reference code:
//   - thermometer_pixels layout
//   - bit-sliced counters
//   - pre-activations and pooled outputs (several channel counts, kernel sizes, pooling)
//   - votes for the input (transposed convolution)
//   - the majority-vote weight update
//   - identical training results for any number of threads
// Built and run by the binnet CMake project (see README.md).

#include "binnet/binary_conv.hpp"
#include "binnet/binary_linear.hpp"
#include "binnet/class_code.hpp"
#include "binnet/residual_block.hpp"
#include "binnet/train/conv_trainer.hpp"
#include "binnet/train/residual_block_trainer.hpp"
#include "binnet/train/linear_trainer.hpp"
#include "binnet/train/thread_pool.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

using namespace binnet;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static bool bit(const BitVec& v, int pix, int wpp, int ch) {
    return (v.words[(size_t)pix * wpp + (ch >> 5)] >> (ch & 31)) & 1u;
}

static BitVec random_image(Rng& rng, int h, int w, int c) {
    int wpp = (c + 31) / 32;
    BitVec x(h * w * wpp * 32);
    for (size_t i = 0; i < x.words.size(); ++i) {
        int wi = (int)(i % wpp);
        x.words[i] = rng.next() & (wi == wpp - 1 ? tail_mask(c) : ~0u);
    }
    return x;
}

// Reference pre-activation: loop over every offset and channel.
static int ref_preact(const BinaryConv2d& L, const BitVec& x, int y, int xx, int j) {
    int r = L.kernel_size() / 2, s = 0, wpi = L.in_words_per_pixel();
    for (int dy = 0; dy < L.kernel_size(); ++dy)
        for (int dx = 0; dx < L.kernel_size(); ++dx) {
            int iy = y + dy - r, ix = xx + dx - r;
            if (iy < 0 || iy >= L.in_h() || ix < 0 || ix >= L.in_w()) continue;
            for (int ch = 0; ch < L.in_c(); ++ch)
                s += L.get_weight(j, dy, dx, ch) == bit(x, iy * L.in_w() + ix, wpi, ch) ? 1 : -1;
        }
    if (L.skip()) s += bit(x, y * L.in_w() + xx, wpi, j) ? L.skip() : -L.skip();
    return s - L.theta(j);
}

static void test_thermometer_pixels() {
    const uint8_t px[6] = {0, 100, 255, 63, 64, 200};   // 2 pixels x 3 channels
    BitVec x = thermometer_pixels(px, 2, 3, 3);           // 9 bits per pixel, 1 word each
    CHECK(x.n == 64, "size %d", x.n);
    // pixel 0: R=0 -> 000, G=100 -> 100 (>=64), B=255 -> 111
    CHECK(x.words[0] == (0b111u << 6 | 0b001u << 3), "pixel 0 = %x", x.words[0]);
    // pixel 1: R=63 -> 000, G=64 -> 001, B=200 -> 111
    CHECK(x.words[1] == (0b111u << 6 | 0b001u << 3), "pixel 1 = %x", x.words[1]);
}

static void test_sliced() {
    Rng rng(3);
    const int B = 7;
    uint32_t planes[B] = {};
    int ref[32] = {};
    for (int t = 0; t < 100; ++t) {
        uint32_t v = rng.next();
        sliced_add(planes, B, v);
        for (int l = 0; l < 32; ++l) ref[l] += (v >> l) & 1;
    }
    for (int l = 0; l < 32; ++l) CHECK(sliced_lane(planes, B, l) == ref[l], "lane %d", l);
    for (long c = -1; c <= 128; ++c) {
        uint32_t gt = sliced_greater(planes, B, c), want = 0;
        for (int l = 0; l < 32; ++l) if (ref[l] > c) want |= 1u << l;
        CHECK(gt == want, "greater than %ld", c);
    }
}

static void test_forward() {
    struct Case { int h, w, cin, cout, k, pool, skip; };
    const Case cases[] = {{6, 8, 3, 5, 3, 1, 0}, {8, 6, 40, 33, 3, 2, 0}, {7, 5, 32, 64, 5, 1, 0},
                          {4, 4, 9, 32, 1, 2, 0}, {6, 6, 32, 32, 3, 2, 7}, {5, 7, 40, 40, 3, 1, 11}};
    Rng rng(11);
    for (const Case& c : cases) {
        BinaryConv2d L(c.h, c.w, c.cin, c.cout, c.k, c.pool);
        L.randomize(rng.next());
        L.set_skip(c.skip);
        for (int j = 0; j < c.cout; ++j) L.set_theta(j, (int)rng.below(9) - 4);
        BitVec x = random_image(rng, c.h, c.w, c.cin);

        std::vector<int> pre(c.cout);
        int bad_pre = 0;
        for (int y = 0; y < c.h; ++y)
            for (int xx = 0; xx < c.w; ++xx) {
                L.preacts_at(x, y, xx, pre.data());
                for (int j = 0; j < c.cout; ++j) bad_pre += pre[j] != ref_preact(L, x, y, xx, j);
            }
        CHECK(bad_pre == 0, "%d wrong pre-activations (case %dx%dx%d k%d)", bad_pre, c.h, c.w, c.cin, c.k);

        BitVec out = L(x);
        int wpo = L.out_words_per_pixel(), bad_out = 0, bad_pad = 0;
        for (int oy = 0; oy < L.out_h(); ++oy)
            for (int ox = 0; ox < L.out_w(); ++ox)
                for (int j = 0; j < wpo * 32; ++j) {
                    bool want = false;
                    if (j < c.cout)
                        for (int py = 0; py < c.pool; ++py)
                            for (int px = 0; px < c.pool; ++px)
                                want |= ref_preact(L, x, oy * c.pool + py, ox * c.pool + px, j) >= 0;
                    bool got = bit(out, oy * L.out_w() + ox, wpo, j);
                    (j < c.cout ? bad_out : bad_pad) += got != want;
                }
        CHECK(bad_out == 0 && bad_pad == 0, "%d wrong outputs, %d padding bits set", bad_out, bad_pad);

        // The trainer's forward pass must give the same bits.
        ConvTrainConfig cfg;
        ConvTrainer T(L, cfg);
        CHECK(T.forward_train(x).words == out.words, "forward_train differs from forward");
    }
}

// Votes for the input and the weight update, against reference code. Uses a
// huge window, so every position that gets a vote is trained (no randomness),
// and lr_shift 0, so every counter that is nudged moves.
static void test_backward() {
    struct Case { int h, w, cin, cout, k, pool, skip; bool centered; };
    const Case cases[] = {{6, 6, 3, 8, 3, 1, 0, false}, {8, 8, 40, 33, 3, 2, 0, false}, {8, 8, 40, 40, 3, 2, 9, false},
                          {6, 6, 32, 32, 3, 1, 5, false}, {6, 6, 3, 8, 3, 1, 0, true}, {8, 8, 40, 33, 3, 2, 0, true}};
    Rng rng(21);
    for (const Case& c : cases) {
        BinaryConv2d L(c.h, c.w, c.cin, c.cout, c.k, c.pool);
        L.randomize(rng.next());
        L.set_skip(c.skip);
        BitVec x = random_image(rng, c.h, c.w, c.cin);
        BinaryConv2d before = L;

        ConvTrainConfig cfg;
        cfg.surrogate = false;
        cfg.window_scale = 1000.0;
        cfg.lr_shift = 0;
        cfg.centered = c.centered;
        ConvTrainer T(L, cfg);
        T.forward_train(x);

        const int wpo = L.out_words_per_pixel(), CP = wpo * 32;
        Votes vout(L.out_bits(), 0);
        for (int p = 0; p < L.out_h() * L.out_w(); ++p)
            for (int j = 0; j < c.cout; ++j) {
                int r = (int)rng.below(5);
                vout[(size_t)p * CP + j] = r == 0 ? 0 : (r <= 2 ? -(int)r : (int)r - 2);
            }

        // Reference: which position each pooled vote goes to (the max pre-activation).
        std::vector<int> vpos(c.h * c.w * c.cout, 0);   // vote at (position, kernel)
        for (int oy = 0; oy < L.out_h(); ++oy)
            for (int ox = 0; ox < L.out_w(); ++ox)
                for (int j = 0; j < c.cout; ++j) {
                    int best = -1, best_pre = 0;
                    for (int py = 0; py < c.pool; ++py)
                        for (int px = 0; px < c.pool; ++px) {
                            int y = oy * c.pool + py, xx = ox * c.pool + px;
                            int pre = ref_preact(before, x, y, xx, j);
                            if (best < 0 || pre > best_pre) { best = y * c.w + xx; best_pre = pre; }
                        }
                    vpos[(size_t)best * c.cout + j] = vout[((size_t)oy * L.out_w() + ox) * CP + j];
                }

        Votes vin = T.backward(vout, rng);

        // Reference votes for the input.
        const int r = c.k / 2, wpi = L.in_words_per_pixel();
        int bad_votes = 0;
        for (int qy = 0; qy < c.h; ++qy)
            for (int qx = 0; qx < c.w; ++qx)
                for (int ch = 0; ch < wpi * 32; ++ch) {
                    int want = 0;
                    if (ch < c.cin)
                        for (int dy = 0; dy < c.k; ++dy)
                            for (int dx = 0; dx < c.k; ++dx) {
                                int py = qy - dy + r, px = qx - dx + r;
                                if (py < 0 || py >= c.h || px < 0 || px >= c.w) continue;
                                for (int j = 0; j < c.cout; ++j) {
                                    int v = vpos[((size_t)py * c.w + px) * c.cout + j];
                                    if (!v) continue;
                                    want += before.get_weight(j, dy, dx, ch) == (v > 0) ? 1 : -1;
                                }
                            }
                    if (c.skip && ch < c.cin) want += vpos[((size_t)qy * c.w + qx) * c.cout + ch];   // shortcut
                    bad_votes += vin[((size_t)qy * c.w + qx) * wpi * 32 + ch] != want;
                }
        CHECK(bad_votes == 0, "%d wrong input votes", bad_votes);

        // Reference update: sum over trained positions of +-1 (does the position
        // want this weight to be 1?). Counters start right at the flip point, so
        // with lr_shift 0 the weight becomes 1 if the sum > 0, 0 if < 0, else stays.
        int bad_w = 0;
        for (int j = 0; j < c.cout; ++j)
            for (int dy = 0; dy < c.k; ++dy)
                for (int dx = 0; dx < c.k; ++dx)
                    for (int ch = 0; ch < c.cin; ++ch) {
                        int sum = 0;
                        long ones_on = 0, n_on = 0, ones_off = 0, n_off = 0;   // for the centered rule
                        for (int y = 0; y < c.h; ++y)
                            for (int xx = 0; xx < c.w; ++xx) {
                                int v = vpos[((size_t)y * c.w + xx) * c.cout + j];
                                int iy = y + dy - r, ix = xx + dx - r;
                                if (!v || iy < 0 || iy >= c.h || ix < 0 || ix >= c.w) continue;
                                bool xb = bit(x, iy * c.w + ix, wpi, ch);
                                bool want_one = (v > 0) == xb;
                                sum += want_one ? 1 : -1;
                                if (v > 0) { ++n_on; ones_on += xb; } else { ++n_off; ones_off += xb; }
                            }
                        bool old = before.get_weight(j, dy, dx, ch);
                        bool want = sum > 0 ? true : sum < 0 ? false : old;
                        if (c.centered) {
                            // 1 if the input bit is 1 more often where the target is on than where it's off
                            long lhs = ones_on * n_off, rhs = ones_off * n_on;
                            want = (!n_on || !n_off || lhs == rhs) ? old : lhs > rhs;
                        }
                        bad_w += L.get_weight(j, dy, dx, ch) != want;
                    }
        CHECK(bad_w == 0, "%d wrong weights after the update", bad_w);
        CHECK(T.last_selected() > 0, "nothing was trained");
    }
}

// Mini-batch: two images, then one nudge per weight by the sign of the summed
// vote margins. Weights don't change between the two images (only thresholds
// may), so the reference uses a snapshot of the layer before each image.
static void test_batched() {
    Rng rng(31);
    for (bool centered : {false, true}) {
        const int h = 8, w = 8, cin = 40, cout = 33, k = 3, pool = 2;
        BinaryConv2d L(h, w, cin, cout, k, pool);
        L.randomize(rng.next());
        BinaryConv2d before = L;
        ConvTrainConfig cfg;
        cfg.surrogate = false;
        cfg.window_scale = 1000.0;
        cfg.lr_shift = 0;
        cfg.batch = 2;
        cfg.centered = centered;
        ConvTrainer T(L, cfg);
        const int CP = L.out_words_per_pixel() * 32, wpi = L.in_words_per_pixel(), r = k / 2;

        std::vector<long> total((size_t)cout * k * k * cin, 0);
        for (int img = 0; img < 2; ++img) {
            BinaryConv2d snap = L;                     // weights + thresholds used for this image
            BitVec x = random_image(rng, h, w, cin);
            T.forward_train(x);
            Votes vout(L.out_bits(), 0);
            for (int p = 0; p < L.out_h() * L.out_w(); ++p)
                for (int j = 0; j < cout; ++j) vout[(size_t)p * CP + j] = (int)rng.below(3) - 1;
            std::vector<int> vpos(h * w * cout, 0);
            for (int oy = 0; oy < L.out_h(); ++oy)
                for (int ox = 0; ox < L.out_w(); ++ox)
                    for (int j = 0; j < cout; ++j) {
                        int best = -1, best_pre = 0;
                        for (int py = 0; py < pool; ++py)
                            for (int px = 0; px < pool; ++px) {
                                int y = oy * pool + py, xx = ox * pool + px, pre = ref_preact(snap, x, y, xx, j);
                                if (best < 0 || pre > best_pre) { best = y * w + xx; best_pre = pre; }
                            }
                        vpos[(size_t)best * cout + j] = vout[((size_t)oy * L.out_w() + ox) * CP + j];
                    }
            T.backward(vout, rng);
            if (img == 0) {
                bool same = std::equal(L.weights(), L.weights() + L.num_weight_words(), before.weights());
                CHECK(same, "weights changed before the end of the batch");
            }
            for (int j = 0; j < cout; ++j)
                for (int dy = 0; dy < k; ++dy)
                    for (int dx = 0; dx < k; ++dx)
                        for (int ch = 0; ch < cin; ++ch) {
                            long want1 = 0, n = 0, a = 0, n1 = 0, b = 0, n0 = 0;
                            for (int y = 0; y < h; ++y)
                                for (int xx = 0; xx < w; ++xx) {
                                    int v = vpos[((size_t)y * w + xx) * cout + j];
                                    int iy = y + dy - r, ix = xx + dx - r;
                                    if (!v || iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
                                    bool xb = bit(x, iy * w + ix, wpi, ch);
                                    ++n; want1 += (v > 0) == xb;
                                    if (v > 0) { ++n1; a += xb; } else { ++n0; b += xb; }
                                }
                            long score = centered ? (n1 && n0 ? 2 * (a * n0 - b * n1) / (n1 + n0) : 0)
                                                  : (n ? 2 * want1 - n : 0);
                            total[(((size_t)j * k + dy) * k + dx) * cin + ch] += score;
                        }
        }
        int bad = 0;
        for (int j = 0; j < cout; ++j)
            for (int dy = 0; dy < k; ++dy)
                for (int dx = 0; dx < k; ++dx)
                    for (int ch = 0; ch < cin; ++ch) {
                        long t = total[(((size_t)j * k + dy) * k + dx) * cin + ch];
                        bool old = before.get_weight(j, dy, dx, ch);
                        bad += L.get_weight(j, dy, dx, ch) != (t > 0 ? true : t < 0 ? false : old);
                    }
        CHECK(bad == 0, "%d wrong weights after a %s batch of 2", bad, centered ? "centered" : "plain");
        bool cleared = std::all_of(T.batch_totals().begin(), T.batch_totals().end(), [](int32_t v) { return v == 0; });
        CHECK(cleared, "vote totals not reset after the batch");
    }
}

// Residual blocks: the shortcut comes from the block's input, two layers back.
static void test_residual_block() {
    Rng rng(41);
    const int h = 8, w = 8, c = 40;
    BinaryConv2d a(h, w, c, c, 3, 1), b(h, w, c, c, 3, 2);
    a.randomize(rng.next()); b.randomize(rng.next());
    b.set_skip(6);
    for (int j = 0; j < c; ++j) { a.set_theta(j, (int)rng.below(9) - 4); b.set_theta(j, (int)rng.below(9) - 4); }
    BitVec x = random_image(rng, h, w, c);
    const int wp = b.in_words_per_pixel();

    // Reference pre-activation of b at (y, xx): dot product with h, shortcut bit from x.
    BitVec hx = a(x);
    BinaryConv2d b_plain = b;
    b_plain.set_skip(0);
    auto ref_b = [&](const BinaryConv2d& bb, int y, int xx, int j) {
        return ref_preact(b_plain, hx, y, xx, j) + (bit(x, y * w + xx, wp, j) ? bb.skip() : -bb.skip())
               - (b_plain.theta(j) - bb.theta(j));
    };
    std::vector<int> pre(c);
    int bad = 0;
    for (int y = 0; y < h; ++y)
        for (int xx = 0; xx < w; ++xx) {
            b.preacts_at(hx, y, xx, pre.data(), &x);
            for (int j = 0; j < c; ++j) bad += pre[j] != ref_b(b, y, xx, j);
        }
    CHECK(bad == 0, "%d wrong pre-activations with the shortcut from the block input", bad);
    CHECK(residual_block_forward(a, b, x).words == b.forward_with_skip(hx, &x).words, "block forward differs");

    // Training: the block's votes = a's votes for x + the shortcut's votes, and
    // the shortcut's votes are the output votes routed to the max position.
    ConvTrainConfig cfg;
    cfg.surrogate = false;
    cfg.window_scale = 1000.0;
    cfg.lr_shift = 0;
    BinaryConv2d a1 = a, b1 = b, a2 = a, b2 = b;
    ResidualBlockTrainer block(a1, b1, cfg);
    ConvTrainer ta(a2, cfg), tb(b2, cfg);
    CHECK(block.forward_train(x).words == residual_block_forward(a, b, x).words, "block forward_train differs");
    BitVec h2 = ta.forward_train(x);
    tb.forward_train_skip(h2, &x);

    const int CP = b.out_words_per_pixel() * 32;
    Votes vout(b.out_bits(), 0);
    for (int p = 0; p < b.out_h() * b.out_w(); ++p)
        for (int j = 0; j < c; ++j) vout[(size_t)p * CP + j] = (int)rng.below(5) - 2;

    Votes want_shortcut(b.in_bits(), 0);
    for (int oy = 0; oy < b.out_h(); ++oy)
        for (int ox = 0; ox < b.out_w(); ++ox)
            for (int j = 0; j < c; ++j) {
                int best = -1, best_pre = 0;
                for (int py = 0; py < 2; ++py)
                    for (int px = 0; px < 2; ++px) {
                        int y = oy * 2 + py, xx = ox * 2 + px, p = ref_b(b, y, xx, j);
                        if (best < 0 || p > best_pre) { best = y * w + xx; best_pre = p; }
                    }
                want_shortcut[(size_t)best * wp * 32 + j] += vout[((size_t)oy * b.out_w() + ox) * CP + j];
            }

    Rng r1(7), r2(7);
    Votes got = block.backward(vout, r1);
    Votes on_h = tb.backward(vout, r2);
    CHECK(tb.shortcut_votes() == want_shortcut, "shortcut votes wrong");
    Votes on_x = ta.backward(on_h, r2);
    for (size_t i = 0; i < on_x.size(); ++i) on_x[i] += want_shortcut[i];
    CHECK(got == on_x, "block votes != first conv's votes + shortcut votes");
    CHECK(std::equal(a1.weights(), a1.weights() + a1.num_weight_words(), a2.weights()) &&
          std::equal(b1.weights(), b1.weights() + b1.num_weight_words(), b2.weights()), "block weights differ");
}

// A small conv -> conv -> linear network must train to exactly the same
// weights with 1, 2 and 3 threads (and without a pool).
struct SmallNet {
    BinaryConv2d c1{8, 8, 3, 32, 3, 2}, c2{4, 4, 32, 40, 3, 2};
    BinaryLinear out{2 * 2 * 64, 40};
};

static std::unique_ptr<SmallNet> train_small(int threads, int steps, int batch = 1) {
    auto net = std::make_unique<SmallNet>();
    net->c1.randomize(1); net->c2.randomize(2); net->out.randomize(3);
    std::unique_ptr<ThreadPool> pool;
    if (threads > 0) pool = std::make_unique<ThreadPool>(threads);
    ConvTrainConfig cc;
    cc.pool = pool.get();
    cc.lr_shift = 2;
    cc.batch = batch;
    ConvTrainConfig first = cc;
    first.input_votes = false;
    LinearTrainConfig lc;
    lc.pool = pool.get();
    lc.lr_shift = 2;
    lc.train_wrong = true;
    lc.thresholds = ThresholdRule::ErrorDriven;
    ConvTrainer t1(net->c1, first), t2(net->c2, cc);
    LinearTrainer t3(net->out, lc);
    std::vector<Trainable*> layers{&t1, &t2, &t3};
    Rng data(5), rng(9);
    for (int s = 0; s < steps; ++s) {
        BitVec x = random_image(data, 8, 8, 3);
        int label = (int)data.below(10);
        train_step_with(layers, x, [&](const BitVec& o) { return class_votes(o, label); }, rng);
    }
    return net;
}

static bool same(const SmallNet& a, const SmallNet& b) {
    auto conv_same = [](const BinaryConv2d& p, const BinaryConv2d& q) {
        for (size_t i = 0; i < p.num_weight_words(); ++i) if (p.weights()[i] != q.weights()[i]) return false;
        for (int j = 0; j < p.out_c(); ++j) if (p.theta(j) != q.theta(j)) return false;
        return true;
    };
    if (!conv_same(a.c1, b.c1) || !conv_same(a.c2, b.c2)) return false;
    size_t nw = (size_t)a.out.out() * a.out.words_per_row();
    for (size_t i = 0; i < nw; ++i) if (a.out.weights()[i] != b.out.weights()[i]) return false;
    return true;
}

static void test_threads() {
    // The linear layer's single-thread path (no pool) uses different random
    // numbers, so compare pools of 1, 2 and 3 threads.
    auto one = train_small(1, 300);
    for (int t : {2, 3}) CHECK(same(*one, *train_small(t, 300)), "%d threads differ from 1", t);
    auto one_b = train_small(1, 300, 8);
    for (int t : {2, 3}) CHECK(same(*one_b, *train_small(t, 300, 8)), "mini-batch: %d threads differ from 1", t);
    auto again = train_small(1, 300);
    CHECK(same(*one, *again), "two runs with 1 thread differ");
    auto untouched = std::make_unique<SmallNet>();
    untouched->c1.randomize(1);
    CHECK(!std::equal(one->c1.weights(), one->c1.weights() + one->c1.num_weight_words(), untouched->c1.weights()),
          "first conv layer never changed");
}

int main() {
    test_thermometer_pixels();
    test_sliced();
    test_forward();
    test_backward();
    test_batched();
    test_residual_block();
    test_threads();
    if (failures) { printf("%d check(s) failed\n", failures); return 1; }
    printf("all binary conv checks passed\n");
    return 0;
}
