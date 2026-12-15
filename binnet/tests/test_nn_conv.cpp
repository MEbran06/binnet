// Convolution: values against a direct loop (outside pixels count as 0), pooling,
// flatten, and where the votes go.
#include "binnet/binnet.hpp"
#include "check.hpp"
using namespace binnet;

struct Net : Module {
    Conv c1{this, 6, 8, 5, 7, 3, 1};
    Conv c2{this, 6, 8, 5, 7, 3, 2};
};

static Tensor random_tensor(int T, int n, Rng& r) {
    Tensor x(T, n);
    for (int t = 0; t < T; ++t) for (int i = 0; i < n; ++i) x[t].set(i, r.next() & 1);
    return x;
}

int main() {
    Net m;
    m.init(4);
    for (int j = 0; j < 7; ++j) m.c1.weights().set_theta(j, j - 3);
    Rng r(6);
    const int H = 6, W = 8, C = 5, K = 3;
    Tensor x = random_tensor(H * W, C, r);
    // ---- values ----
    std::vector<std::vector<int>> pre(H * W, std::vector<int>(7));
    for (int y = 0; y < H; ++y)
        for (int xx = 0; xx < W; ++xx)
            for (int j = 0; j < 7; ++j) {
                int s = 0;
                for (int dy = 0; dy < K; ++dy)
                    for (int dx = 0; dx < K; ++dx) {
                        const int sy = y + dy - 1, sx = xx + dx - 1;
                        if (sy < 0 || sy >= H || sx < 0 || sx >= W) continue;
                        for (int c = 0; c < C; ++c) {
                            const bool wb = m.c1.weights().get_weight(j, (dy * K + dx) * C + c);
                            s += wb == x[sy * W + sx].get(c) ? 1 : -1;
                        }
                    }
                pre[y * W + xx][j] = s - m.c1.weights().theta(j);
            }
    Tensor y1 = m.c1(x);
    bool ok = y1.T() == H * W && y1.n == 7;
    for (int t = 0; t < H * W; ++t) for (int j = 0; j < 7; ++j) ok &= y1[t].get(j) == (pre[t][j] >= 0);
    CHECK(ok);
    // pooled: OR over each 2x2 block of the same convolution
    BinaryLinear& w2 = m.c2.weights();
    w2 = m.c1.weights();
    Tensor y2 = m.c2(x);
    ok = y2.T() == 12 && y2.n == 7;
    for (int Y = 0; Y < 3; ++Y) for (int X = 0; X < 4; ++X) for (int j = 0; j < 7; ++j) {
        bool any = false;
        for (int q = 0; q < 4; ++q) any |= pre[(2 * Y + q / 2) * W + 2 * X + q % 2][j] >= 0;
        ok &= y2[Y * 4 + X].get(j) == any;
    }
    CHECK(ok);
    // ---- votes: patches send each vote to the pixel it came from ----
    {
        Tape tape; TapeScope sc(&tape);
        Tensor xi = x; xi.node = tape.record(H * W, C, nullptr);
        Tensor p = patches(xi, H, W, K);
        CHECK(p.n == K * K * C && (int)p.zero.size() == H * W);
        CHECK(p.zero[0].get(0) && !p.zero[W + 1].get(0));   // corner pixel: offset (-1,-1) is outside
        std::vector<Votes> g(H * W, Votes(K * K * C));
        for (auto& v : g) for (int& q : v) q = (int)(r.next() % 9) - 4;
        for (int t = 0; t < H * W; ++t) tape.add(p.node, t, g[t]);
        tape.backward();
        std::vector<Votes> want(H * W, Votes(C, 0));
        for (int y = 0; y < H; ++y) for (int xx = 0; xx < W; ++xx) for (int dy = 0; dy < K; ++dy) for (int dx = 0; dx < K; ++dx) {
            const int sy = y + dy - 1, sx = xx + dx - 1;
            if (sy < 0 || sy >= H || sx < 0 || sx >= W) continue;
            for (int c = 0; c < C; ++c) want[sy * W + sx][c] += g[y * W + xx][(dy * K + dx) * C + c];
        }
        bool vok = true;
        for (int t = 0; t < H * W; ++t) vok &= tape.grad(xi.node)[t] == want[t];
        CHECK(vok);
    }
    // ---- votes: pooling sends a block's vote to its largest pre-activation; flatten splits ----
    {
        Tape tape; TapeScope sc(&tape);
        Tensor a = random_tensor(H * W, 7, r);
        a.node = tape.record(H * W, 7, nullptr);
        Tensor pooled = maxpool2(a, pre, H, W);
        Tensor f = flatten(pooled);
        CHECK(f.T() == 1 && f.n == 12 * 7);
        Votes v(12 * 7);
        for (int& q : v) q = (int)(r.next() % 7) - 3;
        tape.add(f.node, 0, v);
        tape.backward();
        bool vok = true;
        for (int Y = 0; Y < 3; ++Y) for (int X = 0; X < 4; ++X) for (int j = 0; j < 7; ++j) {
            int best = -1, bp = 0;
            for (int q = 0; q < 4; ++q) { const int t = (2 * Y + q / 2) * W + 2 * X + q % 2; if (best < 0 || pre[t][j] > bp) { best = t; bp = pre[t][j]; } }
            for (int q = 0; q < 4; ++q) {
                const int t = (2 * Y + q / 2) * W + 2 * X + q % 2;
                vok &= tape.grad(a.node)[t][j] == (t == best ? v[(Y * 4 + X) * 7 + j] : 0);
            }
        }
        CHECK(vok);
    }
    // ---- pixels(): one word group per pixel ----
    {
        BitVec img(3 * 2 * 32);   // 3 pixels, 40 bits each -> 2 words per pixel
        img.set(0 * 64 + 39, true); img.set(2 * 64 + 1, true);
        Tensor px = pixels(img, 3, 40);
        CHECK(px.T() == 3 && px.n == 40 && px[0].get(39) && px[2].get(1) && !px[1].get(1));
    }
    return test_result("test_nn_conv");
}
