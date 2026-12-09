#pragma once
// Training for BinaryConv2d. Same ideas as LinearTrainer (linear_trainer.hpp),
// with two differences that come from weight sharing:
//
// 1. Pooling. A pooled output bit is OR of 2x2 positions, i.e. the sign of the
//    largest of their 4 pre-activations. Its vote goes to that position only,
//    exactly like max-pooling in float backprop.
//
// 2. Shared weights. Every position uses the same kernels, so one image gives
//    a kernel many nudge requests (one per trained position), and they can
//    disagree. For every weight bit we count, over the trained positions, how
//    many want it to be 1 (target ? input bit : ~input bit) and how many want 0,
//    and nudge its counter once toward the majority: the binary version of
//    adding up the gradients of all positions. The counting is bit-sliced
//    (sliced_add in binary_train.hpp): 32 weight bits are counted per operation.
//    With margin_scale > 0, a weight is only nudged when the majority wins by at
//    least margin_scale * sqrt(number of positions), i.e. by more than chance.
//
// Votes for the input (the layer below) are the transposed convolution: input
// pixel q collects, from every trained position whose kernel covers q, +1 per
// channel where that kernel's weight agrees with the target and -1 where not.
// Also bit-sliced.
//
// Residual layers (layer.skip() != 0): every vote on an output also goes
// straight down the shortcut, to the same pixel and channel of the input (for
// pooled outputs, the pixel that won the max), on top of the votes from the
// convolution. Like the identity path of a ResNet, this carries the training
// signal to lower layers without passing through the kernels or the selection.
//
// Thresholds keep each channel's output bits on about half the time, counted
// over all output pixels of the image (Balance rule, one decision per image).
//
// Multi-core: forward and input votes are split by image rows, the weight
// update by kernels. Random numbers for the update come from the kernel block
// and the step number, so results are identical for any number of threads,
// including running without a pool.

#include "binnet/binary_conv.hpp"
#include "binnet/train/binary_train.hpp"
#include "binnet/train/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace binnet {

struct ConvTrainConfig {
    int    lr_shift     = 4;     // each nudge reaches a weight with probability 1/2^lr_shift
    double window_scale = 2.0;   // window / surrogate width: window_scale * sqrt(fan-in)
    bool   surrogate    = true;  // pick positions with f(vote) * sech²(pre / W), else hard window
    double margin_scale = 0.0;   // majority must win by margin_scale * sqrt(n) (0 = any majority)
    bool   centered     = false; // compare positions that want "on" with those that want "off"
                                 // instead of a plain majority (see update_kernels)
    int    batch        = 1;     // add up each weight's votes over this many images, then
                                 // nudge once by the sign of the total (mini-batch)
    bool   input_votes  = true;  // false for the first layer: nothing below needs votes
    ThreadPool* pool = nullptr;  // several CPU cores; nullptr = this thread only
};

class ConvTrainer : public Trainable {
public:
    // `layer` must already have its starting weights (e.g. layer.randomize()).
    ConvTrainer(BinaryConv2d& layer, const ConvTrainConfig& cfg)
        : L_(layer), cfg_(cfg),
          H_(layer.in_h()), W_(layer.in_w()), C_(layer.out_c()), CP_(layer.out_words_per_pixel() * 32),
          OH_(layer.out_h()), OW_(layer.out_w()), P_(layer.pool()), k_(layer.kernel_size()),
          wpi_(layer.in_words_per_pixel()), wpo_(layer.out_words_per_pixel()),
          window_((int)std::lround(cfg.window_scale * std::sqrt((double)layer.fan_in()))),
          surrogate_scale_(surrogate_scale(window_)),
          opt_(layer.weights(), layer.num_weight_words(), cfg.lr_shift),
          pre_((size_t)H_ * W_ * C_), src_((size_t)OH_ * OW_ * C_),
          active_(H_ * W_ * CP_), target_(H_ * W_ * CP_), sel_(C_),
          count_bits_(bits_for((long)H_ * W_)), vote_bits_(bits_for((long)k_ * k_ * C_)),
          acc_(cfg.batch > 1 ? layer.num_weight_words() * 32 : 0, 0) {}

    BitVec forward_train(const BitVec& x) override { return forward_train_skip(x, nullptr); }

    // Residual bits from `skip_src` instead of x (a ResNet block's second
    // convolution). The shortcut's votes then go to shortcut_votes() instead of
    // being added to the votes backward() returns.
    BitVec forward_train_skip(const BitVec& x, const BitVec* skip_src) {
        x_ = x;
        external_skip_ = skip_src != nullptr;
        if (skip_src) skip_x_ = *skip_src;
        y_ = BitVec(L_.out_bits());
        blocks(OH_, 1, [&](int b, int e) {
            for (int oy = b; oy < e; ++oy)
                for (int ox = 0; ox < OW_; ++ox) {
                    const int opix = oy * OW_ + ox;
                    int* best_src = &src_[(size_t)opix * C_];
                    for (int py = 0; py < P_; ++py)
                        for (int px = 0; px < P_; ++px) {
                            int pos = (oy * P_ + py) * W_ + (ox * P_ + px);
                            int* pre = &pre_[(size_t)pos * C_];
                            L_.preacts_at(x, oy * P_ + py, ox * P_ + px, pre, external_skip_ ? &skip_x_ : nullptr);
                            for (int j = 0; j < C_; ++j)
                                if ((py | px) == 0 || pre[j] > pre_[(size_t)best_src[j] * C_ + j])
                                    best_src[j] = pos;
                        }
                    uint32_t* dst = &y_.words[(size_t)opix * wpo_];
                    for (int j = 0; j < C_; ++j)
                        if (pre_[(size_t)best_src[j] * C_ + j] >= 0) dst[j >> 5] |= 1u << (j & 31);
                }
        });
        return y_;
    }

    Votes backward(const Votes& votes_on_output, Rng& rng) override {
        select(votes_on_output, rng);
        Votes votes_on_input = cfg_.input_votes ? input_votes() : Votes(L_.in_bits(), 0);
        if (L_.skip() && external_skip_) {
            shortcut_votes_.assign(L_.in_bits(), 0);
            add_shortcut_votes(votes_on_output, shortcut_votes_);
        } else if (L_.skip() && cfg_.input_votes) {
            add_shortcut_votes(votes_on_output, votes_on_input);
        }
        update_kernels(rng);
        balance(rng);
        return votes_on_input;
    }

    void set_lr_shift(int s) { opt_.set_lr_shift(s); }

    // Votes for the shortcut's source, after backward() of a step that used
    // forward_train_skip.
    const Votes& shortcut_votes() const { return shortcut_votes_; }

    // Mini-batch vote totals, one per weight bit (empty when batch == 1).
    const std::vector<int32_t>& batch_totals() const { return acc_; }

    // Positions trained in the last step (for diagnostics).
    long last_selected() const {
        long n = 0;
        for (const auto& s : sel_) n += (long)s.size();
        return n;
    }

private:
    template <typename F>
    void blocks(int n, int block, F&& fn) const {
        if (cfg_.pool) cfg_.pool->for_each_block(n, block, fn);
        else fn(0, n);
    }

    // 1. Route each output vote to its position (the max of its pool window)
    //    and decide which positions to train, as select_active(_surrogate) does.
    void select(const Votes& v, Rng& rng) {
        std::fill(active_.words.begin(), active_.words.end(), 0u);
        std::fill(target_.words.begin(), target_.words.end(), 0u);
        for (auto& s : sel_) s.clear();

        uint64_t sum_sq = 0, nonzero = 0;
        for (int opix = 0; opix < OH_ * OW_; ++opix)
            for (int j = 0; j < C_; ++j) {
                int vj = v[(size_t)opix * CP_ + j];
                if (vj) { sum_sq += (uint64_t)((int64_t)vj * vj); ++nonzero; }
            }
        if (!nonzero) return;
        uint64_t rms = isqrt(sum_sq / nonzero);
        uint64_t rms2 = 2 * (rms > 0 ? rms : 1);

        for (int opix = 0; opix < OH_ * OW_; ++opix)
            for (int j = 0; j < C_; ++j) {
                int vj = v[(size_t)opix * CP_ + j];
                if (!vj) continue;
                int pos = src_[(size_t)opix * C_ + j];
                int pre = pre_[(size_t)pos * C_ + j];
                bool train;
                if (cfg_.surrogate) {
                    uint64_t mag = (uint64_t)(vj < 0 ? -vj : vj);
                    uint32_t f = mag >= rms2 ? 65535u : (uint32_t)(mag * 65535u / rms2);
                    uint32_t p = (f * surrogate_g(pre, surrogate_scale_)) >> 16;
                    train = (rng.next() & 0xFFFFu) < p;
                } else {
                    train = std::abs(pre) <= window_;
                }
                if (!train) continue;
                active_.set(pos * CP_ + j, true);
                target_.set(pos * CP_ + j, vj > 0);
                sel_[j].push_back(pos * 2 + (vj > 0));
            }
    }

    // 2. Transposed convolution of the trained positions, bit-sliced per input pixel.
    Votes input_votes() const {
        Votes votes(L_.in_bits(), 0);
        if (last_selected() == 0) return votes;
        const int r = k_ / 2, B = vote_bits_, cin = L_.in_c();
        blocks(H_, 1, [&](int b, int e) {
            std::vector<uint32_t> planes((size_t)wpi_ * B);
            for (int qy = b; qy < e; ++qy)
                for (int qx = 0; qx < W_; ++qx) {
                    std::fill(planes.begin(), planes.end(), 0u);
                    int n = 0;
                    for (int dy = 0; dy < k_; ++dy) {
                        int py = qy - dy + r;
                        if (py < 0 || py >= H_) continue;
                        for (int dx = 0; dx < k_; ++dx) {
                            int px = qx - dx + r;
                            if (px < 0 || px >= W_) continue;
                            const int pos = py * W_ + px, o = dy * k_ + dx;
                            for (int a = 0; a < wpo_; ++a) {
                                uint32_t act = active_.words[(size_t)pos * wpo_ + a];
                                uint32_t tgt = target_.words[(size_t)pos * wpo_ + a];
                                while (act) {
                                    int bit = ctz32(act);
                                    act &= act - 1;
                                    const uint32_t* K = L_.kernel(a * 32 + bit) + o * wpi_;
                                    uint32_t t = ((tgt >> bit) & 1u) ? ~0u : 0u;
                                    for (int wi = 0; wi < wpi_; ++wi)
                                        sliced_add(&planes[(size_t)wi * B], B, ~(K[wi] ^ t) & L_.channel_mask(wi));
                                    ++n;
                                }
                            }
                        }
                    }
                    if (!n) continue;
                    int* out = &votes[((size_t)qy * W_ + qx) * wpi_ * 32];
                    for (int ch = 0; ch < cin; ++ch)
                        out[ch] = 2 * sliced_lane(&planes[(size_t)(ch >> 5) * B], B, ch & 31) - n;
                }
        });
        return votes;
    }

    // 2b. Residual shortcut: each output vote goes to the same pixel and channel
    //     of the input (in == out channels, so the layouts match).
    void add_shortcut_votes(const Votes& v, Votes& in) const {
        const int ipp = wpi_ * 32;   // vote entries per input pixel
        for (int opix = 0; opix < OH_ * OW_; ++opix)
            for (int j = 0; j < C_; ++j) {
                int vj = v[(size_t)opix * CP_ + j];
                if (vj) in[(size_t)src_[(size_t)opix * C_ + j] * ipp + j] += vj;
            }
    }

    // 3. Majority vote per weight bit over the trained positions, then one nudge.
    //
    // Plain majority: a weight bit moves toward 1 if more trained positions want
    // it to be 1 (target ? input bit : ~input bit) than 0.
    //
    // Centered: a weight bit moves toward 1 if its input bit is 1 more often at
    // the positions that want the channel on (a / n_on) than at the positions
    // that want it off (b / n_off), and toward 0 if less often. This asks whether
    // the input bit tells "on" from "off" apart. The plain majority also follows
    // how common the bit is: when most positions want "on", every kernel is
    // pulled toward the image's average patch, a shift the thresholds then cancel.
    //
    // Mini-batch (batch > 1): each image adds every weight's vote margin to an
    // integer, plain (want-1 positions minus want-0 positions) or centered
    // (2 * (a * n_off - b * n_on) / (n_on + n_off)); every `batch` images each
    // weight is nudged once by the sign of its total, and the totals restart.
    void update_kernels(Rng& rng) {
        if (cfg_.batch > 1) { update_kernels_batched(rng); return; }
        if (cfg_.centered) { update_kernels_centered(rng); return; }
        if (!seeded_) { block_seed_ = (uint64_t)rng.next() << 32 | rng.next(); seeded_ = true; }
        ++step_;
        const int r = k_ / 2, B = count_bits_, wpk = L_.words_per_kernel(), kk = k_ * k_;
        blocks(C_, 4, [&](int b, int e) {
            Rng block_rng(mix64(block_seed_ ^ mix64(step_ * 0x9E3779B97F4A7C15ULL + (uint64_t)b)));
            std::vector<uint32_t> planes((size_t)wpk * B);
            std::vector<int> n(kk);
            for (int j = b; j < e; ++j) {
                if (sel_[j].empty()) continue;
                std::fill(planes.begin(), planes.end(), 0u);
                std::fill(n.begin(), n.end(), 0);
                for (int entry : sel_[j]) {
                    const int pos = entry >> 1, y = pos / W_, x = pos % W_;
                    const bool target = entry & 1;
                    for (int dy = 0; dy < k_; ++dy) {
                        int iy = y + dy - r;
                        if (iy < 0 || iy >= H_) continue;
                        for (int dx = 0; dx < k_; ++dx) {
                            int ix = x + dx - r;
                            if (ix < 0 || ix >= W_) continue;
                            const int o = dy * k_ + dx;
                            ++n[o];
                            const uint32_t* in = &x_.words[((size_t)iy * W_ + ix) * wpi_];
                            for (int wi = 0; wi < wpi_; ++wi)
                                sliced_add(&planes[(size_t)(o * wpi_ + wi) * B], B,
                                           (target ? in[wi] : ~in[wi]) & L_.channel_mask(wi));
                        }
                    }
                }
                for (int o = 0; o < kk; ++o) {
                    const long nn = n[o];
                    if (!nn) continue;
                    long m = std::max(1L, std::lround(cfg_.margin_scale * std::sqrt((double)nn)));
                    for (int wi = 0; wi < wpi_; ++wi) {
                        const uint32_t* pl = &planes[(size_t)(o * wpi_ + wi) * B];
                        uint32_t up   = sliced_greater(pl, B, (nn + m + 1) / 2 - 1);       // 2*ones - n >= m
                        uint32_t down = nn - m < 0 ? 0u : ~sliced_greater(pl, B, (nn - m) / 2); // n - 2*ones >= m
                        uint32_t allowed = (up | down) & L_.channel_mask(wi);
                        if (allowed)
                            opt_.nudge((size_t)j * wpk + o * wpi_ + wi, up, allowed, block_rng);
                    }
                }
            }
        });
    }

    void update_kernels_centered(Rng& rng) {
        if (!seeded_) { block_seed_ = (uint64_t)rng.next() << 32 | rng.next(); seeded_ = true; }
        ++step_;
        const int r = k_ / 2, B = count_bits_, wpk = L_.words_per_kernel(), kk = k_ * k_;
        blocks(C_, 4, [&](int b, int e) {
            Rng block_rng(mix64(block_seed_ ^ mix64(step_ * 0x9E3779B97F4A7C15ULL + (uint64_t)b)));
            std::vector<uint32_t> on_planes((size_t)wpk * B), off_planes((size_t)wpk * B);
            std::vector<int> n_on(kk), n_off(kk);
            for (int j = b; j < e; ++j) {
                if (sel_[j].empty()) continue;
                std::fill(on_planes.begin(), on_planes.end(), 0u);
                std::fill(off_planes.begin(), off_planes.end(), 0u);
                std::fill(n_on.begin(), n_on.end(), 0);
                std::fill(n_off.begin(), n_off.end(), 0);
                for (int entry : sel_[j]) {
                    const int pos = entry >> 1, y = pos / W_, x = pos % W_;
                    const bool target = entry & 1;
                    std::vector<uint32_t>& planes = target ? on_planes : off_planes;
                    std::vector<int>& n = target ? n_on : n_off;
                    for (int dy = 0; dy < k_; ++dy) {
                        int iy = y + dy - r;
                        if (iy < 0 || iy >= H_) continue;
                        for (int dx = 0; dx < k_; ++dx) {
                            int ix = x + dx - r;
                            if (ix < 0 || ix >= W_) continue;
                            const int o = dy * k_ + dx;
                            ++n[o];
                            const uint32_t* in = &x_.words[((size_t)iy * W_ + ix) * wpi_];
                            for (int wi = 0; wi < wpi_; ++wi)
                                sliced_add(&planes[(size_t)(o * wpi_ + wi) * B], B, in[wi] & L_.channel_mask(wi));
                        }
                    }
                }
                for (int o = 0; o < kk; ++o) {
                    const long n1 = n_on[o], n0 = n_off[o];
                    if (!n1 || !n0) continue;                       // nothing to compare
                    for (int wi = 0; wi < wpi_; ++wi) {
                        const uint32_t mask = L_.channel_mask(wi);
                        const uint32_t* pa = &on_planes[(size_t)(o * wpi_ + wi) * B];
                        const uint32_t* pb = &off_planes[(size_t)(o * wpi_ + wi) * B];
                        uint32_t up = 0, down = 0;
                        for (int lane = 0; lane < 32; ++lane) {
                            if (!((mask >> lane) & 1u)) continue;
                            long lhs = (long)sliced_lane(pa, B, lane) * n0, rhs = (long)sliced_lane(pb, B, lane) * n1;
                            if (lhs > rhs) up |= 1u << lane;
                            else if (lhs < rhs) down |= 1u << lane;
                        }
                        if (up | down)
                            opt_.nudge((size_t)j * wpk + o * wpi_ + wi, up, up | down, block_rng);
                    }
                }
            }
        });
    }

    void update_kernels_batched(Rng& rng) {
        if (!seeded_) { block_seed_ = (uint64_t)rng.next() << 32 | rng.next(); seeded_ = true; }
        ++step_;
        const bool apply = step_ % (uint64_t)cfg_.batch == 0;
        const int r = k_ / 2, B = count_bits_, wpk = L_.words_per_kernel(), kk = k_ * k_;
        blocks(C_, 4, [&](int b, int e) {
            Rng block_rng(mix64(block_seed_ ^ mix64(step_ * 0x9E3779B97F4A7C15ULL + (uint64_t)b)));
            // plain: planes_a counts positions that want a 1; centered: planes_a counts
            // 1 inputs at "on" positions and planes_b 1 inputs at "off" positions.
            std::vector<uint32_t> planes_a((size_t)wpk * B), planes_b((size_t)wpk * B);
            std::vector<int> n_a(kk), n_b(kk);
            for (int j = b; j < e; ++j) {
                int32_t* acc = &acc_[(size_t)j * wpk * 32];
                if (!sel_[j].empty()) {
                    std::fill(planes_a.begin(), planes_a.end(), 0u);
                    std::fill(planes_b.begin(), planes_b.end(), 0u);
                    std::fill(n_a.begin(), n_a.end(), 0);
                    std::fill(n_b.begin(), n_b.end(), 0);
                    for (int entry : sel_[j]) {
                        const int pos = entry >> 1, y = pos / W_, x = pos % W_;
                        const bool target = entry & 1;
                        for (int dy = 0; dy < k_; ++dy) {
                            int iy = y + dy - r;
                            if (iy < 0 || iy >= H_) continue;
                            for (int dx = 0; dx < k_; ++dx) {
                                int ix = x + dx - r;
                                if (ix < 0 || ix >= W_) continue;
                                const int o = dy * k_ + dx;
                                const uint32_t* in = &x_.words[((size_t)iy * W_ + ix) * wpi_];
                                if (cfg_.centered) {
                                    std::vector<uint32_t>& pl = target ? planes_a : planes_b;
                                    ++(target ? n_a : n_b)[o];
                                    for (int wi = 0; wi < wpi_; ++wi)
                                        sliced_add(&pl[(size_t)(o * wpi_ + wi) * B], B, in[wi] & L_.channel_mask(wi));
                                } else {
                                    ++n_a[o];
                                    for (int wi = 0; wi < wpi_; ++wi)
                                        sliced_add(&planes_a[(size_t)(o * wpi_ + wi) * B], B,
                                                   (target ? in[wi] : ~in[wi]) & L_.channel_mask(wi));
                                }
                            }
                        }
                    }
                    for (int o = 0; o < kk; ++o) {
                        const long n1 = n_a[o], n0 = n_b[o];
                        if (cfg_.centered ? (!n1 || !n0) : !n1) continue;
                        for (int wi = 0; wi < wpi_; ++wi) {
                            const uint32_t mask = L_.channel_mask(wi);
                            const uint32_t* pa = &planes_a[(size_t)(o * wpi_ + wi) * B];
                            const uint32_t* pb = &planes_b[(size_t)(o * wpi_ + wi) * B];
                            int32_t* a = &acc[(size_t)(o * wpi_ + wi) * 32];
                            for (int lane = 0; lane < 32; ++lane) {
                                if (!((mask >> lane) & 1u)) continue;
                                long ones = sliced_lane(pa, B, lane);
                                a[lane] += cfg_.centered
                                    ? (int32_t)(2 * (ones * n0 - (long)sliced_lane(pb, B, lane) * n1) / (n1 + n0))
                                    : (int32_t)(2 * ones - n1);
                            }
                        }
                    }
                }
                if (!apply) continue;
                for (int w = 0; w < wpk; ++w) {
                    int32_t* a = &acc[(size_t)w * 32];
                    uint32_t up = 0, down = 0;
                    for (int lane = 0; lane < 32; ++lane) {
                        if (a[lane] > 0) up |= 1u << lane;
                        else if (a[lane] < 0) down |= 1u << lane;
                        a[lane] = 0;
                    }
                    uint32_t allowed = (up | down) & L_.channel_mask(w % wpi_);
                    if (allowed) opt_.nudge((size_t)j * wpk + w, up, allowed, block_rng);
                }
            }
        });
    }

    // 4. Keep each channel's output bits on about half the time.
    void balance(Rng& rng) {
        const int npix = OH_ * OW_;
        for (int j = 0; j < C_; ++j) {
            if (rng.below(8) != 0) continue;
            int on = 0;
            for (int p = 0; p < npix; ++p) on += (y_.words[(size_t)p * wpo_ + (j >> 5)] >> (j & 31)) & 1u;
            if (2 * on > npix)      L_.set_theta(j, L_.theta(j) + 1);
            else if (2 * on < npix) L_.set_theta(j, L_.theta(j) - 1);
        }
    }

    static uint64_t mix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    BinaryConv2d& L_;
    ConvTrainConfig cfg_;
    int H_, W_, C_, CP_, OH_, OW_, P_, k_, wpi_, wpo_, window_;
    uint32_t surrogate_scale_;
    CounterOptimizer opt_;
    std::vector<int> pre_;                 // H*W*C pre-activations, before pooling
    std::vector<int> src_;                 // for each pooled output: the position that won the max
    BitVec x_, y_;
    bool external_skip_ = false;           // last forward used forward_train_skip
    BitVec skip_x_;                        // its shortcut source
    Votes shortcut_votes_;
    BitVec active_, target_;               // trained positions, laid out like an image
    std::vector<std::vector<int>> sel_;    // per kernel: trained positions (pos * 2 + target)
    int count_bits_, vote_bits_;
    std::vector<int32_t> acc_;             // mini-batch: running vote total per weight bit
    bool seeded_ = false;
    uint64_t block_seed_ = 0, step_ = 0;
};

}  // namespace binnet
