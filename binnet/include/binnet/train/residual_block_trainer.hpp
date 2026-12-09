#pragma once
// Training for a residual block (residual_block.hpp): two ConvTrainers plus
// the shortcut. Votes on the block's output reach its input two ways:
//   - through both convolutions: b's votes for h, then a's votes for x
//   - straight down the shortcut: every vote on b's output goes to the same
//     pixel and channel of x
// and the block returns their sum, like the two gradient paths of a ResNet block.

#include "binnet/residual_block.hpp"
#include "binnet/train/conv_trainer.hpp"

#include <cassert>

namespace binnet {

class ResidualBlockTrainer : public Trainable {
public:
    // b.skip() must be set. Both layers must already have their starting weights.
    ResidualBlockTrainer(BinaryConv2d& a, BinaryConv2d& b, const ConvTrainConfig& cfg)
        : a_(a, cfg), b_(b, cfg) {
        assert(b.skip() != 0 && a.in_c() == b.out_c());
    }

    BitVec forward_train(const BitVec& x) override {
        x_ = x;
        BitVec h = a_.forward_train(x);
        return b_.forward_train_skip(h, &x_);
    }

    Votes backward(const Votes& votes_on_output, Rng& rng) override {
        Votes on_h = b_.backward(votes_on_output, rng);
        Votes on_x = a_.backward(on_h, rng);
        const Votes& shortcut = b_.shortcut_votes();
        for (size_t i = 0; i < on_x.size(); ++i) on_x[i] += shortcut[i];
        return on_x;
    }

    void set_lr_shift(int s) { a_.set_lr_shift(s); b_.set_lr_shift(s); }

private:
    ConvTrainer a_, b_;
    BitVec x_;
};

}  // namespace binnet
