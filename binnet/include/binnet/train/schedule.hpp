#pragma once
// Step-size schedules: the factor (1 = full steps, 0 = none) by which a trainer
// scales every learned part's steps, batch by batch. Like PyTorch's learning-rate
// schedulers, a schedule is made once and handed to the training loop, which
//
//   - reads rate() before each batch and calls step() after it,
//   - calls epoch_end(val) after each epoch with the validation loss (lower is
//     better; a schedule that does not look at it ignores it),
//   - stops when done() says so.
//
// Two schedules:
//
//   LinearToZero   the factor falls in a straight line from 1 at the first batch
//                  to 0 at the last of a fixed number of epochs ("decay to zero",
//                  Bergsma et al., "Straight to Zero", ICLR 2025).
//
//   StableCooldown full steps for as long as validation keeps improving; when it
//                  has not reached a new best for `patience` epochs, or when only
//                  a fifth of the maximum epochs is left, a linear cooldown to 0
//                  over a quarter as many epochs as the full-step phase took, so
//                  that the cooldown is a fifth of the run. Then training stops.
//                  This is "warmup-stable-decay" without the warmup, with the
//                  decay started by a plateau instead of a fixed step (Hagele et
//                  al., "Scaling Laws and Compute-Optimal Training Beyond Fixed
//                  Training Durations", NeurIPS 2024: a constant rate and a 20%
//                  linear cooldown matched the cosine schedule). The run length
//                  is no longer fixed in advance; epochs is only the maximum.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace binnet {

class Schedule {
public:
    virtual ~Schedule() = default;
    virtual double rate() const = 0;              // the factor for the next batch
    virtual void step() = 0;                      // a batch was trained
    virtual void epoch_end(double val) = 0;       // an epoch ended with this validation loss
    virtual bool done() const = 0;                // no more epochs
    virtual double epochs_left() const = 0;       // at most this many epochs remain
    virtual std::string status() const = 0;       // one line for the log, before an epoch
};

class LinearToZero : public Schedule {
public:
    LinearToZero(long batches_per_epoch, int epochs)
        : bpe_(std::max(1L, batches_per_epoch)), total_(bpe_ * std::max(1, epochs)), epochs_(std::max(1, epochs)) {}
    double rate() const override { return 1.0 - (double)b_ / total_; }
    void step() override { ++b_; }
    void epoch_end(double) override { ++e_; }
    bool done() const override { return e_ >= epochs_; }
    double epochs_left() const override { return epochs_ - e_; }
    std::string status() const override {
        char s[96];
        snprintf(s, sizeof s, "(steps %.2f -> %.2f of the start this epoch)",
                 1.0 - (double)b_ / total_, 1.0 - (double)(b_ + bpe_ - 1) / total_);
        return s;
    }
private:
    long bpe_, total_, b_ = 0;
    int epochs_, e_ = 0;
};

class StableCooldown : public Schedule {
public:
    StableCooldown(long batches_per_epoch, int max_epochs, int patience)
        : bpe_(std::max(1L, batches_per_epoch)), max_(std::max(2, max_epochs)), patience_(std::max(1, patience)) {}
    double rate() const override {
        if (!cooling_) return 1.0;
        return 1.0 - (double)cb_ / ((double)cool_ * bpe_);
    }
    void step() override { if (cooling_) ++cb_; }
    void epoch_end(double val) override {
        ++e_;
        if (cooling_) { if (e_ >= cool_end_) done_ = true; return; }
        if (val < best_) { best_ = val; bad_ = 0; } else ++bad_;
        // Latest start: the cooldown (a fifth of the run) must fit before max_.
        const int latest = max_ - std::max(1, (int)std::lround(max_ * 0.2));
        if (bad_ >= patience_ || e_ >= latest) {
            cooling_ = true;
            plateau_ = bad_ >= patience_;
            cool_ = std::max(1, (int)std::lround(e_ / 4.0));
            cool_end_ = e_ + cool_;
            cb_ = 0;
        }
    }
    bool done() const override { return done_; }
    double epochs_left() const override {
        if (cooling_) return cool_end_ - e_;
        const int latest = max_ - std::max(1, (int)std::lround(max_ * 0.2));
        return (latest - e_) + std::max(1, (int)std::lround(latest / 4.0));
    }
    std::string status() const override {
        char s[160];
        if (!cooling_)
            snprintf(s, sizeof s, "(full steps; %d epoch(s) since validation's last best, cooldown after %d)", bad_, patience_);
        else
            snprintf(s, sizeof s, "(cooldown%s, epoch %d of %d: steps %.2f -> %.2f of the start)",
                     plateau_ ? " after a plateau" : " at the epoch limit", cool_ - (cool_end_ - e_) + 1, cool_,
                     rate(), 1.0 - (double)(cb_ + bpe_ - 1) / ((double)cool_ * bpe_));
        return s;
    }
private:
    long bpe_;
    int max_, patience_;
    int e_ = 0, bad_ = 0;
    double best_ = 1e300;
    bool cooling_ = false, plateau_ = false, done_ = false;
    int cool_ = 0, cool_end_ = 0;
    long cb_ = 0;                                  // batches into the cooldown
};

}  // namespace binnet
