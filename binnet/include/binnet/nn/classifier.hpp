#pragma once
// Classifier: an output layer that picks one of `classes` classes, trained for
// accuracy.
//
// Each class owns a block of 4 output bits. The target class's block should fire,
// the others not: the target's bits always get a vote to fire, another class's bit
// gets a vote to stop only when it fired (pushing every wrong bit off on every
// sample would make "all off" a safe answer). Outputs that are wrong, or right but
// close to their threshold, are trained.
//
// The predicted class is the block with the most fired bits; ties go to the
// larger sum of the block's pre-activations.

#include <vector>

#include "binnet/nn/head.hpp"
#include "binnet/nn/linear_core.hpp"

namespace binnet {

class Classifier : public Head {
public:
    static constexpr int BLOCK = 4;   // output bits per class

    Classifier(Module* owner, int in, int classes)
        : Head(owner), core_(in, classes * BLOCK, Rule::Perceptron), classes_(classes) {}

    Output operator()(const Tensor& h) {
        Output o;
        o.head = this;
        Tensor y = core_.forward(h, &o.y);
        o.node = y.node;
        return o;
    }

    int classes() const override { return classes_; }

    void scores(const std::vector<int>& y, std::vector<double>& s) const override {
        s.assign(classes_, 0.0);
        for (int b = 0; b < classes_ * BLOCK; ++b)
            s[b / BLOCK] += (y[b] >= 0 ? 1048576.0 : 0.0) + y[b];   // fired bits first, then the sum
    }

    double loss(const Output& o, const std::vector<int>& targets) override {
        Tape* tp = current_tape();
        if (!tp || o.node < 0) return 0;
        const int D = classes_ * BLOCK;
        Votes v(D);
        std::vector<double> s;
        double wrong = 0;
        for (int t = 0; t < o.T(); ++t) {
            const int lab = targets[t];
            if (lab < 0) continue;
            for (int b = 0; b < D; ++b) v[b] = b / BLOCK == lab ? 1 : (o.y[t][b] >= 0 ? -1 : 0);
            tp->add(o.node, t, v);
            scores(o.y[t], s);
            wrong += (std::max_element(s.begin(), s.end()) - s.begin()) != lab;
        }
        return wrong;
    }

    const char* kind() const override { return "classifier"; }
    void reset(uint64_t seed) override { core_.reset(seed); }
    void save_params(Writer& w, const std::string& p) const override { core_.save(w, p); }
    bool load_params(Reader& r, const std::string& p) override { return core_.load(r, p); }
    long param_bits() const override { return core_.bits(); }

    void train_begin(const TrainSetup& s) override { core_.train_begin(s); }
    void set_rate(double r) override { core_.set_rate(r); }
    void sample_begin(int w) override { core_.sample_begin(w); }
    void sample_end(int w, Rng& rng) override { core_.sample_end(w, rng); }
    int merge_tasks() const override { return core_.merge_tasks(); }
    void merge(int task, uint64_t seed) override { core_.merge(task, seed); }
    void batch_end(double) override { core_.batch_end(); }
    void train_end() override { core_.train_end(); }

private:
    LinearCore core_;
    int classes_;
};

}  // namespace binnet
