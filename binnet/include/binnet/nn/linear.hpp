#pragma once
// Linear: a fully binary hidden layer, y = sign(W x - theta) at every position.

#include "binnet/nn/linear_core.hpp"

namespace binnet {

class Linear : public Module {
public:
    Linear(Module* owner, int in, int out) : Module(owner), core_(in, out, Rule::Hidden) {}

    Tensor operator()(const Tensor& x) { return core_.forward(x); }

    int in() const { return core_.in(); }
    int out() const { return core_.out(); }
    BinaryLinear& weights() { return core_.W; }
    LinearCore& core() { return core_; }

    const char* kind() const override { return "linear"; }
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
};

}  // namespace binnet
