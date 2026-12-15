#pragma once
// Module: the base class of every model and layer, like torch.nn.Module.
//
// A model is a class that derives from Module, holds its layers as members and
// says in forward() how they connect:
//
//     struct MLP : Module {
//         Linear l1{this, 784, 1024};
//         Classifier out{this, 1024, 10};
//         Output forward(const BitVec& x) { return out(l1(Tensor(x))); }
//     };
//
// Each layer is given its owner (`this`), which registers it. That is all the
// Trainer and save/load need: they visit the registered layers in the order they
// were declared. Layers that learn override the training hooks below; the
// Trainer calls them, a user never does.

#include <cstdint>
#include <string>
#include <vector>

#include "binnet/nn/io.hpp"
#include "binnet/train/binary_train.hpp"   // Rng

namespace binnet {

// splitmix64: turns any number into a well-mixed 64-bit seed.
inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

class ThreadPool;

// What a learning layer needs to know before training starts.
struct TrainSetup {
    int workers = 1;     // training threads; each has its own copy of the training state
    int batch = 16;      // samples per weight update
    double lr = 1.0;     // step probability factor for every learning layer
    ThreadPool* pool = nullptr;   // one sample per update: layers split their work over this
};

class Module {
public:
    Module() = default;
    explicit Module(Module* owner) { if (owner) owner->children_.push_back(this); }
    virtual ~Module() = default;
    Module(const Module&) = delete;              // layers are registered by address
    Module& operator=(const Module&) = delete;

    // A short name for the kind of layer, used in the model file ("linear").
    virtual const char* kind() const { return "module"; }

    // ---- parameters (override in layers that have numbers to keep) ----
    virtual void reset(uint64_t /*seed*/) {}         // fresh random starting values
    virtual void save_params(Writer&, const std::string& /*prefix*/) const {}
    virtual bool load_params(Reader&, const std::string& /*prefix*/) { return true; }
    virtual long param_bits() const { return 0; }   // for reports: how much the layer stores

    // ---- training hooks (override in layers that learn; called by the Trainer) ----
    virtual void train_begin(const TrainSetup&) {}
    virtual void set_rate(double /*rate*/) {}        // step-size factor for the next batch
    virtual void sample_begin(int /*worker*/) {}
    virtual void sample_end(int /*worker*/, Rng&) {}
    virtual int  merge_tasks() const { return 0; }   // independent pieces of the batch-end update
    virtual void merge(int /*task*/, uint64_t /*seed*/) {}
    virtual void batch_end(double /*rate*/) {}       // after all merge tasks of the batch
    virtual void train_end() {}

    // This module and all registered below it, depth-first in declaration order.
    std::vector<Module*> modules() {
        std::vector<Module*> out;
        collect(out);
        return out;
    }

    // Fresh random starting values for every layer (each from its own seed). The
    // Trainer does this before training a model that was neither initialized nor loaded.
    void init(uint64_t seed) {
        auto ms = modules();
        for (size_t i = 0; i < ms.size(); ++i) ms[i]->reset(mix64(seed * 0x100000001B3ull + i));
        initialized_ = true;
    }
    bool initialized() const { return initialized_; }

    // ---- saving and loading ----
    std::vector<uint8_t> to_bytes() {
        Writer w;
        auto ms = modules();
        for (size_t i = 0; i < ms.size(); ++i) ms[i]->save_params(w, prefix(i, ms[i]));
        return w.bytes();
    }
    bool from_bytes(const uint8_t* p, size_t n, std::string* error = nullptr) {
        Reader r;
        bool ok = r.parse(p, n);
        auto ms = modules();
        for (size_t i = 0; ok && i < ms.size(); ++i) ok = ms[i]->load_params(r, prefix(i, ms[i]));
        if (!ok && error) *error = r.error();
        if (ok) initialized_ = true;
        return ok;
    }
    bool save(const std::string& path) { return write_file(path, to_bytes()); }
    bool load(const std::string& path, std::string* error = nullptr) {
        std::vector<uint8_t> b;
        if (!read_file(path, b)) { if (error) *error = "cannot read " + path; return false; }
        return from_bytes(b.data(), b.size(), error);
    }

    long total_param_bits() {
        long n = 0;
        for (Module* m : modules()) n += m->param_bits();
        return n;
    }

private:
    void collect(std::vector<Module*>& out) {
        out.push_back(this);
        for (Module* c : children_) c->collect(out);
    }
    static std::string prefix(size_t i, const Module* m) { return std::to_string(i) + "." + m->kind() + "."; }
    std::vector<Module*> children_;
    bool initialized_ = false;
};

}  // namespace binnet
