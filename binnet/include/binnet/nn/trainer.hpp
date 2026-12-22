#pragma once
// Trainer: trains a model on a dataset, like a few lines of a PyTorch loop.
//
//     Trainer trainer(model, TrainConfig().epochs(20).threads(8));
//     trainer.fit(train, &val);
//
// A dataset is any class with
//     size_t size() const;
//     Example<In> get(size_t i) const;     // thread-safe
// where the model has `Output forward(const In&)` (see Example in tensor.hpp).
//
// Each epoch visits the samples in a new random order, in batches. Within a batch
// the samples are spread over the threads and the weights are frozen; at the
// batch end the collected votes are applied. Results do not depend on the number
// of threads. The step size falls in a straight line to zero over the run. With
// a validation set, the model is evaluated after every epoch and the best epoch's
// model is kept at the end (best accuracy for a Classifier, lowest cross-entropy
// for a Softmax head).
//
// Options: epochs, batch (samples per weight update), lr (a factor on every step's
// probability: smaller = smaller, steadier steps), threads, seed,
// samples_per_epoch (default: the whole dataset), save_best (a file to keep the
// best model in), quiet.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <thread>
#include <vector>

#include "binnet/nn/head.hpp"
#include "binnet/nn/module.hpp"
#include "binnet/nn/tensor.hpp"
#include "binnet/train/schedule.hpp"
#include "binnet/train/thread_pool.hpp"

namespace binnet {

class TrainConfig {
public:
    TrainConfig& epochs(int n) { epochs_ = n; return *this; }
    TrainConfig& batch(int n) { batch_ = n; return *this; }
    TrainConfig& lr(double f) { lr_ = f; return *this; }
    TrainConfig& threads(int n) { threads_ = n; return *this; }
    TrainConfig& seed(uint64_t s) { seed_ = s; return *this; }
    TrainConfig& samples_per_epoch(long n) { spe_ = n; return *this; }   // 0 = the whole dataset
    TrainConfig& quiet(bool q) { quiet_ = q; return *this; }
    TrainConfig& save_best(const std::string& path) { save_ = path; return *this; }

    int epochs() const { return epochs_; }
    int batch() const { return batch_; }
    double lr() const { return lr_; }
    int threads() const { return threads_ > 0 ? threads_ : std::max(1u, std::thread::hardware_concurrency()); }
    uint64_t seed() const { return seed_; }
    long samples_per_epoch() const { return spe_; }
    bool quiet() const { return quiet_; }
    const std::string& save_path() const { return save_; }

private:
    int epochs_ = 10, batch_ = 16, threads_ = 0;
    double lr_ = 1.0;
    uint64_t seed_ = 1;
    long spe_ = 0;
    bool quiet_ = false;
    std::string save_;
};

struct Metrics {
    double bits = 0;        // mean bits per target (cross-entropy, at the chosen temperature; Softmax heads)
    double bits_per_unit = 0;
    double accuracy = 0;    // share of targets predicted right
    long targets = 0;
    double temp = 1;        // the temperature factor the bits are at
};

template <class Model>
class Trainer {
public:
    Trainer(Model& model, const TrainConfig& cfg) : model_(model), cfg_(cfg) {}

    template <class Data>
    void fit(const Data& train, const Data* val = nullptr) {
        if (train.size() == 0) return;
        if (!model_.initialized()) model_.init(cfg_.seed());
        const int W = cfg_.threads(), B = cfg_.batch();
        std::vector<Module*> mods = model_.modules();
        bool prob = true;
        {   // a dry run on one sample: every layer counts how often it is used per sample
            Tape t;
            t.counting = true;
            TapeScope scope(&t);
            auto ex = train.get(0);
            prob = model_.forward(ex.input).head->probabilistic();
        }
        ThreadPool pool(W);
        // Several samples per update: each worker trains its own samples. One sample
        // per update: it runs on this thread, and the layers split its work over the pool.
        const bool split = B == 1;
        TrainSetup setup;
        setup.workers = split ? 1 : W;
        setup.batch = B;
        setup.lr = cfg_.lr();
        setup.pool = split ? &pool : nullptr;
        for (Module* m : mods) m->train_begin(setup);
        struct Task { int mod, task; };
        std::vector<Task> tasks;
        for (size_t i = 0; i < mods.size(); ++i)
            for (int k = 0; k < mods[i]->merge_tasks(); ++k) tasks.push_back({(int)i, k});

        const long N = (long)train.size();
        const long spe = cfg_.samples_per_epoch() > 0 ? std::min(cfg_.samples_per_epoch(), N) : N;
        LinearToZero sched((spe + B - 1) / B, cfg_.epochs());
        std::vector<Tape> tapes(W);
        std::vector<double> lossw(W), unitsw(W);
        std::vector<long> targw(W);
        std::vector<uint8_t> best;
        double best_val = 1e300;
        int best_epoch = 0;
        uint64_t batch_no = 0;

        for (int e = 1; e <= cfg_.epochs(); ++e) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<long> order(N);
            std::iota(order.begin(), order.end(), 0L);
            Rng prng(mix64(cfg_.seed() * 7919 + (uint64_t)e));
            for (long i = N - 1; i > 0; --i) std::swap(order[i], order[prng.below((uint32_t)(i + 1))]);
            std::fill(lossw.begin(), lossw.end(), 0.0);
            std::fill(unitsw.begin(), unitsw.end(), 0.0);
            std::fill(targw.begin(), targw.end(), 0L);

            for (long done = 0; done < spe; ) {
                const long g = std::min<long>(B, spe - done);
                const double rate = sched.rate();
                sched.step();
                for (Module* m : mods) m->set_rate(rate);
                std::atomic<long> next{0};
                const int nw = split ? 1 : (int)std::min<long>(W, g);
                auto work = [&](int w, int) {
                    for (long i; (i = next.fetch_add(1)) < g; ) {
                        const long s = done + i;
                        Tape& tape = tapes[w];
                        tape.clear();
                        tape.worker = w;
                        tape.rng = Rng(mix64(cfg_.seed() ^ ((uint64_t)e << 40) ^ (uint64_t)s));
                        TapeScope scope(&tape);
                        for (Module* m : mods) m->sample_begin(w);
                        auto ex = train.get((size_t)order[s]);
                        Output out = model_.forward(ex.input);
                        lossw[w] += out.head->loss(out, ex.target);
                        for (auto& aux : tape.aux_losses) aux(ex.target);
                        for (int lab : ex.target) targw[w] += lab >= 0;
                        unitsw[w] += ex.units;
                        tape.backward();
                        for (Module* m : mods) m->sample_end(w, tape.rng);
                        tape.clear();
                    }
                };
                if (split) work(0, 1);
                else pool.for_each_block(nw, 1, work);
                const uint64_t bseed = mix64(cfg_.seed() * 0x9E3779B97F4A7C15ull + (++batch_no));
                pool.for_each_block((int)tasks.size(), 1, [&](int k, int) {
                    mods[tasks[k].mod]->merge(tasks[k].task, mix64(bseed + 0x632BE59BD9B4E019ull * (uint64_t)(tasks[k].mod + 1)));
                });
                for (Module* m : mods) m->batch_end(rate);
                done += g;
            }
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double tl = 0, tu = 0; long tt = 0;
            for (int w = 0; w < W; ++w) { tl += lossw[w]; tu += unitsw[w]; tt += targw[w]; }
            char line[256];
            int at = snprintf(line, sizeof line, "epoch %d/%d: train ", e, cfg_.epochs());
            if (!prob) at += snprintf(line + at, sizeof line - at, "accuracy %.2f%%", tt ? 100.0 * (1.0 - tl / tt) : 0.0);
            else if (tu > 0) at += snprintf(line + at, sizeof line - at, "%.4f bits per unit", tl / tu);
            else at += snprintf(line + at, sizeof line - at, "%.4f bits", tt ? tl / tt : 0.0);
            if (val) {
                Metrics m = evaluate(*val, true);
                double v;
                if (!prob) { v = -m.accuracy; at += snprintf(line + at, sizeof line - at, " | val accuracy %.2f%%", 100 * m.accuracy); }
                else {
                    v = m.bits_per_unit > 0 ? m.bits_per_unit : m.bits;
                    at += snprintf(line + at, sizeof line - at, " | val %.4f bits%s, accuracy %.2f%%", v,
                                   m.bits_per_unit > 0 ? " per unit" : "", 100 * m.accuracy);
                }
                if (v < best_val) {
                    best_val = v; best_epoch = e;
                    best = model_.to_bytes();
                    if (!cfg_.save_path().empty()) model_.save(cfg_.save_path());
                    at += snprintf(line + at, sizeof line - at, " *");
                }
            }
            snprintf(line + at, sizeof line - at, " | %.1f s", secs);
            if (!cfg_.quiet()) { printf("%s\n", line); fflush(stdout); }
        }
        for (Module* m : mods) m->train_end();
        if (!best.empty()) {
            model_.from_bytes(best.data(), best.size());
            if (!cfg_.quiet()) printf("kept the model of epoch %d\n", best_epoch);
        } else if (!cfg_.save_path().empty()) model_.save(cfg_.save_path());
    }

    // Cross-entropy and accuracy on a dataset. With calibrate, also picks the
    // prediction temperature that gives the lowest cross-entropy here and stores
    // it in the model's Classifier (use a validation set for that, not the test set).
    template <class Data>
    Metrics evaluate(const Data& data, bool calibrate = false) {
        static const double F[] = {0.354, 0.5, 0.707, 0.841, 1.0, 1.19, 1.414, 2.0, 2.83};
        const long N = (long)data.size();
        if (N == 0) return Metrics();
        Head* head = model_.forward(data.get(0).input).head;
        const bool prob = head->probabilistic();
        const int NF = !prob ? 0 : calibrate ? 9 : 1;
        // temperatures to try, as multiples of the training temperature
        std::vector<double> temps(NF);
        const double base = prob ? head->temperature() / head->read_temp() : 1.0;
        for (int k = 0; k < NF; ++k) temps[k] = base * (calibrate ? F[k] : head->read_temp());
        std::vector<std::vector<double>> bits(N, std::vector<double>(NF, 0.0));
        std::vector<long> correct(N, 0), targets(N, 0);
        std::vector<double> units(N, 0.0);
        ThreadPool pool(cfg_.threads());
        pool.for_each_block((int)N, 16, [&](int b0, int b1) {
            std::vector<double> s;
            for (int i = b0; i < b1; ++i) {
                auto ex = data.get((size_t)i);
                Output out = model_.forward(ex.input);
                units[i] = ex.units;
                for (int t = 0; t < out.T(); ++t) {
                    const int lab = ex.target[t];
                    if (lab < 0) continue;
                    ++targets[i];
                    out.scores(t, s);
                    const int pred = (int)(std::max_element(s.begin(), s.end()) - s.begin());
                    correct[i] += pred == lab;
                    if (!NF) continue;
                    double mx = s[0];
                    for (double v : s) mx = std::max(mx, v);
                    for (int k = 0; k < NF; ++k) {
                        double z = 0;
                        for (double v : s) z += std::exp((v - mx) / temps[k]);
                        bits[i][k] += -((s[lab] - mx) / temps[k] - std::log(z)) / std::log(2.0);
                    }
                }
            }
        });
        std::vector<double> tot(NF, 0.0);
        long nt = 0, nc = 0;
        double nu = 0;
        for (long i = 0; i < N; ++i) {
            for (int k = 0; k < NF; ++k) tot[k] += bits[i][k];
            nt += targets[i]; nc += correct[i]; nu += units[i];
        }
        Metrics m;
        m.targets = nt;
        m.accuracy = nt ? (double)nc / nt : 0;
        if (NF) {
            int bk = 0;
            for (int k = 1; k < NF; ++k) if (tot[k] < tot[bk]) bk = k;
            if (calibrate) head->set_read_temp(F[bk]);
            m.bits = nt ? tot[bk] / nt : 0;
            m.bits_per_unit = nu > 0 ? tot[bk] / nu : 0;
            m.temp = calibrate ? F[bk] : head->read_temp();
        }
        return m;
    }

private:
    Model& model_;
    TrainConfig cfg_;
};

}  // namespace binnet
