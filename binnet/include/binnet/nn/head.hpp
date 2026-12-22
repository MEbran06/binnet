#pragma once
// Output layers ("heads") and what a model's forward() returns.
//
// A head turns the last hidden bits into integer outputs y at every position and
// knows what they mean: class scores, and the loss that trains them. Two heads:
//   Classifier  (classifier.hpp) picks a class; trained for accuracy.
//   Softmax     (softmax.hpp) gives probabilities; trained for cross-entropy
//               (language models, or whenever the probabilities matter).

#include <algorithm>
#include <vector>

#include "binnet/nn/module.hpp"
#include "binnet/nn/tensor.hpp"

namespace binnet {

class Head;

struct Output {
    Head* head = nullptr;
    std::vector<std::vector<int>> y;   // y[t]: the head's integer outputs at position t
    int node = -1;                     // its tape node while training

    int T() const { return (int)y.size(); }
    inline void scores(int t, std::vector<double>& s) const;   // one score per class; highest = predicted
    inline int predict(int t) const;                           // the predicted class at position t
    inline double bits(int t, int label) const;                // -log2 P(label) (Softmax heads only)
};

class Head : public Module {
public:
    using Module::Module;
    virtual int classes() const = 0;
    virtual void scores(const std::vector<int>& y, std::vector<double>& s) const = 0;
    // Training: put votes on the output for the positions with a target (>= 0).
    // Returns the loss summed over those positions: bits for a probabilistic head,
    // the number of wrong predictions otherwise.
    virtual double loss(const Output& out, const std::vector<int>& targets) = 0;
    virtual bool probabilistic() const { return false; }
    // Probabilistic heads: P = softmax(scores / temperature()). The Trainer fits the
    // prediction temperature on validation data (set_read_temp, a factor of the
    // training temperature).
    virtual double temperature() const { return 1.0; }
    virtual double read_temp() const { return 1.0; }
    virtual void set_read_temp(double) {}
};

inline void Output::scores(int t, std::vector<double>& s) const { head->scores(y[t], s); }
inline int Output::predict(int t) const {
    std::vector<double> s;
    scores(t, s);
    return (int)(std::max_element(s.begin(), s.end()) - s.begin());
}
inline double Output::bits(int t, int label) const {
    std::vector<double> s;
    scores(t, s);
    const double T = head->temperature();
    double mx = s[0];
    for (double v : s) mx = std::max(mx, v);
    double z = 0;
    for (double v : s) z += std::exp((v - mx) / T);
    return -((s[label] - mx) / T - std::log(z)) / std::log(2.0);
}

// An auxiliary output: while training, its head's loss also trains the model (votes
// on what it reads), from the same targets as the main output; it is not counted in
// the reported loss. Outside training it does nothing.
inline void aux_loss(const Output& out) {
    Tape* tp = current_tape();
    if (!tp || tp->counting) return;
    tp->aux_losses.push_back([out](const std::vector<int>& targets) { out.head->loss(out, targets); });
}

}  // namespace binnet
