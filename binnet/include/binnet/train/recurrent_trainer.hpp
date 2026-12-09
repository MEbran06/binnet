#pragma once
// Training for BinaryRNN / BinaryGRU plus an output layer, by backpropagation
// through time with votes.
//
// Forward: run the whole sequence, keeping every step's inputs and outputs.
// Backward, from the last step to the first: the votes on state h_t are the
// votes coming back from step t+1 plus the output layer's votes for h_t (when
// step t has a loss). The cell turns them into votes for [h_{t-1}, x_t]; the
// h_{t-1} part goes on to step t-1.
//
// GRU, per state bit with vote v on h_t (want = v > 0):
//   - z = 1 (kept h_{t-1}): v goes straight to h_{t-1}   (the shortcut)
//   - z = 0 (took c_t):     v goes to the candidate c_t
//   - the gate gets a vote when h_{t-1} and c_t differ: +|v| (keep) if h_{t-1}
//     has the wanted value, -|v| (replace) if c_t has it. If they are equal,
//     the gate makes no difference and gets no vote.
//
// LSTM, per unit with vote v on c_t (want = v > 0). The votes on c_t are the
// votes on h_t (h = sign(c), passed straight through) plus the votes carried
// back from c_{t+1}:
//   - candidate g: if the input gate wrote (i = 1), it gets v
//   - input gate i: writing adds g's +-1, so +|v| (write) if g has the wanted
//     sign, -|v| (don't write) otherwise
//   - forget gate f: keeping adds c_{t-1} instead of 0, so +|v| (keep) if
//     c_{t-1} has the wanted sign, -|v| (reset) if the opposite, 0 if c_{t-1} = 0
//   - c_{t-1}: gets v unchanged if f = 1 (the cell's shortcut through time,
//     an LSTM's "constant error carousel"), nothing if the cell was reset
// The three layers' votes for h_{t-1} are added (and scaled by back_div).
//
// All layers share their weights over time, so they use SharedLinearTrainer:
// weight votes add up over the steps of `batch` sequences before any weight
// moves (see shared_linear_trainer.hpp).

#include "binnet/recurrent.hpp"
#include "binnet/train/shared_linear_trainer.hpp"

#include <cstdlib>
#include <memory>
#include <vector>

namespace binnet {

struct RecurrentTrainConfig {
    SharedLinearConfig cell;     // Elman cell, or the GRU candidate
    SharedLinearConfig gate;     // GRU gate, or the LSTM input gate
    SharedLinearConfig forget;   // LSTM forget gate
    SharedLinearConfig output;   // output layer
    bool output_sees_input = false;  // the output layer reads [h_t, x_t] instead of h_t (it
                                     // must then have hidden + input bits as its input)
    int back_div = 1;            // votes the cell (and gate) pass back to h_{t-1} are divided
                                 // by this (rounded), relative to the votes on h_t itself.
                                 // Each one is a full count (every trained neuron adds +-1 to
                                 // every input bit), so without scaling, votes from later
                                 // steps can drown the direct votes from a step's own loss.
    RecurrentTrainConfig() {
        output.train_wrong = true;
        output.surrogate = false;
        output.thresholds = SharedThresholds::ErrorDriven;
        gate.thresholds = SharedThresholds::ErrorDriven;
        forget.thresholds = SharedThresholds::ErrorDriven;
    }
};

class RecurrentTrainer {
public:
    RecurrentTrainer(BinaryRNN& rnn, BinaryLinear& out, const RecurrentTrainConfig& cfg)
        : N_(rnn.hidden), back_div(cfg.back_div), out_skip_(cfg.output_sees_input), cell_(std::make_unique<SharedLinearTrainer>(rnn.cell, cfg.cell)),
          out_(out, cfg.output) {}

    RecurrentTrainer(BinaryGRU& gru, BinaryLinear& out, const RecurrentTrainConfig& cfg)
        : N_(gru.hidden), back_div(cfg.back_div), out_skip_(cfg.output_sees_input), gru_(true),
          cell_(std::make_unique<SharedLinearTrainer>(gru.cand, cfg.cell)),
          gate_(std::make_unique<SharedLinearTrainer>(gru.gate, cfg.gate)),
          out_(out, cfg.output) {}

    RecurrentTrainer(BinaryLSTM& lstm, BinaryLinear& out, const RecurrentTrainConfig& cfg)
        : N_(lstm.hidden), back_div(cfg.back_div), out_skip_(cfg.output_sees_input), lstm_(true), cmax_(lstm.cmax),
          cell_(std::make_unique<SharedLinearTrainer>(lstm.cand, cfg.cell)),
          gate_(std::make_unique<SharedLinearTrainer>(lstm.ingate, cfg.gate)),
          forget_(std::make_unique<SharedLinearTrainer>(lstm.forget, cfg.forget)),
          out_(out, cfg.output) {}

    // Run one sequence (starting from an all-zero state) and train on it.
    // loss(t, output_bits) returns the votes on step t's output, or an empty
    // vector for no loss at that step. With `profile`, adds the mean |vote| on
    // each state h_{t+1} to (*profile)[t] (for studying how votes travel back).
    template <typename Loss>
    void train_sequence(const std::vector<BitVec>& xs, Loss loss, Rng& rng, std::vector<double>* profile = nullptr) {
        const int T = (int)xs.size();
        cell_->begin_sequence();
        if (gru_ || lstm_) gate_->begin_sequence();
        if (lstm_) forget_->begin_sequence();
        out_.begin_sequence();
        hs_.assign(1, BitVec(N_));
        if (lstm_) cs_.assign(1, std::vector<int8_t>(N_, 0));
        for (int t = 0; t < T; ++t) {
            BitVec hx = concat_state(hs_.back(), xs[t]);
            BitVec h;
            if (lstm_) {
                BitVec f = forget_->forward_step(hx), i = gate_->forward_step(hx), g = cell_->forward_step(hx);
                std::vector<int8_t> c(N_);
                h = BitVec(N_);
                const std::vector<int8_t>& cp = cs_.back();
                for (int j = 0; j < N_; ++j) {
                    c[j] = (int8_t)BinaryLSTM::next_cell(cp[j], f.get(j), i.get(j), g.get(j), cmax_);
                    if (c[j] > 0) h.set(j, true);
                }
                cs_.push_back(std::move(c));
            } else if (!gru_) {
                h = cell_->forward_step(hx);
            } else {
                BitVec z = gate_->forward_step(hx), c = cell_->forward_step(hx);
                h = BitVec(N_);
                const BitVec& prev = hs_.back();
                for (size_t w = 0; w < h.words.size(); ++w)
                    h.words[w] = (z.words[w] & prev.words[w]) | (~z.words[w] & c.words[w]);
            }
            hs_.push_back(h);
            out_.forward_step(out_skip_ ? concat_state(h, xs[t]) : h);
        }

        Votes dh(N_, 0);                                     // votes on h_{t+1} from later steps
        Votes dc(N_, 0);                                     // LSTM: votes on c_{t+1} carried back
        for (int t = T - 1; t >= 0; --t) {
            Votes vh = dh;
            Votes vo = loss(t, out_.output(t));
            if (!vo.empty()) {
                Votes from_out = out_.backward_step(t, vo, rng);
                for (int i = 0; i < N_; ++i) vh[i] += from_out[i];
            }
            if (profile) {
                double s = 0;
                for (int v : vh) s += std::abs(v);
                (*profile)[t] += s / N_;
            }
            if (lstm_) {
                const BitVec& f = forget_->output(t);
                const BitVec& in = gate_->output(t);
                const BitVec& g = cell_->output(t);
                const std::vector<int8_t>& cp = cs_[t];           // c_{t-1}
                Votes vf(N_, 0), vi(N_, 0), vg(N_, 0), carry(N_, 0);
                for (int j = 0; j < N_; ++j) {
                    const int v = vh[j] + dc[j];                  // votes on c_t
                    if (!v) continue;
                    const bool want = v > 0;
                    const int mag = std::abs(v);
                    if (in.get(j)) vg[j] = v;
                    vi[j] = (g.get(j) == want) ? mag : -mag;
                    if (cp[j] != 0) vf[j] = ((cp[j] > 0) == want) ? mag : -mag;
                    if (f.get(j)) carry[j] = v;
                }
                Votes a = forget_->backward_step(t, vf, rng);
                Votes b = gate_->backward_step(t, vi, rng);
                Votes cvote = cell_->backward_step(t, vg, rng);
                Votes dprev(N_, 0);
                for (int j = 0; j < N_; ++j) dprev[j] = scaled(a[j] + b[j] + cvote[j]);
                dh = std::move(dprev);
                dc = std::move(carry);
            } else if (!gru_) {
                Votes vin = cell_->backward_step(t, vh, rng);
                dh.assign(vin.begin(), vin.begin() + N_);
                for (int& v : dh) v = scaled(v);
            } else {
                const BitVec& prev = hs_[t];
                const BitVec& z = gate_->output(t);
                const BitVec& c = cell_->output(t);
                Votes vz(N_, 0), vc(N_, 0), dprev(N_, 0);
                for (int i = 0; i < N_; ++i) {
                    const int v = vh[i];
                    if (!v) continue;
                    const bool want = v > 0, hp = prev.get(i);
                    if (z.get(i)) dprev[i] += v; else vc[i] = v;
                    if (hp != c.get(i)) vz[i] = (hp == want) ? std::abs(v) : -std::abs(v);
                }
                Votes a = gate_->backward_step(t, vz, rng);
                Votes b = cell_->backward_step(t, vc, rng);
                for (int i = 0; i < N_; ++i) dprev[i] += scaled(a[i] + b[i]);
                dh = std::move(dprev);
            }
        }
        cell_->end_sequence(rng);
        if (gru_ || lstm_) gate_->end_sequence(rng);
        if (lstm_) forget_->end_sequence(rng);
        out_.end_sequence(rng);
    }

    // Save / restore the training state of every layer (between sequences).
    void save_state(std::ostream& o) const {
        cell_->save_state(o);
        if (gate_) gate_->save_state(o);
        if (forget_) forget_->save_state(o);
        out_.save_state(o);
    }
    bool load_state(std::istream& i) {
        bool ok = cell_->load_state(i);
        if (gate_) ok = ok && gate_->load_state(i);
        if (forget_) ok = ok && forget_->load_state(i);
        return ok && out_.load_state(i);
    }

    // State after step t (t = 0 .. T-1) of the last sequence.
    const BitVec& state(int t) const { return hs_[t + 1]; }
    // LSTM: cell counters after step t.
    const std::vector<int8_t>& cell(int t) const { return cs_[t + 1]; }

private:
    int scaled(int v) const {
        if (back_div == 1) return v;
        return (v + (v >= 0 ? back_div / 2 : -(back_div / 2))) / back_div;
    }

    int N_;
    int back_div = 1;
    bool out_skip_ = false;
    bool gru_ = false, lstm_ = false;
    int cmax_ = 7;
    std::unique_ptr<SharedLinearTrainer> cell_, gate_, forget_;
    SharedLinearTrainer out_;
    std::vector<BitVec> hs_;   // hs_[0] = initial state, hs_[t + 1] = state after step t
    std::vector<std::vector<int8_t>> cs_;   // LSTM: cell counters, same indexing
};

}  // namespace binnet
