#pragma once
// binnet: fully binary neural networks. Include this one header.
//
//     #include <binnet/binnet.hpp>
//     using namespace binnet;
//
//     struct MLP : Module {
//         Linear l1{this, 784, 1024};
//         Classifier out{this, 1024, 10};
//         Output forward(const BitVec& x) { return out(l1(Tensor(x))); }
//     };
//
//     MLP model;
//     Trainer<MLP>(model, TrainConfig().epochs(20)).fit(train, &val);
//     model.save("mlp.bnm");

#include "binnet/bitvec.hpp"
#include "binnet/nn/tensor.hpp"
#include "binnet/nn/module.hpp"
#include "binnet/nn/ops.hpp"
#include "binnet/nn/linear.hpp"
#include "binnet/nn/conv.hpp"
#include "binnet/nn/embedding.hpp"
#include "binnet/nn/attention.hpp"
#include "binnet/nn/head.hpp"
#include "binnet/nn/classifier.hpp"
#include "binnet/nn/softmax.hpp"
#include "binnet/nn/trainer.hpp"
