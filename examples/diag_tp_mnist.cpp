// DIAG: target propagation vs votes through W^T, on an MLP of N hidden layers (MNIST).
//   diag_tp_mnist <mnist folder> <epochs> <hidden layers> <off|xor|blend>
#include <binnet/binnet.hpp>
#include <binnet/data/mnist.hpp>
#include <cstring>
#include <memory>
using namespace binnet;

struct MLP : Module {
    std::vector<std::unique_ptr<Linear>> hs;
    std::unique_ptr<Classifier> out;
    MLP(int n) {
        for (int i = 0; i < n; ++i) hs.push_back(std::make_unique<Linear>(this, i ? 1024 : 784 * 3, 1024));
        out = std::make_unique<Classifier>(this, 1024, 10);
    }
    Output forward(const BitVec& image) {
        Tensor x(image);
        for (auto& h : hs) x = (*h)(x);
        return (*out)(x);
    }
};

int main(int argc, char** argv) {
    const std::string dir = argv[1];
    const int epochs = atoi(argv[2]), n = atoi(argv[3]);
    const char* mode = argv[4];
    diag_target_prop().mode = !strcmp(mode, "xor") ? DiagTargetProp::Xor : !strcmp(mode, "blend") ? DiagTargetProp::Blend : !strcmp(mode, "none") ? DiagTargetProp::None : DiagTargetProp::Off;
    ImageSet all = load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte", 3);
    ImageSet test = load_mnist(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte", 3);
    ImageSet train = all.range(0, 50000), val = all.range(50000, 60000);
    printf("%d hidden layers, %s\n", n, mode);
    MLP model(n);
    Trainer<MLP> tr(model, TrainConfig().epochs(epochs).batch(1).lr(0.125));
    tr.fit(train, &val);
    printf("test %.2f%%\n", 100 * tr.evaluate(test).accuracy);
    for (int i = 1; i < n; ++i) printf("decoder of layer %d: rebuilds %.1f%% of input bits (whole run)\n", i + 1, 100 * model.hs[i]->core().diag_decoder_accuracy());
}
