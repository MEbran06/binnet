// A fully binary MLP on MNIST.
//   mnist_mlp <mnist folder> [epochs]
// Trains on the first 50,000 training images, keeps the epoch with the best accuracy on
// the last 10,000, reports the test accuracy once and saves the model to mnist_mlp.bnm.
// One image per update with steps of 1/8, as v1's best run (96.87% after 200 epochs);
// updating every few images costs about 2 points here.
#include <binnet/binnet.hpp>
#include <binnet/data/mnist.hpp>
#include <cstdlib>
using namespace binnet;

struct MLP : Module {
    Linear l1{this, 784 * 3, 1024};          // 3 bits per pixel (thermometer code)
    Linear l2{this, 1024, 1024};
    Classifier out{this, 1024, 10};
    Output forward(const BitVec& image) { return out(l2(l1(Tensor(image)))); }
};

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s <mnist folder> [epochs]\n", argv[0]); return 1; }
    const std::string dir = argv[1];
    ImageSet all = load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte", 3);
    ImageSet test = load_mnist(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte", 3);
    ImageSet train = all.range(0, 50000), val = all.range(50000, 60000);

    MLP model;
    Trainer<MLP> trainer(model, TrainConfig().epochs(argc > 2 ? atoi(argv[2]) : 20).batch(1).lr(0.125));
    trainer.fit(train, &val);
    printf("test accuracy %.2f%%\n", 100 * trainer.evaluate(test).accuracy);
    model.save("mnist_mlp.bnm");
}
