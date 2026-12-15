// A fully binary convolutional network on MNIST.
//   mnist_cnn <mnist folder> [epochs]
// Same data split and reporting as mnist_mlp; saves the model to mnist_cnn.bnm.
#include <binnet/binnet.hpp>
#include <binnet/data/mnist.hpp>
#include <cstdlib>
using namespace binnet;

struct CNN : Module {
    Conv c1{this, 28, 28, 3, 32, 3, 2};      // 28x28 pixels, 3 bits each -> 14x14 x 32 channels
    Conv c2{this, 14, 14, 32, 64, 3, 2};     // -> 7x7 x 64
    Linear fc{this, 7 * 7 * 64, 512};
    Classifier out{this, 512, 10};
    Output forward(const BitVec& image) {
        Tensor x = pixels(image, 28 * 28, 3);
        return out(fc(flatten(c2(c1(x)))));
    }
};

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s <mnist folder> [epochs]\n", argv[0]); return 1; }
    const std::string dir = argv[1];
    ImageSet all = load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte", 3, true);
    ImageSet test = load_mnist(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte", 3, true);
    ImageSet train = all.range(0, 50000), val = all.range(50000, 60000);

    CNN model;
    Trainer<CNN> trainer(model, TrainConfig().epochs(argc > 2 ? atoi(argv[2]) : 10).batch(4).lr(0.5));
    trainer.fit(train, &val);
    printf("test accuracy %.2f%%\n", 100 * trainer.evaluate(test).accuracy);
    model.save("mnist_cnn.bnm");
}
