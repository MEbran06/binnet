// Evaluate a saved classifier on the MNIST test set.
// The file says how the input must be encoded (bits per pixel), so this
// prepares the images to match.
//
// Build: from bnn-experiments/, see README.md (cmake -B build && cmake --build build)
// Run:   ./eval_model <model.bnn> <mnist_dir>

#include "binnet/binary_linear.hpp"
#include "binnet/class_code.hpp"
#include "binnet/data/mnist.hpp"
#include "binnet/model_io.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace binnet;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <model.bnn> <mnist_dir>\n", argv[0]); return 1; }
    Model model;
    const char* err = nullptr;
    if (!load_model(argv[1], model, &err)) { fprintf(stderr, "cannot load %s: %s\n", argv[1], err); return 1; }

    const ModelInfo& info = model.info;
    long weight_bytes = 0, theta_bytes = 0;
    printf("model %s:", argv[1]);
    printf(" %d", model.layers.front().in());
    for (const BinaryLinear& l : model.layers) {
        printf(" %d", l.out());
        weight_bytes += 4L * l.out() * l.words_per_row();
        theta_bytes  += 2L * l.out();
    }
    printf(" | %.1f KB weights + %.1f KB thresholds | %d bit(s) per pixel | %d classes x %d bits\n",
           weight_bytes / 1024.0, theta_bytes / 1024.0, info.input_levels, info.num_classes, info.bits_per_class);
    if (info.num_classes != 10 || info.bits_per_class != BITS_PER_CLASS) {
        fprintf(stderr, "this tool expects an MNIST classifier with %d bits per class\n", BITS_PER_CLASS);
        return 1;
    }

    std::string dir = argv[2];
    MnistSet test = load_mnist(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte", info.input_levels);

    int correct = 0;
    std::vector<int> scores(model.layers.back().out());
    for (size_t i = 0; i < test.images.size(); ++i) {
        BitVec h = test.images[i];
        for (size_t l = 0; l + 1 < model.layers.size(); ++l) h = model.layers[l](h);
        BitVec out = model.layers.back()(h);
        model.layers.back().scores(h, scores.data());
        if (decode_class_scored(out, scores.data(), info.num_classes) == test.labels[i]) ++correct;
    }
    printf("test accuracy: %.2f%% (%d / %zu)\n", 100.0 * correct / test.images.size(), correct, test.images.size());
    return 0;
}
