#include "binnet/binary_linear.hpp"
#include <cstdio>
#include <cstdlib>

using namespace binnet;

int main() {
    const int IN = 784, OUT = 1024;
    BinaryLinear L(IN, OUT);
    L.randomize(12345);
    for (int i = 0; i < OUT; ++i) L.set_theta(i, (i % 21) - 10);

    uint8_t img[IN];
    srand(7);
    for (int i = 0; i < IN; ++i) img[i] = rand() & 0xFF;
    BitVec x = pack_image(img, IN);

    int bad = 0;
    for (int i = 0; i < OUT; ++i) {
        int dot = 0;
        for (int j = 0; j < IN; ++j) {
            int w = L.get_weight(i, j) ? 1 : -1;
            int v = x.get(j) ? 1 : -1;
            dot += w * v;
        }
        int ref = dot - L.theta(i);
        if (ref != L.preact(i, x)) ++bad;
    }
    BitVec y = L.forward(x);
    printf("words per row: %d, output words: %d, mismatches: %d\n",
           L.words_per_row(), y.num_words(), bad);
    return bad != 0;
}
