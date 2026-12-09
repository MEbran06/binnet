#pragma once
// Load CIFAR-10 (the "binary version": data_batch_1.bin ... data_batch_5.bin,
// test_batch.bin) and pack every image for convolution layers.
//
// File format: 10000 records of 3073 bytes: the label (0-9), then the 32x32
// red values, then green, then blue (each row by row).
// Classes: 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog,
//          7 horse, 8 ship, 9 truck.
//
// Images come out as thermometer_pixels (bitvec.hpp): 32x32 pixels, each with
// `levels` bits for red, then green, then blue (RRRGGGBBB for levels = 3).

#include "binnet/bitvec.hpp"
#include "binnet/data/mnist.hpp"   // ImageSet

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace binnet {

static const char* const CIFAR10_CLASSES[10] = {
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"};

// Append the images of one batch file to `set`.
inline void load_cifar10_batch(const std::string& path, int levels, ImageSet& set) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    uint8_t rec[3073], px[3072];
    while (fread(rec, 1, 3073, f) == 3073) {
        if (rec[0] > 9) { fprintf(stderr, "%s: not a CIFAR-10 batch file\n", path.c_str()); exit(1); }
        for (int i = 0; i < 1024; ++i)                    // planar RRR..GGG..BBB -> interleaved RGBRGB
            for (int ch = 0; ch < 3; ++ch) px[i * 3 + ch] = rec[1 + ch * 1024 + i];
        set.labels.push_back(rec[0]);
        set.images.push_back(thermometer_pixels(px, 1024, 3, levels));
    }
    fclose(f);
}

// train = true: the 50000 training images (batches 1-5, in order).
// train = false: the 10000 test images.
inline ImageSet load_cifar10(const std::string& dir, bool train, int levels) {
    ImageSet set;
    if (train)
        for (int b = 1; b <= 5; ++b) load_cifar10_batch(dir + "/data_batch_" + std::to_string(b) + ".bin", levels, set);
    else
        load_cifar10_batch(dir + "/test_batch.bin", levels, set);
    return set;
}

// Mirror an image left-right (a per-pixel image of h x w pixels, wpp words each).
inline BitVec flip_horizontal(const BitVec& x, int h, int w, int wpp) {
    BitVec y(x.n);
    for (int r = 0; r < h; ++r)
        for (int c = 0; c < w; ++c)
            for (int k = 0; k < wpp; ++k)
                y.words[((size_t)r * w + (w - 1 - c)) * wpp + k] = x.words[((size_t)r * w + c) * wpp + k];
    return y;
}

}  // namespace binnet
