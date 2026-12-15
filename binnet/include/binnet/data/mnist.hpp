#pragma once
// Load MNIST (the original idx files) and pack every image into bits.

#include "binnet/bitvec.hpp"
#include "binnet/nn/tensor.hpp"   // Example

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace binnet {

// A labeled image set, already packed into bits (MNIST, CIFAR-10, ...).
struct ImageSet {
    std::vector<BitVec>  images;   // MNIST: 784 * levels bits each (levels = 1: pixel > 127 -> 1),
                                   // or 784 words (one per pixel) with per_pixel
    std::vector<uint8_t> labels;   // class 0-9

    // A dataset for the Trainer: image i and its label.
    size_t size() const { return images.size(); }
    Example<BitVec> get(size_t i) const { return {images[i], {(int)labels[i]}, 0}; }
    // Images [from, to) as a set of their own.
    ImageSet range(size_t from, size_t to) const {
        ImageSet s;
        s.images.assign(images.begin() + from, images.begin() + to);
        s.labels.assign(labels.begin() + from, labels.begin() + to);
        return s;
    }
};
using MnistSet = ImageSet;

// idx files store their header numbers big-endian.
inline uint32_t read_big_endian(FILE* f) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) { fprintf(stderr, "MNIST file too short\n"); exit(1); }
    return (uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3];
}

// levels = 1: one bit per pixel (threshold 127). levels > 1: thermometer code
// with `levels` bits per pixel (see thermometer_image in bitvec.hpp).
// per_pixel = true: lay the bits out per pixel for convolution layers
// (thermometer_pixels: 28x28 pixels, one word each, `levels` bits used).
inline MnistSet load_mnist(const std::string& images_path, const std::string& labels_path,
                           int levels = 1, bool per_pixel = false) {
    FILE* fi = fopen(images_path.c_str(), "rb");
    FILE* fl = fopen(labels_path.c_str(), "rb");
    if (!fi || !fl) { fprintf(stderr, "cannot open %s\n", images_path.c_str()); exit(1); }

    // Images header: magic 2051, count, rows, cols. Labels header: magic 2049, count.
    if (read_big_endian(fi) != 2051 || read_big_endian(fl) != 2049) {
        fprintf(stderr, "not an MNIST file\n"); exit(1);
    }
    int count = (int)read_big_endian(fi);
    read_big_endian(fi);  // rows (28)
    read_big_endian(fi);  // cols (28)
    read_big_endian(fl);  // label count, same as image count

    MnistSet set;
    set.images.resize(count);
    set.labels.resize(count);
    uint8_t pixels[784];
    for (int i = 0; i < count; ++i) {
        if (fread(pixels, 1, 784, fi) != 784 || fread(&set.labels[i], 1, 1, fl) != 1) {
            fprintf(stderr, "MNIST file too short\n"); exit(1);
        }
        set.images[i] = per_pixel   ? thermometer_pixels(pixels, 784, 1, levels)
                      : levels == 1 ? pack_image(pixels, 784)
                                    : thermometer_image(pixels, 784, levels);
    }
    fclose(fi);
    fclose(fl);
    return set;
}

}  // namespace binnet
