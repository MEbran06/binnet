// Run the trained MNIST model on the ESP32.
//
//   1. Load:   the model file is compiled into the firmware (embedded_model.hpp)
//              and read straight from flash, without copying the weights.
//   2. Place:  the biggest layers that fit are copied into RAM, which is
//              faster to read than flash; the rest stay in flash.
//   3. Encode: one MNIST test image (mnist_sample.hpp) is turned into bits,
//              the same way the model was trained (3-bit thermometer code).
//   4. Run:    the bits go through the layers; the 40 output bits (4 per digit)
//              are decoded into a prediction.
//   5. Report: the prediction, the time each step took, and the memory used,
//              printed to the serial monitor.

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>

#include "esp_heap_caps.h"
#include "esp_timer.h"

#include "binnet/binary_linear.hpp"
#include "binnet/class_code.hpp"
#include "binnet/model_io.hpp"

#include "benchmark.hpp"
#include "embedded_model.hpp"
#include "mnist_sample.hpp"

using namespace binnet;

// How many times to repeat the inference when measuring its speed.
constexpr int TIMING_RUNS = 20;

// RAM to always leave free for everything else when copying layers into RAM.
constexpr size_t RAM_RESERVE = 32 * 1024;

// ---------------------------------------------------------------- helpers

static int64_t now_us() { return esp_timer_get_time(); }

static size_t free_heap() { return heap_caps_get_free_size(MALLOC_CAP_8BIT); }

// Draw the 28x28 image with characters, so you can see what the model sees.
static void print_image(const uint8_t* pixels) {
    for (int row = 0; row < 28; ++row) {
        for (int col = 0; col < 28; ++col) {
            uint8_t p = pixels[row * 28 + col];
            putchar(p < 64 ? ' ' : p < 128 ? '.' : p < 192 ? '+' : '#');
        }
        putchar('\n');
    }
}

// Bytes of weights and thresholds in one layer.
static size_t layer_bytes(const BinaryLinear& layer) {
    return (size_t)layer.out() * layer.words_per_row() * 4 + (size_t)layer.out() * 2;
}

// Copy the biggest layers that fit from flash into RAM.
//
// Every weight is read exactly once per inference, so each byte moved to RAM
// saves the same time (measured: reading from flash cost ~37 extra cycles per
// 4-byte word). Moving as many bytes as possible is therefore the fastest
// arrangement, so we try the biggest layers first.
//
// Two checks: the weights need one contiguous block of RAM (the ESP32's RAM
// is split into regions, so the largest free block is smaller than the total),
// and RAM_RESERVE must stay free overall.
static void move_layers_to_ram(Model& model) {
    std::vector<size_t> order(model.layers.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return layer_bytes(model.layers[a]) > layer_bytes(model.layers[b]);
    });

    for (size_t i : order) {
        const BinaryLinear& layer = model.layers[i];
        size_t weight_block = (size_t)layer.out() * layer.words_per_row() * 4;
        bool block_ok = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT) >= weight_block + 1024;
        bool total_ok = free_heap() >= layer_bytes(layer) + RAM_RESERVE;
        if (block_ok && total_ok) model.layers[i] = owned_copy(layer);   // owning layer: weights in RAM
    }
}

// Turn pixels into bits, using the encoding stored in the model file.
static BitVec encode_image(const uint8_t* pixels, const ModelInfo& info) {
    if (info.input_levels == 1) return pack_image(pixels, info.input_pixels);
    return thermometer_image(pixels, info.input_pixels, info.input_levels);
}

// The result of one inference.
struct Prediction {
    int digit;              // the predicted class
    BitVec output_bits;     // the 40 output bits, 4 per class
    std::vector<int> scores; // the 40 pre-activations behind those bits
};

// Run the network: hidden layers produce bits, the last layer also gives
// scores so ties between classes can be broken.
static Prediction run_model(const Model& model, const BitVec& input) {
    const std::vector<BinaryLinear>& layers = model.layers;
    BitVec h = input;
    for (size_t l = 0; l + 1 < layers.size(); ++l)
        h = layers[l](h);

    const BinaryLinear& last = layers.back();
    Prediction p;
    p.output_bits = last(h);
    p.scores.resize(last.out());
    last.scores(h, p.scores.data());
    p.digit = decode_class_scored(p.output_bits, p.scores.data(), model.info.num_classes);
    return p;
}

// Show each class's 4 output bits and the sum of their scores.
static void print_output(const Prediction& p, int num_classes) {
    printf("class  bits   score\n");
    for (int c = 0; c < num_classes; ++c) {
        int sum = 0;
        printf("  %d    ", c);
        for (int b = 0; b < BITS_PER_CLASS; ++b) {
            int i = c * BITS_PER_CLASS + b;
            putchar(p.output_bits.get(i) ? '1' : '0');
            sum += p.scores[i];
        }
        printf("  %6d%s\n", sum, c == p.digit ? "   <- prediction" : "");
    }
}

// ---------------------------------------------------------------- main

extern "C" void app_main(void) {
    printf("\n=== binnet MNIST demo ===\n\n");

    // 1. Load the model from flash. parse_model checks the header, then creates
    //    layers that point into the flash data. The checksum check is off: the
    //    model is part of the firmware image, which ESP-IDF already verifies
    //    at boot, and checking it again here took ~400 ms. Turn it on for
    //    models that come from somewhere else (SD card, download).
    const size_t model_size = (size_t)(model_end - model_start);
    const size_t heap_before = free_heap();
    int64_t t = now_us();

    Model model;
    const char* error = nullptr;
    if (!parse_model(model_start, model_size, model, /*check_crc=*/false, &error)) {
        printf("Could not load the model: %s\n", error);
        return;
    }
    const int64_t load_us = now_us() - t;

    printf("Model: %u bytes in flash, layers", (unsigned)model_size);
    printf(" %d", model.layers.front().in());
    for (const BinaryLinear& layer : model.layers) printf(" -> %d", layer.out());
    printf("\n       %d bit(s) per pixel, %d classes x %d bits\n\n",
           model.info.input_levels, model.info.num_classes, model.info.bits_per_class);

    // 2. Copy what fits into RAM, and show where each layer's weights are.
    t = now_us();
    move_layers_to_ram(model);
    const int64_t place_us = now_us() - t;
    const size_t model_ram = heap_before - free_heap();

    printf("Where the weights are:\n");
    for (size_t l = 0; l < model.layers.size(); ++l)
        printf("  layer %u  %6.1f KB  %s\n", (unsigned)l, layer_bytes(model.layers[l]) / 1024.0,
               model.layers[l].is_view() ? "flash" : "RAM");
    printf("\n");

    // 3. Show the image and encode it.
    printf("Input image (correct answer: %d):\n", SAMPLE_LABEL);
    print_image(SAMPLE_PIXELS);

    t = now_us();
    BitVec input = encode_image(SAMPLE_PIXELS, model.info);
    const int64_t encode_us = now_us() - t;

    // 4. Run the model once and show what it decided.
    Prediction p = run_model(model, input);
    printf("\n");
    print_output(p, model.info.num_classes);
    printf("\nPredicted %d, correct answer %d: %s\n\n",
           p.digit, SAMPLE_LABEL, p.digit == SAMPLE_LABEL ? "CORRECT" : "wrong");

    // 5. Measure: repeat the inference and average.
    t = now_us();
    for (int i = 0; i < TIMING_RUNS; ++i) run_model(model, input);
    const int64_t infer_us = (now_us() - t) / TIMING_RUNS;

    printf("Load model:       %lld us\n", (long long)load_us);
    printf("Copy to RAM:      %lld us\n", (long long)place_us);
    printf("Encode image:     %lld us\n", (long long)encode_us);
    printf("Inference:        %lld us (average of %d runs)\n", (long long)infer_us, TIMING_RUNS);
    printf("RAM for the model: %u bytes (layers copied to RAM + layer descriptions)\n",
           (unsigned)model_ram);
    printf("Free heap now:    %u bytes\n", (unsigned)free_heap());

    // 6. Where does the time go? (benchmark.hpp; remove this line to skip it)
    //    It loads its own flash-only copy of the model, so its flash numbers
    //    really read flash.
    run_benchmarks(model_start, model_size, input);
}
