#pragma once
// Measurements for the MNIST demo: where does the inference time go?
// Uses its own copy of the model with every layer in flash, so the flash
// numbers are real even when main.cpp has moved some layers into RAM.
//
//   1. Per layer:      time each layer on its own (weights read from flash).
//   2. Flash vs RAM:   copy part of layer 1 into RAM and time the same rows
//                      from flash and from RAM. The difference is the cost of
//                      reading weights from flash.
//   3. Popcount:       time XOR + popcount over weights already in RAM, with
//                      different ways of counting bits, to see what the
//                      counting itself costs.
//
// Times are averaged over BENCH_RUNS runs. "cycles/word" is CPU cycles per
// 32-bit weight word (one XOR + one popcount + loop overhead + any waiting).
// Include this header from one .cpp file only.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "sdkconfig.h"

#include "binnet/binary_linear.hpp"
#include "binnet/model_io.hpp"

constexpr int BENCH_RUNS = 10;
constexpr int CPU_MHZ = CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ;

// Results are written here so the compiler can't skip the work being timed.
static volatile uint32_t bench_sink;

// Average time of f() in microseconds.
template <typename F>
static double average_us(F f) {
    int64_t start = esp_timer_get_time();
    for (int i = 0; i < BENCH_RUNS; ++i) f();
    return (double)(esp_timer_get_time() - start) / BENCH_RUNS;
}

static double cycles_per_word(double us, double words) { return us * CPU_MHZ / words; }

// Time one layer's forward pass and print a line about it.
static void bench_layer(const char* label, const binnet::BinaryLinear& layer, const binnet::BitVec& x) {
    double us = average_us([&] { bench_sink = bench_sink + layer(x).words[0]; });
    double words = (double)layer.out() * layer.words_per_row();
    double kb = words * 4 / 1024;
    printf("  %-8s %4d -> %4d  %6.1f KB  %7.2f ms  %5.1f MB/s  %4.0f cycles/word\n",
           label, layer.in(), layer.out(), kb, us / 1000, words * 4 / us, cycles_per_word(us, words));
}

// ---------------------------------------------------------------- popcount variants

// What binnet uses now: popcount32 (SWAR on the ESP32, see binnet/bits.hpp).
struct PopcountBinnet {
    int operator()(uint32_t v) const { return binnet::popcount32(v); }
};

// The compiler's builtin (a library call on the ESP32): what binnet used before.
struct PopcountBuiltin {
    int operator()(uint32_t v) const { return __builtin_popcount(v); }
};

// Lookup table: the number of 1s in every byte value, kept in RAM.
struct PopcountTable {
    uint8_t table[256];
    PopcountTable() { for (int i = 0; i < 256; ++i) table[i] = (uint8_t)binnet::popcount32((uint32_t)i); }
    int operator()(uint32_t v) const {
        return table[v & 0xFF] + table[(v >> 8) & 0xFF] + table[(v >> 16) & 0xFF] + table[v >> 24];
    }
};

// The inner loop of a layer: XOR every weight row with the input and count.
template <typename Popcount>
static double bench_popcount(const char* name, const Popcount& pc, const uint32_t* weights,
                             int rows, int words_per_row, const uint32_t* x) {
    double us = average_us([&] {
        uint32_t total = 0;
        for (int r = 0; r < rows; ++r) {
            const uint32_t* w = weights + (size_t)r * words_per_row;
            for (int k = 0; k < words_per_row; ++k) total += (uint32_t)pc(w[k] ^ x[k]);
        }
        bench_sink = bench_sink + total;
    });
    printf("  %-8s %7.2f ms  %4.0f cycles/word\n", name, us / 1000,
           cycles_per_word(us, (double)rows * words_per_row));
    return us;
}

// ---------------------------------------------------------------- entry point

static void run_benchmarks(const uint8_t* model_data, size_t model_size, const binnet::BitVec& input) {
    using namespace binnet;
    Model model;   // every layer in flash
    if (!parse_model(model_data, model_size, model, /*check_crc=*/false)) { printf("benchmark: bad model\n"); return; }
    const std::vector<BinaryLinear>& layers = model.layers;
    printf("\n=== Benchmarks (CPU %d MHz, %d runs each) ===\n", CPU_MHZ, BENCH_RUNS);

    // The input each layer sees during a normal inference.
    std::vector<BitVec> inputs{input};
    for (size_t l = 0; l + 1 < layers.size(); ++l) inputs.push_back(layers[l](inputs.back()));

    // 1. Per layer, weights in flash.
    printf("\nPer layer (weights in flash):\n");
    const char* names[] = {"layer 0", "layer 1", "layer 2", "layer 3", "layer 4", "layer 5"};
    for (size_t l = 0; l < layers.size() && l < 6; ++l) bench_layer(names[l], layers[l], inputs[l]);

    // 2. Flash vs RAM: the same rows of layer 1, as many as fit in free RAM.
    //    Both are view layers, so they run exactly the same code.
    const BinaryLinear& src = layers[1];
    const int wpr = src.words_per_row();
    const size_t row_bytes = (size_t)wpr * 4;
    const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
    int rows = (int)((largest > 16384 ? largest - 16384 : 0) / row_bytes);   // keep 16 KB spare
    if (rows > src.out()) rows = src.out();
    if (rows < 1) { printf("\nNot enough free RAM for the flash vs RAM test.\n"); return; }

    std::vector<uint32_t> ram_weights(src.weights(), src.weights() + (size_t)rows * wpr);
    std::vector<int16_t> ram_thetas(src.thetas(), src.thetas() + rows);
    BinaryLinear from_flash = BinaryLinear::view(src.in(), rows, src.weights(), src.thetas());
    BinaryLinear from_ram   = BinaryLinear::view(src.in(), rows, ram_weights.data(), ram_thetas.data());

    double kb = rows * row_bytes / 1024.0;
    printf("\nFlash vs RAM (first %d rows of layer 1, %.0f KB; the flash cache is 32 KB):\n", rows, kb);
    bench_layer("flash", from_flash, inputs[1]);
    bench_layer("RAM", from_ram, inputs[1]);

    // 3. Popcount on its own, over the weights already in RAM.
    printf("\nXOR + popcount over the same %.0f KB in RAM:\n", kb);
    bench_popcount("binnet", PopcountBinnet{}, ram_weights.data(), rows, wpr, inputs[1].words.data());
    bench_popcount("builtin", PopcountBuiltin{}, ram_weights.data(), rows, wpr, inputs[1].words.data());
    static PopcountTable table;   // static: keeps its 256 bytes off the small main-task stack
    bench_popcount("table", table, ram_weights.data(), rows, wpr, inputs[1].words.data());
}
