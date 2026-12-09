#pragma once
// Saving and loading binary networks.
//
// The file stores every layer exactly as BinaryLinear keeps it in memory
// (packed uint32 words, row-major, little-endian), so a loaded model can use
// the file's bytes directly: on the ESP32 the weights stay in flash and use
// no RAM; on a PC the file is read into one buffer and the layers point into it.
//
// Layout (all integers little-endian, all offsets from the start of the file):
//
//   offset  size    field
//   0       4       magic "BNN1"
//   4       2       version = 1
//   6       2       number of layers L
//   8       2       input bits per pixel   (1 = threshold, 3 = thermometer, ...)
//   10      2       input pixels           (784 for MNIST)
//   12      2       number of classes      (0 = not a classifier, e.g. an autoencoder)
//   14      2       bits per class         (4)
//   16      4       total file size
//   20      4       CRC32 of everything after the header (bytes 32 .. end)
//   24      8       reserved, zero
//   32      16 * L  layer table: in, out, weights offset, thresholds offset (u32 each)
//   ...             per layer: weights (out * words_per_row u32) on a 16-byte boundary,
//                   then thresholds (out * i16), padded to 16 bytes

#include "binnet/binary_linear.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace binnet {

struct ModelInfo {
    int input_levels   = 1;    // bits per pixel
    int input_pixels   = 784;
    int num_classes    = 0;    // 0 = not a classifier
    int bits_per_class = 0;
};

// A loaded model. `layers` are views into `storage` (PC) or into memory the
// caller provides (ESP32: the model embedded in flash). Not copyable, because
// the layers point into `storage`; moving is fine (the buffer doesn't move).
struct Model {
    ModelInfo info;
    std::vector<BinaryLinear> layers;
    std::vector<uint8_t> storage;

    Model() = default;
    Model(Model&&) = default;
    Model& operator=(Model&&) = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
};

constexpr uint32_t MODEL_HEADER_SIZE = 32;
constexpr uint32_t MODEL_LAYER_ENTRY = 16;

// Standard CRC-32 (the one used by zip and PNG), bit by bit: small code, no table.
inline uint32_t crc32(const uint8_t* data, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

namespace model_io_detail {
inline uint32_t align16(uint32_t x) { return (x + 15u) & ~15u; }
inline void put16(std::vector<uint8_t>& b, size_t at, uint32_t v) { b[at] = (uint8_t)v; b[at + 1] = (uint8_t)(v >> 8); }
inline void put32(std::vector<uint8_t>& b, size_t at, uint32_t v) { for (int i = 0; i < 4; ++i) b[at + i] = (uint8_t)(v >> (8 * i)); }
inline uint32_t get16(const uint8_t* p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
inline uint32_t get32(const uint8_t* p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
}

// Build the file contents in memory.
inline std::vector<uint8_t> serialize_model(const std::vector<BinaryLinear>& layers, const ModelInfo& info) {
    using namespace model_io_detail;
    const uint32_t L = (uint32_t)layers.size();
    uint32_t pos = align16(MODEL_HEADER_SIZE + MODEL_LAYER_ENTRY * L);
    std::vector<uint32_t> w_off(L), t_off(L);
    for (uint32_t l = 0; l < L; ++l) {
        const BinaryLinear& layer = layers[l];
        w_off[l] = pos;
        pos += 4u * (uint32_t)layer.out() * (uint32_t)layer.words_per_row();
        t_off[l] = pos;
        pos = align16(pos + 2u * (uint32_t)layer.out());
    }
    const uint32_t size = pos;

    std::vector<uint8_t> buf(size, 0);
    std::memcpy(&buf[0], "BNN1", 4);
    put16(buf, 4, 1);
    put16(buf, 6, L);
    put16(buf, 8, (uint32_t)info.input_levels);
    put16(buf, 10, (uint32_t)info.input_pixels);
    put16(buf, 12, (uint32_t)info.num_classes);
    put16(buf, 14, (uint32_t)info.bits_per_class);
    put32(buf, 16, size);
    for (uint32_t l = 0; l < L; ++l) {
        const BinaryLinear& layer = layers[l];
        size_t e = MODEL_HEADER_SIZE + (size_t)MODEL_LAYER_ENTRY * l;
        put32(buf, e, (uint32_t)layer.in());
        put32(buf, e + 4, (uint32_t)layer.out());
        put32(buf, e + 8, w_off[l]);
        put32(buf, e + 12, t_off[l]);
        size_t nw = (size_t)layer.out() * layer.words_per_row();
        for (size_t k = 0; k < nw; ++k) put32(buf, w_off[l] + 4 * k, layer.weights()[k]);
        for (int i = 0; i < layer.out(); ++i) put16(buf, t_off[l] + 2 * (size_t)i, (uint16_t)layer.theta(i));
    }
    put32(buf, 20, crc32(&buf[MODEL_HEADER_SIZE], size - MODEL_HEADER_SIZE));
    return buf;
}

inline bool save_model(const std::string& path, const std::vector<BinaryLinear>& layers, const ModelInfo& info) {
    std::vector<uint8_t> buf = serialize_model(layers, info);
    std::string tmp = path + ".tmp";                 // write, then rename: never a half-written file
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    ok = (fclose(f) == 0) && ok;
    if (ok && std::rename(tmp.c_str(), path.c_str()) != 0) {
        // On Windows, rename fails if the destination exists: replace it.
        std::remove(path.c_str());
        ok = std::rename(tmp.c_str(), path.c_str()) == 0;
    }
    if (!ok) std::remove(tmp.c_str());
    return ok;
}

// Read a model from memory without copying the weights: the layers in `out`
// point into `data`, which must stay valid and be 4-byte aligned. This is the
// loader to use on the ESP32 (data = the model embedded in flash).
// Returns false with a reason in *error if the data is not a valid model.
inline bool parse_model(const uint8_t* data, size_t size, Model& out, bool check_crc = true,
                        const char** error = nullptr) {
    using namespace model_io_detail;
    auto fail = [&](const char* why) { if (error) *error = why; return false; };
    if (((uintptr_t)data & 3u) != 0)               return fail("model data must be 4-byte aligned");
    if (size < MODEL_HEADER_SIZE)                  return fail("file too short for a header");
    if (std::memcmp(data, "BNN1", 4) != 0)         return fail("not a BNN1 model file");
    if (get16(data + 4) != 1)                      return fail("unsupported version");
    uint32_t L = get16(data + 6);
    if (get32(data + 16) != size)                  return fail("file size does not match the header (truncated?)");
    if (size < MODEL_HEADER_SIZE + (size_t)MODEL_LAYER_ENTRY * L) return fail("layer table out of range");
    if (check_crc && crc32(data + MODEL_HEADER_SIZE, size - MODEL_HEADER_SIZE) != get32(data + 20))
        return fail("checksum mismatch (corrupted file)");

    out.info.input_levels   = (int)get16(data + 8);
    out.info.input_pixels   = (int)get16(data + 10);
    out.info.num_classes    = (int)get16(data + 12);
    out.info.bits_per_class = (int)get16(data + 14);
    out.layers.clear();
    out.layers.reserve(L);
    for (uint32_t l = 0; l < L; ++l) {
        const uint8_t* e = data + MODEL_HEADER_SIZE + (size_t)MODEL_LAYER_ENTRY * l;
        uint32_t in = get32(e), n_out = get32(e + 4), w = get32(e + 8), t = get32(e + 12);
        uint64_t w_bytes = 4ull * n_out * ((in + 31) / 32), t_bytes = 2ull * n_out;
        if ((w & 3u) || (t & 1u) || w + w_bytes > size || t + t_bytes > size)
            return fail("layer data out of range");
        if (l > 0 && in != (uint32_t)out.layers.back().out())
            return fail("layer sizes do not chain");
        out.layers.push_back(BinaryLinear::view((int)in, (int)n_out,
                                                reinterpret_cast<const uint32_t*>(data + w),
                                                reinterpret_cast<const int16_t*>(data + t)));
    }
    return true;
}

// PC: read a model file into memory. The returned layers are views into
// out.storage, so they need no further copying.
inline bool load_model(const std::string& path, Model& out, const char** error = nullptr) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { if (error) *error = "cannot open file"; return false; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); if (error) *error = "empty file"; return false; }
    out.storage.resize((size_t)n);
    bool ok = fread(out.storage.data(), 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    if (!ok) { if (error) *error = "read error"; return false; }
    return parse_model(out.storage.data(), out.storage.size(), out, true, error);
}

// A trainable (owning) copy of a layer, e.g. to keep training a loaded model.
inline BinaryLinear owned_copy(const BinaryLinear& src) {
    BinaryLinear dst(src.in(), src.out());
    size_t nw = (size_t)src.out() * src.words_per_row();
    std::memcpy(dst.row(0), src.weights(), nw * sizeof(uint32_t));
    for (int i = 0; i < src.out(); ++i) dst.set_theta(i, src.theta(i));
    return dst;
}

}  // namespace binnet
