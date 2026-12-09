// Round-trip test for model_io.hpp: save, load, and check the loaded model
// computes exactly the same thing; check that damaged files are rejected.
// Built and run by the binnet CMake project (see README.md).

#include "binnet/binary_linear.hpp"
#include "binnet/model_io.hpp"

#include <cstdio>
#include <vector>

using namespace binnet;

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) { printf("%-55s %s\n", what, ok ? "ok" : "FAIL"); bad += !ok; };

    // A random 2352 -> 300 -> 77 -> 40 network with random thresholds (odd sizes on purpose).
    const int sizes[4] = {2352, 300, 77, 40};
    std::vector<BinaryLinear> net;
    uint32_t s = 99;
    for (int l = 0; l < 3; ++l) {
        net.emplace_back(sizes[l], sizes[l + 1]);
        net.back().randomize(1000 + l);
        for (int i = 0; i < sizes[l + 1]; ++i) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; net.back().set_theta(i, (int)(s % 201) - 100); }
    }
    ModelInfo info; info.input_levels = 3; info.input_pixels = 784; info.num_classes = 10; info.bits_per_class = 4;

    const char* path = "test_model.bnn";
    check(save_model(path, net, info), "save");

    Model m;
    const char* err = nullptr;
    bool loaded = load_model(path, m, &err);
    check(loaded, "load");
    if (!loaded) { printf("  reason: %s\n", err); return 1; }

    check(m.info.input_levels == 3 && m.info.input_pixels == 784 && m.info.num_classes == 10 && m.info.bits_per_class == 4,
          "header info restored");
    check(m.layers.size() == 3 && m.layers[0].is_view(), "3 layers, in view mode (no copy)");

    bool same_weights = true, same_thetas = true;
    for (int l = 0; l < 3; ++l) {
        size_t nw = (size_t)net[l].out() * net[l].words_per_row();
        for (size_t k = 0; k < nw; ++k) same_weights &= net[l].weights()[k] == m.layers[l].weights()[k];
        for (int i = 0; i < net[l].out(); ++i) same_thetas &= net[l].theta(i) == m.layers[l].theta(i);
    }
    check(same_weights, "every weight word identical");
    check(same_thetas, "every threshold identical");

    bool same_outputs = true;
    for (int t = 0; t < 200; ++t) {
        BitVec x(2352);
        for (int k = 0; k < x.num_words(); ++k) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; x.words[k] = s; }
        x.words.back() &= tail_mask(2352);
        BitVec a = x, b = x;
        for (int l = 0; l < 2; ++l) { a = net[l](a); b = m.layers[l](b); }
        std::vector<int> sa(40), sb(40);
        net[2].scores(a, sa.data());
        m.layers[2].scores(b, sb.data());
        same_outputs &= (a.words == b.words) && (sa == sb);
    }
    check(same_outputs, "200 random inputs: identical outputs and scores");

    Model moved = std::move(m);
    BitVec x(2352);
    check(moved.layers[0](x).n == 300, "model still works after being moved");

    BinaryLinear own = owned_copy(moved.layers[1]);
    check(!own.is_view() && own.row(0)[0] == net[1].row(0)[0] && own.theta(5) == net[1].theta(5),
          "owned_copy gives a trainable layer with the same values");

    // Damaged files must be rejected.
    std::vector<uint8_t> bytes = serialize_model(net, info);
    Model tmp;
    std::vector<uint32_t> aligned((bytes.size() + 3) / 4);
    auto load_bytes = [&](const std::vector<uint8_t>& b) {
        aligned.assign((b.size() + 3) / 4, 0);
        std::memcpy(aligned.data(), b.data(), b.size());
        return parse_model(reinterpret_cast<const uint8_t*>(aligned.data()), b.size(), tmp, true, &err);
    };
    check(load_bytes(bytes), "in-memory parse of a good file");
    std::vector<uint8_t> flipped = bytes; flipped[bytes.size() / 2] ^= 0x10;
    check(!load_bytes(flipped) && std::string(err).find("checksum") != std::string::npos, "one flipped bit -> checksum error");
    std::vector<uint8_t> cut(bytes.begin(), bytes.begin() + (long)bytes.size() - 100);
    check(!load_bytes(cut) && std::string(err).find("size") != std::string::npos, "truncated file -> size error");
    std::vector<uint8_t> wrong = bytes; wrong[0] = 'X';
    check(!load_bytes(wrong), "wrong magic -> rejected");

    long expected = 0;
    for (const BinaryLinear& l : net) expected += 4L * l.out() * l.words_per_row() + 2L * l.out();
    printf("file size %zu bytes (weights + thresholds = %ld, overhead %ld)\n",
           bytes.size(), expected, (long)bytes.size() - expected);
    std::remove(path);
    printf(bad ? "%d FAILED\n" : "all model_io checks passed\n", bad);
    return bad != 0;
}
