#include "binnet/class_code.hpp"
#include <cstdio>

using namespace binnet;

static BitVec from_blocks(const uint32_t blocks[10]) {
    BitVec v(40);
    for (int c = 0; c < 10; ++c)
        for (int b = 0; b < 4; ++b) if ((blocks[c] >> b) & 1u) v.set(c * 4 + b, true);
    return v;
}

int main() {
    int bad = 0;
    auto check = [&](const char* name, const uint32_t blocks[10], int want, bool want_conf) {
        bool conf; int got = decode_class(from_blocks(blocks), 10, &conf);
        bool ok = got == want && conf == want_conf;
        printf("%-34s -> class %d confused %d %s\n", name, got, conf, ok ? "ok" : "FAIL");
        bad += !ok;
    };
    for (int c = 0; c < 10; ++c) {           // clean codes decode to themselves
        bool conf; int got = decode_class(class_code(c, 10), 10, &conf);
        if (got != c || conf) { printf("clean code %d FAIL\n", c); ++bad; }
    }
    uint32_t a[10] = {0, 0, 0b0111, 0, 0, 0, 0, 0, 0b0001, 0};
    check("3 of 4 beats 1 of 4", a, 2, false);
    uint32_t b[10] = {0, 0b0011, 0, 0, 0, 0, 0, 0b0101, 0, 0};
    check("tie on count, larger digit wins", b, 7, false);
    uint32_t c[10] = {0, 0b0110, 0, 0, 0b0110, 0, 0, 0, 0, 0};
    check("identical blocks -> confused", c, 1, true);
    uint32_t d[10] = {0};
    check("all zero -> confused", d, 0, true);
    uint32_t e[10] = {0, 0b0110, 0, 0, 0b0110, 0, 0, 0, 0b1110, 0};
    check("tie lower than leader isn't confused", e, 8, false);
    printf(bad ? "%d FAILED\n" : "all decode checks passed\n", bad);
    return bad != 0;
}
