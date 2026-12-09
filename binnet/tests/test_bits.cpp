// Checks popcount32, popcount32_swar and ctz32 against a plain bit-by-bit count.
// Built and run by the binnet CMake project (see README.md).

#include "binnet/bits.hpp"

#include <cstdint>
#include <cstdio>

using namespace binnet;

static int slow_popcount(uint32_t v) { int n = 0; for (int i = 0; i < 32; ++i) n += (v >> i) & 1u; return n; }
static int slow_ctz(uint32_t v) { int i = 0; while (!((v >> i) & 1u)) ++i; return i; }

int main() {
    int bad = 0;
    auto check = [&](uint32_t v) {
        int want = slow_popcount(v);
        if (popcount32_swar(v) != want || popcount32(v) != want) {
            printf("popcount(0x%08x): swar %d, popcount32 %d, expected %d\n",
                   (unsigned)v, popcount32_swar(v), popcount32(v), want);
            ++bad;
        }
        if (v && ctz32(v) != slow_ctz(v)) { printf("ctz32(0x%08x) wrong\n", (unsigned)v); ++bad; }
    };

    const uint32_t edges[] = {0u, 1u, 0x80000000u, 0xFFFFFFFFu, 0x55555555u, 0xAAAAAAAAu,
                              0x0F0F0F0Fu, 0xF0F0F0F0u, 0x00FF00FFu, 0x7FFFFFFFu, 0xFFFFFFFEu};
    for (uint32_t v : edges) check(v);
    for (int i = 0; i < 32; ++i) { check(1u << i); check(~(1u << i)); }
    uint32_t s = 2463534242u;                        // xorshift32: a million pseudo-random values
    for (int i = 0; i < 1000000; ++i) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; check(s); }

    printf("popcount32 uses %s on this target\n", BINNET_POPCOUNT_SWAR ? "SWAR" : "the compiler builtin / intrinsic");
    printf(bad ? "%d FAILED\n" : "all bit-helper checks passed\n", bad);
    return bad != 0;
}
