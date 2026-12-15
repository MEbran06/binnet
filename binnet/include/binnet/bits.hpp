#pragma once
// Bit-counting helpers that work on every compiler and chip binnet is used with.
//
// popcount32 picks the fastest way to count 1 bits on the target:
//   - MSVC:                        the __popcnt intrinsic (one instruction)
//   - chips without a popcount     SWAR, a few shifts and one multiply.
//     instruction (ESP32 / S2 / S3   On the ESP32 this measured 23 cycles per
//     are Xtensa; C3 / C6 are        word vs 73 for __builtin_popcount, which
//     RISC-V without the Zbb         there is a library call.
//     extension)
//   - everything else (PCs):       __builtin_popcount, which compiles to the
//                                  CPU's popcount instruction when available.

#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#if defined(__XTENSA__) || (defined(__riscv) && !defined(__riscv_zbb))
#define BINNET_POPCOUNT_SWAR 1
#else
#define BINNET_POPCOUNT_SWAR 0
#endif

namespace binnet {

// Number of 1 bits in v, without any special instruction ("SIMD within a
// register"): add neighbouring bits in pairs, then the pairs into nibbles,
// then the nibbles into bytes, and finally add the 4 bytes with one multiply.
inline int popcount32_swar(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555u);                 // 16 sums of 2 bits
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u); // 8 sums of 4 bits
    v = (v + (v >> 4)) & 0x0F0F0F0Fu;                 // 4 sums of 8 bits
    return (int)((v * 0x01010101u) >> 24);            // top byte = sum of all 4 bytes
}

// Number of 1 bits in v.
inline int popcount32(uint32_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    return (int)__popcnt(v);
#elif BINNET_POPCOUNT_SWAR
    return popcount32_swar(v);
#else
    return __builtin_popcount(v);
#endif
}

// On 64-bit PCs (x86-64, ARM64 with GCC/Clang) count 64 bits per popcount
// instruction: two packed words at a time. Elsewhere (the ESP32 and other
// 32-bit targets) one word at a time, as before. Same results either way.
#if !BINNET_POPCOUNT_SWAR && (defined(__x86_64__) || defined(__aarch64__)) && (defined(__GNUC__) || defined(__clang__))
#define BINNET_POPCOUNT64 1
#else
#define BINNET_POPCOUNT64 0
#endif

#if BINNET_POPCOUNT64
inline uint64_t load64(const uint32_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
#endif

// Sum over k < n of popcount(a[k] ^ b[k]): the mismatches of two packed vectors.
inline int xor_popcount(const uint32_t* a, const uint32_t* b, int n) {
    int c = 0, k = 0;
#if BINNET_POPCOUNT64
    int c1 = 0;                                       // two sums: popcounts can overlap
    for (; k + 4 <= n; k += 4) {
        c  += __builtin_popcountll(load64(a + k) ^ load64(b + k));
        c1 += __builtin_popcountll(load64(a + k + 2) ^ load64(b + k + 2));
    }
    for (; k + 2 <= n; k += 2) c += __builtin_popcountll(load64(a + k) ^ load64(b + k));
    c += c1;
#endif
    for (; k < n; ++k) c += popcount32(a[k] ^ b[k]);
    return c;
}

// Sum over k < n of popcount(~(a[k] ^ b[k]) & m[k]): agreements within mask m.
inline int xnor_and_popcount(const uint32_t* a, const uint32_t* b, const uint32_t* m, int n) {
    int c = 0, k = 0;
#if BINNET_POPCOUNT64
    for (; k + 2 <= n; k += 2) c += __builtin_popcountll(~(load64(a + k) ^ load64(b + k)) & load64(m + k));
#endif
    for (; k < n; ++k) c += popcount32(~(a[k] ^ b[k]) & m[k]);
    return c;
}

// Index of the lowest 1 bit in v. v must not be 0.
inline int ctz32(uint32_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long index;
    _BitScanForward(&index, v);
    return (int)index;
#else
    return __builtin_ctz(v);
#endif
}

// Number of 1 bits in a 64-bit word.
inline int popcount64(uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
    return (int)__popcnt64(v);
#elif defined(_MSC_VER) && !defined(__clang__)
    return popcount32((uint32_t)v) + popcount32((uint32_t)(v >> 32));
#elif BINNET_POPCOUNT_SWAR
    return popcount32_swar((uint32_t)v) + popcount32_swar((uint32_t)(v >> 32));
#else
    return __builtin_popcountll(v);
#endif
}

// Index of the lowest 1 bit in a 64-bit word. v must not be 0.
inline int ctz64(uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
    unsigned long index;
    _BitScanForward64(&index, v);
    return (int)index;
#elif defined(_MSC_VER) && !defined(__clang__)
    return (uint32_t)v ? ctz32((uint32_t)v) : 32 + ctz32((uint32_t)(v >> 32));
#else
    return __builtin_ctzll(v);
#endif
}

}  // namespace binnet
