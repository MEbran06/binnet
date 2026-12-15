#pragma once
// The hot loops of the softmax output, with AVX2 where the compiler has it
// (-march=native) and plain loops otherwise. Integer results are the same either
// way; exp_shifted is within about 1 ulp of std::exp.

#include <cmath>
#include <cstdint>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace binnet {

// Round half away from zero, like std::llround, without the library call.
inline int64_t iround(double x) {
    const double r = std::trunc(x);
    return (int64_t)r + (std::fabs(x - r) >= 0.5 ? (x < 0 ? -1 : 1) : 0);
}

#if defined(__AVX2__)
// exp of 4 doubles (Cephes-style: 2^n times a rational function on [-ln2/2, ln2/2]).
inline __m256d exp4(__m256d x) {
    const __m256d lo = _mm256_set1_pd(-708.0);
    const __m256d under = _mm256_cmp_pd(x, lo, _CMP_LT_OQ);
    x = _mm256_max_pd(x, lo);
    const __m256d n = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634073599)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_sub_pd(x, _mm256_mul_pd(n, _mm256_set1_pd(6.93145751953125E-1)));
    r = _mm256_sub_pd(r, _mm256_mul_pd(n, _mm256_set1_pd(1.42860682030941723212E-6)));
    const __m256d xx = _mm256_mul_pd(r, r);
    __m256d p = _mm256_set1_pd(1.26177193074810590878E-4);
    p = _mm256_add_pd(_mm256_mul_pd(p, xx), _mm256_set1_pd(3.02994407707441961300E-2));
    p = _mm256_add_pd(_mm256_mul_pd(p, xx), _mm256_set1_pd(9.99999999999999999910E-1));
    p = _mm256_mul_pd(p, r);
    __m256d q = _mm256_set1_pd(3.00198505138664455042E-6);
    q = _mm256_add_pd(_mm256_mul_pd(q, xx), _mm256_set1_pd(2.52448340349684104192E-3));
    q = _mm256_add_pd(_mm256_mul_pd(q, xx), _mm256_set1_pd(2.27265548208155028766E-1));
    q = _mm256_add_pd(_mm256_mul_pd(q, xx), _mm256_set1_pd(2.00000000000000000009E0));
    __m256d e = _mm256_div_pd(p, _mm256_sub_pd(q, p));
    e = _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_add_pd(e, e));
    const __m128i n32 = _mm256_cvtpd_epi32(n);
    const __m256i sh = _mm256_slli_epi64(_mm256_cvtepi32_epi64(n32), 52);
    e = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(e), sh));
    return _mm256_andnot_pd(under, e);
}
#endif

// out[c] = exp((s[c] - mx) / t).
inline void exp_shifted(const double* s, int n, double mx, double t, double* out) {
    int c = 0;
#if defined(__AVX2__)
    const __m256d m = _mm256_set1_pd(mx), tt = _mm256_set1_pd(t);
    for (; c + 4 <= n; c += 4)
        _mm256_storeu_pd(out + c, exp4(_mm256_div_pd(_mm256_sub_pd(_mm256_loadu_pd(s + c), m), tt)));
#endif
    for (; c < n; ++c) out[c] = std::exp((s[c] - mx) / t);
}

// Dot product of n int16 values (n a multiple of 16).
inline int32_t dot16(const int16_t* a, const int16_t* b, int n) {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 16)
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(a + i)), _mm256_loadu_si256((const __m256i*)(b + i))));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
#else
    int32_t t = 0;
    for (int i = 0; i < n; ++i) t += (int32_t)a[i] * b[i];
    return t;
#endif
}

// s1[b] += q wherever code[b] > 0 (n a multiple of 16; 16-bit lanes, the caller keeps sums < 2^16).
inline void add_where_set(uint16_t* s1, const int16_t* code, uint16_t q, int n) {
#if defined(__AVX2__)
    const __m256i qq = _mm256_set1_epi16((short)q), zero = _mm256_setzero_si256();
    for (int b = 0; b < n; b += 16) {
        const __m256i set = _mm256_cmpgt_epi16(_mm256_loadu_si256((const __m256i*)(code + b)), zero);
        const __m256i a = _mm256_loadu_si256((const __m256i*)(s1 + b));
        _mm256_storeu_si256((__m256i*)(s1 + b), _mm256_add_epi16(a, _mm256_and_si256(set, qq)));
    }
#else
    for (int b = 0; b < n; ++b) if (code[b] > 0) s1[b] = (uint16_t)(s1[b] + q);
#endif
}

// acc[b] += iround(d * y[b]) for b < n.
inline void add_rounded32(int32_t* acc, double d, const int* y, int n) {
    int b = 0;
#if defined(__AVX2__)
    const __m256d dd = _mm256_set1_pd(d), half = _mm256_set1_pd(0.5), zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0), mone = _mm256_set1_pd(-1.0), sign = _mm256_set1_pd(-0.0);
    for (; b + 4 <= n; b += 4) {
        const __m256d x = _mm256_mul_pd(dd, _mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i*)(y + b))));
        const __m256d r = _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __m256d far = _mm256_cmp_pd(_mm256_andnot_pd(sign, _mm256_sub_pd(x, r)), half, _CMP_GE_OQ);
        const __m256d step = _mm256_blendv_pd(one, mone, _mm256_cmp_pd(x, zero, _CMP_LT_OQ));
        const __m128i v = _mm256_cvttpd_epi32(_mm256_add_pd(r, _mm256_and_pd(far, step)));
        _mm_storeu_si128((__m128i*)(acc + b), _mm_add_epi32(_mm_loadu_si128((const __m128i*)(acc + b)), v));
    }
#endif
    for (; b < n; ++b) acc[b] += (int32_t)iround(d * y[b]);
}

}  // namespace binnet
