#pragma once
// A minimal test helper: CHECK(cond) and CHECK_NEAR(a, b, tol) count failures and
// print where they happened; a test's main returns test_result().
#include <cmath>
#include <cstdio>

inline int& test_failures() { static int n = 0; return n; }
#define CHECK(cond) do { if (!(cond)) { ++test_failures(); std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)
#define CHECK_NEAR(a, b, tol) do { const double a_ = (a), b_ = (b); if (!(std::fabs(a_ - b_) <= (tol))) { ++test_failures(); \
    std::printf("FAIL %s:%d: %s = %g, %s = %g (tolerance %g)\n", __FILE__, __LINE__, #a, a_, #b, b_, (double)(tol)); } } while (0)
inline int test_result(const char* name) {
    if (test_failures()) std::printf("%s: %d check(s) failed\n", name, test_failures());
    else std::printf("%s: all checks passed\n", name);
    return test_failures() ? 1 : 0;
}
