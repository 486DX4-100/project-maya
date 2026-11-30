// ds4_ar6_test: the DS4_AR6_P2P transport alone, on six GPUs, through the same allreduce_ar6() the engine calls.
//   * T = 1, 2, 3, 5, 8, 16 at D = 5120 (10 KB .. 160 KB of FP16 on the wire), 32 consecutive calls a size (the
//     eight slots wrap four times: a stale L1 line or a lost flag shows up as a mismatch within those),
//   * dyadic values (every partial, every intermediate sum exact in FP16): max_err must be 0.0 - routing, chunk
//     boundaries and the flag protocol's correctness,
//   * N(0,1) values against the same rounding emulated on the host (each partial rounded, member order for
//     Two-Shot, the pair/three-pair tree for Hier 2x3): max_err must be 0.0 too,
//   * host-launched latency: us a call, and 80 calls (a decode round's all-reduces at one token).
// Nothing here touches a running engine: ~10 MB a GPU, peer access is this process's contexts only.
#include "ds4_ar6.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using maya::ds4::Ar6Group;
using maya::ds4::allreduce_ar6;
using maya::ds4::ar6_algo;
using maya::ds4::ar6_create;
using maya::ds4::ar6_destroy;
using maya::ds4::kAr6TwoShotWire;

#define CK(call)                                                                              \
    do {                                                                                      \
        cudaError_t e__ = (call);                                                             \
        if (e__ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

constexpr int kG = 6;
constexpr int kDim = 5120;      // ds4's d_model: a token's row
constexpr int kMaxT = 16;       // kWin
constexpr int kIters = 32;      // consecutive calls a size

// (the host's F32 add: SSE2 float, round to nearest - the device's __fadd_rn on these adds)
static inline float addrn(float a, float b) { return a + b; }
float h16(float v) { return __half2float(__float2half_rn(v)); }   // (FP16, round to nearest even - the wire's)

// Two-Shot: the element's owner sums the members' FP16 partials in member order and rounds once - ar_rs16's bits
float expect_two_shot(const std::vector<std::vector<float>>& part, int q) {
    float acc = 0.0f;
    for (int m = 0; m < kG; ++m) {
        const float v = h16(part[(size_t) m][(size_t) q]);
        acc = m == 0 ? v : addrn(acc, v);
    }
    return h16(acc);
}
// Hier 2x3 (1S): the pair's sum rounded, then the three pairs' mids summed and rounded
float expect_hier(const std::vector<std::vector<float>>& part, int q) {
    auto mid = [&](int pair) {   // (the pair's two partials, rounded, summed in F32, rounded)
        const float a = h16(part[(size_t) (2 * pair)][(size_t) q]);
        const float b = h16(part[(size_t) (2 * pair + 1)][(size_t) q]);
        return h16(addrn(a, b));
    };
    const float m0 = mid(0), m1 = mid(1), m2 = mid(2);   // (pair order: the same bits on every member)
    return h16(addrn(addrn(m0, m1), m2));
}

}  // namespace

int main() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < kG) {
        std::fprintf(stderr, "six GPUs needed, %d found\n", ndev);
        return 1;
    }
    for (int d = 0; d < kG; ++d) {
        CK(cudaSetDevice(d));
        size_t free_b = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_b, &total_b));
        if (free_b < (size_t) 200 << 20) {
            std::fprintf(stderr, "CUDA%d: %zu MiB free, 200 needed\n", d, free_b >> 20);
            return 1;
        }
    }

    std::string err;
    Ar6Group* g = ar6_create({0, 1, 2, 3, 4, 5}, kMaxT * kDim, 4, err);   // ds4's G.ar: slots 4, a row kWin * dim
    if (g == nullptr) {
        std::fprintf(stderr, "ar6_create: %s\n", err.c_str());
        return 1;
    }
    std::printf("=== ds4_ar6_test: %.2f MB a GPU, DS4_AR6_ALGO=%d (0 auto, 1 Two-Shot, 2 Hier 2x3), wire <= %d KB "
                "Two-Shot ===\n",
                g->mb, ar6_algo(), kAr6TwoShotWire >> 10);

    float* x[kG] = {};
    cudaStream_t st[kG] = {};
    for (int d = 0; d < kG; ++d) {
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&x[d], (size_t) kMaxT * kDim * sizeof(float)));
        CK(cudaStreamCreateWithFlags(&st[d], cudaStreamNonBlocking));
    }

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int sizes[] = {1, 2, 3, 5, 8, 16};
    int bad = 0;

    std::printf("%-4s %-8s %-9s %-10s %-10s %-10s %-10s %-10s\n", "T", "wire", "algo", "max_err(dy)",
                "max_err(rnd)", "rank spread", "us/call", "80x AR");
    for (int T : sizes) {
        const int n = T * kDim;
        const int n_vec4 = n / 8;
        const bool two = ar6_algo() == 1 || (ar6_algo() != 2 && n * 2 <= kAr6TwoShotWire);

        // (a) dyadic: member m's element i = (m + 1 + it) * 0.25 + (i % 7) * 0.0625 - every stage exact in FP16
        std::vector<float> host((size_t) n);
        double max_dy = 0.0;
        for (int it = 0; it < kIters; ++it) {
            for (int m = 0; m < kG; ++m) {
                for (int i = 0; i < n; ++i)
                    host[(size_t) i] = (float) ((m + 1 + it) * 0.25 + (i % 7) * 0.0625);
                CK(cudaSetDevice(m));
                CK(cudaMemcpyAsync(x[m], host.data(), (size_t) n * 4, cudaMemcpyHostToDevice, st[m]));
            }
            for (int m = 0; m < kG; ++m) {
                CK(cudaSetDevice(m));
                if (allreduce_ar6(x[m], n, *g, m, st[m]) != maya::ds4::Ar6Call::kLaunched) {
                    std::fprintf(stderr, "allreduce_ar6 refused T=%d\n", T);
                    return 1;
                }
            }
            for (int m = 0; m < kG; ++m) {
                CK(cudaSetDevice(m));
                CK(cudaMemcpyAsync(host.data(), x[m], (size_t) n * 4, cudaMemcpyDeviceToHost, st[m]));
                CK(cudaStreamSynchronize(st[m]));
                const double base = (kG * (kG + 1) / 2 + kG * it) * 0.25;   // sum over m of (m + 1 + it) * 0.25
                for (int i = 0; i < n; ++i) {
                    const double exp_v = base + kG * (i % 7) * 0.0625;
                    max_dy = std::max(max_dy, std::fabs((double) host[(size_t) i] - exp_v));
                }
            }
        }

        // (b) N(0,1) against the host's emulation of the same rounding
        std::vector<std::vector<float>> part((size_t) kG, std::vector<float>((size_t) n));
        std::vector<float> first((size_t) n, 0.0f);
        double max_rnd = 0.0, max_div = 0.0;   // (and: do the six members hold the same bits?)
        for (int it = 0; it < kIters; ++it) {
            for (int m = 0; m < kG; ++m) {
                for (int i = 0; i < n; ++i) part[(size_t) m][(size_t) i] = nd(rng);
                CK(cudaSetDevice(m));
                CK(cudaMemcpyAsync(x[m], part[(size_t) m].data(), (size_t) n * 4, cudaMemcpyHostToDevice, st[m]));
            }
            for (int m = 0; m < kG; ++m) {
                CK(cudaSetDevice(m));
                if (allreduce_ar6(x[m], n, *g, m, st[m]) != maya::ds4::Ar6Call::kLaunched) { std::fprintf(stderr, "allreduce_ar6 refused T=%d\n", T); return 1; }
            }
            for (int m = 0; m < kG; ++m) {
                CK(cudaSetDevice(m));
                CK(cudaMemcpyAsync(host.data(), x[m], (size_t) n * 4, cudaMemcpyDeviceToHost, st[m]));
                CK(cudaStreamSynchronize(st[m]));
                for (int i = 0; i < n; ++i) {
                    const float e = two ? expect_two_shot(part, i) : expect_hier(part, i);
                    max_rnd = std::max(max_rnd, (double) std::fabs(host[(size_t) i] - e));
                    if (m > 0) max_div = std::max(max_div, (double) std::fabs(host[(size_t) i] - first[(size_t) i]));
                }
                if (m == 0) first = host;
            }
        }

        // (c) host-launched latency, as the engine launches it (one call a stream, six streams)
        const int warm = 100, meas = 1000;
        for (int m = 0; m < kG; ++m) {
            CK(cudaSetDevice(m));
            CK(cudaMemcpyAsync(x[m], part[(size_t) m].data(), (size_t) n * 4, cudaMemcpyHostToDevice, st[m]));
        }
        for (int m = 0; m < kG; ++m) {
            CK(cudaSetDevice(m));
            CK(cudaStreamSynchronize(st[m]));
        }
        for (int it = 0; it < warm; ++it) {
            for (int m = 0; m < kG; ++m) {
                CK(cudaSetDevice(m));
                if (allreduce_ar6(x[m], n, *g, m, st[m]) != maya::ds4::Ar6Call::kLaunched) return 1;
            }
        }
        for (int m = 0; m < kG; ++m) {
            CK(cudaSetDevice(m));
            CK(cudaStreamSynchronize(st[m]));
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < meas; ++it) {
            for (int m = 0; m < kG; ++m) {
                CK(cudaSetDevice(m));
                if (allreduce_ar6(x[m], n, *g, m, st[m]) != maya::ds4::Ar6Call::kLaunched) return 1;
            }
        }
        for (int m = 0; m < kG; ++m) {
            CK(cudaSetDevice(m));
            CK(cudaStreamSynchronize(st[m]));
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / meas;

        std::printf("%-4d %-8d %-9s %-10.6f %-10.6f %-10.6f %-10.2f %-10.2f\n", T, n * 2, two ? "2shot" : "hier2x3",
                    max_dy, max_rnd, max_div, us, us * 80.0 / 1000.0);
        if (max_dy != 0.0 || max_rnd != 0.0 || max_div != 0.0) {
            std::fprintf(stderr, "MISMATCH T=%d (%s): dyadic %.6f, normal %.6f, members apart %.6f\n", T,
                         two ? "2shot" : "hier2x3", max_dy, max_rnd, max_div);
            ++bad;
        }
        (void) n_vec4;
    }

    for (int d = 0; d < kG; ++d) {
        CK(cudaSetDevice(d));
        cudaFree(x[d]);
        cudaStreamDestroy(st[d]);
    }
    ar6_destroy(g);
    std::printf("%s\n", bad == 0 ? "OK: every size bit-exact for its algorithm" : "FAILED");
    return bad == 0 ? 0 : 2;
}