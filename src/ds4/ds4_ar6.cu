// DS4_AR6_P2P: the six-member decode all-reduce over direct GPU links.  The two algorithms are the bench's
// (~/neon-ds4.1/bench_p2p_ar6.cu, algorithms 1 and 2) moved onto ds4's row: x is float* in place, every partial is
// packed to FP16 on the way out (sat4 + round-to-nearest-even, ar_rs16_kernel's rounding) and every sum is taken in
// F32 in member order.  Two-Shot WC keeps ar_rs16's bits exactly (own partial rounded like the others', member order,
// one rounding of the sum); Hier 2x3 (1S) rounds twice on its way (the pair's sum, then the three pairs'), so its
// values differ from ar_rs16's in the last bits of FP16 - DS4_AR6_ALGO=1 keeps the exact path at any size.
#include "ds4_ar6.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace maya::ds4 {
namespace {

union Vec8Half {
    uint4 u4;
    __half2 h2[4];
};

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// a peer's stores land in L2; a plain load could take an L1 line left from an earlier slot (the bench's rule, and
// what a stale slot would break)
__device__ __forceinline__ uint4 ld_cg_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ float sat1(float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); }
__device__ __forceinline__ float4 sat4(float4 v) {
    return make_float4(sat1(v.x), sat1(v.y), sat1(v.z), sat1(v.w));
}
// 8 floats -> 8 halves, saturated and round-to-nearest-even: ar_rs16_kernel's sat4/to_h4
__device__ __forceinline__ uint4 pack8(const float* p) {
    const float4 a = sat4(*(const float4*) p), b = sat4(*(const float4*) (p + 4));
    Vec8Half v;
    v.h2[0] = __floats2half2_rn(a.x, a.y);
    v.h2[1] = __floats2half2_rn(a.z, a.w);
    v.h2[2] = __floats2half2_rn(b.x, b.y);
    v.h2[3] = __floats2half2_rn(b.z, b.w);
    return v.u4;
}
__device__ __forceinline__ void unpack8(uint4 u, float* p) {
    Vec8Half v;
    v.u4 = u;
    const float2 f0 = __half22float2(v.h2[0]), f1 = __half22float2(v.h2[1]);
    const float2 f2 = __half22float2(v.h2[2]), f3 = __half22float2(v.h2[3]);
    *(float4*) p = make_float4(f0.x, f0.y, f1.x, f1.y);
    *(float4*) (p + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
}
__device__ __forceinline__ void set8(uint4 u, float (&acc)[8]) {   // (the first member's value, as ar_rs16's v = p)
    Vec8Half v;
    v.u4 = u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(v.h2[j]);
        acc[2 * j] = f.x;
        acc[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void add8(uint4 u, float (&acc)[8]) {   // (__fadd_rn, the members in order)
    Vec8Half v;
    v.u4 = u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(v.h2[j]);
        acc[2 * j] = __fadd_rn(acc[2 * j], f.x);
        acc[2 * j + 1] = __fadd_rn(acc[2 * j + 1], f.y);
    }
}
__device__ __forceinline__ uint4 pack_acc(const float (&acc)[8]) {   // (the sum's one rounding, ar_rs16's to_h4(sat4))
    Vec8Half v;
#pragma unroll
    for (int j = 0; j < 4; ++j) v.h2[j] = __floats2half2_rn(sat1(acc[2 * j]), sat1(acc[2 * j + 1]));
    return v.u4;
}

// The wall clock, in ns: NVIDIA's %globaltimer counts nanoseconds; HIP's wall clock is the same idea.  A core cycle
// counter (clock64) may move backwards on this hardware - a deadline on it would never be reached.
__device__ __forceinline__ unsigned long long ar6_clock_ns() {
#if defined(__CUDACC__) && !defined(MAYA_USE_HIP)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return (unsigned long long) clock64();
#endif
}

// A flag's wait: `>= seq`, with the deadline read once every 1024 iterations (nothing on the hot path).  false: the
// wait gave up - this rank's diag entry records the stage, the algorithm, the sequence it waited for and every
// member's flag in that slot as it stood, and the block's `aborted` flag stops the step (no endless 170 W spin).
__device__ __forceinline__ bool ar6_wait(const uint32_t* my, uint32_t seq, const Ar6Table& t, unsigned stage,
                                         unsigned algo, int peer, unsigned long long start_ns, int* aborted) {
    unsigned i = 0;
    while (ld_acquire_sys_u32(my) < seq) {
        if (t.timeout_ns == 0 || (++i & 1023u) != 0u) continue;
        if (*(const volatile int*) aborted != 0) return false;
        const unsigned long long now = ar6_clock_ns();
        if (now - start_ns < t.timeout_ns) continue;
        if (atomicCAS(aborted, 0, 1) == 0 && t.diag != nullptr) {
            Ar6DiagEntry& e = t.diag->rank[t.rank];
            static_assert(sizeof(e.error) == sizeof(uint32_t), "Ar6DiagEntry::error must be 32-bit");
            e.stage = stage;
            e.algo = algo;
            e.seq = seq;
            e.expected = seq;
            e.elapsed_ns = now - start_ns;
            e.timeout_ns = t.timeout_ns;
            for (int j = 0; j < t.gpus; ++j) e.observed[j] = ld_acquire_sys_u32(my - peer + j);
            __threadfence_system();
            st_release_sys_u32((uint32_t*) &e.error, 1u);
        }
        return false;
    }
    return true;
}

// Algorithm 1 (the bench's): reduce-scatter, then all-gather of the sums with every peer's slice written in one burst.
// 2 RTT, 1.67*B a card.  Every element is summed by its owner in member order and rounded once - ar_rs16's bits.
__device__ __forceinline__ bool two_shot_step(const Ar6Table& t, float* __restrict__ x, int n_vec4, uint32_t seq,
                                              unsigned long long start_ns, int* aborted) {
    const int tid = threadIdx.x, G = t.gpus, r = t.rank;
    const int slot = (int) (seq & (uint32_t) t.slot_mask);
    const int slice = t.slice;

    // phase 1: this member's slice p of every peer's row, packed on the way out (contiguous a peer)
    for (int k = 0; k < G - 1; ++k) {
        const int p = (r + 1 + k) % G;
        const int pbeg = (p * n_vec4) / G, pend = ((p + 1) * n_vec4) / G;
        uint4* __restrict__ peer_in = t.inbox[p] + (size_t) (slot * G + r) * slice;
        for (int i = tid; i < pend - pbeg; i += blockDim.x) peer_in[i] = pack8(x + (size_t) (pbeg + i) * 8);
    }
    __threadfence_system();
    __syncthreads();
    if (tid < G && tid != r) st_release_sys_u32(t.f1[tid] + slot * G + r, seq);
    if (tid < G && tid != r)
        (void) ar6_wait(t.f1[r] + slot * G + tid, seq, t, 1, 1, tid, start_ns, aborted);
    __syncthreads();
    if (*aborted) return false;

    // phase 2a: this member's slice reduced in member order, rounded once, into x and into its dst row
    const int rbeg = (r * n_vec4) / G, rend = ((r + 1) * n_vec4) / G;
    uint4* __restrict__ my_dst = t.dst[r] + (size_t) slot * slice + rbeg;
    for (int i = tid; i < rend - rbeg; i += blockDim.x) {
        float acc[8];
        for (int m = 0; m < G; ++m) {
            const uint4 u = m == r ? pack8(x + (size_t) (rbeg + i) * 8)
                                   : ld_cg_u4(t.inbox[r] + (size_t) (slot * G + m) * slice + i);
            if (m == 0) set8(u, acc);
            else add8(u, acc);
        }
        const uint4 o = pack_acc(acc);
        my_dst[i] = o;
        unpack8(o, x + (size_t) (rbeg + i) * 8);
    }
    __syncthreads();

    // phase 2b: the sums to every peer, one burst a peer
    for (int k = 0; k < G - 1; ++k) {
        const int p = (r + 1 + k) % G;
        uint4* __restrict__ peer_dst = t.dst[p] + (size_t) slot * slice + rbeg;
        for (int i = tid; i < rend - rbeg; i += blockDim.x) peer_dst[i] = my_dst[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid < G && tid != r) st_release_sys_u32(t.f2[tid] + slot * G + r, seq);
    if (tid < G && tid != r)
        (void) ar6_wait(t.f2[r] + slot * G + tid, seq, t, 2, 1, tid, start_ns, aborted);
    __syncthreads();
    if (*aborted) return false;

    // phase 2c: the peers' sums back into x
    for (int k = 0; k < G - 1; ++k) {
        const int p = (r + 1 + k) % G;
        const int cbeg = (p * n_vec4) / G, cend = ((p + 1) * n_vec4) / G;
        const uint4* __restrict__ peer = t.dst[r] + (size_t) slot * slice + cbeg;
        for (int i = tid; i < cend - cbeg; i += blockDim.x) unpack8(ld_cg_u4(peer + i), x + (size_t) (cbeg + i) * 8);
    }
    return true;
}

// Algorithm 2 (the bench's): pair reduce-scatter inside (0,1)/(2,3)/(4,5), a 3-way one-shot between (0,2,4) and
// (1,3,5), pair all-gather.  3 RTT, 1.0*B cross-root-complex, fan-out 2 at most.
__device__ __forceinline__ bool hier_step(const Ar6Table& t, float* __restrict__ x, int n_vec4, uint32_t seq,
                                          unsigned long long start_ns, int* aborted) {
    const int tid = threadIdx.x, G = t.gpus, r = t.rank;
    const int slot = (int) (seq & (uint32_t) t.slot_mask);
    const int slice = t.slice;
    const int pair = r >> 1, lane = r & 1, pair_peer = r ^ 1;
    const int mid = n_vec4 >> 1;
    const int my_beg = lane == 0 ? 0 : mid, my_len = mid;
    const int peer_beg = lane == 0 ? mid : 0;

    // stage 1: the pair's reduce-scatter (the half this member does not own goes to its partner)
    {
        uint4* __restrict__ peer_in = t.inbox[pair_peer] + (size_t) (slot * G + r) * slice;
        for (int i = tid; i < my_len; i += blockDim.x) peer_in[i] = pack8(x + (size_t) (peer_beg + i) * 8);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(t.f1[pair_peer] + slot * G + r, seq);
        (void) ar6_wait(t.f1[r] + slot * G + pair_peer, seq, t, 1, 2, pair_peer, start_ns, aborted);
    }
    __syncthreads();
    if (*aborted) return false;
    uint4* __restrict__ my_mid = t.mid[r] + (size_t) slot * slice;
    {
        const uint4* pair_in = t.inbox[r] + (size_t) (slot * G + pair_peer) * slice;
        for (int i = tid; i < my_len; i += blockDim.x) {
            float acc[8];
            const uint4 u = ld_cg_u4(pair_in + i);
            set8(pack8(x + (size_t) (my_beg + i) * 8), acc);
            add8(u, acc);
            my_mid[i] = pack_acc(acc);
        }
    }
    __syncthreads();

    // stage 2: one shot between the three pairs that share a lane
    const int inter[2] = {((pair + 1) % 3) * 2 + lane, ((pair + 2) % 3) * 2 + lane};
    for (int k = 0; k < 2; ++k) {
        uint4* __restrict__ peer_in = t.inbox[inter[k]] + (size_t) (slot * G + r) * slice;
        for (int i = tid; i < my_len; i += blockDim.x) peer_in[i] = my_mid[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid < 2) st_release_sys_u32(t.f2[inter[tid]] + slot * G + r, seq);
    if (tid < 2) (void) ar6_wait(t.f2[r] + slot * G + inter[tid], seq, t, 2, 2, inter[tid], start_ns, aborted);
    __syncthreads();
    if (*aborted) return false;
    uint4* __restrict__ my_dst_half = t.dst[r] + (size_t) slot * slice + my_beg;
    {
        // the three pairs' sums in pair order 0,1,2 whichever pair this member is in: every member then has the same
        // bits (the bench took its own pair first, which need not agree across members on non-dyadic data)
        const uint4* mid_of[3];
        for (int j = 0; j < 3; ++j)
            mid_of[j] = j == pair ? my_mid : t.inbox[r] + (size_t) (slot * G + j * 2 + lane) * slice;
        for (int i = tid; i < my_len; i += blockDim.x) {
            float acc[8];
            set8(ld_cg_u4(mid_of[0] + i), acc);
            add8(ld_cg_u4(mid_of[1] + i), acc);
            add8(ld_cg_u4(mid_of[2] + i), acc);
            const uint4 o = pack_acc(acc);
            my_dst_half[i] = o;
            unpack8(o, x + (size_t) (my_beg + i) * 8);
        }
    }
    __syncthreads();

    // stage 3: the pair's all-gather - the partner's half of the row is its own reduction
    {
        uint4* __restrict__ peer_dst = t.dst[pair_peer] + (size_t) slot * slice + my_beg;
        for (int i = tid; i < my_len; i += blockDim.x) peer_dst[i] = my_dst_half[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(t.f3[pair_peer] + slot * G + r, seq);
        (void) ar6_wait(t.f3[r] + slot * G + pair_peer, seq, t, 3, 2, pair_peer, start_ns, aborted);
    }
    __syncthreads();
    if (*aborted) return false;
    {
        const uint4* __restrict__ peer = t.dst[r] + (size_t) slot * slice + peer_beg;
        for (int i = tid; i < my_len; i += blockDim.x) unpack8(ld_cg_u4(peer + i), x + (size_t) (peer_beg + i) * 8);
    }
    return true;
}

__global__ void __launch_bounds__(kAr6Threads) ar6_two_shot_kernel(Ar6Table t, float* __restrict__ x, int n_vec4,
                                                                  uint32_t seq) {
    __shared__ int aborted;
    if (threadIdx.x == 0) aborted = 0;
    __syncthreads();
    const unsigned long long start = t.timeout_ns != 0 ? ar6_clock_ns() : 0;
    (void) two_shot_step(t, x, n_vec4, seq, start, &aborted);
}
__global__ void __launch_bounds__(kAr6Threads) ar6_hier_kernel(Ar6Table t, float* __restrict__ x, int n_vec4,
                                                               uint32_t seq) {
    __shared__ int aborted;
    if (threadIdx.x == 0) aborted = 0;
    __syncthreads();
    const unsigned long long start = t.timeout_ns != 0 ? ar6_clock_ns() : 0;
    (void) hier_step(t, x, n_vec4, seq, start, &aborted);
}

bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && std::atoi(e) != 0;
}

}  // namespace

bool ar6_enabled() { return env_on("DS4_AR6_P2P"); }

int ar6_algo() {
    static const int a = [] {
        const char* e = std::getenv("DS4_AR6_ALGO");
        return e != nullptr ? std::atoi(e) : 0;   // (0: by the wire size, 1: Two-Shot, 2: Hier 2x3)
    }();
    return a;
}

// A wait's deadline in ns (DS4_AR6_TIMEOUT_MS, 10000 by default, 0: none): on the wall clock the kernels read.
unsigned long long ar6_timeout_ns() {
    static const unsigned long long ns = [] {
        const char* e = std::getenv("DS4_AR6_TIMEOUT_MS");
        const long long ms = e != nullptr ? std::atoll(e) : (long long) kAr6TimeoutMs;
        return ms > 0 ? (unsigned long long) ms * 1000000ull : 0ull;
    }();
    return ns;
}

Ar6Group* ar6_create(const std::vector<int>& ids, int max_elems, int slots, std::string& err) {
    if ((int) ids.size() != kAr6MaxGpus) {
        err = "ar6: " + std::to_string(ids.size()) + " members, six expected";
        return nullptr;
    }
    if (max_elems <= 0 || (max_elems & 7)) {
        err = "ar6: max_elems " + std::to_string(max_elems) + " is not a positive multiple of 8";
        return nullptr;
    }
    if (slots < 2 || (slots & (slots - 1)) || slots > kAr6Slots) slots = kAr6Slots;
    const int G = kAr6MaxGpus;
    const size_t slice = (size_t) (max_elems / 8);            // uint4s of one row
    const size_t row_bytes = slice * 16;
    const size_t inbox_bytes = (size_t) slots * G * row_bytes;
    const size_t mid_bytes = (size_t) slots * row_bytes;
    const size_t flag_bytes = (size_t) slots * G * sizeof(uint32_t);

    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) {
        err = "ar6: cudaGetDevice";
        (void) cudaGetLastError();
        return nullptr;
    }
    // every pair must reach every other (a kernel's load and store through the link, not the copy engines' alone)
    for (int a = 0; a < G; ++a) {
        if (cudaSetDevice(ids[a]) != cudaSuccess) {
            err = "ar6: cudaSetDevice " + std::to_string(ids[a]);
            (void) cudaGetLastError();
            cudaSetDevice(cur);
            return nullptr;
        }
        for (int b = 0; b < G; ++b) {
            if (a == b) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, ids[a], ids[b]) != cudaSuccess || !can) {
                err = "ar6: no peer access CUDA" + std::to_string(ids[a]) + " -> CUDA" + std::to_string(ids[b]);
                (void) cudaGetLastError();
                cudaSetDevice(cur);
                return nullptr;
            }
            const cudaError_t pe = cudaDeviceEnablePeerAccess(ids[b], 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                err = std::string("ar6: EnablePeerAccess ") + std::to_string(ids[a]) + " -> " +
                      std::to_string(ids[b]) + ": " + cudaGetErrorString(pe);
                (void) cudaGetLastError();
                cudaSetDevice(cur);
                return nullptr;
            }
        }
    }
    Ar6Group* g = new Ar6Group();
    g->gpus = G;
    g->max_elems = max_elems;
    g->slots = slots;
    g->slice = slice;
    for (int a = 0; a < G; ++a) g->ids[a] = ids[a];
    // the diagnostics: host-mapped, one entry a rank, so a wait that gives up leaves its record where the host can
    // read it without a copy or a sync (the device writes only this rank's entry, with plain stores)
    void* diag = nullptr;
    if (cudaHostAlloc(&diag, sizeof(Ar6Diag), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        err = "ar6: cudaHostAlloc for the diagnostics";
        (void) cudaGetLastError();
        cudaSetDevice(cur);
        delete g;
        return nullptr;
    }
    std::memset(diag, 0, sizeof(Ar6Diag));
    g->diag = (Ar6Diag*) diag;
    const unsigned long long tmo = ar6_timeout_ns();
    size_t made = 0;
    bool ok = true;
    for (int a = 0; a < G && ok; ++a) {
        if (cudaSetDevice(ids[a]) != cudaSuccess) { ok = false; break; }
        void* inbox = nullptr;
        void* mid = nullptr;
        void* dst = nullptr;
        void* flags = nullptr;
        ok = cudaMalloc(&inbox, inbox_bytes) == cudaSuccess && cudaMalloc(&mid, mid_bytes) == cudaSuccess &&
             cudaMalloc(&dst, mid_bytes) == cudaSuccess && cudaMalloc(&flags, 3 * flag_bytes) == cudaSuccess &&
             cudaMemset(inbox, 0, inbox_bytes) == cudaSuccess && cudaMemset(mid, 0, mid_bytes) == cudaSuccess &&
             cudaMemset(dst, 0, mid_bytes) == cudaSuccess && cudaMemset(flags, 0, 3 * flag_bytes) == cudaSuccess;
        if (ok) {
            g->owned[a][0] = inbox;
            g->owned[a][1] = mid;
            g->owned[a][2] = dst;
            g->owned_flags[a] = (uint32_t*) flags;
            made += inbox_bytes + 2 * mid_bytes;
        } else {
            (void) cudaGetLastError();
            if (inbox != nullptr) cudaFree(inbox);
            if (mid != nullptr) cudaFree(mid);
            if (dst != nullptr) cudaFree(dst);
            if (flags != nullptr) cudaFree(flags);
            err = "ar6: cudaMalloc/memset on CUDA" + std::to_string(ids[a]);
        }
    }
    if (!ok) {
        cudaSetDevice(cur);
        ar6_destroy(g);
        return nullptr;
    }
    // the members' views (a peer's pointers are usable from any member: every pair enabled above)
    for (int a = 0; a < G; ++a) {
        Ar6Table& t = g->table[a];
        t.gpus = G;
        t.rank = a;
        t.slice = (int) slice;
        t.slot_mask = slots - 1;
        t.diag = g->diag;
        t.timeout_ns = tmo;
        for (int b = 0; b < G; ++b) {
            t.inbox[b] = (uint4*) g->owned[b][0];
            t.mid[b] = (uint4*) g->owned[b][1];
            t.dst[b] = (uint4*) g->owned[b][2];
            uint32_t* f = g->owned_flags[b];
            t.f1[b] = f;
            t.f2[b] = f + flag_bytes / sizeof(uint32_t);
            t.f3[b] = f + 2 * (flag_bytes / sizeof(uint32_t));
        }
    }
    // CUDA loads a kernel at its first launch on a device (lazy loading), and beside a spinning peer that load can
    // wait for the peer's work for good: load both here, on every member (peer_ar_preload's lesson)
#if !defined(MAYA_USE_HIP)
    for (int a = 0; a < G; ++a) {
        cudaSetDevice(ids[a]);
        cudaFuncAttributes fa{};
        (void) cudaFuncGetAttributes(&fa, ar6_two_shot_kernel);
        (void) cudaFuncGetAttributes(&fa, ar6_hier_kernel);
        (void) cudaGetLastError();
    }
#endif
    cudaSetDevice(cur);
    g->mb = (double) made / G / 1e6;
    g->ready = true;
    return g;
}

void ar6_destroy(Ar6Group* g) {
    if (g == nullptr) return;
    int cur = 0;
    cudaGetDevice(&cur);
    for (int a = 0; a < g->gpus; ++a) {
        if (cudaSetDevice(g->ids[a]) != cudaSuccess) continue;
        for (int k = 0; k < 3; ++k)
            if (g->owned[a][k] != nullptr) cudaFree(g->owned[a][k]);
        if (g->owned_flags[a] != nullptr) cudaFree(g->owned_flags[a]);
        (void) cudaGetLastError();
    }
    cudaSetDevice(cur);
    if (g->diag != nullptr) {
        (void) cudaFreeHost(g->diag);
        g->diag = nullptr;
    }
    delete g;
}

namespace {
// A rank's call failed: sticky, and loud once.  Switching that rank to another transport is what would hang the
// other five (they would wait for a flag it never writes), so nothing is launched here any more.
void ar6_mark_dead(Ar6Group& g, int mi, int n, unsigned seq, const char* why) {
    g.dead.store(true, std::memory_order_relaxed);
    if (!g.reported.exchange(true, std::memory_order_relaxed))
        std::fprintf(stderr,
                     "ds4: AR6_FATAL rank=%d n=%d seq=%u: %s (no fallback to another transport: the model state is "
                     "invalid, reload required)\n",
                     mi, n, seq, why);
}
}  // namespace

Ar6Call allreduce_ar6(float* x, int n, Ar6Group& g, int mi, cudaStream_t s) {
    // (a) a shape this transport does not take: one answer for all six members, and the counter is not spent
    if (!g.ready || x == nullptr || mi < 0 || mi >= g.gpus || n <= 0 || (n & 7) || n > g.max_elems)
        return Ar6Call::kNotAr6;
    // (b) a failure already on record on any rank: no launch, and no fallback (see ar6_mark_dead)
    if (ar6_failed(g))
        return Ar6Call::kFailed;
    // (c) this rank's own defect (8 floats a lane): fatal - the other five would spin on its flag for good
    if (((uintptr_t) x & 31u) != 0) {
        ar6_mark_dead(g, mi, n, 0, "x is not 32-byte aligned");
        return Ar6Call::kFailed;
    }
    const unsigned seq = g.rank_seq[mi].fetch_add(1, std::memory_order_relaxed) + 1;   // (this rank's own, spent now)
    const int n_vec4 = n / 8;
    const int algo = ar6_algo();
    const bool two = algo == 1 || (algo != 2 && n * 2 <= kAr6TwoShotWire);
    if (two) ar6_two_shot_kernel<<<1, kAr6Threads, 0, s>>>(g.table[mi], x, n_vec4, seq);
    else ar6_hier_kernel<<<1, kAr6Threads, 0, s>>>(g.table[mi], x, n_vec4, seq);
    const cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess) {
        ar6_mark_dead(g, mi, n, seq, cudaGetErrorString(le));
        return Ar6Call::kFailed;
    }
    return Ar6Call::kLaunched;
}

bool ar6_failed(const Ar6Group& g) {
    if (g.diag == nullptr) return g.dead.load(std::memory_order_relaxed);
    for (int r = 0; r < g.gpus; ++r)
        if (*(const volatile uint32_t*) &g.diag->rank[r].error != 0) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        }
    return g.dead.load(std::memory_order_relaxed);
}

std::string ar6_failure_text(const Ar6Group& g) {
    if (g.diag == nullptr) return std::string();
    std::string out;
    for (int r = 0; r < g.gpus; ++r) {
        const Ar6DiagEntry& e = g.diag->rank[r];
        if (e.error == 0) continue;
        out += "AR6_TIMEOUT rank=" + std::to_string(r) + " seq=" + std::to_string(e.seq) + " stage=" +
               std::to_string(e.stage) + " algo=" + std::string(e.algo == 1 ? "two_shot" : "hier") + " observed=[";
        for (int j = 0; j < g.gpus; ++j) out += (j == 0 ? "" : ",") + std::to_string(e.observed[j]);
        out += "] elapsed_ms=" + std::to_string(e.elapsed_ns / 1000000ull) + " timeout_ms=" +
               std::to_string(e.timeout_ns / 1000000ull) + "\n";
    }
    if (!out.empty() && !g.reported.exchange(true, std::memory_order_relaxed))
        std::fputs(out.c_str(), stderr);   // (the one line the log keeps: which rank, which stage, which flags)
    return out;
}

}  // namespace maya::ds4
