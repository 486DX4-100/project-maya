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
    const int inter[2] = {((pair + 1) % 3) * 2 + lane, ((pair + 2) % 3) * 2 + lane};
    {
        const uint4* __restrict__ pair_in = t.inbox[r] + (size_t) (slot * G + pair_peer) * slice;
        for (int i = tid; i < my_len; i += blockDim.x) {
            float acc[8];
            const uint4 u = ld_cg_u4(pair_in + i);
            set8(pack8(x + (size_t) (my_beg + i) * 8), acc);
            add8(u, acc);
            my_mid[i] = pack_acc(acc);
        }
    }
    __syncthreads();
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
    {
        // Fused Stage 2b + Stage 3a: sum three pairs in canonical order 0,1,2 -> unpack to own x AND write to peer_dst
        const uint4* mid_of[3];
        for (int j = 0; j < 3; ++j)
            mid_of[j] = j == pair ? my_mid : t.inbox[r] + (size_t) (slot * G + j * 2 + lane) * slice;
        uint4* __restrict__ peer_dst = t.dst[pair_peer] + (size_t) slot * slice + my_beg;
        for (int i = tid; i < my_len; i += blockDim.x) {
            float acc[8];
            set8(pair == 0 ? mid_of[0][i] : ld_cg_u4(mid_of[0] + i), acc);
            add8(pair == 1 ? mid_of[1][i] : ld_cg_u4(mid_of[1] + i), acc);
            add8(pair == 2 ? mid_of[2][i] : ld_cg_u4(mid_of[2] + i), acc);
            const uint4 o = pack_acc(acc);
            peer_dst[i] = o;
            unpack8(o, x + (size_t) (my_beg + i) * 8);
        }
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

// 4->6 Two-Shot WC: ranks 0 and 1 have zero input (skip Stage 1 TX completely); all 6 ranks own 1/6 in Stage 2
// for balanced 5/6*B all-gather TX.  Exact same FP16 bits as summing active ranks 2,3,4,5 in member order.
__global__ void __launch_bounds__(kAr6Threads) ar6_4to6_two_shot_kernel(Ar6Table t, float* __restrict__ x, int n_vec4,
                                                                        uint32_t seq) {
    __shared__ int aborted;
    if (threadIdx.x == 0) aborted = 0;
    __syncthreads();
    const unsigned long long start_ns = t.timeout_ns != 0 ? ar6_clock_ns() : 0;
    const int tid = threadIdx.x, G = t.gpus, r = t.rank;
    const int slot = (int) (seq & (uint32_t) t.slot_mask);
    const int slice = t.slice;

    // Stage 1: only ranks 2..5 scatter their 1/6 slices to all 5 peers
    if (r >= 2) {
        for (int k = 0; k < G - 1; ++k) {
            const int p = (r + 1 + k) % G;
            const int pbeg = (p * n_vec4) / G, pend = ((p + 1) * n_vec4) / G;
            uint4* __restrict__ peer_in = t.inbox[p] + (size_t) (slot * G + r) * slice;
            for (int i = tid; i < pend - pbeg; i += blockDim.x) peer_in[i] = pack8(x + (size_t) (pbeg + i) * 8);
        }
        __threadfence_system();
        __syncthreads();
        if (tid < G && tid != r) st_release_sys_u32(t.f1[tid] + slot * G + r, seq);
    }
    // Every rank waits only for active peers in {2,3,4,5} \ {r}
    if (tid >= 2 && tid < G && tid != r)
        (void) ar6_wait(t.f1[r] + slot * G + tid, seq, t, 1, 4, tid, start_ns, &aborted);
    __syncthreads();
    if (aborted) return;

    // Stage 2a: reduce own 1/6 slice across active ranks 2..5 -> unpack to x & scatter directly to peers' dst
    const int rbeg = (r * n_vec4) / G, rend = ((r + 1) * n_vec4) / G;
    const int rlen = rend - rbeg;
    uint4* __restrict__ my_dst = t.dst[r] + (size_t) slot * slice + rbeg;
    for (int i = tid; i < rlen; i += blockDim.x) {
        float acc[8];
        for (int m = 2; m < G; ++m) {
            const uint4 u = m == r ? pack8(x + (size_t) (rbeg + i) * 8)
                                   : ld_cg_u4(t.inbox[r] + (size_t) (slot * G + m) * slice + i);
            if (m == 2) set8(u, acc);
            else add8(u, acc);
        }
        const uint4 o = pack_acc(acc);
        my_dst[i] = o;
        unpack8(o, x + (size_t) (rbeg + i) * 8);
    }
    __syncthreads();
    for (int k = 0; k < G - 1; ++k) {
        const int p = (r + 1 + k) % G;
        uint4* __restrict__ peer_dst = t.dst[p] + (size_t) slot * slice + rbeg;
        for (int i = tid; i < rlen; i += blockDim.x) peer_dst[i] = my_dst[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid < G && tid != r) st_release_sys_u32(t.f2[tid] + slot * G + r, seq);
    if (tid < G && tid != r)
        (void) ar6_wait(t.f2[r] + slot * G + tid, seq, t, 2, 4, tid, start_ns, &aborted);
    __syncthreads();
    if (aborted) return;

    const uint4* __restrict__ dst = t.dst[r] + (size_t) slot * slice;
    for (int i = tid; i < n_vec4; i += blockDim.x)
        if (i < rbeg || i >= rend) unpack8(ld_cg_u4(dst + i), x + (size_t) i * 8);
}

// 4->6 Hier 2x2 (exploits PHB pairs (2,3) and (4,5)):
// Stage 1: PHB pair RS (2<->3, 4<->5), 0 cross-root; ranks 0,1 wait for Stage 3 multicast.
// Stage 2: 1-to-1 inter exchange (2<->4, 3<->5), 0 fan-in.
// Stage 3: fused reduce + unpack + write to PHB partner AND multicast to rank 0 (from 2,3) / rank 1 (from 4,5).
__global__ void __launch_bounds__(kAr6Threads) ar6_4to6_hier_kernel(Ar6Table t, float* __restrict__ x, int n_vec4,
                                                                    uint32_t seq) {
    __shared__ int aborted;
    if (threadIdx.x == 0) aborted = 0;
    __syncthreads();
    const unsigned long long start_ns = t.timeout_ns != 0 ? ar6_clock_ns() : 0;
    const int tid = threadIdx.x, G = t.gpus, r = t.rank;
    const int slot = (int) (seq & (uint32_t) t.slot_mask);
    const int slice = t.slice;
    const int mid = n_vec4 >> 1;

    if (r < 2) {
        const int src0 = r == 0 ? 2 : 4;
        const int src1 = r == 0 ? 3 : 5;
        if (tid == 0) (void) ar6_wait(t.f3[r] + slot * G + src0, seq, t, 3, 5, src0, start_ns, &aborted);
        if (tid == 1) (void) ar6_wait(t.f3[r] + slot * G + src1, seq, t, 3, 5, src1, start_ns, &aborted);
        __syncthreads();
        if (aborted) return;
        const uint4* __restrict__ my_dst = t.dst[r] + (size_t) slot * slice;
        for (int i = tid; i < n_vec4; i += blockDim.x) unpack8(ld_cg_u4(my_dst + i), x + (size_t) i * 8);
        return;
    }

    const int lane = r & 1, pair_peer = r ^ 1;
    const int inter = r < 4 ? r + 2 : r - 2;
    const int zero_peer = r < 4 ? 0 : 1;
    const int my_beg = lane == 0 ? 0 : mid, peer_beg = lane == 0 ? mid : 0;

    // Stage 1: PHB pair RS
    {
        uint4* __restrict__ peer_in = t.inbox[pair_peer] + (size_t) (slot * G + r) * slice;
        for (int i = tid; i < mid; i += blockDim.x) peer_in[i] = pack8(x + (size_t) (peer_beg + i) * 8);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(t.f1[pair_peer] + slot * G + r, seq);
        (void) ar6_wait(t.f1[r] + slot * G + pair_peer, seq, t, 1, 5, pair_peer, start_ns, &aborted);
    }
    __syncthreads();
    if (aborted) return;

    // Fused Stage 1b + Stage 2a: sum pair -> store my_mid AND stream to 1-to-1 inter peer
    uint4* __restrict__ my_mid = t.mid[r] + (size_t) slot * slice;
    {
        const uint4* __restrict__ pair_in = t.inbox[r] + (size_t) (slot * G + pair_peer) * slice;
        uint4* __restrict__ inter_in = t.inbox[inter] + (size_t) (slot * G + r) * slice;
        for (int i = tid; i < mid; i += blockDim.x) {
            float acc[8];
            const uint4 u = ld_cg_u4(pair_in + i);
            set8(pack8(x + (size_t) (my_beg + i) * 8), acc);
            add8(u, acc);
            const uint4 m = pack_acc(acc);
            my_mid[i] = m;
            inter_in[i] = m;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(t.f2[inter] + slot * G + r, seq);
        (void) ar6_wait(t.f2[r] + slot * G + inter, seq, t, 2, 5, inter, start_ns, &aborted);
    }
    __syncthreads();
    if (aborted) return;

    // Stage 2b + Stage 3a: canonical pair order (pair1=2/3, pair2=4/5) -> unpack x + two separate contiguous WC bursts
    // (one to PHB pair_peer, then one to zero_peer 0/1; never interleave two remote BAR1 targets in one loop!)
    {
        const uint4* __restrict__ inter_in = t.inbox[r] + (size_t) (slot * G + inter) * slice;
        uint4* __restrict__ my_dst_half = t.dst[r] + (size_t) slot * slice + my_beg;
        uint4* __restrict__ peer_dst = t.dst[pair_peer] + (size_t) slot * slice + my_beg;
        for (int i = tid; i < mid; i += blockDim.x) {
            float acc[8];
            if (r < 4) {
                set8(my_mid[i], acc);
                add8(ld_cg_u4(inter_in + i), acc);
            } else {
                set8(ld_cg_u4(inter_in + i), acc);
                add8(my_mid[i], acc);
            }
            const uint4 o = pack_acc(acc);
            my_dst_half[i] = o;
            peer_dst[i] = o;
            unpack8(o, x + (size_t) (my_beg + i) * 8);
        }
        uint4* __restrict__ zero_dst = t.dst[zero_peer] + (size_t) slot * slice + my_beg;
        for (int i = tid; i < mid; i += blockDim.x) zero_dst[i] = my_dst_half[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) st_release_sys_u32(t.f3[pair_peer] + slot * G + r, seq);
    if (tid == 1) st_release_sys_u32(t.f3[zero_peer] + slot * G + r, seq);
    if (tid == 0) (void) ar6_wait(t.f3[r] + slot * G + pair_peer, seq, t, 3, 5, pair_peer, start_ns, &aborted);
    __syncthreads();
    if (aborted) return;
    {
        const uint4* __restrict__ peer = t.dst[r] + (size_t) slot * slice + peer_beg;
        for (int i = tid; i < mid; i += blockDim.x) unpack8(ld_cg_u4(peer + i), x + (size_t) (peer_beg + i) * 8);
    }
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

__device__ __forceinline__ bool ar6_wait_one(const uint32_t* my, uint32_t seq, const Ar6Table& t, unsigned stage,
                                             unsigned algo, int peer, unsigned long long start_ns, int* aborted) {
    unsigned i = 0;
    while ((int32_t) (ld_acquire_sys_u32(my) - seq) < 0) {
        if (t.timeout_ns == 0 || (++i & 1023u) != 0u) continue;
        if (*(const volatile int*) aborted != 0) return false;
        const unsigned long long now = ar6_clock_ns();
        if (now - start_ns < t.timeout_ns) continue;
        if (atomicCAS(aborted, 0, 1) == 0 && t.diag != nullptr) {
            Ar6DiagEntry& e = t.diag->rank[t.rank];
            e.stage = stage;
            e.algo = algo;
            e.seq = seq;
            e.expected = seq;
            e.elapsed_ns = now - start_ns;
            e.timeout_ns = t.timeout_ns;
            for (int j = 0; j < t.gpus; ++j) e.observed[j] = 0;
            if (peer >= 0 && peer < t.gpus) e.observed[peer] = ld_acquire_sys_u32(my);
            __threadfence_system();
            st_release_sys_u32((uint32_t*) &e.error, 1u);
        }
        return false;
    }
    return true;
}

__device__ __forceinline__ uint4 add_pack8(const uint4 u, const float* p) {
    const float4 a = sat4(*(const float4*) p), b = sat4(*(const float4*) (p + 4));
    Vec8Half v;
    v.u4 = u;
    const float2 f0 = __half22float2(v.h2[0]), f1 = __half22float2(v.h2[1]);
    const float2 f2 = __half22float2(v.h2[2]), f3 = __half22float2(v.h2[3]);
    Vec8Half o;
    o.h2[0] = __floats2half2_rn(sat1(__fadd_rn(f0.x, a.x)), sat1(__fadd_rn(f0.y, a.y)));
    o.h2[1] = __floats2half2_rn(sat1(__fadd_rn(f1.x, a.z)), sat1(__fadd_rn(f1.y, a.w)));
    o.h2[2] = __floats2half2_rn(sat1(__fadd_rn(f2.x, b.x)), sat1(__fadd_rn(f2.y, b.y)));
    o.h2[3] = __floats2half2_rn(sat1(__fadd_rn(f3.x, b.z)), sat1(__fadd_rn(f3.y, b.w)));
    return o.u4;
}

// Multi-block 6-GPU Ring P2P chunk all-reduce (prefill, DS4_AR6_CHUNK_P2P=1):
// 5 steps Reduce-Scatter + 5 steps All-Gather over 1-to-1 P2P links (~24 GB/s per GPU, 0 DDR4 RAM, 0 extra VRAM via
// attached Chunk::y scratch buffers). Entry ready-handshake guarantees next's Chunk::y is free before writing.
__global__ void __launch_bounds__(kAr6Threads) ar6_chunk_ring_kernel(Ar6Table t, float* __restrict__ x, int n_vec4,
                                                                     uint32_t call_seq, uint32_t base_step) {
    __shared__ int aborted;
    if (threadIdx.x == 0) aborted = 0;
    __syncthreads();
    const int tid = threadIdx.x, bid = blockIdx.x, NB = gridDim.x;
    const int G = t.gpus, r = t.rank;
    const int next = (r + 1) % G;
    const int prev = (r + G - 1) % G;
    const unsigned long long start_ns = t.timeout_ns != 0 ? ar6_clock_ns() : 0;

    // Entry handshake: tell prev our Chunk::y is free; wait for next's Chunk::y to be free before any P2P write.
    if (tid == 0) {
        st_release_sys_u32(t.crdy[prev] + bid, call_seq);
        (void) ar6_wait_one(t.crdy[r] + bid, call_seq, t, 0, 3, next, start_ns, &aborted);
    }
    __syncthreads();
    if (aborted) return;

    const size_t blk_beg = ((size_t) bid * (size_t) n_vec4) / (size_t) NB;
    const size_t blk_end = ((size_t) (bid + 1) * (size_t) n_vec4) / (size_t) NB;
    const size_t blk_len = blk_end - blk_beg;
    if (blk_len == 0) return;

    const size_t per_blk_slot = t.chunk_slot_u4 / (size_t) NB;
    const size_t max_chunk = per_blk_slot * (size_t) G;
    uint32_t step = base_step;

    for (size_t coff = 0; coff < blk_len; coff += max_chunk) {
        const size_t clen = min(max_chunk, blk_len - coff);
        const size_t cbase = blk_beg + coff;

        auto seg_range = [&](int s, size_t& sbeg, int& slen) {
            const size_t a = ((size_t) s * clen) / (size_t) G;
            const size_t b = ((size_t) (s + 1) * clen) / (size_t) G;
            sbeg = cbase + a;
            slen = (int) (b - a);
        };

        // Reduce-Scatter hop 0: send own segment s = r to next
        {
            const uint32_t cur = ++step;
            const int slot = (int) (cur & (uint32_t) (kAr6ChunkSlots - 1));
            size_t sbeg; int slen;
            seg_range(r, sbeg, slen);
            uint4* __restrict__ dst = t.chunk_recv[next] + (size_t) slot * t.chunk_slot_u4 + (size_t) bid * per_blk_slot;
            for (int i = tid; i < slen; i += blockDim.x) dst[i] = pack8(x + (sbeg + (size_t) i) * 8u);
            __threadfence_system();
            __syncthreads();
            if (tid == 0) st_release_sys_u32(t.cstep[next] + slot * kAr6ChunkBlocks + bid, cur);
        }

        // Reduce-Scatter hops 1..4: recv from prev, add own x[s], forward to next
        for (int k = 1; k < G - 1; ++k) {
            const uint32_t prev_step = step;
            const int prev_slot = (int) (prev_step & (uint32_t) (kAr6ChunkSlots - 1));
            if (tid == 0)
                (void) ar6_wait_one(t.cstep[r] + prev_slot * kAr6ChunkBlocks + bid, prev_step, t, 1, 3, prev, start_ns,
                                    &aborted);
            __syncthreads();
            if (aborted) return;

            const int s = (r - k + G) % G;
            size_t sbeg; int slen;
            seg_range(s, sbeg, slen);
            const uint32_t cur = ++step;
            const int cur_slot = (int) (cur & (uint32_t) (kAr6ChunkSlots - 1));
            const uint4* __restrict__ src =
                t.chunk_recv[r] + (size_t) prev_slot * t.chunk_slot_u4 + (size_t) bid * per_blk_slot;
            uint4* __restrict__ dst =
                t.chunk_recv[next] + (size_t) cur_slot * t.chunk_slot_u4 + (size_t) bid * per_blk_slot;
            for (int i = tid; i < slen; i += blockDim.x) {
                const uint4 u = ld_cg_u4(src + i);
                dst[i] = add_pack8(u, x + (sbeg + (size_t) i) * 8u);
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0) st_release_sys_u32(t.cstep[next] + cur_slot * kAr6ChunkBlocks + bid, cur);
        }

        // Final RS + First AG hop: recv from prev, add own x[s_own], unpack to x AND forward to next
        {
            const uint32_t prev_step = step;
            const int prev_slot = (int) (prev_step & (uint32_t) (kAr6ChunkSlots - 1));
            if (tid == 0)
                (void) ar6_wait_one(t.cstep[r] + prev_slot * kAr6ChunkBlocks + bid, prev_step, t, 2, 3, prev, start_ns,
                                    &aborted);
            __syncthreads();
            if (aborted) return;

            const int s = (r + 1) % G;
            size_t sbeg; int slen;
            seg_range(s, sbeg, slen);
            const uint32_t cur = ++step;
            const int cur_slot = (int) (cur & (uint32_t) (kAr6ChunkSlots - 1));
            const uint4* __restrict__ src =
                t.chunk_recv[r] + (size_t) prev_slot * t.chunk_slot_u4 + (size_t) bid * per_blk_slot;
            uint4* __restrict__ dst =
                t.chunk_recv[next] + (size_t) cur_slot * t.chunk_slot_u4 + (size_t) bid * per_blk_slot;
            for (int i = tid; i < slen; i += blockDim.x) {
                const uint4 u = ld_cg_u4(src + i);
                const uint4 o = add_pack8(u, x + (sbeg + (size_t) i) * 8u);
                dst[i] = o;
                unpack8(o, x + (sbeg + (size_t) i) * 8u);
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0) st_release_sys_u32(t.cstep[next] + cur_slot * kAr6ChunkBlocks + bid, cur);
        }

        // All-Gather forward hops 1..4: recv from prev, unpack to x AND forward to next
        for (int k = 1; k < G - 1; ++k) {
            const uint32_t prev_step = step;
            const int prev_slot = (int) (prev_step & (uint32_t) (kAr6ChunkSlots - 1));
            if (tid == 0)
                (void) ar6_wait_one(t.cstep[r] + prev_slot * kAr6ChunkBlocks + bid, prev_step, t, 3, 3, prev, start_ns,
                                    &aborted);
            __syncthreads();
            if (aborted) return;

            const int s = (r + 1 - k + G) % G;
            size_t sbeg; int slen;
            seg_range(s, sbeg, slen);
            const uint32_t cur = ++step;
            const int cur_slot = (int) (cur & (uint32_t) (kAr6ChunkSlots - 1));
            const uint4* __restrict__ src =
                t.chunk_recv[r] + (size_t) prev_slot * t.chunk_slot_u4 + (size_t) bid * per_blk_slot;
            uint4* __restrict__ dst =
                t.chunk_recv[next] + (size_t) cur_slot * t.chunk_slot_u4 + (size_t) bid * per_blk_slot;
            for (int i = tid; i < slen; i += blockDim.x) {
                const uint4 o = ld_cg_u4(src + i);
                dst[i] = o;
                unpack8(o, x + (sbeg + (size_t) i) * 8u);
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0) st_release_sys_u32(t.cstep[next] + cur_slot * kAr6ChunkBlocks + bid, cur);
        }

        // Final AG receive (no forward): recv last segment from prev and unpack to x
        {
            const uint32_t prev_step = step;
            const int prev_slot = (int) (prev_step & (uint32_t) (kAr6ChunkSlots - 1));
            if (tid == 0)
                (void) ar6_wait_one(t.cstep[r] + prev_slot * kAr6ChunkBlocks + bid, prev_step, t, 4, 3, prev, start_ns,
                                    &aborted);
            __syncthreads();
            if (aborted) return;

            const int s = (r + 2) % G;
            size_t sbeg; int slen;
            seg_range(s, sbeg, slen);
            const uint4* __restrict__ src =
                t.chunk_recv[r] + (size_t) prev_slot * t.chunk_slot_u4 + (size_t) bid * per_blk_slot;
            for (int i = tid; i < slen; i += blockDim.x) {
                const uint4 o = ld_cg_u4(src + i);
                unpack8(o, x + (sbeg + (size_t) i) * 8u);
            }
            __syncthreads();
        }
    }
}

bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && std::atoi(e) != 0;
}

}  // namespace

bool ar6_enabled() { return env_on("DS4_AR6_P2P"); }
bool ar6_chunk_enabled() { return env_on("DS4_AR6_CHUNK_P2P"); }
bool ar6_4to6_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_AR6_4TO6");
        return e == nullptr || std::atoi(e) != 0;   // on by default when DS4_AR6_P2P=1 (DS4_AR6_4TO6=0 disables)
    }();
    return on;
}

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
    const size_t cflag_u32 = (size_t) kAr6ChunkBlocks + (size_t) kAr6ChunkSlots * kAr6ChunkBlocks;
    const size_t cflag_bytes = cflag_u32 * sizeof(uint32_t);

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
        void* cflags = nullptr;
        ok = cudaMalloc(&inbox, inbox_bytes) == cudaSuccess && cudaMalloc(&mid, mid_bytes) == cudaSuccess &&
             cudaMalloc(&dst, mid_bytes) == cudaSuccess && cudaMalloc(&flags, 3 * flag_bytes) == cudaSuccess &&
             cudaMalloc(&cflags, cflag_bytes) == cudaSuccess &&
             cudaMemset(inbox, 0, inbox_bytes) == cudaSuccess && cudaMemset(mid, 0, mid_bytes) == cudaSuccess &&
             cudaMemset(dst, 0, mid_bytes) == cudaSuccess && cudaMemset(flags, 0, 3 * flag_bytes) == cudaSuccess &&
             cudaMemset(cflags, 0, cflag_bytes) == cudaSuccess;
        if (ok) {
            g->owned[a][0] = inbox;
            g->owned[a][1] = mid;
            g->owned[a][2] = dst;
            g->owned_flags[a] = (uint32_t*) flags;
            g->owned_cflags[a] = (uint32_t*) cflags;
            made += inbox_bytes + 2 * mid_bytes + cflag_bytes;
        } else {
            (void) cudaGetLastError();
            if (inbox != nullptr) cudaFree(inbox);
            if (mid != nullptr) cudaFree(mid);
            if (dst != nullptr) cudaFree(dst);
            if (flags != nullptr) cudaFree(flags);
            if (cflags != nullptr) cudaFree(cflags);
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
        t.chunk_slot_u4 = 0;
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
            uint32_t* cf = g->owned_cflags[b];
            t.crdy[b] = cf;
            t.cstep[b] = cf + kAr6ChunkBlocks;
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
        (void) cudaFuncGetAttributes(&fa, ar6_4to6_two_shot_kernel);
        (void) cudaFuncGetAttributes(&fa, ar6_4to6_hier_kernel);
        (void) cudaFuncGetAttributes(&fa, ar6_chunk_ring_kernel);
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
        if (g->owned_cflags[a] != nullptr) cudaFree(g->owned_cflags[a]);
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

Ar6Call allreduce_ar6_4to6(float* x, int n, Ar6Group& g, int mi, cudaStream_t s) {
    if (!g.ready || x == nullptr || mi < 0 || mi >= g.gpus || n <= 0 || (n & 7) || n > g.max_elems)
        return Ar6Call::kNotAr6;
    if (ar6_failed(g))
        return Ar6Call::kFailed;
    if (((uintptr_t) x & 31u) != 0) {
        ar6_mark_dead(g, mi, n, 0, "4to6 x is not 32-byte aligned");
        return Ar6Call::kFailed;
    }
    const unsigned seq = g.rank_seq[mi].fetch_add(1, std::memory_order_relaxed) + 1;
    const int n_vec4 = n / 8;
    const int algo = ar6_algo();
    const bool two = algo == 1 || (algo != 2 && (n * 2 <= kAr6TwoShotWire || (n & 15) != 0));
    if (two) ar6_4to6_two_shot_kernel<<<1, kAr6Threads, 0, s>>>(g.table[mi], x, n_vec4, seq);
    else ar6_4to6_hier_kernel<<<1, kAr6Threads, 0, s>>>(g.table[mi], x, n_vec4, seq);
    const cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess) {
        ar6_mark_dead(g, mi, n, seq, cudaGetErrorString(le));
        return Ar6Call::kFailed;
    }
    return Ar6Call::kLaunched;
}

void ar6_attach_chunk_bufs(Ar6Group& g, const std::vector<void*>& bufs, size_t bytes) {
    if (!g.ready || (int) bufs.size() != g.gpus) return;
    const size_t slot_u4 = (bytes / 16u) / (size_t) kAr6ChunkSlots;
    if (slot_u4 < (size_t) kAr6ChunkBlocks) return;
    for (int a = 0; a < g.gpus; ++a)
        if (bufs[(size_t) a] == nullptr || (((uintptr_t) bufs[(size_t) a] & 15u) != 0)) return;
    g.chunk_slot_u4 = slot_u4;
    for (int a = 0; a < g.gpus; ++a) {
        g.table[a].chunk_slot_u4 = slot_u4;
        for (int b = 0; b < g.gpus; ++b) g.table[a].chunk_recv[b] = (uint4*) bufs[(size_t) b];
    }
}

Ar6Call allreduce_ar6_chunk(float* x, int n, Ar6Group& g, int mi, cudaStream_t s) {
    if (!g.ready || g.chunk_slot_u4 < (size_t) kAr6ChunkBlocks || x == nullptr || mi < 0 || mi >= g.gpus || n < 64 ||
        (n & 7))
        return Ar6Call::kNotAr6;
    if (ar6_failed(g))
        return Ar6Call::kFailed;
    if (((uintptr_t) x & 31u) != 0) {
        ar6_mark_dead(g, mi, n, 0, "chunk x is not 32-byte aligned");
        return Ar6Call::kFailed;
    }
    const int n_vec4 = n / 8;
    const int nb = kAr6ChunkBlocks;
    const size_t max_blk_len = ((size_t) n_vec4 + (size_t) nb - 1u) / (size_t) nb;
    const size_t per_blk_slot = g.chunk_slot_u4 / (size_t) nb;
    const size_t max_chunk = per_blk_slot * (size_t) g.gpus;
    const unsigned n_chunks = (unsigned) ((max_blk_len + max_chunk - 1u) / max_chunk);
    const unsigned call_seq = g.chunk_call_seq[mi].fetch_add(1u, std::memory_order_relaxed) + 1u;
    const unsigned base_step = g.chunk_step_seq[mi].fetch_add(n_chunks * (unsigned) (2 * (g.gpus - 1)),
                                                             std::memory_order_relaxed);
    ar6_chunk_ring_kernel<<<nb, kAr6Threads, 0, s>>>(g.table[mi], x, n_vec4, call_seq, base_step);
    const cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess) {
        ar6_mark_dead(g, mi, n, call_seq, cudaGetErrorString(le));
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
        const char* aname = e.algo == 1 ? "two_shot"
                            : e.algo == 3 ? "chunk_ring"
                            : e.algo == 4 ? "4to6_2shot"
                            : e.algo == 5 ? "4to6_hier"
                                          : "hier";
        out += "AR6_TIMEOUT rank=" + std::to_string(r) + " seq=" + std::to_string(e.seq) + " stage=" +
               std::to_string(e.stage) + " algo=" + std::string(aname) + " observed=[";
        for (int j = 0; j < g.gpus; ++j) out += (j == 0 ? "" : ",") + std::to_string(e.observed[j]);
        out += "] elapsed_ms=" + std::to_string(e.elapsed_ns / 1000000ull) + " timeout_ms=" +
               std::to_string(e.timeout_ns / 1000000ull) + "\n";
    }
    if (!out.empty() && !g.reported.exchange(true, std::memory_order_relaxed))
        std::fputs(out.c_str(), stderr);   // (the one line the log keeps: which rank, which stage, which flags)
    return out;
}

}  // namespace maya::ds4
