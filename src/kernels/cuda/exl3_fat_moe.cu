// exl3_fat_moe.cu - the "fat MoE" prefill kernels for EXL3 (trellis) routed experts: opt-in, MAYA_DS4_FAT_MOE=1.
//
// Derived from MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks (overlay/e3v2) - AGPL-3.0 - and exllamav3 (MIT); the
// float4 atomicAdd of the original is gone (the down kernel stores each sorted row, the engine's moe_combine sums them
// in pick order as for the other kernels).  LOCAL USE ONLY: this file is AGPL-licensed work, do not redistribute a
// binary built with it without complying with the AGPL.
//
// The tiles of exl3.cu (tc::, 32 rows a block, synchronous staging) decode an expert's weights again for every 32 of
// its rows.  These take 64-row tiles, stage A and the trellis through a 4-stage cp.async pipeline and decode each B tile
// once per 16 K for all 4 m-blocks.  gate/up + SwiGLU + the down input's suh/Hadamard fuse into one kernel (its output
// h2 is the down kernel's input as it is - NOT the FP16 SwiGLU rows the tc:: down takes), then the down kernel.
//
//   fat_gather   : h13g/h13u[row] = H(x[idx[row]] * suh_gate/up)  (FP16, in the caller's scratch)
//   fat_gate_up  : h2 = H(swiglu(H(h13g W_g) svh_g, H(h13u W_u) svh_u) * down.suh)
//   fat_down     : y[row] = H(h2 W_d) svh_d                         (F32 rows; the route weight stays the combine's)
//
// Only the experts of at least `fat_ge` rows run here (the rest: the tc:: kernels with SetArgs-style skip).
#include "strata/kernels/exl3.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#if !defined(MAYA_USE_HIP)
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace strata::kernels::exl3 {

#if defined(MAYA_USE_HIP) || !defined(__CUDACC__)

bool fat_moe_ok(const SetArgs&) { return false; }
bool fat_gather_gate_up(const SetArgs&, const float*, int, const int*, int, uint16_t*, int, uint16_t*, int, int,
                        cudaStream_t) {
    return false;
}
bool fat_down(const SetArgs&, const uint16_t*, int, float*, int, int, int, cudaStream_t) { return false; }

#else

namespace fatmoe {

#include "fatmoe/arch.cuh"
#include "fatmoe/ptx_portable.cuh"
#include "fatmoe/ptx.cuh"
#include "fatmoe/fm_common.cuh"
#include "fatmoe/codebook.cuh"
#include "fatmoe/exl3_dq.cuh"

namespace {


constexpr int FM_THREADS = 256;                 // 8 warps
constexpr int FM_WARPS = FM_THREADS / 32;
constexpr int FM_TILE_N = 128;                  // one 16-col block per warp
constexpr int FM_TILE_K = 32;                   // per pipeline stage
constexpr int FM_STAGES = 4;
constexpr float FM_HAD_SCALE = 0.088388347648f; // 1/sqrt(128)

constexpr int FM_MB_GATEUP = 4;                 // 64-row tiles, 2 B streams
constexpr int FM_MB_DOWN = 4;                   // 64-row tiles, 2 B streams (256 cols)

template <int BITS>
struct FmPack
{
    static constexpr int words = BITS * 16;                     // int16 words per 16x16 tile
    static constexpr int chunks = words / 8;                    // 16 B chunks per tile
    static constexpr int b_stage_words = 2 * FM_WARPS * words;  // 2 k16 sub-steps x 8 warps
};

template <int MB, int NS, int BITS, int NA>
constexpr int fm_smem_bytes()
{
    constexpr int a_stage = NA * MB * 16 * FM_TILE_K * 2;
    constexpr int b_stage = NS * FmPack<BITS>::b_stage_words * 2;
    constexpr int pipe = FM_STAGES * (a_stage + b_stage);
    constexpr int epi = 16 * NS * FM_TILE_N * 4;
    return pipe > epi ? pipe : epi;
}

// 128-element Hadamard over one row held as float4 per lane, then optional
// per-column scale. Same arithmetic as fat_had_ff_128 / had_ff_r_128_inner.
__device__ __forceinline__ void fm_had_row(float4& v, int lane)
{
    float s0 = v.x + v.y;
    float d0 = v.x - v.y;
    float s1 = v.z + v.w;
    float d1 = v.z - v.w;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;
    shuffle_had_f2x32(v.x, v.y, lane);
    shuffle_had_f2x32(v.z, v.w, lane);
    v.x *= FM_HAD_SCALE;
    v.y *= FM_HAD_SCALE;
    v.z *= FM_HAD_SCALE;
    v.w *= FM_HAD_SCALE;
}

__device__ __forceinline__ float4 fm_load_half4(const half* p)
{
    half4 h = *reinterpret_cast<const half4*>(p);
    return make_float4(__low2float(h.x), __high2float(h.x), __low2float(h.y), __high2float(h.y));
}

__device__ __forceinline__ void fm_mul_half4(float4& v, const half* p)
{
    float4 s = fm_load_half4(p);
    v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w;
}

__device__ __forceinline__ void fm_store_half4(half* p, const float4& v)
{
    half4 h(__floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w));
    *reinterpret_cast<half4*>(p) = h;
}

// XOR swizzle of the 16-byte chunk column inside a 32-wide (64 B) A row so
// ldmatrix phases (8 consecutive rows, one chunk) hit 8 distinct bank groups.
__device__ __forceinline__ int fm_swz(int row, int chunk)
{
    return chunk ^ ((row >> 1) & 3);
}

// ---------------------------------------------------------------------------
// Shared mainloop: acc[NS][MB][2] += A_(NA==2 ? s : 0)(tile rows, K) @ B_s(K, 128 cols)
// ---------------------------------------------------------------------------

// NB_STRIDE: 16-col block offset between streams (0 = different matrices
// over the same columns, 8 = adjacent 128-col halves of one matrix).
// NA: number of A (activation) buffers; 2 = one per B stream (gate/up with
// their own input sign vectors), 1 = shared.
template <int MB, int NS, int NB_STRIDE, int BITS, int CB, int NA>
__device__ __forceinline__ void fm_mainloop(
    const half* const (&a)[NA],          // fat-row buffers [rows_cap, size_k]
    int size_k,
    int row0,
    int rows,
    const uint16_t* const (&packed)[NS], // per-stream trellis, (K/16, tiles_n, bits*16)
    int tiles_n,
    int n_block0,                        // first 16-col block of this tile
    half* sh_a,                          // FM_STAGES * NA * MB*16*32 halves
    uint16_t* sh_b,                      // FM_STAGES * NS * b_stage_words
    FragC (&acc)[NS][MB][2])
{
    constexpr int TILE_M = MB * 16;
    constexpr int A_TILE = TILE_M * FM_TILE_K;           // halves, one A buffer
    constexpr int A_STAGE = NA * A_TILE;                 // halves per stage
    constexpr int A_CHUNKS = NA * TILE_M * 4;            // 16 B chunks per stage
    constexpr int A_ITERS = (A_CHUNKS + FM_THREADS - 1) / FM_THREADS;
    constexpr int PW = FmPack<BITS>::words;
    constexpr int CH = FmPack<BITS>::chunks;
    constexpr int B_STAGE = NS * FmPack<BITS>::b_stage_words;   // int16 words
    constexpr int B_CHUNKS = NS * 2 * FM_WARPS * CH;            // 16 B chunks per stage
    constexpr int B_ITERS = (B_CHUNKS + FM_THREADS - 1) / FM_THREADS;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int k_tiles = size_k / FM_TILE_K;

    #pragma unroll
    for (int s = 0; s < NS; ++s)
        #pragma unroll
        for (int mb = 0; mb < MB; ++mb)
        {
            acc[s][mb][0] = {};
            acc[s][mb][1] = {};
        }

    auto load_stage = [&](int stage, int kt)
    {
        half* sa = sh_a + stage * A_STAGE;
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i)
        {
            int c = i * FM_THREADS + t;
            if (c < A_CHUNKS)
            {
                int buf = c / (TILE_M * 4);
                int cc = c % (TILE_M * 4);
                int row = cc >> 2;
                int chunk = cc & 3;
                int src_row = row < rows ? row : rows - 1;
                const half* src = a[buf] + (int64_t) (row0 + src_row) * size_k + kt * FM_TILE_K + chunk * 8;
                half* dst = sa + buf * A_TILE + row * FM_TILE_K + fm_swz(row, chunk) * 8;
                cp_async(dst, src);
            }
        }
        uint16_t* sb = sh_b + stage * B_STAGE;
        #pragma unroll
        for (int i = 0; i < B_ITERS; ++i)
        {
            int c = i * FM_THREADS + t;
            if (c < B_CHUNKS)
            {
                int s = c / (2 * FM_WARPS * CH);
                int r = c % (2 * FM_WARPS * CH);
                int j = r / (FM_WARPS * CH);         // k16 sub-step
                int nb = (r / CH) % FM_WARPS;        // 16-col block (= warp)
                int q = r % CH;                      // 16 B chunk of the tile
                const uint16_t* src = packed[s]
                    + ((int64_t) (kt * 2 + j) * tiles_n + n_block0 + s * NB_STRIDE + nb) * PW + q * 8;
                uint16_t* dst = sb + (s * 2 + j) * (FM_WARPS * PW) + nb * PW + q * 8;
                cp_async(dst, src);
            }
        }
    };

    #pragma unroll
    for (int s = 0; s < FM_STAGES - 1; ++s)
    {
        if (s < k_tiles) load_stage(s, s);
        cp_async_fence();
    }

    const int a_row = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_chunk_hi = lane >> 4;

    for (int kt = 0; kt < k_tiles; ++kt)
    {
        cp_async_wait<FM_STAGES - 2>();
        __syncthreads();
        int nk = kt + FM_STAGES - 1;
        if (nk < k_tiles) load_stage(nk % FM_STAGES, nk);
        cp_async_fence();

        const int stage = kt % FM_STAGES;
        const half* sa = sh_a + stage * A_STAGE;
        const uint16_t* sb = sh_b + stage * B_STAGE;

        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            FragB fb[NS][2];
            #pragma unroll
            for (int s = 0; s < NS; ++s)
            {
                const uint32_t* wb = reinterpret_cast<const uint32_t*>(
                    sb + (s * 2 + j) * (FM_WARPS * PW) + warp * PW);
                dq_dispatch<BITS, CB>(wb, lane << 3, fb[s][0], fb[s][1]);
            }
            #pragma unroll
            for (int mb = 0; mb < MB; ++mb)
            {
                FragA fa[NA];
                int row = mb * 16 + a_row;
                int chunk = j * 2 + a_chunk_hi;
                #pragma unroll
                for (int i = 0; i < NA; ++i)
                    ldsm4(fa[i], sa + i * A_TILE + row * FM_TILE_K + fm_swz(row, chunk) * 8);
                #pragma unroll
                for (int s = 0; s < NS; ++s)
                {
                    constexpr int dummy = 0; (void) dummy;
                    const FragA& fas = fa[NA == 2 ? s : 0];
                    ptx_mma_m16n8k16(fas, fb[s][0], acc[s][mb][0]);
                    ptx_mma_m16n8k16(fas, fb[s][1], acc[s][mb][1]);
                }
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();
}

// Stage one 16-row block of accumulators into sh_c[16][NS * 128] (fp32).
template <int NS>
__device__ __forceinline__ void fm_stage_acc(
    float* sh_c, FragC (&acc0)[2], FragC (&acc1)[2], int warp, int lane)
{
    constexpr int W = NS * FM_TILE_N;
    int r0 = lane >> 2;
    int col = (lane & 3) * 2 + warp * 16;
    {
        float* d0 = sh_c + r0 * W + col;
        float* d1 = sh_c + (r0 + 8) * W + col;
        d0[0] = acc0[0][0]; d0[1] = acc0[0][1]; d0[8] = acc0[1][0]; d0[9] = acc0[1][1];
        d1[0] = acc0[0][2]; d1[1] = acc0[0][3]; d1[8] = acc0[1][2]; d1[9] = acc0[1][3];
    }
    if constexpr (NS == 2)
    {
        float* d0 = sh_c + r0 * W + FM_TILE_N + col;
        float* d1 = sh_c + (r0 + 8) * W + FM_TILE_N + col;
        d0[0] = acc1[0][0]; d0[1] = acc1[0][1]; d0[8] = acc1[1][0]; d0[9] = acc1[1][1];
        d1[0] = acc1[0][2]; d1[1] = acc1[0][3]; d1[8] = acc1[1][2]; d1[9] = acc1[1][3];
    }
}


// ---------------------------------------------------------------------------
// Gather + input Hadamard (F32 rows in, FP16 out) for gate and up (their own suh)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int fm_find_expert(const int* __restrict__ bounds, int n_exp, int row) {
    int lo = 0, hi = n_exp;   // bounds[lo] <= row < bounds[hi]
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

__global__ __launch_bounds__(FM_THREADS)
void fm_gather_kernel(const float* __restrict__ x, int ldx, const int* __restrict__ idx, const uint8_t* __restrict__ wbase,
                      size_t stride, size_t suh_g, size_t suh_u, const int* __restrict__ bounds, int n_exp, int row0,
                      int nrows, int fat_ge, half* __restrict__ h13g, half* __restrict__ h13u, int size_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.y;   // 128-wide K block
    for (int lr = blockIdx.x * FM_WARPS + warp; lr < nrows; lr += gridDim.x * FM_WARPS) {
        const int e = fm_find_expert(bounds, n_exp, row0 + lr);
        if (bounds[e + 1] - bounds[e] < fat_ge) continue;
        const uint8_t* blob = wbase + (size_t) e * stride;
        const float* src = x + (size_t) idx[lr] * ldx + blk * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4*>(src);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const half* suh = reinterpret_cast<const half*>(blob + (m == 0 ? suh_g : suh_u)) + blk * 128 + lane * 4;
            const half4 hs = *reinterpret_cast<const half4*>(suh);
            float4 v = make_float4(xv.x * __low2float(hs.x), xv.y * __high2float(hs.x), xv.z * __low2float(hs.y),
                                   xv.w * __high2float(hs.y));
            fm_had_row(v, lane);
            half* dst = (m == 0 ? h13g : h13u) + (size_t) lr * size_k + blk * 128 + lane * 4;
            fm_store_half4(dst, v);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// gate/up GEMM + SwiGLU + down-input Hadamard.  grid (n / 128, experts, row tiles of 64)
// ---------------------------------------------------------------------------

template <int BITS, int CB>
__global__ __launch_bounds__(FM_THREADS, 2)
void fm_gateup_kernel(const half* __restrict__ h13g, const half* __restrict__ h13u, const uint8_t* __restrict__ wbase,
                      size_t stride, size_t tr_g, size_t tr_u, size_t svh_g, size_t svh_u, size_t suh_d,
                      half* __restrict__ h2, const int* __restrict__ bounds, int row0, int fat_ge, int size_k,
                      int size_n, float act_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MB = FM_MB_GATEUP;
    constexpr int NS = 2;
    constexpr int NA = 2;
    const int e = blockIdx.y;
    const int lo = bounds[e], rows_e = bounds[e + 1] - lo;
    if (rows_e < fat_ge || (int) blockIdx.z * (MB * 16) >= rows_e) return;
    const int rows = min(MB * 16, rows_e - (int) blockIdx.z * (MB * 16));
    const int row_l = lo - row0 + (int) blockIdx.z * (MB * 16);   // local row of the tile's first row
    extern __shared__ __align__(16) unsigned char fm_smem[];
    half* sh_a = reinterpret_cast<half*>(fm_smem);
    uint16_t* sh_b = reinterpret_cast<uint16_t*>(sh_a + FM_STAGES * NA * MB * 16 * FM_TILE_K);
    float* sh_c = reinterpret_cast<float*>(fm_smem);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles_n = size_n / 16;
    const int n_base = blockIdx.x * FM_TILE_N;
    const half* const a[NA] = {h13g, h13u};
    const uint8_t* blob = wbase + (size_t) e * stride;
    const uint16_t* const packed[NS] = {reinterpret_cast<const uint16_t*>(blob + tr_g),
                                        reinterpret_cast<const uint16_t*>(blob + tr_u)};
    const half* svh_gp = reinterpret_cast<const half*>(blob + svh_g) + n_base;
    const half* svh_up = reinterpret_cast<const half*>(blob + svh_u) + n_base;
    const half* suh_dp = reinterpret_cast<const half*>(blob + suh_d) + n_base;

    FragC acc[NS][MB][2];
    fm_mainloop<MB, NS, 0, BITS, CB, NA>(a, size_k, row_l, rows, packed, tiles_n, n_base / 16, sh_a, sh_b, acc);

#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
        int rows_mb = rows - mb * 16;
        if (rows_mb <= 0) break;
        fm_stage_acc<NS>(sh_c, acc[0][mb], acc[1][mb], warp, lane);
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            int r = warp + rr * FM_WARPS;
            if (r < rows_mb) {
                const float* src = sh_c + r * (NS * FM_TILE_N) + lane * 4;
                float4 g = *reinterpret_cast<const float4*>(src);
                float4 u = *reinterpret_cast<const float4*>(src + FM_TILE_N);
                fm_had_row(g, lane);
                fm_mul_half4(g, svh_gp + lane * 4);
                fm_had_row(u, lane);
                fm_mul_half4(u, svh_up + lane * 4);
                // silu(min(g, limit)) * clamp(u, -limit, limit)
                g.x = fminf(g.x, act_limit); g.y = fminf(g.y, act_limit);
                g.z = fminf(g.z, act_limit); g.w = fminf(g.w, act_limit);
                u.x = fminf(fmaxf(u.x, -act_limit), act_limit);
                u.y = fminf(fmaxf(u.y, -act_limit), act_limit);
                u.z = fminf(fmaxf(u.z, -act_limit), act_limit);
                u.w = fminf(fmaxf(u.w, -act_limit), act_limit);
                float4 act;
                act.x = __fdiv_rn(1.0f, 1.0f + (float) exp(-(double) g.x)) * g.x * u.x;
                act.y = __fdiv_rn(1.0f, 1.0f + (float) exp(-(double) g.y)) * g.y * u.y;
                act.z = __fdiv_rn(1.0f, 1.0f + (float) exp(-(double) g.z)) * g.z * u.z;
                act.w = __fdiv_rn(1.0f, 1.0f + (float) exp(-(double) g.w)) * g.w * u.w;
                half4 ha(__floats2half2_rn(act.x, act.y), __floats2half2_rn(act.z, act.w));
                half4 hs = *reinterpret_cast<const half4*>(suh_dp + lane * 4);
                ha.x = __hmul2(ha.x, hs.x);
                ha.y = __hmul2(ha.y, hs.y);
                act = make_float4(__low2float(ha.x), __high2float(ha.x), __low2float(ha.y), __high2float(ha.y));
                fm_had_row(act, lane);
                half* dst = h2 + (int64_t) (row_l + mb * 16 + r) * size_n + n_base + lane * 4;
                fm_store_half4(dst, act);
            }
        }
        __syncthreads();
    }
#endif
}

// ---------------------------------------------------------------------------
// down GEMM + output Hadamard -> F32 rows.  grid (n / 256, experts, row tiles of 64)
// ---------------------------------------------------------------------------

template <int BITS, int CB>
__global__ __launch_bounds__(FM_THREADS, 2)
void fm_down_kernel(const half* __restrict__ h2, const uint8_t* __restrict__ wbase, size_t stride, size_t tr_d,
                    size_t svh_d, float* __restrict__ y, int ldy, const int* __restrict__ bounds, int row0, int fat_ge,
                    int size_k, int size_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MB = FM_MB_DOWN;
    constexpr int NS = 2;   // two adjacent 128-col halves
    constexpr int NA = 1;
    constexpr int TILE_N2 = NS * FM_TILE_N;
    const int e = blockIdx.y;
    const int lo = bounds[e], rows_e = bounds[e + 1] - lo;
    if (rows_e < fat_ge || (int) blockIdx.z * (MB * 16) >= rows_e) return;
    const int rows = min(MB * 16, rows_e - (int) blockIdx.z * (MB * 16));
    const int row_l = lo - row0 + (int) blockIdx.z * (MB * 16);
    extern __shared__ __align__(16) unsigned char fm_smem[];
    half* sh_a = reinterpret_cast<half*>(fm_smem);
    uint16_t* sh_b = reinterpret_cast<uint16_t*>(sh_a + FM_STAGES * NA * MB * 16 * FM_TILE_K);
    float* sh_c = reinterpret_cast<float*>(fm_smem);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles_n = size_n / 16;
    const int n_base = blockIdx.x * TILE_N2;
    const half* const a[NA] = {h2};
    const uint8_t* blob = wbase + (size_t) e * stride;
    const uint16_t* tr = reinterpret_cast<const uint16_t*>(blob + tr_d);
    const uint16_t* const packed[NS] = {tr, tr};
    const half* svh = reinterpret_cast<const half*>(blob + svh_d) + n_base;

    FragC acc[NS][MB][2];
    fm_mainloop<MB, NS, FM_TILE_N / 16, BITS, CB, NA>(a, size_k, row_l, rows, packed, tiles_n, n_base / 16, sh_a, sh_b,
                                                       acc);

#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
        int rows_mb = rows - mb * 16;
        if (rows_mb <= 0) break;
        fm_stage_acc<NS>(sh_c, acc[0][mb], acc[1][mb], warp, lane);
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            int r = warp + rr * FM_WARPS;
            if (r < rows_mb) {
                const float* srow = sh_c + r * TILE_N2;
                float* dst = y + (int64_t) (row_l + mb * 16 + r) * ldy + n_base + lane * 4;
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    float4 v = *reinterpret_cast<const float4*>(srow + s * FM_TILE_N + lane * 4);
                    fm_had_row(v, lane);
                    fm_mul_half4(v, svh + s * FM_TILE_N + lane * 4);
                    *reinterpret_cast<float4*>(dst + s * FM_TILE_N) = v;
                }
            }
        }
        __syncthreads();
    }
#endif
}

bool fm_supported(int bits, int cb) { return (bits == 4 && (cb == 1 || cb == 2)) || ((bits == 3 || bits == 2) && cb == 2); }

int fm_bits(int k2) { return (k2 & 1) == 0 ? k2 / 2 : 0; }   // half-integer K: not here

template <int BITS, int CB>
bool launch_gateup(const SetArgs& sa, const half* g, const half* u, half* h2, int fat_ge, int max_rows,
                   cudaStream_t s) {
    constexpr int smem = fm_smem_bytes<FM_MB_GATEUP, 2, BITS, 2>();
    static bool attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(fm_gateup_kernel<BITS, CB>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
            return false;
        attr[dev] = true;
    }
    const dim3 grid(sa.n_ff / FM_TILE_N, sa.n_exp, (max_rows + FM_MB_GATEUP * 16 - 1) / (FM_MB_GATEUP * 16));
    fm_gateup_kernel<BITS, CB><<<grid, FM_THREADS, smem, s>>>(
        g, u, sa.wbase, sa.stride, sa.lay.trellis[0], sa.lay.trellis[1], sa.lay.svh[0], sa.lay.svh[1], sa.lay.suh[2], h2,
        sa.bounds, sa.row0, fat_ge, sa.n_embd, sa.n_ff, sa.limit > 0.0f ? sa.limit : INFINITY);
    return cudaPeekAtLastError() == cudaSuccess;
}

template <int BITS, int CB>
bool launch_down(const SetArgs& sa, const half* h2, float* y, int ldy, int fat_ge, int max_rows, cudaStream_t s) {
    constexpr int smem = fm_smem_bytes<FM_MB_DOWN, 2, BITS, 1>();
    static bool attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(fm_down_kernel<BITS, CB>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
            return false;
        attr[dev] = true;
    }
    const dim3 grid(sa.n_embd / (2 * FM_TILE_N), sa.n_exp, (max_rows + FM_MB_DOWN * 16 - 1) / (FM_MB_DOWN * 16));
    fm_down_kernel<BITS, CB><<<grid, FM_THREADS, smem, s>>>(h2, sa.wbase, sa.stride, sa.lay.trellis[2], sa.lay.svh[2], y,
                                                             ldy, sa.bounds, sa.row0, fat_ge, sa.n_ff, sa.n_embd);
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace
}  // namespace fatmoe

bool fat_moe_ok(const SetArgs& sa) {
    static bool said = false;
    auto no = [&](const char* why) {
        if (!said) {
            said = true;
            std::fprintf(stderr, "exl3 fat MoE: not used (%s)\n", why);
        }
        return false;
    };
    if (sa.mix.n > 0 || sa.eptr != nullptr) return no("mixed-class layer");
    if (sa.lay.fmt != 0) return no("not an EXL3 layout");
    if (sa.wbase == nullptr || sa.bounds == nullptr || sa.n_exp <= 0) return false;
    if (!mma_supported()) return no("needs sm_80+");
    if (sa.lay.k2[0] != sa.lay.k2[1]) return no("gate K != up K");
    for (int r = 0; r < 3; ++r) {
        const int bits = fatmoe::fm_bits(sa.lay.k2[r]);
        if (bits == 0 || !fatmoe::fm_supported(bits, sa.lay.cb)) return no("K / codebook not instantiated (K 2-4, mul1; K 4 mcg)");
        // cp.async stages 16 B of a trellis tile, the epilogue reads the sign vectors 8 B at a time
        if (sa.lay.trellis[r] % 16 != 0 || sa.lay.suh[r] % 8 != 0 || sa.lay.svh[r] % 8 != 0) return no("blob offsets not 16 B aligned");
    }
    if (sa.stride % 16 != 0 || ((uintptr_t) sa.wbase) % 16 != 0) return no("expert blobs not 16 B aligned");
    if (sa.n_embd % 256 != 0 || sa.n_ff % 128 != 0 || sa.n_embd % 128 != 0 || sa.n_ff % 32 != 0) return no("dimensions");
    return true;
}

bool fat_gather_gate_up(const SetArgs& sa, const float* x, int ldx, const int* row_idx, int nrows, uint16_t* h2, int ldh,
                        uint16_t* scratch, int fat_ge, int max_rows, cudaStream_t s) {
    using namespace fatmoe;
    if (!fat_moe_ok(sa) || ldh != sa.n_ff || nrows <= 0 || max_rows <= 0 || ldx % 4 != 0 || ((uintptr_t) x) % 16 != 0 ||
        ((uintptr_t) scratch) % 16 != 0 || ((uintptr_t) h2) % 8 != 0)
        return false;
    half* g = reinterpret_cast<half*>(scratch);
    half* u = g + (size_t) nrows * sa.n_embd;
    int gx = (nrows + FM_WARPS - 1) / FM_WARPS;
    gx = gx > 1024 ? 1024 : (gx < 1 ? 1 : gx);
    fm_gather_kernel<<<dim3(gx, sa.n_embd / 128), FM_THREADS, 0, s>>>(x, ldx, row_idx, sa.wbase, sa.stride, sa.lay.suh[0],
                                                                      sa.lay.suh[1], sa.bounds, sa.n_exp, sa.row0, nrows,
                                                                      fat_ge, g, u, sa.n_embd);
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    const int bits = fm_bits(sa.lay.k2[0]), cb = sa.lay.cb;
    half* o = reinterpret_cast<half*>(h2);
    if (bits == 4 && cb == 1) return launch_gateup<4, 1>(sa, g, u, o, fat_ge, max_rows, s);
    if (bits == 4 && cb == 2) return launch_gateup<4, 2>(sa, g, u, o, fat_ge, max_rows, s);
    if (bits == 3 && cb == 2) return launch_gateup<3, 2>(sa, g, u, o, fat_ge, max_rows, s);
    return launch_gateup<2, 2>(sa, g, u, o, fat_ge, max_rows, s);
}

bool fat_down(const SetArgs& sa, const uint16_t* h2, int ldh, float* y, int ldy, int fat_ge, int max_rows, cudaStream_t s) {
    using namespace fatmoe;
    if (!fat_moe_ok(sa) || ldh != sa.n_ff || max_rows <= 0 || ldy % 4 != 0 || ((uintptr_t) y) % 16 != 0) return false;
    const int bits = fm_bits(sa.lay.k2[2]), cb = sa.lay.cb;
    const half* in = reinterpret_cast<const half*>(h2);
    if (bits == 4 && cb == 1) return launch_down<4, 1>(sa, in, y, ldy, fat_ge, max_rows, s);
    if (bits == 4 && cb == 2) return launch_down<4, 2>(sa, in, y, ldy, fat_ge, max_rows, s);
    if (bits == 3 && cb == 2) return launch_down<3, 2>(sa, in, y, ldy, fat_ge, max_rows, s);
    return launch_down<2, 2>(sa, in, y, ldy, fat_ge, max_rows, s);
}

#endif  // CUDA

}  // namespace strata::kernels::exl3
