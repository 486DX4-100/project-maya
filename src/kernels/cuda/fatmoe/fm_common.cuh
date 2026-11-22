// Shared device helpers of the "fat MoE" prefill kernels (exl3_fat_moe.cu).
// Derived from MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks (overlay/e3v2, AGPL-3.0) and exllamav3 (MIT).
// Included inside namespace strata::kernels::exl3::fatmoe: the helpers keep their exllamav3 names.
#pragma once

typedef struct __align__(8) half4 {
    half2 x;
    half2 y;
    __device__ half4() = default;
    __device__ half4(half2 x_, half2 y_) : x(x_), y(y_) {}
} half4;

union half2_uint32 {
    uint32_t as_uint32;
    half2 as_half2;
    __device__ half2_uint32(uint32_t val) : as_uint32(val) {}
    __device__ half2_uint32(half2 val) : as_half2(val) {}
    __device__ half2_uint32() : as_uint32(0) {}
};

union half_uint16 {
    uint16_t as_uint16;
    half as_half;
    __device__ half_uint16(uint16_t val) : as_uint16(val) {}
    __device__ half_uint16(half val) : as_half(val) {}
    __device__ half_uint16() : as_uint16(0) {}
};

#define SWAP16(__x) __byte_perm(__x, 0, 0x1032)

__device__ inline void shuffle_had_f2x32(float& v, float& w, const int lane_id) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint64_t vw = ((uint64_t) __float_as_uint(v)) | (((uint64_t) __float_as_uint(w)) << 32);
        uint64_t pvw = __shfl_xor_sync(0xffffffff, vw, i);
        float pv = __uint_as_float((uint32_t) (pvw & 0xffffffff));
        float pw = __uint_as_float((uint32_t) (pvw >> 32));
        uint32_t vi = __float_as_uint(v);
        uint32_t wi = __float_as_uint(w);
        int32_t sfm = -static_cast<int16_t>(lane_id & i) >> 31;
        vi ^= (sfm & 0x80000000);
        wi ^= (sfm & 0x80000000);
        v = __uint_as_float(vi) + pv;
        w = __uint_as_float(wi) + pw;
    }
}
