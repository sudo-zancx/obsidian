#pragma once
#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Obsidian Metal Common Primitives (Apple Silicon M5 Max - Metal 3.2 / 4.0)
// Bit-exact equivalents of include/obsidian/quant.hpp
// ============================================================================

constant int8_t kValuesFp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

constant float kValuesFp4F[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

constant half kValuesFp4H[16] = {
    0.0h, 1.0h, 2.0h, 3.0h, 4.0h, 6.0h, 8.0h, 12.0h,
    0.0h, -1.0h, -2.0h, -3.0h, -4.0h, -6.0h, -8.0h, -12.0h
};

// Exact FP16 LUTs for UE4M3 (with 0.5x baked in) and signed OCP FP8 E4M3FN (0.0 round-trip error)
constant half kUe4M3HalfLut[128] = {
    0.0h, 0.0009765625h, 0.001953125h, 0.0029296875h, 0.00390625h, 0.0048828125h, 0.005859375h, 0.0068359375h,
    0.0078125h, 0.0087890625h, 0.009765625h, 0.010742188h, 0.01171875h, 0.012695312h, 0.013671875h, 0.014648438h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 0.0h,
};

constant half kE4M3FnLut[256] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
    0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h,
    -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
    -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h,
    -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
    -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h,
    -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
    -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h,
    -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
    -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h,
    -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
    -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h,
    -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
    -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h,
    -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
    -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h,
    -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h,
};

inline float bf16_to_f32(uint16_t b) {
    return as_type<float>(uint(b) << 16);
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// Unsigned UE4M3 scale with 0.5x baked in (1-cycle constant cache LUT)
inline float ue4m3_half_to_f32(uint8_t raw) {
    return float(kUe4M3HalfLut[raw & 0x7Fu]);
}

// Signed OCP FP8 E4M3FN -> FP32 (1-cycle constant cache LUT)
inline float e4m3fn_to_f32(uint8_t raw) {
    return float(kE4M3FnLut[raw]);
}

// NVFP4 block: 64 values in four 16-value sub-blocks = 36 bytes
struct BlockNvfp4 {
    uchar d[4];
    uchar qs[32];
};

// Q8_0 block: 32 values = 2-byte fp16 scale + 32 int8 quants = 34 bytes
struct BlockQ8_0 {
    half d;
    char qs[32];
};

// In-place threadgroup FWHT-256 (self-inverse: H*H = I, scaled by 1/16)
// Must be called by 256 threads in a threadgroup holding tg[0..255].
inline void tg_fwht256(threadgroup float* tg, uint tid) {
    for (uint len = 1u; len < 256u; len <<= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pair = (tid / len) * (len << 1u) + (tid % len);
        if (tid < 128u) {
            float u = tg[pair];
            float v = tg[pair + len];
            tg[pair]       = u + v;
            tg[pair + len] = u - v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg[tid] *= (1.0f / 16.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// In-place 128-thread FWHT-256 (100% active lanes, 2 elements per thread)
inline void tg_fwht256_128(threadgroup float* tg, uint tid) {
    for (uint len = 1u; len < 256u; len <<= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pair = (tid / len) * (len << 1u) + (tid % len);
        const float u = tg[pair];
        const float v = tg[pair + len];
        tg[pair]       = u + v;
        tg[pair + len] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg[tid]        *= (1.0f / 16.0f);
    tg[tid + 128u] *= (1.0f / 16.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Simdgroup-parallel NVFP4 row dot product (32 lanes cooperate over K/64 BlockNvfp4 blocks)
inline float nvfp4_dot_row_simd(
    device const uchar* row_ptr,
    device const float* x,
    uint K,
    uint lane)
{
    const uint nb = K >> 6;
    device const BlockNvfp4* blks = (device const BlockNvfp4*)row_ptr;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        const BlockNvfp4 blk = blks[b];
        device const float* xb = x + b * 64u;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const float sc = ue4m3_half_to_f32(blk.d[s]);
            float sub = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uchar byte = blk.qs[s * 8u + j];
                const float lo = float(kValuesFp4[byte & 0x0Fu]);
                const float hi = float(kValuesFp4[byte >> 4]);
                sub = fma(lo, xb[s * 16u + j], sub);
                sub = fma(hi, xb[s * 16u + j + 8u], sub);
            }
            acc = fma(sc, sub, acc);
        }
    }
    return simd_sum(acc);
}
