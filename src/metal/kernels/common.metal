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

inline float bf16_to_f32(uint16_t b) {
    return as_type<float>(uint(b) << 16);
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// Unsigned UE4M3 scale with 0.5x baked in (matches kUe4M3HalfLut bit-for-bit!)
inline float ue4m3_half_to_f32(uint8_t raw) {
    uint x = uint(raw) & 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint e = x >> 3;
    uint m = x & 7u;
    if (e == 0u) return float(m) * (1.0f / 1024.0f);
    return as_type<float>(((e + 119u) << 23) | (m << 20));
}

// Signed OCP FP8 E4M3FN -> FP32 (bias=7, 0x7F/0xFF NaN -> 0.0f)
inline float e4m3fn_to_f32(uint8_t raw) {
    uint mag = uint(raw) & 0x7Fu;
    if (mag == 0u || mag == 0x7Fu) return 0.0f;
    uint e = mag >> 3;
    uint m = mag & 7u;
    float v = (e == 0u) ? (float(m) * (1.0f / 512.0f))
                        : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (raw & 0x80u) ? -v : v;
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
