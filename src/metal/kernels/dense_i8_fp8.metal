#include "common.metal"

// ============================================================================
// Dense INT8 (dense_i8 & head_i8), BF16, and FP8 E4M3FN Hyper-Connection Kernels
// Tuned for Apple M5 Max 32-core / 40-core Unified Memory Bandwidth
// ============================================================================

struct GemvParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t n_in;
    uint32_t n_out;
};

struct MultiGemvParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t T;      // 1..8 tokens in registers
    uint32_t K;      // input dim (multiple of 4)
    uint32_t N;      // output dim
    float    post_scale;
    uint32_t apply_silu;
};

// INT8 row-major [n_out, n_in] + FP32 [n_out] scales -> FP32 [n_out]
// 4 simdgroups x 2 rows = 8 rows/TG; reuses x4 across 2 rows in registers + 4x K unroll!
// Dispatch: grid = ((n_out + 7) / 8, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_i8_row(
    device const uchar*  sec_base [[buffer(0)]],
    device const float*  x        [[buffer(1)]],
    device float*        y        [[buffer(2)]],
    constant GemvParams& p        [[buffer(3)]],
    uint3                tgid     [[threadgroup_position_in_grid]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint                 sg       [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tgid.x * 8u + sg * 2u;
    if (r0 >= p.n_out) return;
    const uint r1 = r0 + 1u;

    device const float4* x4 = (device const float4*)x;
    const uint n4 = p.n_in >> 2;
    device const char4* w0 = (device const char4*)(sec_base + p.codes_off + uint64_t(r0) * p.n_in);

    if (r1 < p.n_out) {
        device const char4* w1 = (device const char4*)(sec_base + p.codes_off + uint64_t(r1) * p.n_in);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        uint j = lane;
        for (; j + 96u < n4; j += 128u) {
            const float4 xj0 = x4[j];
            const float4 xj1 = x4[j + 32u];
            const float4 xj2 = x4[j + 64u];
            const float4 xj3 = x4[j + 96u];
            a0 += dot(float4(w0[j]),       xj0);
            b0 += dot(float4(w1[j]),       xj0);
            a1 += dot(float4(w0[j + 32u]), xj1);
            b1 += dot(float4(w1[j + 32u]), xj1);
            a2 += dot(float4(w0[j + 64u]), xj2);
            b2 += dot(float4(w1[j + 64u]), xj2);
            a3 += dot(float4(w0[j + 96u]), xj3);
            b3 += dot(float4(w1[j + 96u]), xj3);
        }
        for (; j < n4; j += 32u) {
            const float4 xj = x4[j];
            a0 += dot(float4(w0[j]), xj);
            b0 += dot(float4(w1[j]), xj);
        }
        const float sa = simd_sum((a0 + a1) + (a2 + a3));
        const float sb = simd_sum((b0 + b1) + (b2 + b3));
        if (lane == 0u) {
            device const float* scales = (device const float*)(sec_base + p.scales_off);
            y[r0] = sa * scales[r0];
            y[r1] = sb * scales[r1];
        }
    } else {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint j = lane;
        for (; j + 96u < n4; j += 128u) {
            acc0 += dot(float4(w0[j]),       x4[j]);
            acc1 += dot(float4(w0[j + 32u]), x4[j + 32u]);
            acc2 += dot(float4(w0[j + 64u]), x4[j + 64u]);
            acc3 += dot(float4(w0[j + 96u]), x4[j + 96u]);
        }
        for (; j < n4; j += 32u) {
            acc0 += dot(float4(w0[j]), x4[j]);
        }
        const float acc = simd_sum((acc0 + acc1) + (acc2 + acc3));
        if (lane == 0u) {
            device const float* scales = (device const float*)(sec_base + p.scales_off);
            y[r0] = acc * scales[r0];
        }
    }
}

// Fused dual INT8 GEMV sharing identical input vector x (GDN attn_qkv + attn_gate for T=1)
// 8 rows/TG (2 rows/simdgroup, x4 reused in registers!)
// Dispatch: grid = ((n_out1 + n_out2 + 7) / 8, 1, 1), threadgroup = (128, 1, 1)
struct FusedTwoI8Params {
    uint64_t codes1_off;
    uint64_t scales1_off;
    uint64_t codes2_off;
    uint64_t scales2_off;
    uint32_t n_in;
    uint32_t n_out1;
    uint32_t n_out2;
    uint32_t _pad0;
};

kernel void gemv_i8_pair_row(
    device const uchar*        sec_base [[buffer(0)]],
    device const float*        x        [[buffer(1)]],
    device float*              y1       [[buffer(2)]],
    device float*              y2       [[buffer(3)]],
    constant FusedTwoI8Params& p        [[buffer(4)]],
    uint3                      tgid     [[threadgroup_position_in_grid]],
    uint                       lane     [[thread_index_in_simdgroup]],
    uint                       sg       [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = tgid.x * 8u + sg * 2u;
    const uint total = p.n_out1 + p.n_out2;
    if (row0 >= total) return;

    const bool is_sec0 = (row0 >= p.n_out1);
    const uint r0 = is_sec0 ? (row0 - p.n_out1) : row0;
    const uint64_t coff0 = is_sec0 ? p.codes2_off : p.codes1_off;
    const uint64_t soff0 = is_sec0 ? p.scales2_off : p.scales1_off;

    const uint row1 = row0 + 1u;
    const bool has_r1_same = (row1 < total) && ((row1 >= p.n_out1) == is_sec0);

    device const float4* x4 = (device const float4*)x;
    const uint n4 = p.n_in >> 2;
    device const char4* w0 = (device const char4*)(sec_base + coff0 + uint64_t(r0) * p.n_in);

    if (has_r1_same) {
        const uint r1 = r0 + 1u;
        device const char4* w1 = (device const char4*)(sec_base + coff0 + uint64_t(r1) * p.n_in);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        uint j = lane;
        for (; j + 96u < n4; j += 128u) {
            const float4 xj0 = x4[j];
            const float4 xj1 = x4[j + 32u];
            const float4 xj2 = x4[j + 64u];
            const float4 xj3 = x4[j + 96u];
            a0 += dot(float4(w0[j]),       xj0);
            b0 += dot(float4(w1[j]),       xj0);
            a1 += dot(float4(w0[j + 32u]), xj1);
            b1 += dot(float4(w1[j + 32u]), xj1);
            a2 += dot(float4(w0[j + 64u]), xj2);
            b2 += dot(float4(w1[j + 64u]), xj2);
            a3 += dot(float4(w0[j + 96u]), xj3);
            b3 += dot(float4(w1[j + 96u]), xj3);
        }
        for (; j < n4; j += 32u) {
            const float4 xj = x4[j];
            a0 += dot(float4(w0[j]), xj);
            b0 += dot(float4(w1[j]), xj);
        }
        const float sa = simd_sum((a0 + a1) + (a2 + a3));
        const float sb = simd_sum((b0 + b1) + (b2 + b3));
        if (lane == 0u) {
            device const float* scales = (device const float*)(sec_base + soff0);
            device float* dst = is_sec0 ? y2 : y1;
            dst[r0] = sa * scales[r0];
            dst[r1] = sb * scales[r1];
        }
    } else {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint j = lane;
        for (; j + 96u < n4; j += 128u) {
            acc0 += dot(float4(w0[j]),       x4[j]);
            acc1 += dot(float4(w0[j + 32u]), x4[j + 32u]);
            acc2 += dot(float4(w0[j + 64u]), x4[j + 64u]);
            acc3 += dot(float4(w0[j + 96u]), x4[j + 96u]);
        }
        for (; j < n4; j += 32u) {
            acc0 += dot(float4(w0[j]), x4[j]);
        }
        const float acc = simd_sum((acc0 + acc1) + (acc2 + acc3));
        if (lane == 0u) {
            device const float* scales = (device const float*)(sec_base + soff0);
            device float* dst = is_sec0 ? y2 : y1;
            dst[r0] = acc * scales[r0];
        }
    }
}

// Fused triple INT8 GEMV sharing identical input vector x (QSA attn_q + attn_k + attn_v for T=1)
// Dispatch: grid = ((n_out1 + n_out2 + n_out3 + 7) / 8, 1, 1), threadgroup = (128, 1, 1)
struct FusedThreeI8Params {
    uint64_t codes1_off;
    uint64_t scales1_off;
    uint64_t codes2_off;
    uint64_t scales2_off;
    uint64_t codes3_off;
    uint64_t scales3_off;
    uint32_t n_in;
    uint32_t n_out1;
    uint32_t n_out2;
    uint32_t n_out3;
};

kernel void gemv_i8_triple_row(
    device const uchar*          sec_base [[buffer(0)]],
    device const float*          x        [[buffer(1)]],
    device float*                y1       [[buffer(2)]],
    device float*                y2       [[buffer(3)]],
    device float*                y3       [[buffer(4)]],
    constant FusedThreeI8Params& p        [[buffer(5)]],
    uint3                        tgid     [[threadgroup_position_in_grid]],
    uint                         lane     [[thread_index_in_simdgroup]],
    uint                         sg       [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = tgid.x * 8u + sg * 2u;
    const uint o12 = p.n_out1 + p.n_out2;
    const uint total = o12 + p.n_out3;
    if (row0 >= total) return;

    const uint which = (row0 < p.n_out1) ? 0u : ((row0 < o12) ? 1u : 2u);
    const uint r0 = (which == 0u) ? row0 : ((which == 1u) ? (row0 - p.n_out1) : (row0 - o12));
    const uint64_t coff = (which == 0u) ? p.codes1_off  : ((which == 1u) ? p.codes2_off  : p.codes3_off);
    const uint64_t soff = (which == 0u) ? p.scales1_off : ((which == 1u) ? p.scales2_off : p.scales3_off);
    device float* dst   = (which == 0u) ? y1            : ((which == 1u) ? y2            : y3);

    const uint row1 = row0 + 1u;
    const uint which1 = (row1 < p.n_out1) ? 0u : ((row1 < o12) ? 1u : 2u);
    const bool has_r1_same = (row1 < total) && (which1 == which);

    device const float4* x4 = (device const float4*)x;
    const uint n4 = p.n_in >> 2;
    device const char4* w0 = (device const char4*)(sec_base + coff + uint64_t(r0) * p.n_in);

    if (has_r1_same) {
        const uint r1 = r0 + 1u;
        device const char4* w1 = (device const char4*)(sec_base + coff + uint64_t(r1) * p.n_in);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        uint j = lane;
        for (; j + 96u < n4; j += 128u) {
            const float4 xj0 = x4[j];
            const float4 xj1 = x4[j + 32u];
            const float4 xj2 = x4[j + 64u];
            const float4 xj3 = x4[j + 96u];
            a0 += dot(float4(w0[j]),       xj0);
            b0 += dot(float4(w1[j]),       xj0);
            a1 += dot(float4(w0[j + 32u]), xj1);
            b1 += dot(float4(w1[j + 32u]), xj1);
            a2 += dot(float4(w0[j + 64u]), xj2);
            b2 += dot(float4(w1[j + 64u]), xj2);
            a3 += dot(float4(w0[j + 96u]), xj3);
            b3 += dot(float4(w1[j + 96u]), xj3);
        }
        for (; j < n4; j += 32u) {
            const float4 xj = x4[j];
            a0 += dot(float4(w0[j]), xj);
            b0 += dot(float4(w1[j]), xj);
        }
        const float sa = simd_sum((a0 + a1) + (a2 + a3));
        const float sb = simd_sum((b0 + b1) + (b2 + b3));
        if (lane == 0u) {
            device const float* scales = (device const float*)(sec_base + soff);
            dst[r0] = sa * scales[r0];
            dst[r1] = sb * scales[r1];
        }
    } else {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint j = lane;
        for (; j + 96u < n4; j += 128u) {
            acc0 += dot(float4(w0[j]),       x4[j]);
            acc1 += dot(float4(w0[j + 32u]), x4[j + 32u]);
            acc2 += dot(float4(w0[j + 64u]), x4[j + 64u]);
            acc3 += dot(float4(w0[j + 96u]), x4[j + 96u]);
        }
        for (; j < n4; j += 32u) {
            acc0 += dot(float4(w0[j]), x4[j]);
        }
        const float acc = simd_sum((acc0 + acc1) + (acc2 + acc3));
        if (lane == 0u) {
            device const float* scales = (device const float*)(sec_base + soff);
            dst[r0] = acc * scales[r0];
        }
    }
}

// Multi-token INT8 GEMV (T = 2..8): loads W ONCE and multiplies across all T tokens in registers!
// 2x K-unrolled, zero threadgroup barriers, 8x higher GPU occupancy than tiled GEMM at T <= 8!
// Dispatch: grid = ((N + 3) / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_i8_multi(
    device const uchar*       sec_base [[buffer(0)]],
    device const float*       X        [[buffer(1)]],
    device float*             Y        [[buffer(2)]],
    constant MultiGemvParams& p        [[buffer(3)]],
    uint3                     tgid     [[threadgroup_position_in_grid]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      sg       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    if (row >= p.N) return;

    device const char4*  w4 = (device const char4*)(sec_base + p.codes_off + uint64_t(row) * p.K);
    device const float4* X4 = (device const float4*)X;
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint j = lane;
    for (; j + 32u < n4; j += 64u) {
        const float4 wf0 = float4(w4[j]);
        const float4 wf1 = float4(w4[j + 32u]);
        for (uint t = 0u; t < T; ++t) {
            const uint base = t * n4 + j;
            acc[t] += dot(wf0, X4[base]) + dot(wf1, X4[base + 32u]);
        }
    }
    if (j < n4) {
        const float4 wf0 = float4(w4[j]);
        for (uint t = 0u; t < T; ++t) {
            acc[t] += dot(wf0, X4[t * n4 + j]);
        }
    }
    device const float* scales = (device const float*)(sec_base + p.scales_off);
    const float sc = scales[row];
    for (uint t = 0u; t < T; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) Y[uint64_t(t) * p.N + row] = s * sc;
    }
}

// BF16 row-major [n_out, n_in] -> FP32 [n_out]
// Dispatch: grid = ((n_out + 3) / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_bf16_row(
    device const uchar*  sec_base [[buffer(0)]],
    device const float*  x        [[buffer(1)]],
    device float*        y        [[buffer(2)]],
    constant GemvParams& p        [[buffer(3)]],
    uint3                tgid     [[threadgroup_position_in_grid]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint                 sg       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    if (row >= p.n_out) return;

    device const ushort4* w4 = (device const ushort4*)(sec_base + p.codes_off + uint64_t(row) * p.n_in * 2u);
    device const float4* x4 = (device const float4*)x;
    const uint n4 = p.n_in >> 2;

    float acc = 0.0f;
    for (uint j = lane; j < n4; j += 32u) {
        ushort4 wv = w4[j];
        float4 xv = x4[j];
        acc = fma(bf16_to_f32(wv.x), xv.x, acc);
        acc = fma(bf16_to_f32(wv.y), xv.y, acc);
        acc = fma(bf16_to_f32(wv.z), xv.z, acc);
        acc = fma(bf16_to_f32(wv.w), xv.w, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[row] = acc;
}

// Wide-TG BF16 GEMV for tiny-N / large-K projections (e.g. hc_inject: N=4, K=8192)
// 1 threadgroup (256 threads = 8 simdgroups) per output row -> 8x faster than 1 simdgroup!
// Dispatch: grid = (N, T, 1), threadgroup = (256, 1, 1)
kernel void gemv_bf16_wide(
    device const uchar*       sec_base [[buffer(0)]],
    device const float*       X        [[buffer(1)]],
    device float*             Y        [[buffer(2)]],
    constant MultiGemvParams& p        [[buffer(3)]],
    uint2                     tgid     [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      sg       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x;
    const uint t = tgid.y;
    if (row >= p.N || t >= p.T) return;

    threadgroup float partials[8];
    device const ushort4* w4 = (device const ushort4*)(sec_base + p.codes_off + uint64_t(row) * p.K * 2u);
    device const float4*  x4 = (device const float4*)(X + uint64_t(t) * p.K);
    const uint n4 = p.K >> 2;

    float acc = 0.0f;
    for (uint j = tid; j < n4; j += 256u) {
        ushort4 wv = w4[j];
        float4 xv = x4[j];
        acc = fma(bf16_to_f32(wv.x), xv.x, acc);
        acc = fma(bf16_to_f32(wv.y), xv.y, acc);
        acc = fma(bf16_to_f32(wv.z), xv.z, acc);
        acc = fma(bf16_to_f32(wv.w), xv.w, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) partials[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) Y[uint64_t(t) * p.N + row] = tot;
    }
}

// Multi-token BF16 GEMV (T = 2..8): loads W ONCE across all T tokens!
// Dispatch: grid = ((N + 3) / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_bf16_multi(
    device const uchar*       sec_base [[buffer(0)]],
    device const float*       X        [[buffer(1)]],
    device float*             Y        [[buffer(2)]],
    constant MultiGemvParams& p        [[buffer(3)]],
    uint3                     tgid     [[threadgroup_position_in_grid]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      sg       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    if (row >= p.N) return;

    device const ushort4* w4 = (device const ushort4*)(sec_base + p.codes_off + uint64_t(row) * p.K * 2u);
    device const float4*  X4 = (device const float4*)X;
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint j = lane;
    for (; j + 32u < n4; j += 64u) {
        const ushort4 w0 = w4[j];
        const ushort4 w1 = w4[j + 32u];
        const float4 wf0 = float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w));
        const float4 wf1 = float4(bf16_to_f32(w1.x), bf16_to_f32(w1.y), bf16_to_f32(w1.z), bf16_to_f32(w1.w));
        for (uint t = 0u; t < T; ++t) {
            const uint base = t * n4 + j;
            acc[t] += dot(wf0, X4[base]) + dot(wf1, X4[base + 32u]);
        }
    }
    if (j < n4) {
        const ushort4 w0 = w4[j];
        const float4 wf0 = float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w));
        for (uint t = 0u; t < T; ++t) {
            acc[t] += dot(wf0, X4[t * n4 + j]);
        }
    }
    for (uint t = 0u; t < T; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) Y[uint64_t(t) * p.N + row] = s;
    }
}

// FP8 E4M3FN row-major [rows, cols] + BF16 [rows] scales -> FP32 [rows]
struct Fp8GemvParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t cols;
    uint32_t rows;
    float    post_scale;
    uint32_t apply_silu;
};

// High-occupancy FP8 GEMV using 1-cycle kE4M3FnLut!
// Dispatch: grid = ((rows + 3) / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_fp8_row(
    device const uchar*     sec_base [[buffer(0)]],
    device const float*     x        [[buffer(1)]],
    device float*           y        [[buffer(2)]],
    constant Fp8GemvParams& p        [[buffer(3)]],
    uint3                   tgid     [[threadgroup_position_in_grid]],
    uint                    lane     [[thread_index_in_simdgroup]],
    uint                    sg       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    if (row >= p.rows) return;

    device const uchar4* w4 = (device const uchar4*)(sec_base + p.codes_off + uint64_t(row) * p.cols);
    device const float4* x4 = (device const float4*)x;
    const uint n4 = p.cols >> 2;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint j = lane;
    for (; j + 32u < n4; j += 64u) {
        uchar4 w0 = w4[j];
        float4 x0 = x4[j];
        uchar4 w1 = w4[j + 32u];
        float4 x1 = x4[j + 32u];
        acc0 += dot(float4(kE4M3FnLut[w0.x], kE4M3FnLut[w0.y], kE4M3FnLut[w0.z], kE4M3FnLut[w0.w]), x0);
        acc1 += dot(float4(kE4M3FnLut[w1.x], kE4M3FnLut[w1.y], kE4M3FnLut[w1.z], kE4M3FnLut[w1.w]), x1);
    }
    if (j < n4) {
        uchar4 w0 = w4[j];
        float4 x0 = x4[j];
        acc0 += dot(float4(kE4M3FnLut[w0.x], kE4M3FnLut[w0.y], kE4M3FnLut[w0.z], kE4M3FnLut[w0.w]), x0);
    }
    float acc = simd_sum(acc0 + acc1);
    if (lane == 0u) {
        device const ushort* scales = (device const ushort*)(sec_base + p.scales_off);
        float v = acc * bf16_to_f32(scales[row]) * p.post_scale;
        if (p.apply_silu != 0u) v = silu_f32(v);
        y[row] = v;
    }
}

// Multi-token FP8 GEMV (T = 2..8): loads FP8 weights ONCE with 1-cycle LUT across all T tokens!
// Dispatch: grid = ((N + 3) / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_fp8_multi(
    device const uchar*       sec_base [[buffer(0)]],
    device const float*       X        [[buffer(1)]],
    device float*             Y        [[buffer(2)]],
    constant MultiGemvParams& p        [[buffer(3)]],
    uint3                     tgid     [[threadgroup_position_in_grid]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      sg       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    if (row >= p.N) return;

    device const uchar4* w4 = (device const uchar4*)(sec_base + p.codes_off + uint64_t(row) * p.K);
    device const float4* X4 = (device const float4*)X;
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint j = lane;
    for (; j + 32u < n4; j += 64u) {
        const uchar4 w0 = w4[j];
        const uchar4 w1 = w4[j + 32u];
        const float4 wf0 = float4(kE4M3FnLut[w0.x], kE4M3FnLut[w0.y], kE4M3FnLut[w0.z], kE4M3FnLut[w0.w]);
        const float4 wf1 = float4(kE4M3FnLut[w1.x], kE4M3FnLut[w1.y], kE4M3FnLut[w1.z], kE4M3FnLut[w1.w]);
        for (uint t = 0u; t < T; ++t) {
            const uint base = t * n4 + j;
            acc[t] += dot(wf0, X4[base]) + dot(wf1, X4[base + 32u]);
        }
    }
    if (j < n4) {
        const uchar4 w0 = w4[j];
        const float4 wf0 = float4(kE4M3FnLut[w0.x], kE4M3FnLut[w0.y], kE4M3FnLut[w0.z], kE4M3FnLut[w0.w]);
        for (uint t = 0u; t < T; ++t) {
            acc[t] += dot(wf0, X4[t * n4 + j]);
        }
    }
    device const ushort* scales = (device const ushort*)(sec_base + p.scales_off);
    const float sc = bf16_to_f32(scales[row]) * p.post_scale;
    for (uint t = 0u; t < T; ++t) {
        float v = simd_sum(acc[t]) * sc;
        if (p.apply_silu != 0u) v = silu_f32(v);
        if (lane == 0u) Y[uint64_t(t) * p.N + row] = v;
    }
}

// Wide-TG INT8 GEMV for small-N / large-K projections (e.g. ffn_gate_shexp N=512, qsa k/v N=512)
// 1 threadgroup (128 threads = 4 simdgroups splitting K) per output row -> 4x more TGs on 32-core GPU!
// Dispatch: grid = (N, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_i8_wide_multi(
    device const uchar*       sec_base [[buffer(0)]],
    device const float*       X        [[buffer(1)]],
    device float*             Y        [[buffer(2)]],
    constant MultiGemvParams& p        [[buffer(3)]],
    uint                      row      [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      sg       [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.N) return;
    threadgroup float partials[4][8];

    device const char4* w4 = (device const char4*)(sec_base + p.codes_off + uint64_t(row) * p.K);
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint j = tid; j < n4; j += 128u) {
        const float4 wf = float4(w4[j]);
        for (uint t = 0u; t < T; ++t) {
            const float4 xv = ((device const float4*)(X + uint64_t(t) * p.K))[j];
            acc[t] += dot(wf, xv);
        }
    }
    for (uint t = 0u; t < T; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) partials[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        device const float* scales = (device const float*)(sec_base + p.scales_off);
        const float tot = partials[0][tid] + partials[1][tid] + partials[2][tid] + partials[3][tid];
        Y[uint64_t(tid) * p.N + row] = tot * scales[row];
    }
}

// Wide-TG FP8 GEMV for small-N / large-K (hc_down: N=256, K=8192 -> 256 TGs x 128 threads = 100% GPU!)
// Handles T = 1..8 tokens in one pass with 1-cycle kE4M3FnLut!
// Dispatch: grid = (N, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_fp8_wide_multi(
    device const uchar*       sec_base [[buffer(0)]],
    device const float*       X        [[buffer(1)]],
    device float*             Y        [[buffer(2)]],
    constant MultiGemvParams& p        [[buffer(3)]],
    uint                      row      [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      sg       [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.N) return;
    threadgroup float partials[4][8];

    device const uchar4* w4 = (device const uchar4*)(sec_base + p.codes_off + uint64_t(row) * p.K);
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint j = tid; j < n4; j += 128u) {
        const uchar4 wv = w4[j];
        const float4 wf = float4(kE4M3FnLut[wv.x], kE4M3FnLut[wv.y], kE4M3FnLut[wv.z], kE4M3FnLut[wv.w]);
        for (uint t = 0u; t < T; ++t) {
            const float4 xv = ((device const float4*)(X + uint64_t(t) * p.K))[j];
            acc[t] += dot(wf, xv);
        }
    }
    for (uint t = 0u; t < T; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) partials[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        device const ushort* scales = (device const ushort*)(sec_base + p.scales_off);
        float v = (partials[0][tid] + partials[1][tid] + partials[2][tid] + partials[3][tid])
                * bf16_to_f32(scales[row]) * p.post_scale;
        if (p.apply_silu != 0u) v = silu_f32(v);
        Y[uint64_t(tid) * p.N + row] = v;
    }
}

// Fused Shared Expert Gate + Up + SwiGLU (+ optional scalar gate on extra TG row==p.N!) for T = 1..8
// Dispatch: grid = (N + (gate_w_off != 0 ? 1 : 0), 1, 1), threadgroup = (128, 1, 1)
struct FusedShexpParams {
    uint64_t g_codes_off;
    uint64_t g_scales_off;
    uint64_t u_codes_off;
    uint64_t u_scales_off;
    uint64_t gate_w_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t has_gate;
};

kernel void shexp_gate_up_swiglu_i8(
    device const uchar*        sec_base     [[buffer(0)]],
    device const float*        X            [[buffer(1)]],
    device float*              Y            [[buffer(2)]],
    constant FusedShexpParams& p            [[buffer(3)]],
    device const uchar*        dense_base   [[buffer(4)]],
    device float*              shexp_scalar [[buffer(5)]],
    uint                       row          [[threadgroup_position_in_grid]],
    uint                       tid          [[thread_index_in_threadgroup]],
    uint                       lane         [[thread_index_in_simdgroup]],
    uint                       sg           [[simdgroup_index_in_threadgroup]])
{
    const uint n4 = p.K >> 2;
    const uint T = p.T;
    device const float4* X4 = (device const float4*)X;

    if (row == p.N) {
        if (p.has_gate == 0u) return;
        threadgroup float ps[4][8];
        device const ushort4* gw4 = (device const ushort4*)(dense_base + p.gate_w_off);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint j = tid; j < n4; j += 128u) {
            const ushort4 wv = gw4[j];
            const float4 wf = float4(bf16_to_f32(wv.x), bf16_to_f32(wv.y), bf16_to_f32(wv.z), bf16_to_f32(wv.w));
            for (uint t = 0u; t < T; ++t) {
                acc[t] += dot(wf, X4[t * n4 + j]);
            }
        }
        for (uint t = 0u; t < T; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0u) ps[sg][t] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < T) {
            const float tot = ps[0][tid] + ps[1][tid] + ps[2][tid] + ps[3][tid];
            shexp_scalar[tid] = sigmoid_f32(tot);
        }
        return;
    }

    if (row > p.N) return;
    threadgroup float p_g[4][8];
    threadgroup float p_u[4][8];

    device const char4* wg4 = (device const char4*)(sec_base + p.g_codes_off + uint64_t(row) * p.K);
    device const char4* wu4 = (device const char4*)(sec_base + p.u_codes_off + uint64_t(row) * p.K);

    float ga[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float ua[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint j = tid; j < n4; j += 128u) {
        const float4 gf = float4(wg4[j]);
        const float4 uf = float4(wu4[j]);
        for (uint t = 0u; t < T; ++t) {
            const float4 xv = X4[t * n4 + j];
            ga[t] += dot(gf, xv);
            ua[t] += dot(uf, xv);
        }
    }
    for (uint t = 0u; t < T; ++t) {
        float sg_v = simd_sum(ga[t]);
        float su_v = simd_sum(ua[t]);
        if (lane == 0u) { p_g[sg][t] = sg_v; p_u[sg][t] = su_v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        const float gsc = ((device const float*)(sec_base + p.g_scales_off))[row];
        const float usc = ((device const float*)(sec_base + p.u_scales_off))[row];
        const float gv = (p_g[0][tid] + p_g[1][tid] + p_g[2][tid] + p_g[3][tid]) * gsc;
        const float uv = (p_u[0][tid] + p_u[1][tid] + p_u[2][tid] + p_u[3][tid]) * usc;
        Y[uint64_t(tid) * p.N + row] = silu_f32(gv) * uv;
    }
}

// Hyper-Connection RMSNorm per stream (4 streams x 2048)
// Dispatch: grid = (hc, 1, 1), threadgroup = (256, 1, 1)
struct HcParams {
    uint64_t norm_off;
    uint32_t n_embd;
    uint32_t hc;
    float    eps;
};

kernel void hc_rms_norm_streams(
    device const float* R          [[buffer(0)]],
    device const uchar* dense_base [[buffer(1)]],
    device float*       xn         [[buffer(2)]],
    constant HcParams&  p          [[buffer(3)]],
    uint                c          [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                lane       [[thread_index_in_simdgroup]],
    uint                sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[8];
    const uint base = c * p.n_embd;
    device const float* gamma = (device const float*)(dense_base + p.norm_off) + base;

    float ss = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        float v = R[base + d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? partials[lane] : 0.0f;
    tot = simd_sum(tot);
    const float scale = rsqrt(tot / float(p.n_embd) + p.eps);

    for (uint d = tid; d < p.n_embd; d += 256u) {
        xn[base + d] = R[base + d] * scale * gamma[d];
    }
}

// Hyper-Connection gated mix across 4 streams -> mixed[2048]
// Dispatch: grid = (n_embd / 256, 1, 1), threadgroup = (256, 1, 1)
kernel void hc_pre_gated_mix(
    device const float* xn     [[buffer(0)]],
    device const float* gate   [[buffer(1)]],
    device float*       mixed  [[buffer(2)]],
    constant HcParams&  p      [[buffer(3)]],
    uint                d      [[thread_position_in_grid]])
{
    if (d >= p.n_embd) return;
    float sum = 0.0f;
    for (uint c = 0u; c < p.hc; ++c) {
        const uint i = c * p.n_embd + d;
        sum = fma(xn[i], sigmoid_f32(gate[i]), sum);
    }
    mixed[d] = sum / float(p.hc);
}

// Hyper-Connection residual write: R[c, d] += block_out[d] * (2 * sigmoid(inject[c] / hc))
// Dispatch: grid = ((hc * n_embd) / 256, 1, 1), threadgroup = (256, 1, 1)
kernel void hc_gr_write(
    device float*       R         [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* inject    [[buffer(2)]],
    constant HcParams&  p         [[buffer(3)]],
    uint                idx       [[thread_position_in_grid]])
{
    const uint total = p.hc * p.n_embd;
    if (idx >= total) return;
    const uint c = idx / p.n_embd;
    const uint d = idx % p.n_embd;
    const float w = 2.0f * sigmoid_f32(inject[c] / float(p.hc));
    R[idx] = fma(block_out[d], w, R[idx]);
}

// ============================================================================
// Obsidian v0.8.0 Fused Hyper-Connection T=1 Decode Kernels
// Eliminates 240 dispatches/tok + hc_gate[8192] & R[8192] DRAM round-trips!
// ============================================================================

struct HcDownInjectParams {
    uint64_t down_codes_off;
    uint64_t down_scales_off;
    uint64_t inject_w_off;
    uint32_t hcd;
    uint32_t hc_lr;
    uint32_t n_inject;
    float    post_scale;
};

// Fuses FP8 hc_down [hc_lr, hcd] + BF16 hc_inject [n_inject, hcd] into ONE 260-TG dispatch sharing L2-hot xn!
// Dispatch: grid = (hc_lr + n_inject, 1, 1), threadgroup = (128, 1, 1)
kernel void hc_down_inject_fused(
    device const uchar*          fp8_base   [[buffer(0)]],
    device const uchar*          dense_base [[buffer(1)]],
    device const float*          xn         [[buffer(2)]],
    device float*                hc_lo      [[buffer(3)]],
    device float*                inject     [[buffer(4)]],
    constant HcDownInjectParams& p          [[buffer(5)]],
    uint                         row        [[threadgroup_position_in_grid]],
    uint                         tid        [[thread_index_in_threadgroup]],
    uint                         lane       [[thread_index_in_simdgroup]],
    uint                         sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[4];
    const uint n4 = p.hcd >> 2;
    device const float4* x4 = (device const float4*)xn;

    if (row < p.hc_lr) {
        device const uchar4* w4 = (device const uchar4*)(fp8_base + p.down_codes_off + uint64_t(row) * p.hcd);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint j = tid;
        for (; j + 384u < n4; j += 512u) {
            const uchar4 w0 = w4[j];
            const uchar4 w1 = w4[j + 128u];
            const uchar4 w2 = w4[j + 256u];
            const uchar4 w3 = w4[j + 384u];
            acc0 += dot(float4(kE4M3FnLut[w0.x], kE4M3FnLut[w0.y], kE4M3FnLut[w0.z], kE4M3FnLut[w0.w]), x4[j]);
            acc1 += dot(float4(kE4M3FnLut[w1.x], kE4M3FnLut[w1.y], kE4M3FnLut[w1.z], kE4M3FnLut[w1.w]), x4[j + 128u]);
            acc2 += dot(float4(kE4M3FnLut[w2.x], kE4M3FnLut[w2.y], kE4M3FnLut[w2.z], kE4M3FnLut[w2.w]), x4[j + 256u]);
            acc3 += dot(float4(kE4M3FnLut[w3.x], kE4M3FnLut[w3.y], kE4M3FnLut[w3.z], kE4M3FnLut[w3.w]), x4[j + 384u]);
        }
        for (; j < n4; j += 128u) {
            const uchar4 w0 = w4[j];
            acc0 += dot(float4(kE4M3FnLut[w0.x], kE4M3FnLut[w0.y], kE4M3FnLut[w0.z], kE4M3FnLut[w0.w]), x4[j]);
        }
        float s = simd_sum((acc0 + acc1) + (acc2 + acc3));
        if (lane == 0u) partials[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            device const ushort* scales = (device const ushort*)(fp8_base + p.down_scales_off);
            const float v = (partials[0] + partials[1] + partials[2] + partials[3])
                          * bf16_to_f32(scales[row]) * p.post_scale;
            hc_lo[row] = silu_f32(v);
        }
    } else {
        const uint c = row - p.hc_lr;
        if (c >= p.n_inject) return;
        device const ushort4* w4 = (device const ushort4*)(dense_base + p.inject_w_off + uint64_t(c) * p.hcd * 2ull);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint j = tid;
        for (; j + 128u < n4; j += 256u) {
            const ushort4 w0 = w4[j];
            const ushort4 w1 = w4[j + 128u];
            acc0 += dot(float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w)), x4[j]);
            acc1 += dot(float4(bf16_to_f32(w1.x), bf16_to_f32(w1.y), bf16_to_f32(w1.z), bf16_to_f32(w1.w)), x4[j + 128u]);
        }
        if (j < n4) {
            const ushort4 w0 = w4[j];
            acc0 += dot(float4(bf16_to_f32(w0.x), bf16_to_f32(w0.y), bf16_to_f32(w0.z), bf16_to_f32(w0.w)), x4[j]);
        }
        float s = simd_sum(acc0 + acc1);
        if (lane == 0u) partials[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            inject[c] = partials[0] + partials[1] + partials[2] + partials[3];
        }
    }
}

struct HcUpMixParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t cols;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t _pad0;
};

// Fuses FP8 hc_up [hc*n_embd, hc_lr] + hc_pre_gated_mix -> mixed[n_embd]
// Loads hc_lo[256] ONCE into registers across all 4 streams; eliminates hc_gate[8192] DRAM round-trip!
// Dispatch: grid = ((n_embd + 3) / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void hc_up_fused_mix(
    device const uchar*     fp8_base [[buffer(0)]],
    device const float*     hc_lo    [[buffer(1)]],
    device const float*     xn       [[buffer(2)]],
    device float*           mixed    [[buffer(3)]],
    constant HcUpMixParams& p        [[buffer(4)]],
    uint3                   tgid     [[threadgroup_position_in_grid]],
    uint                    lane     [[thread_index_in_simdgroup]],
    uint                    sg       [[simdgroup_index_in_threadgroup]])
{
    const uint d = tgid.x * 4u + sg;
    if (d >= p.n_embd) return;

    device const float4* x4 = (device const float4*)hc_lo;
    device const ushort* scales = (device const ushort*)(fp8_base + p.scales_off);
    float sum = 0.0f;

    if (p.cols == 256u && p.hc == 4u) {
        // Issue all 4 streams' FP8 loads up front for 4x memory-level parallelism before simd_sum!
        const float4 x0 = x4[lane];
        const float4 x1 = x4[lane + 32u];
        const uint r0 = 0u * p.n_embd + d;
        const uint r1 = 1u * p.n_embd + d;
        const uint r2 = 2u * p.n_embd + d;
        const uint r3 = 3u * p.n_embd + d;
        device const uchar4* p0 = (device const uchar4*)(fp8_base + p.codes_off + uint64_t(r0) * 256ull);
        device const uchar4* p1 = (device const uchar4*)(fp8_base + p.codes_off + uint64_t(r1) * 256ull);
        device const uchar4* p2 = (device const uchar4*)(fp8_base + p.codes_off + uint64_t(r2) * 256ull);
        device const uchar4* p3 = (device const uchar4*)(fp8_base + p.codes_off + uint64_t(r3) * 256ull);

        const uchar4 w0a = p0[lane], w0b = p0[lane + 32u];
        const uchar4 w1a = p1[lane], w1b = p1[lane + 32u];
        const uchar4 w2a = p2[lane], w2b = p2[lane + 32u];
        const uchar4 w3a = p3[lane], w3b = p3[lane + 32u];

        const float a0 = dot(float4(kE4M3FnLut[w0a.x], kE4M3FnLut[w0a.y], kE4M3FnLut[w0a.z], kE4M3FnLut[w0a.w]), x0)
                       + dot(float4(kE4M3FnLut[w0b.x], kE4M3FnLut[w0b.y], kE4M3FnLut[w0b.z], kE4M3FnLut[w0b.w]), x1);
        const float a1 = dot(float4(kE4M3FnLut[w1a.x], kE4M3FnLut[w1a.y], kE4M3FnLut[w1a.z], kE4M3FnLut[w1a.w]), x0)
                       + dot(float4(kE4M3FnLut[w1b.x], kE4M3FnLut[w1b.y], kE4M3FnLut[w1b.z], kE4M3FnLut[w1b.w]), x1);
        const float a2 = dot(float4(kE4M3FnLut[w2a.x], kE4M3FnLut[w2a.y], kE4M3FnLut[w2a.z], kE4M3FnLut[w2a.w]), x0)
                       + dot(float4(kE4M3FnLut[w2b.x], kE4M3FnLut[w2b.y], kE4M3FnLut[w2b.z], kE4M3FnLut[w2b.w]), x1);
        const float a3 = dot(float4(kE4M3FnLut[w3a.x], kE4M3FnLut[w3a.y], kE4M3FnLut[w3a.z], kE4M3FnLut[w3a.w]), x0)
                       + dot(float4(kE4M3FnLut[w3b.x], kE4M3FnLut[w3b.y], kE4M3FnLut[w3b.z], kE4M3FnLut[w3b.w]), x1);

        const float s0 = simd_sum(a0);
        const float s1 = simd_sum(a1);
        const float s2 = simd_sum(a2);
        const float s3 = simd_sum(a3);
        if (lane == 0u) {
            sum = fma(xn[r0], sigmoid_f32(s0 * bf16_to_f32(scales[r0])), sum);
            sum = fma(xn[r1], sigmoid_f32(s1 * bf16_to_f32(scales[r1])), sum);
            sum = fma(xn[r2], sigmoid_f32(s2 * bf16_to_f32(scales[r2])), sum);
            sum = fma(xn[r3], sigmoid_f32(s3 * bf16_to_f32(scales[r3])), sum);
        }
    } else {
        const uint n4 = p.cols >> 2;
        for (uint c = 0u; c < p.hc; ++c) {
            const uint row = c * p.n_embd + d;
            device const uchar4* w4 = (device const uchar4*)(fp8_base + p.codes_off + uint64_t(row) * p.cols);
            float acc = 0.0f;
            for (uint j = lane; j < n4; j += 32u) {
                const uchar4 wv = w4[j];
                acc += dot(float4(kE4M3FnLut[wv.x], kE4M3FnLut[wv.y], kE4M3FnLut[wv.z], kE4M3FnLut[wv.w]), x4[j]);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                const float g = acc * bf16_to_f32(scales[row]);
                sum = fma(xn[row], sigmoid_f32(g), sum);
            }
        }
    }

    if (lane == 0u) {
        mixed[d] = sum / float(p.hc);
    }
}

// Fuses hc_gr_write + next half-layer hc_rms_norm_streams into ONE register-resident pass!
// Eliminates 79 dispatches/tok and 79x R[8192] DRAM re-reads!
// Dispatch: grid = (hc, 1, 1), threadgroup = (256, 1, 1)
kernel void hc_write_norm_fused(
    device float*       R          [[buffer(0)]],
    device const float* block_out  [[buffer(1)]],
    device const float* inject     [[buffer(2)]],
    device const uchar* dense_base [[buffer(3)]],
    device float*       xn         [[buffer(4)]],
    constant HcParams&  p          [[buffer(5)]],
    uint                c          [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                lane       [[thread_index_in_simdgroup]],
    uint                sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[8];
    const uint base = c * p.n_embd;
    device const float* gamma = (device const float*)(dense_base + p.norm_off) + base;
    const float w = 2.0f * sigmoid_f32(inject[c] / float(p.hc));

    if (p.n_embd <= 2048u) {
        float vals[8];
        float ss = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            const uint d = tid + k * 256u;
            if (d < p.n_embd) {
                const float v = fma(block_out[d], w, R[base + d]);
                R[base + d] = v;
                vals[k] = v;
                ss = fma(v, v, ss);
            }
        }
        ss = simd_sum(ss);
        if (lane == 0u) partials[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < 8u) ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        const float scale = rsqrt(tot / float(p.n_embd) + p.eps);

        for (uint k = 0u; k < 8u; ++k) {
            const uint d = tid + k * 256u;
            if (d < p.n_embd) {
                xn[base + d] = vals[k] * scale * gamma[d];
            }
        }
    } else {
        float ss = 0.0f;
        for (uint d = tid; d < p.n_embd; d += 256u) {
            const float v = fma(block_out[d], w, R[base + d]);
            R[base + d] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) partials[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < 8u) ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        const float scale = rsqrt(tot / float(p.n_embd) + p.eps);

        for (uint d = tid; d < p.n_embd; d += 256u) {
            xn[base + d] = R[base + d] * scale * gamma[d];
        }
    }
}
