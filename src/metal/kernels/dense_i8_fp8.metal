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
// 4 simdgroups (4 rows) per threadgroup; unrolled 2x char4 (8 elements/iter/lane)
// Dispatch: grid = ((n_out + 3) / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void gemv_i8_row(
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

    device const char4*  w4 = (device const char4*)(sec_base + p.codes_off + uint64_t(row) * p.n_in);
    device const float4* x4 = (device const float4*)x;
    const uint n4 = p.n_in >> 2;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint j = lane;
    for (; j + 32u < n4; j += 64u) {
        char4 w0 = w4[j];
        float4 x0 = x4[j];
        char4 w1 = w4[j + 32u];
        float4 x1 = x4[j + 32u];
        acc0 = fma(float(w0.x), x0.x, acc0);
        acc0 = fma(float(w0.y), x0.y, acc0);
        acc0 = fma(float(w0.z), x0.z, acc0);
        acc0 = fma(float(w0.w), x0.w, acc0);
        acc1 = fma(float(w1.x), x1.x, acc1);
        acc1 = fma(float(w1.y), x1.y, acc1);
        acc1 = fma(float(w1.z), x1.z, acc1);
        acc1 = fma(float(w1.w), x1.w, acc1);
    }
    if (j < n4) {
        char4 w0 = w4[j];
        float4 x0 = x4[j];
        acc0 = fma(float(w0.x), x0.x, acc0);
        acc0 = fma(float(w0.y), x0.y, acc0);
        acc0 = fma(float(w0.z), x0.z, acc0);
        acc0 = fma(float(w0.w), x0.w, acc0);
    }
    float acc = simd_sum(acc0 + acc1);
    if (lane == 0u) {
        device const float* scales = (device const float*)(sec_base + p.scales_off);
        y[row] = acc * scales[row];
    }
}

// Multi-token INT8 GEMV (T = 2..8): loads W ONCE and multiplies across all T tokens in registers!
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

    device const char4* w4 = (device const char4*)(sec_base + p.codes_off + uint64_t(row) * p.K);
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint j = lane; j < n4; j += 32u) {
        char4 wv = w4[j];
        float4 wf = float4(wv);
        for (uint t = 0u; t < T; ++t) {
            float4 xv = ((device const float4*)(X + uint64_t(t) * p.K))[j];
            acc[t] += dot(wf, xv);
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
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint j = lane; j < n4; j += 32u) {
        ushort4 wv = w4[j];
        float4 wf = float4(bf16_to_f32(wv.x), bf16_to_f32(wv.y), bf16_to_f32(wv.z), bf16_to_f32(wv.w));
        for (uint t = 0u; t < T; ++t) {
            float4 xv = ((device const float4*)(X + uint64_t(t) * p.K))[j];
            acc[t] += dot(wf, xv);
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
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint j = lane; j < n4; j += 32u) {
        uchar4 wv = w4[j];
        float4 wf = float4(kE4M3FnLut[wv.x], kE4M3FnLut[wv.y], kE4M3FnLut[wv.z], kE4M3FnLut[wv.w]);
        for (uint t = 0u; t < T; ++t) {
            float4 xv = ((device const float4*)(X + uint64_t(t) * p.K))[j];
            acc[t] += dot(wf, xv);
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

// Fused Shared Expert Gate + Up + SwiGLU for T = 1..8 (reads X ONCE, zero shexp_up write, zero extra dispatch!)
// Dispatch: grid = (N, 1, 1), threadgroup = (128, 1, 1) (512 TGs -> 100% 32-core occupancy!)
struct FusedShexpParams {
    uint64_t g_codes_off;
    uint64_t g_scales_off;
    uint64_t u_codes_off;
    uint64_t u_scales_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
};

kernel void shexp_gate_up_swiglu_i8(
    device const uchar*        sec_base [[buffer(0)]],
    device const float*        X        [[buffer(1)]],
    device float*              Y        [[buffer(2)]],
    constant FusedShexpParams& p        [[buffer(3)]],
    uint                       row      [[threadgroup_position_in_grid]],
    uint                       tid      [[thread_index_in_threadgroup]],
    uint                       lane     [[thread_index_in_simdgroup]],
    uint                       sg       [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.N) return;
    threadgroup float p_g[4][8];
    threadgroup float p_u[4][8];

    device const char4* wg4 = (device const char4*)(sec_base + p.g_codes_off + uint64_t(row) * p.K);
    device const char4* wu4 = (device const char4*)(sec_base + p.u_codes_off + uint64_t(row) * p.K);
    const uint n4 = p.K >> 2;
    const uint T = p.T;

    float ga[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float ua[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint j = tid; j < n4; j += 128u) {
        const float4 gf = float4(wg4[j]);
        const float4 uf = float4(wu4[j]);
        for (uint t = 0u; t < T; ++t) {
            const float4 xv = ((device const float4*)(X + uint64_t(t) * p.K))[j];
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
