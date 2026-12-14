#include "common.metal"

// ============================================================================
// Dense INT8 (dense_i8 & head_i8), BF16, and FP8 E4M3FN Hyper-Connection Kernels
// ============================================================================

struct GemvParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t n_in;
    uint32_t n_out;
};

// INT8 row-major [n_out, n_in] + FP32 [n_out] scales -> FP32 [n_out]
// Coalesced char4 / float4 loads across 32-lane simdgroup; 4 simdgroups (rows) per threadgroup!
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

    device const char4* w4 = (device const char4*)(sec_base + p.codes_off + uint64_t(row) * p.n_in);
    device const float4* x4 = (device const float4*)x;
    const uint n4 = p.n_in >> 2;

    float acc = 0.0f;
    for (uint j = lane; j < n4; j += 32u) {
        char4 wv = w4[j];
        float4 xv = x4[j];
        acc = fma(float(wv.x), xv.x, acc);
        acc = fma(float(wv.y), xv.y, acc);
        acc = fma(float(wv.z), xv.z, acc);
        acc = fma(float(wv.w), xv.w, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        device const float* scales = (device const float*)(sec_base + p.scales_off);
        y[row] = acc * scales[row];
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

// FP8 E4M3FN row-major [rows, cols] + BF16 [rows] scales -> FP32 [rows] (with optional post-scale & SiLU)
struct Fp8GemvParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t cols;
    uint32_t rows;
    float    post_scale;
    uint32_t apply_silu;
};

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

    float acc = 0.0f;
    for (uint j = lane; j < n4; j += 32u) {
        uchar4 wv = w4[j];
        float4 xv = x4[j];
        acc = fma(e4m3fn_to_f32(wv.x), xv.x, acc);
        acc = fma(e4m3fn_to_f32(wv.y), xv.y, acc);
        acc = fma(e4m3fn_to_f32(wv.z), xv.z, acc);
        acc = fma(e4m3fn_to_f32(wv.w), xv.w, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        device const ushort* scales = (device const ushort*)(sec_base + p.scales_off);
        float v = acc * bf16_to_f32(scales[row]) * p.post_scale;
        if (p.apply_silu != 0u) v = silu_f32(v);
        y[row] = v;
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
