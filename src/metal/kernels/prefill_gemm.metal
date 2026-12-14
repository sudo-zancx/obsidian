#include "common.metal"
#include <metal_simdgroup_matrix>

// ============================================================================
// Apple Silicon Batched Prefill & Speculative Verify Kernels
// Uses hardware simdgroup_matrix (8x8 MMA) for 10-20x prefill & verify speedup
// ============================================================================

struct BatchedGemmParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t T;      // batch tokens (e.g. 8 for verify, 32..64 for prefill)
    uint32_t K;      // input dim
    uint32_t N;      // output dim
    float    post_scale;
    uint32_t apply_silu;
};

// Tiled 32x32x32 simdgroup_matrix INT8 Batched GEMM: Y[T, N] = (X[T, K] @ W[N, K]^T) * scales[N]
// Dispatch: grid = ((N + 31)/32, (T + 31)/32, 1), threadgroup = (128, 1, 1) (4 simdgroups = 2x2)
kernel void gemm_i8_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[32 * 32]; // [32 tokens x 32 K]
    threadgroup half  Bs[32 * 32]; // [32 K x 32 N]
    threadgroup float Cs[32 * 32]; // [32 tokens x 32 N]

    const uint n0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;

    const uint sg_row = (sg >> 1) * 16u; // 0 or 16 (tokens)
    const uint sg_col = (sg & 1u) * 16u; // 0 or 16 (outputs)

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const int8_t* W = (device const int8_t*)(sec_base + p.codes_off);
    device const float*  S = (device const float*)(sec_base + p.scales_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        // Cooperative load: 128 threads load 32x32 = 1024 elements (8 per thread)
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gt = t0 + r;
            const uint gk = k0 + c;
            As[r * 32u + c] = (gt < p.T && gk < p.K) ? half(X[uint64_t(gt) * p.K + gk]) : half(0.0h);

            const uint gn = n0 + r;
            const int8_t wq = (gn < p.N && gk < p.K) ? W[uint64_t(gn) * p.K + gk] : int8_t(0);
            Bs[c * 32u + r] = half(wq);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            simdgroup_load(a_frag[0], &As[(sg_row + 0u) * 32u + kk], 32);
            simdgroup_load(a_frag[1], &As[(sg_row + 8u) * 32u + kk], 32);
            simdgroup_load(b_frag[0], &Bs[kk * 32u + (sg_col + 0u)], 32);
            simdgroup_load(b_frag[1], &Bs[kk * 32u + (sg_col + 8u)], 32);

            simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators to threadgroup memory, apply per-row INT8 scale, write to Y
    simdgroup_store(acc[0][0], &Cs[(sg_row + 0u) * 32u + (sg_col + 0u)], 32);
    simdgroup_store(acc[0][1], &Cs[(sg_row + 0u) * 32u + (sg_col + 8u)], 32);
    simdgroup_store(acc[1][0], &Cs[(sg_row + 8u) * 32u + (sg_col + 0u)], 32);
    simdgroup_store(acc[1][1], &Cs[(sg_row + 8u) * 32u + (sg_col + 8u)], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            Y[uint64_t(gt) * p.N + gn] = Cs[r * 32u + c] * S[gn];
        }
    }
}

// Tiled 32x32x32 simdgroup_matrix FP8 E4M3FN Batched GEMM (for HC down/up across T tokens!)
kernel void gemm_fp8_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[32 * 32];
    threadgroup half  Bs[32 * 32];
    threadgroup float Cs[32 * 32];

    const uint n0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_row = (sg >> 1) * 16u;
    const uint sg_col = (sg & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uchar*    W = sec_base + p.codes_off;
    device const uint16_t* S = (device const uint16_t*)(sec_base + p.scales_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gt = t0 + r;
            const uint gk = k0 + c;
            As[r * 32u + c] = (gt < p.T && gk < p.K) ? half(X[uint64_t(gt) * p.K + gk]) : half(0.0h);

            const uint gn = n0 + r;
            float wv = (gn < p.N && gk < p.K) ? e4m3fn_to_f32(W[uint64_t(gn) * p.K + gk]) : 0.0f;
            Bs[c * 32u + r] = half(wv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[2], b_frag[2];
            simdgroup_load(a_frag[0], &As[(sg_row + 0u) * 32u + kk], 32);
            simdgroup_load(a_frag[1], &As[(sg_row + 8u) * 32u + kk], 32);
            simdgroup_load(b_frag[0], &Bs[kk * 32u + (sg_col + 0u)], 32);
            simdgroup_load(b_frag[1], &Bs[kk * 32u + (sg_col + 8u)], 32);

            simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &Cs[(sg_row + 0u) * 32u + (sg_col + 0u)], 32);
    simdgroup_store(acc[0][1], &Cs[(sg_row + 0u) * 32u + (sg_col + 8u)], 32);
    simdgroup_store(acc[1][0], &Cs[(sg_row + 8u) * 32u + (sg_col + 0u)], 32);
    simdgroup_store(acc[1][1], &Cs[(sg_row + 8u) * 32u + (sg_col + 8u)], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            float v = Cs[r * 32u + c] * bf16_to_f32(S[gn]) * p.post_scale;
            if (p.apply_silu != 0u) v = silu_f32(v);
            Y[uint64_t(gt) * p.N + gn] = v;
        }
    }
}

// Tiled 32x32x32 simdgroup_matrix BF16 Batched GEMM (for router, HC inject, PLE key/val, indexer proj!)
kernel void gemm_bf16_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[32 * 32];
    threadgroup half  Bs[32 * 32];
    threadgroup float Cs[32 * 32];

    const uint n0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_row = (sg >> 1) * 16u;
    const uint sg_col = (sg & 1u) * 16u;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint16_t* W = (device const uint16_t*)(sec_base + p.codes_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gt = t0 + r;
            const uint gk = k0 + c;
            As[r * 32u + c] = (gt < p.T && gk < p.K) ? half(X[uint64_t(gt) * p.K + gk]) : half(0.0h);

            const uint gn = n0 + r;
            float wv = (gn < p.N && gk < p.K) ? bf16_to_f32(W[uint64_t(gn) * p.K + gk]) : 0.0f;
            Bs[c * 32u + r] = half(wv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_frag[2], b_frag[2];
            simdgroup_load(a_frag[0], &As[(sg_row + 0u) * 32u + kk], 32);
            simdgroup_load(a_frag[1], &As[(sg_row + 8u) * 32u + kk], 32);
            simdgroup_load(b_frag[0], &Bs[kk * 32u + (sg_col + 0u)], 32);
            simdgroup_load(b_frag[1], &Bs[kk * 32u + (sg_col + 8u)], 32);

            simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &Cs[(sg_row + 0u) * 32u + (sg_col + 0u)], 32);
    simdgroup_store(acc[0][1], &Cs[(sg_row + 0u) * 32u + (sg_col + 8u)], 32);
    simdgroup_store(acc[1][0], &Cs[(sg_row + 8u) * 32u + (sg_col + 0u)], 32);
    simdgroup_store(acc[1][1], &Cs[(sg_row + 8u) * 32u + (sg_col + 8u)], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            Y[uint64_t(gt) * p.N + gn] = Cs[r * 32u + c];
        }
    }
}

// Batched Q8_0 Token Embedding Broadcast across T tokens & 4 HC streams
// Dispatch: grid = (H/32, T, 1), threadgroup = (32, 1, 1)
struct BatchedEmbedParams {
    uint32_t T;
    uint32_t n_embd;
    uint32_t hc;
};

kernel void embed_q8_0_batched(
    device const uchar*          embd_base [[buffer(0)]],
    device const int32_t*        token_ids [[buffer(1)]],
    device float*                R_batch   [[buffer(2)]], // [T, hc * n_embd]
    constant BatchedEmbedParams& p         [[buffer(3)]],
    uint2                        tgid      [[threadgroup_position_in_grid]],
    uint                         lane      [[thread_index_in_simdgroup]])
{
    const uint blk_i = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T) return;

    const uint tok = uint(token_ids[t]);
    const uint nb_per_row = p.n_embd / 32u;
    const uint64_t off = (uint64_t(tok) * nb_per_row + blk_i) * 34u;
    device const BlockQ8_0* blk = (device const BlockQ8_0*)(embd_base + off);
    const float v = float(blk->d) * float(blk->qs[lane]);
    const uint d = blk_i * 32u + lane;

    const uint64_t row_base = uint64_t(t) * (p.hc * p.n_embd);
    for (uint c = 0u; c < p.hc; ++c) {
        R_batch[row_base + c * p.n_embd + d] = v;
    }
}

// Batched HC RMSNorm across [T, hc, n_embd]
// Dispatch: grid = (hc, T, 1), threadgroup = (256, 1, 1)
struct BatchedHcParams {
    uint64_t norm_off;
    uint32_t T;
    uint32_t n_embd;
    uint32_t hc;
    float    eps;
};

kernel void hc_rms_norm_batched(
    device const float*       R_batch    [[buffer(0)]],
    device const uchar*       dense_base [[buffer(1)]],
    device float*             xn_batch   [[buffer(2)]],
    constant BatchedHcParams& p          [[buffer(3)]],
    uint2                     tgid       [[threadgroup_position_in_grid]],
    uint                      tid        [[thread_index_in_threadgroup]],
    uint                      lane       [[thread_index_in_simdgroup]],
    uint                      sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[8];
    const uint c = tgid.x;
    const uint t = tgid.y;
    if (c >= p.hc || t >= p.T) return;

    const uint64_t base = (uint64_t(t) * p.hc + c) * p.n_embd;
    device const float* src = R_batch + base;
    device float*       dst = xn_batch + base;
    device const float* gn  = (device const float*)(dense_base + p.norm_off) + c * p.n_embd;

    float ss = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const float v = src[d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? partials[lane] : 0.0f;
    tot = simd_sum(tot);
    const float scale = rsqrt(tot / float(p.n_embd) + p.eps);

    for (uint d = tid; d < p.n_embd; d += 256u) {
        dst[d] = src[d] * scale * gn[d];
    }
}

// Batched HC Pre-Gated Mix: mixed[t, d] = (1/4) * sum_c xn[t, c, d] * sigmoid(hc_gate[t, c, d])
// Dispatch: grid = (H/256, T, 1), threadgroup = (256, 1, 1)
kernel void hc_pre_gated_mix_batched(
    device const float*       xn_batch   [[buffer(0)]],
    device const float*       gate_batch [[buffer(1)]],
    device float*             mixed_b    [[buffer(2)]],
    constant BatchedHcParams& p          [[buffer(3)]],
    uint2                     gid        [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.n_embd || t >= p.T) return;

    const uint64_t hcd_off = uint64_t(t) * (p.hc * p.n_embd);
    float sum = 0.0f;
    for (uint c = 0u; c < p.hc; ++c) {
        const uint64_t idx = hcd_off + c * p.n_embd + d;
        sum = fma(xn_batch[idx], sigmoid_f32(gate_batch[idx]), sum);
    }
    mixed_b[uint64_t(t) * p.n_embd + d] = sum / float(p.hc);
}

// Batched HC Residual Write: R[t, c, d] += block_out[t, d] * (2 * sigmoid(inject[t, c] / 4))
// Dispatch: grid = ((hc*H)/256, T, 1), threadgroup = (256, 1, 1)
kernel void hc_gr_write_batched(
    device float*             R_batch   [[buffer(0)]],
    device const float*       bo_batch  [[buffer(1)]],
    device const float*       inj_batch [[buffer(2)]],
    constant BatchedHcParams& p         [[buffer(3)]],
    uint2                     gid       [[thread_position_in_grid]])
{
    const uint idx = gid.x;
    const uint t = gid.y;
    const uint hcd = p.hc * p.n_embd;
    if (idx >= hcd || t >= p.T) return;
    const uint c = idx / p.n_embd;
    const uint d = idx % p.n_embd;
    const float w = 2.0f * sigmoid_f32(inj_batch[uint64_t(t) * p.hc + c] / float(p.hc));
    R_batch[uint64_t(t) * hcd + idx] += bo_batch[uint64_t(t) * p.n_embd + d] * w;
}

// Batched Router Top-8 Softmax: 1 simdgroup per token t
// Dispatch: grid = (T, 1, 1), threadgroup = (32, 1, 1)
kernel void router_softmax_topk8_batched(
    device const float* logits_b  [[buffer(0)]], // [T, 256]
    device uint32_t*    top_ids_b [[buffer(1)]], // [T, 8]
    device float*       top_w_b   [[buffer(2)]], // [T, 8]
    uint                t         [[threadgroup_position_in_grid]],
    uint                lane      [[thread_index_in_simdgroup]])
{
    device const float* logits = logits_b + uint64_t(t) * 256u;
    device uint32_t*    top_ids = top_ids_b + uint64_t(t) * 8u;
    device float*       top_w   = top_w_b   + uint64_t(t) * 8u;

    float v[8];
    float mx = -INFINITY;
    for (uint i = 0u; i < 8u; ++i) {
        v[i] = logits[i * 32u + lane];
        mx = max(mx, v[i]);
    }
    mx = simd_max(mx);

    float s = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        v[i] = exp(v[i] - mx);
        s += v[i];
    }
    const float inv_s = 1.0f / simd_sum(s);
    for (uint i = 0u; i < 8u; ++i) v[i] *= inv_s;

    float picked_sum = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        float best_p = -1.0f;
        uint  best_i = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            if (v[i] > best_p) {
                best_p = v[i];
                best_i = i * 32u + lane;
            }
        }
        const float gmax = simd_max(best_p);
        uint cand = (best_p == gmax) ? best_i : 0xFFFFFFFFu;
        const uint win = simd_min(cand);
        if (lane == 0u) {
            top_ids[k] = win;
            top_w[k]   = gmax;
            picked_sum += gmax;
        }
        if ((win & 31u) == lane) v[win >> 5] = -2.0f;
    }
    if (lane == 0u && picked_sum > 0.0f) {
        const float inv = 1.0f / picked_sum;
        for (uint k = 0u; k < 8u; ++k) top_w[k] *= inv;
    }
}

// Batched SwiGLU in-place across [T, width]
kernel void swiglu_batched(
    device float*       gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    uint                gid  [[thread_position_in_grid]])
{
    gate[gid] = silu_f32(gate[gid]) * up[gid];
}

// Batched Shared Expert Scalar Gate across T tokens
// Dispatch: grid = (T, 1, 1), threadgroup = (256, 1, 1)
struct BatchedSharedGateParams {
    uint64_t w_off;
    uint32_t T;
    uint32_t n_embd;
};

kernel void shared_expert_gate_batched(
    device const float*             mixed_b    [[buffer(0)]],
    device const uchar*             dense_base [[buffer(1)]],
    device float*                   shexp_b    [[buffer(2)]],
    constant BatchedSharedGateParams& p        [[buffer(3)]],
    uint                            t          [[threadgroup_position_in_grid]],
    uint                            tid        [[thread_index_in_threadgroup]],
    uint                            lane       [[thread_index_in_simdgroup]],
    uint                            sg         [[simdgroup_index_in_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float partials[8];
    device const uint16_t* w = (device const uint16_t*)(dense_base + p.w_off);
    device const float* m = mixed_b + uint64_t(t) * p.n_embd;
    device float* out = shexp_b + uint64_t(t) * p.n_embd;

    float acc = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        acc = fma(bf16_to_f32(w[d]), m[d], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) partials[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? partials[lane] : 0.0f;
    tot = simd_sum(tot);
    const float g = sigmoid_f32(tot);
    for (uint d = tid; d < p.n_embd; d += 256u) out[d] *= g;
}

// Batched Routed NVFP4 Experts Gate+Up+SwiGLU (grid = (n_ff/4, k_experts, T), tg = (128,1,1))
struct BatchedMoeParams {
    uint64_t layer_off;
    uint64_t blob_bytes;
    uint32_t T;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t k_experts;
};

kernel void nvfp4_moe_batched_gu(
    device const uchar*        experts_base [[buffer(0)]],
    device const float*        mixed_b      [[buffer(1)]], // [T, 2048]
    device const uint32_t*     top_ids_b    [[buffer(2)]], // [T, 8]
    device float*              ff_act_b     [[buffer(3)]], // [T, 8, 512]
    constant BatchedMoeParams& p            [[buffer(4)]],
    uint3                      tgid         [[threadgroup_position_in_grid]],
    uint                       lane         [[thread_index_in_simdgroup]],
    uint                       sg           [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    const uint slot = tgid.y;
    const uint t = tgid.z;
    if (row >= p.n_ff || slot >= p.k_experts || t >= p.T) return;

    const uint exp_id = top_ids_b[uint64_t(t) * p.k_experts + slot];
    device const uchar* blob = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;

    const uint64_t gu_row_bytes   = uint64_t(p.n_embd / 64u) * 36u;
    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * gu_row_bytes;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * uint64_t(p.n_ff / 64u) * 36u;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);

    device const float* x = mixed_b + uint64_t(t) * p.n_embd;
    const float gv = nvfp4_dot_row_simd(blob + row * gu_row_bytes,                x, p.n_embd, lane) * trailer[0];
    const float uv = nvfp4_dot_row_simd(blob + gu_mat_bytes + row * gu_row_bytes, x, p.n_embd, lane) * trailer[1];
    if (lane == 0u) {
        ff_act_b[(uint64_t(t) * p.k_experts + slot) * p.n_ff + row] = silu_f32(gv) * uv;
    }
}

// Batched Routed NVFP4 Experts Down + Combine + Shared Expert (grid = (n_embd/4, T, 1), tg = (128,1,1))
kernel void nvfp4_moe_batched_down(
    device const uchar*        experts_base [[buffer(0)]],
    device const float*        ff_act_b     [[buffer(1)]], // [T, 8, 512]
    device const uint32_t*     top_ids_b    [[buffer(2)]], // [T, 8]
    device const float*        top_w_b      [[buffer(3)]], // [T, 8]
    device const float*        shexp_b      [[buffer(4)]], // [T, 2048]
    device float*              out_b        [[buffer(5)]], // [T, 2048]
    constant BatchedMoeParams& p            [[buffer(6)]],
    uint2                      tgid         [[threadgroup_position_in_grid]],
    uint                       lane         [[thread_index_in_simdgroup]],
    uint                       sg           [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    const uint t = tgid.y;
    if (row >= p.n_embd || t >= p.T) return;

    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * uint64_t(p.n_embd / 64u) * 36u;
    const uint64_t down_row_bytes = uint64_t(p.n_ff / 64u) * 36u;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * down_row_bytes;

    float combined = (lane == 0u) ? shexp_b[uint64_t(t) * p.n_embd + row] : 0.0f;
    for (uint slot = 0u; slot < p.k_experts; ++slot) {
        const uint exp_id = top_ids_b[uint64_t(t) * p.k_experts + slot];
        device const uchar* blob = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
        device const float* trailer = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
        device const float* act = ff_act_b + (uint64_t(t) * p.k_experts + slot) * p.n_ff;

        const float dv = nvfp4_dot_row_simd(blob + 2u * gu_mat_bytes + row * down_row_bytes, act, p.n_ff, lane) * trailer[2];
        if (lane == 0u) {
            combined = fma(top_w_b[uint64_t(t) * p.k_experts + slot], dv, combined);
        }
    }
    if (lane == 0u) {
        out_b[uint64_t(t) * p.n_embd + row] = combined;
    }
}

// Copy DFlash2 target-layer hidden state tap into contiguous tap buffer
struct TapCopyParams {
    uint32_t T;
    uint32_t n_embd;
    uint32_t tap_slot;
    uint32_t n_targets;
};

kernel void copy_tap_rows_batched(
    device const float*     mixed_b [[buffer(0)]],
    device float*           taps_b  [[buffer(1)]],
    constant TapCopyParams& p       [[buffer(2)]],
    uint2                   gid     [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.n_embd || t >= p.T) return;
    taps_b[(uint64_t(t) * p.n_targets + p.tap_slot) * p.n_embd + d] = mixed_b[uint64_t(t) * p.n_embd + d];
}
