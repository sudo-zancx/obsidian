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

// ============================================================================
// Grouped Expert Compaction + Hardware simdgroup_matrix MMA NVFP4 MoE
// Reads each active expert's NVFP4 weights ONCE across all tokens routed to it!
// ============================================================================

struct MoeBucketParams {
    uint32_t T;         // <= 32
    uint32_t k_experts; // 8
    uint32_t n_experts; // 256
};

// Compacts [T, 8] expert assignments into unique active expert buckets in 1 threadgroup (256 threads).
// Dispatch: grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void moe_build_expert_buckets(
    device const uint32_t*    top_ids_b      [[buffer(0)]], // [T * 8]
    device uint32_t*          n_active_out   [[buffer(1)]], // [1]
    device uint32_t*          active_experts [[buffer(2)]], // [256]
    device uint32_t*          bucket_offsets [[buffer(3)]], // [257]
    device uint32_t*          bucket_tokens  [[buffer(4)]], // [T * 8]
    device uint32_t*          bucket_slots   [[buffer(5)]], // [T * 8]
    constant MoeBucketParams& p              [[buffer(6)]],
    uint                      tid            [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint counts[256];
    threadgroup uint        starts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint        n_act;

    const uint total_assigns = p.T * p.k_experts;
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_assigns; i += 256u) {
        const uint e = top_ids_b[i];
        if (e < p.n_experts) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint active = 0u;
        uint off = 0u;
        for (uint e = 0u; e < p.n_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c > 0u) {
                active_experts[active] = e;
                bucket_offsets[active] = off;
                starts[e] = off;
                atomic_store_explicit(&cursors[e], off, memory_order_relaxed);
                off += c;
                active += 1u;
            } else {
                starts[e] = 0u;
                atomic_store_explicit(&cursors[e], 0u, memory_order_relaxed);
            }
        }
        bucket_offsets[active] = off;
        n_active_out[0] = active;
        n_act = active;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_assigns; i += 256u) {
        const uint e = top_ids_b[i];
        if (e < p.n_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            bucket_tokens[pos] = i / p.k_experts;
            bucket_slots[pos]  = i % p.k_experts;
        }
    }
}

// Grouped NVFP4 MoE Gate + Up + SwiGLU using simdgroup_matrix MMA!
// Each threadgroup handles 16 output rows (n0..n0+15) of 1 active expert `eb` across all `m` tokens in its bucket!
// Dispatch: grid = (n_ff / 16, min(256, T * k_experts), 1), threadgroup = (128, 1, 1)
kernel void nvfp4_moe_grouped_gu_mma(
    device const uchar*        experts_base   [[buffer(0)]],
    device const float*        mixed_b        [[buffer(1)]], // [T, 2048]
    device const uint32_t*     n_active_buf   [[buffer(2)]], // [1]
    device const uint32_t*     active_experts [[buffer(3)]], // [256]
    device const uint32_t*     bucket_offsets [[buffer(4)]], // [257]
    device const uint32_t*     bucket_tokens  [[buffer(5)]], // [T * 8]
    device const uint32_t*     bucket_slots   [[buffer(6)]], // [T * 8]
    device float*              ff_act_b       [[buffer(7)]], // [T, 8, 512]
    constant BatchedMoeParams& p              [[buffer(8)]],
    uint2                      tgid           [[threadgroup_position_in_grid]],
    uint                       tid            [[thread_index_in_threadgroup]],
    uint                       sg             [[simdgroup_index_in_threadgroup]])
{
    const uint eb = tgid.y;
    if (eb >= n_active_buf[0]) return;

    const uint n0 = tgid.x * 16u;
    const uint exp_id = active_experts[eb];
    const uint b_start = bucket_offsets[eb];
    const uint b_end   = bucket_offsets[eb + 1u];
    const uint m_tot   = b_end - b_start;

    const uint64_t gu_row_bytes   = uint64_t(p.n_embd >> 6) * 36u;
    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * gu_row_bytes;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * uint64_t(p.n_ff >> 6) * 36u;
    device const uchar* blob      = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_gate = trailer[0];
    const float s_up   = trailer[1];

    // Tile dimensions: 16 tokens x 16 output rows x 64 K per NVFP4 block (1 BlockNvfp4 = 64 elems!)
    threadgroup half  As[16 * 64];  // [16 tokens x 64 K]
    threadgroup half  Bg[64 * 16];  // [64 K x 16 N] gate
    threadgroup half  Bu[64 * 16];  // [64 K x 16 N] up
    threadgroup float Cg[16 * 16];
    threadgroup float Cu[16 * 16];

    // 4 simdgroups -> 2x2 layout over 16x16 output tile (sg_r = 0 or 8, sg_c = 0 or 8)
    const uint sg_r = (sg >> 1) * 8u;
    const uint sg_c = (sg & 1u) * 8u;

    for (uint m0 = 0u; m0 < m_tot; m0 += 16u) {
        const uint m_cur = min(16u, m_tot - m0);
        simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.n_embd; k0 += 64u) {
            const uint blk_i = k0 >> 6;
            // Load As[16][64] (1024 elems -> 8 per thread)
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                const uint r = idx >> 6;
                const uint c = idx & 63u;
                half v = half(0.0h);
                if (r < m_cur) {
                    const uint tok = bucket_tokens[b_start + m0 + r];
                    v = half(mixed_b[uint64_t(tok) * p.n_embd + k0 + c]);
                }
                As[idx] = v;
            }
            // Dequantize 16 rows x 64 K = 1024 elements of Gate and Up ONCE for all m_cur tokens!
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                const uint r = idx >> 6;  // 0..15 output row
                const uint c = idx & 63u; // 0..63 K lane inside BlockNvfp4
                const uint gn = n0 + r;
                half vg = half(0.0h), vu = half(0.0h);
                if (gn < p.n_ff) {
                    const uint sub = c >> 4;
                    const uint in_sub = c & 15u;
                    const uint bj = in_sub & 7u;
                    const bool hi = (in_sub >= 8u);
                    device const BlockNvfp4* bg_ptr = (device const BlockNvfp4*)(blob + uint64_t(gn) * gu_row_bytes + blk_i * 36u);
                    device const BlockNvfp4* bu_ptr = (device const BlockNvfp4*)(blob + gu_mat_bytes + uint64_t(gn) * gu_row_bytes + blk_i * 36u);
                    const uchar gb = bg_ptr->qs[sub * 8u + bj];
                    const uchar ub = bu_ptr->qs[sub * 8u + bj];
                    vg = half(ue4m3_half_to_f32(bg_ptr->d[sub]) * float(kValuesFp4[hi ? (gb >> 4) : (gb & 0x0Fu)]));
                    vu = half(ue4m3_half_to_f32(bu_ptr->d[sub]) * float(kValuesFp4[hi ? (ub >> 4) : (ub & 0x0Fu)]));
                }
                Bg[c * 16u + r] = vg;
                Bu[c * 16u + r] = vu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a_f, bg_f, bu_f;
                simdgroup_load(a_f,  &As[sg_r * 64u + kk], 64);
                simdgroup_load(bg_f, &Bg[kk * 16u + sg_c], 16);
                simdgroup_load(bu_f, &Bu[kk * 16u + sg_c], 16);
                simdgroup_multiply_accumulate(acc_g, a_f, bg_f, acc_g);
                simdgroup_multiply_accumulate(acc_u, a_f, bu_f, acc_u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc_g, &Cg[sg_r * 16u + sg_c], 16);
        simdgroup_store(acc_u, &Cu[sg_r * 16u + sg_c], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint r = idx >> 4;
            const uint c = idx & 15u;
            const uint gn = n0 + c;
            if (r < m_cur && gn < p.n_ff) {
                const uint tok  = bucket_tokens[b_start + m0 + r];
                const uint slot = bucket_slots[b_start + m0 + r];
                const float gv = Cg[idx] * s_gate;
                const float uv = Cu[idx] * s_up;
                ff_act_b[(uint64_t(tok) * p.k_experts + slot) * p.n_ff + gn] = silu_f32(gv) * uv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grouped NVFP4 MoE Down projection using simdgroup_matrix MMA!
// Writes per-(token, slot) output to exp_parts_b[(tok * 8 + slot) * n_embd + gn].
// Dispatch: grid = (n_embd / 16, min(256, T * k_experts), 1), threadgroup = (128, 1, 1)
kernel void nvfp4_moe_grouped_down_mma(
    device const uchar*        experts_base   [[buffer(0)]],
    device const float*        ff_act_b       [[buffer(1)]], // [T, 8, 512]
    device const uint32_t*     n_active_buf   [[buffer(2)]], // [1]
    device const uint32_t*     active_experts [[buffer(3)]], // [256]
    device const uint32_t*     bucket_offsets [[buffer(4)]], // [257]
    device const uint32_t*     bucket_tokens  [[buffer(5)]], // [T * 8]
    device const uint32_t*     bucket_slots   [[buffer(6)]], // [T * 8]
    device float*              exp_parts_b    [[buffer(7)]], // [T, 8, 2048]
    constant BatchedMoeParams& p              [[buffer(8)]],
    uint2                      tgid           [[threadgroup_position_in_grid]],
    uint                       tid            [[thread_index_in_threadgroup]],
    uint                       sg             [[simdgroup_index_in_threadgroup]])
{
    const uint eb = tgid.y;
    if (eb >= n_active_buf[0]) return;

    const uint n0 = tgid.x * 16u;
    const uint exp_id = active_experts[eb];
    const uint b_start = bucket_offsets[eb];
    const uint b_end   = bucket_offsets[eb + 1u];
    const uint m_tot   = b_end - b_start;

    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * uint64_t(p.n_embd >> 6) * 36u;
    const uint64_t down_row_bytes = uint64_t(p.n_ff >> 6) * 36u;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * down_row_bytes;
    device const uchar* blob      = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_down = trailer[2];

    threadgroup half  As[16 * 64];
    threadgroup half  Bd[64 * 16];
    threadgroup float Cd[16 * 16];

    const uint sg_r = (sg >> 1) * 8u;
    const uint sg_c = (sg & 1u) * 8u;

    for (uint m0 = 0u; m0 < m_tot; m0 += 16u) {
        const uint m_cur = min(16u, m_tot - m0);
        simdgroup_float8x8 acc_d = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.n_ff; k0 += 64u) {
            const uint blk_i = k0 >> 6;
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                const uint r = idx >> 6;
                const uint c = idx & 63u;
                half v = half(0.0h);
                if (r < m_cur) {
                    const uint tok  = bucket_tokens[b_start + m0 + r];
                    const uint slot = bucket_slots[b_start + m0 + r];
                    v = half(ff_act_b[(uint64_t(tok) * p.k_experts + slot) * p.n_ff + k0 + c]);
                }
                As[idx] = v;
            }
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                const uint r = idx >> 6;
                const uint c = idx & 63u;
                const uint gn = n0 + r;
                half vd = half(0.0h);
                if (gn < p.n_embd) {
                    const uint sub = c >> 4;
                    const uint in_sub = c & 15u;
                    const uint bj = in_sub & 7u;
                    const bool hi = (in_sub >= 8u);
                    device const BlockNvfp4* bd_ptr = (device const BlockNvfp4*)(blob + 2u * gu_mat_bytes + uint64_t(gn) * down_row_bytes + blk_i * 36u);
                    const uchar db = bd_ptr->qs[sub * 8u + bj];
                    vd = half(ue4m3_half_to_f32(bd_ptr->d[sub]) * float(kValuesFp4[hi ? (db >> 4) : (db & 0x0Fu)]));
                }
                Bd[c * 16u + r] = vd;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a_f, bd_f;
                simdgroup_load(a_f,  &As[sg_r * 64u + kk], 64);
                simdgroup_load(bd_f, &Bd[kk * 16u + sg_c], 16);
                simdgroup_multiply_accumulate(acc_d, a_f, bd_f, acc_d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc_d, &Cd[sg_r * 16u + sg_c], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint r = idx >> 4;
            const uint c = idx & 15u;
            const uint gn = n0 + c;
            if (r < m_cur && gn < p.n_embd) {
                const uint tok  = bucket_tokens[b_start + m0 + r];
                const uint slot = bucket_slots[b_start + m0 + r];
                exp_parts_b[(uint64_t(tok) * p.k_experts + slot) * p.n_embd + gn] = Cd[idx] * s_down;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Weighted router combine + shared expert residual across [T, n_embd]
// Dispatch: grid = (n_embd / 256, T, 1), threadgroup = (256, 1, 1)
kernel void moe_combine_batched(
    device const float*        exp_parts_b [[buffer(0)]], // [T, 8, 2048]
    device const float*        top_w_b     [[buffer(1)]], // [T, 8]
    device const float*        shexp_b     [[buffer(2)]], // [T, 2048]
    device float*              out_b       [[buffer(3)]], // [T, 2048]
    constant BatchedMoeParams& p           [[buffer(4)]],
    uint2                      gid         [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.n_embd || t >= p.T) return;

    float acc = shexp_b[uint64_t(t) * p.n_embd + d];
    for (uint s = 0u; s < p.k_experts; ++s) {
        acc = fma(top_w_b[uint64_t(t) * p.k_experts + s],
                  exp_parts_b[(uint64_t(t) * p.k_experts + s) * p.n_embd + d],
                  acc);
    }
    out_b[uint64_t(t) * p.n_embd + d] = acc;
}
