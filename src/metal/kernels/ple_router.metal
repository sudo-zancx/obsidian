#include "common.metal"

// ============================================================================
// Embedding Gather (Q8_0), Layer-1 PLE Dilated Conv1D Block,
// Warp-Level MoE Router (256 -> top-8), and Shared Expert SwiGLU + Scalar Gate
// ============================================================================

// Q8_0 token embedding gather + broadcast across 4 HC streams R[0..3]
// Dispatch: grid = (2048 / 32, 1, 1) = (64, 1, 1), threadgroup = (32, 1, 1)
struct EmbedParams {
    uint32_t token_id;
    uint32_t n_embd; // 2048
    uint32_t hc;     // 4
};

kernel void embed_q8_0_broadcast(
    device const uchar*  embd_table [[buffer(0)]],
    device float*        R_out      [[buffer(1)]],
    constant EmbedParams& p         [[buffer(2)]],
    uint                 bid        [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]])
{
    const uint nb = p.n_embd / 32u;
    const uint64_t row_off = uint64_t(p.token_id) * nb * 34u;
    device const BlockQ8_0* blk = (device const BlockQ8_0*)(embd_table + row_off + bid * 34u);
    const float v = float(blk->d) * float(blk->qs[tid]);
    const uint d = bid * 32u + tid;
    for (uint c = 0u; c < p.hc; ++c) {
        R_out[c * p.n_embd + d] = v;
    }
}

// PLE Layer-1 Postops Part 1: per-stream RMSNorm(key), RMSNorm(R), gate[h], gated[h,d], RMSNorm(gated)
// Dispatch: grid = (4, 1, 1), threadgroup = (256, 1, 1)
struct PleParams {
    uint64_t norm_key_off;
    uint64_t norm_query_off;
    uint64_t norm_conv_off;
    uint64_t conv1d_off;
    uint32_t n_embd; // 2048
    uint32_t hc;     // 4
    float    eps;    // 1e-6
};

kernel void ple_norm_gate(
    device const float* ple_key    [[buffer(0)]], // [4 * 2048]
    device const float* ple_val    [[buffer(1)]], // [2048]
    device const float* R          [[buffer(2)]], // [4 * 2048]
    device const uchar* dense_base [[buffer(3)]],
    device float*       ple_gated  [[buffer(4)]], // [4 * 2048]
    device float*       ple_norm   [[buffer(5)]], // [4 * 2048]
    constant PleParams& p          [[buffer(6)]],
    uint                h          [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                lane       [[thread_index_in_simdgroup]],
    uint                sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float p0[8], p1[8], p2[8];
    const uint base = h * p.n_embd;
    device const float* nk = (device const float*)(dense_base + p.norm_key_off) + base;
    device const float* nq = (device const float*)(dense_base + p.norm_query_off) + base;
    device const float* nc = (device const float*)(dense_base + p.norm_conv_off) + base;

    float ssk = 0.0f, ssq = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        float kv = ple_key[base + d];
        float qv = R[base + d];
        ssk = fma(kv, kv, ssk);
        ssq = fma(qv, qv, ssq);
    }
    ssk = simd_sum(ssk); ssq = simd_sum(ssq);
    if (lane == 0u) { p0[sg] = ssk; p1[sg] = ssq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tk = simd_sum((lane < 8u) ? p0[lane] : 0.0f);
    float tq = simd_sum((lane < 8u) ? p1[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sk = rsqrt(tk / float(p.n_embd) + p.eps);
    const float sq = rsqrt(tq / float(p.n_embd) + p.eps);

    float dot_kq = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        float k_n = ple_key[base + d] * sk * nk[d];
        float q_n = R[base + d]       * sq * nq[d];
        dot_kq = fma(k_n, q_n, dot_kq);
    }
    dot_kq = simd_sum(dot_kq);
    if (lane == 0u) p2[sg] = dot_kq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_dot = simd_sum((lane < 8u) ? p2[lane] : 0.0f);
    const float sc  = tot_dot * rsqrt(float(p.n_embd));
    const float mag = sqrt(max(fabs(sc), 1e-6f));
    const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
    const float g   = sigmoid_f32(sgn * mag);

    float ssg = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        float gv = ple_val[d] * g;
        ple_gated[base + d] = gv;
        ssg = fma(gv, gv, ssg);
    }
    ssg = simd_sum(ssg);
    if (lane == 0u) p0[sg] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tg_ss = simd_sum((lane < 8u) ? p0[lane] : 0.0f);
    const float s_conv = rsqrt(tg_ss / float(p.n_embd) + p.eps);

    for (uint d = tid; d < p.n_embd; d += 256u) {
        ple_norm[base + d] = ple_gated[base + d] * s_conv * nc[d];
    }
}

// PLE Layer-1 Postops Part 2: dilated causal conv1d (t-9, t-6, t-3, t) + residual update + history shift
// Dispatch: grid = (8192 / 256, 1, 1) = (32, 1, 1), threadgroup = (256, 1, 1)
kernel void ple_conv_residual_shift(
    device float*       R          [[buffer(0)]], // [8192]
    device const float* ple_gated  [[buffer(1)]], // [8192]
    device const float* ple_norm   [[buffer(2)]], // [8192]
    device float*       ple_hist   [[buffer(3)]], // [8192 * 9]
    device const uchar* dense_base [[buffer(4)]],
    constant PleParams& p          [[buffer(5)]],
    uint                c          [[thread_position_in_grid]])
{
    const uint total = p.hc * p.n_embd;
    if (c >= total) return;
    device const half* cw = (device const half*)(dense_base + p.conv1d_off);
    device float* col = ple_hist + c * 9u;

    const float xn = ple_norm[c];
    float sum = col[0] * float(cw[c * 4u + 0u])
              + col[3] * float(cw[c * 4u + 1u])
              + col[6] * float(cw[c * 4u + 2u])
              + xn     * float(cw[c * 4u + 3u]);

    R[c] += ple_gated[c] + silu_f32(sum);

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) col[r] = col[r + 1u];
    col[8] = xn;
}

// MoE Router: 1 simdgroup (32 lanes x 8 experts/lane = 256 experts!)
// Softmax over all 256 -> top-8 descending (tie by lower index) -> renorm!
// Dispatch: grid = (1, 1, 1), threadgroup = (32, 1, 1)
kernel void router_softmax_topk8(
    device const float* logits  [[buffer(0)]], // [256]
    device int32_t*     top_ids [[buffer(1)]], // [8]
    device float*       top_w   [[buffer(2)]], // [8]
    uint                lane    [[thread_index_in_simdgroup]])
{
    float vals[8];
    float lmax = -INFINITY;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        vals[i] = logits[lane + i * 32u];
        lmax = max(lmax, vals[i]);
    }
    const float gmax = simd_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        vals[i] = exp(vals[i] - gmax);
        lsum += vals[i];
    }
    const float inv_sum = 1.0f / simd_sum(lsum);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

    float sel_w = 0.0f;
    int32_t sel_id = 0;
    float sel_sum = 0.0f;

    for (uint rank = 0u; rank < 8u; ++rank) {
        float best_v = -INFINITY;
        int32_t best_e = 256;
        int best_i = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t eid = int32_t(lane + uint(i) * 32u);
            if (vals[i] > best_v || (vals[i] == best_v && eid < best_e)) {
                best_v = vals[i];
                best_e = eid;
                best_i = i;
            }
        }
        const float g_best = simd_max(best_v);
        const int32_t cand_e = (best_v == g_best) ? best_e : 256;
        const int32_t win_e = simd_min(cand_e);
        if (best_e == win_e && best_i >= 0) {
            vals[best_i] = -INFINITY;
        }
        if (lane == rank) {
            sel_w = g_best;
            sel_id = win_e;
        }
        sel_sum += g_best;
    }

    const float inv_sel = 1.0f / max(sel_sum, 6.103515625e-5f);
    if (lane < 8u) {
        top_ids[lane] = sel_id;
        top_w[lane]   = sel_w * inv_sel;
    }
}

// Elementwise SwiGLU for Shared Expert: gate[i] = silu(gate[i]) * up[i]
// Dispatch: grid = (512 / 256, 1, 1), threadgroup = (256, 1, 1)
kernel void swiglu_inplace(
    device float*       gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    uint                i    [[thread_position_in_grid]])
{
    gate[i] = silu_f32(gate[i]) * up[i];
}

// Shared expert scalar BF16 gate: shared_out[d] *= sigmoid(dot(w_shexp_gate, x))
// Dispatch: grid = (1, 1, 1), threadgroup = (256, 1, 1)
struct SharedGateParams {
    uint64_t w_off;
    uint32_t n_embd; // 2048
};

kernel void shared_expert_scalar_gate(
    device const float*        x          [[buffer(0)]],
    device const uchar*        dense_base [[buffer(1)]],
    device float*              shared_out [[buffer(2)]],
    constant SharedGateParams& p          [[buffer(3)]],
    uint                       tid        [[thread_index_in_threadgroup]],
    uint                       lane       [[thread_index_in_simdgroup]],
    uint                       sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[8];
    device const ushort* w = (device const ushort*)(dense_base + p.w_off);
    float acc = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        acc = fma(bf16_to_f32(w[d]), x[d], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) partials[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum((lane < 8u) ? partials[lane] : 0.0f);
    const float g = sigmoid_f32(tot);
    for (uint d = tid; d < p.n_embd; d += 256u) {
        shared_out[d] *= g;
    }
}
