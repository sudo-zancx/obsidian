#include "common.metal"

// ============================================================================
// DFlash2 Parallel Block-8 Speculative Drafter Metal Kernels
// Supports Q8_0 and BF16 drafter projections, dynamic conv2, and causal GQA
// ============================================================================

struct DflashGemmParams {
    uint64_t w_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
};

// Batched Q8_0 GEMM for DFlash2 drafter (4 rows per threadgroup, 128 threads, grid = ((N+3)/4, T, 1))
kernel void dflash2_gemm_q8_0(
    device const uchar*        df_base [[buffer(0)]],
    device const float*        X       [[buffer(1)]],
    device float*              Y       [[buffer(2)]],
    constant DflashGemmParams& p       [[buffer(3)]],
    uint2                      tgid    [[threadgroup_position_in_grid]],
    uint                       lane    [[thread_index_in_simdgroup]],
    uint                       sg      [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    const uint t   = tgid.y;
    if (row >= p.N || t >= p.T) return;

    const uint nb = p.K / 32u;
    const uint64_t row_bytes = uint64_t(nb) * 34u;
    device const uchar* wrow = df_base + p.w_off + uint64_t(row) * row_bytes;
    device const float* xt   = X + uint64_t(t) * p.K;

    float acc = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const BlockQ8_0* blk = (device const BlockQ8_0*)(wrow + b * 34u);
        const float d = float(blk->d);
        acc = fma(d * float(blk->qs[lane]), xt[b * 32u + lane], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        Y[uint64_t(t) * p.N + row] = acc;
    }
}

// DFlash2 Dynamic Causal Conv2:
// out[t, c] = (base[c] + dyn[t, d_off + c/group]) * x[t, c]
//           + (t > 0 ? (base[H+c] + dyn[t, d_off + groups + c/group]) * x[t-1, c] : 0)
struct DynConv2Params {
    uint64_t base_off;
    uint32_t T;
    uint32_t H;
    uint32_t group;
    uint32_t d_off;
    uint32_t add_mode;
};

kernel void dflash2_dyn_conv2(
    device const float*      x       [[buffer(0)]],
    device const float*      dyn     [[buffer(1)]],
    device const uchar*      df_base [[buffer(2)]],
    device float*            out     [[buffer(3)]],
    constant DynConv2Params& p       [[buffer(4)]],
    uint2                    gid     [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.H || t >= p.T) return;

    const uint groups = p.H / p.group;
    const uint g = c / p.group;
    const uint ld = 4u * groups;
    device const uint16_t* base = (device const uint16_t*)(df_base + p.base_off);
    device const float* dr = dyn + uint64_t(t) * ld + p.d_off;

    float acc = (bf16_to_f32(base[c]) + dr[g]) * x[uint64_t(t) * p.H + c];
    if (t > 0u) {
        acc = fma(bf16_to_f32(base[p.H + c]) + dr[groups + g], x[uint64_t(t - 1u) * p.H + c], acc);
    }
    if (p.add_mode != 0u) out[uint64_t(t) * p.H + c] += acc;
    else out[uint64_t(t) * p.H + c] = acc;
}

// DFlash2 Causal Sliding-Window GQA (head_dim = 128, 1 threadgroup per (head, t), 128 threads)
struct DflashGqaParams {
    int32_t  pos0;
    int32_t  min_pos;
    int32_t  window;
    int32_t  cap;
    uint32_t B;
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t causal;
    float    scale;
};

kernel void dflash2_gqa_window(
    device const float*       q        [[buffer(0)]], // [B, n_head * 128]
    device const half*        ring_k   [[buffer(1)]], // [cap, n_kv * 128]
    device const half*        ring_v   [[buffer(2)]], // [cap, n_kv * 128]
    device float*             attn_out [[buffer(3)]], // [B, n_head * 128]
    constant DflashGqaParams& p        [[buffer(4)]],
    uint2                     tgid     [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[4];
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_head || t >= p.B || tid >= 128u) return;

    const uint g_ratio = p.n_head / p.n_kv;
    const uint kvh = h / g_ratio;
    const uint aq = p.n_head * 128u;
    const uint kv = p.n_kv * 128u;
    const float qv = q[uint64_t(t) * aq + h * 128u + tid];

    const int hi = (p.causal != 0u) ? (p.pos0 + int(t) + 1) : (p.pos0 + int(p.B));
    const int lo = max(p.min_pos, (p.pos0 + int(t) + 1) - p.window);

    float acc = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int pos = lo; pos < hi; ++pos) {
        const uint slot = uint(pos % p.cap);
        const uint64_t off = uint64_t(slot) * kv + kvh * 128u + tid;
        const float kv_val = float(ring_k[off]);
        const float vv_val = float(ring_v[off]);

        float dp = simd_sum(qv * kv_val);
        if (lane == 0u) partials[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc = (partials[0] + partials[1] + partials[2] + partials[3]) * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float m_new = max(m_run, sc);
        const float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        const float beta  = exp(sc - m_new);
        acc   = fma(acc, alpha, vv_val * beta);
        l_run = fma(l_run, alpha, beta);
        m_run = m_new;
    }

    attn_out[uint64_t(t) * aq + h * 128u + tid] = (l_run > 0.0f) ? (acc / l_run) : 0.0f;
}
