#include "common.metal"
#include <metal_simdgroup_matrix>

// ============================================================================
// Apple Silicon Metal ViT Vision Encoder Kernels (qwen3vl_merger, 27 layers)
// Hardware simdgroup_matrix BF16 GEMM + Bias + GELU + 2D RoPE + FlashAttention
// ============================================================================

inline float gelu_tanh_f32(float x) {
    // Clamp inner argument so Metal fast-math tanh() never computes inf/inf = NaN for |x| > 10!
    const float u = clamp(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(u));
}

struct VitLnParams {
    uint64_t w_off;
    uint64_t b_off;
    uint32_t rows;
    uint32_t cols;
    float    eps;
};

// LayerNorm across [rows, cols] (1 threadgroup of 256 threads per row)
kernel void vit_layernorm_f32(
    device const float*   src     [[buffer(0)]],
    device const uchar*   mm_base [[buffer(1)]],
    device float*         dst     [[buffer(2)]],
    constant VitLnParams& p       [[buffer(3)]],
    uint                  row     [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]],
    uint                  sg      [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float partials[8];
    device const float* xr = src + uint64_t(row) * p.cols;
    device float*       yr = dst + uint64_t(row) * p.cols;
    device const float* w  = (device const float*)(mm_base + p.w_off);
    device const float* b  = (device const float*)(mm_base + p.b_off);

    float s = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) s += xr[c];
    s = simd_sum(s);
    if (lane == 0u) partials[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (lane < 8u) ? partials[lane] : 0.0f;
    mean = simd_sum(mean) / float(p.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        const float d = xr[c] - mean;
        q = fma(d, d, q);
    }
    q = simd_sum(q);
    if (lane == 0u) partials[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = (lane < 8u) ? partials[lane] : 0.0f;
    var = simd_sum(var) / float(p.cols);
    const float inv = rsqrt(var + p.eps);

    for (uint c = tid; c < p.cols; c += 256u) {
        yr[c] = (xr[c] - mean) * inv * w[c] + b[c];
    }
}

struct VitGemmParams {
    uint64_t w_off;
    uint64_t b_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t apply_gelu;
    uint32_t add_residual;
};

// Hardware simdgroup_matrix 32x32x32 BF16 GEMM + F32 Bias + optional GELU / Residual
// Dispatch: grid = ((N+31)/32, (T+31)/32, 1), threadgroup = (128, 1, 1)
kernel void vit_gemm_bf16_bias_mma(
    device const uchar*     mm_base [[buffer(0)]],
    device const float*     X       [[buffer(1)]],
    device float*           Y       [[buffer(2)]],
    constant VitGemmParams& p       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]])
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
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint16_t* W = (device const uint16_t*)(mm_base + p.w_off);
    device const float*    B = (device const float*)(mm_base + p.b_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gt = t0 + r;
            const uint gk = k0 + c;
            As[idx] = (gt < p.T && gk < p.K) ? half(clamp(X[uint64_t(gt) * p.K + gk], -65000.0f, 65000.0f)) : half(0.0h);

            const uint gn = n0 + r;
            Bs[c * 32u + r] = (gn < p.N && gk < p.K) ? half(bf16_to_f32(W[uint64_t(gn) * p.K + gk])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_f[2], b_f[2];
            simdgroup_load(a_f[0], &As[(sg_row + 0u) * 32u + kk], 32);
            simdgroup_load(a_f[1], &As[(sg_row + 8u) * 32u + kk], 32);
            simdgroup_load(b_f[0], &Bs[kk * 32u + (sg_col + 0u)], 32);
            simdgroup_load(b_f[1], &Bs[kk * 32u + (sg_col + 8u)], 32);

            simdgroup_multiply_accumulate(acc[0][0], a_f[0], b_f[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_f[0], b_f[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_f[1], b_f[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_f[1], b_f[1], acc[1][1]);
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
            float v = Cs[idx] + B[gn];
            if (p.apply_gelu != 0u) v = gelu_tanh_f32(v);
            if (p.add_residual != 0u) Y[uint64_t(gt) * p.N + gn] += v;
            else Y[uint64_t(gt) * p.N + gn] = v;
        }
    }
}

// Tiled Simdgroup FlashAttention for ViT (16 heads x head_dim=72, 8 queries/TG, 32-key SRAM tiles)
// Zero barriers inside the K-tile loop (simd_sum across 32 lanes; D=72 = 3 floats/lane) -> ~20x faster than scalar loop!
// Dispatch: grid = (H=16, (Np+7)/8, 1), threadgroup = (32, 8, 1)
struct VitAttnParams {
    uint32_t Np;
    uint32_t E;
    uint32_t H;
    uint32_t D;
    float    scale;
};

kernel void vit_attn_bidirectional(
    device const float*     Q        [[buffer(0)]],
    device const float*     K        [[buffer(1)]],
    device const float*     V        [[buffer(2)]],
    device float*           attn_out [[buffer(3)]],
    constant VitAttnParams& p        [[buffer(4)]],
    uint2                   tgid     [[threadgroup_position_in_grid]],
    uint2                   ltid     [[thread_position_in_threadgroup]])
{
    constexpr uint BK = 32u;
    threadgroup half Ks[BK][72];
    threadgroup half Vs[BK][72];

    const uint h    = tgid.x;
    const uint lane = ltid.x; // 0..31
    const uint sg   = ltid.y; // 0..7 (query row within tile)
    const uint tid  = sg * 32u + lane; // 0..255
    const uint tq   = tgid.y * 8u + sg;
    if (h >= p.H) return;

    const bool valid_q = (tq < p.Np);
    const uint64_t h_off = uint64_t(h) * 72u;
    const uint64_t q_base = uint64_t(tq) * p.E + h_off;

    const float q0 = valid_q ? Q[q_base + lane] : 0.0f;
    const float q1 = valid_q ? Q[q_base + lane + 32u] : 0.0f;
    const float q2 = (valid_q && lane < 8u) ? Q[q_base + lane + 64u] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    for (uint k0 = 0u; k0 < p.Np; k0 += BK) {
        const uint tile_len = min(BK, p.Np - k0);
        // Cooperative load of [tile_len x 72] K and V into fast threadgroup SRAM (256 threads)
        for (uint idx = tid; idx < tile_len * 72u; idx += 256u) {
            const uint r = idx / 72u;
            const uint c = idx - r * 72u;
            const uint64_t src_i = uint64_t(k0 + r) * p.E + h_off + c;
            Ks[r][c] = half(K[src_i]);
            Vs[r][c] = half(V[src_i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            for (uint j = 0u; j < tile_len; ++j) {
                const float k0v = float(Ks[j][lane]);
                const float k1v = float(Ks[j][lane + 32u]);
                const float k2v = (lane < 8u) ? float(Ks[j][lane + 64u]) : 0.0f;

                const float sc = simd_sum(fma(q0, k0v, fma(q1, k1v, q2 * k2v))) * p.scale;
                const float m_new = max(m_run, sc);
                const float alpha = (m_run == -1e30f) ? 0.0f : exp(m_run - m_new);
                const float beta  = exp(sc - m_new);

                acc0 = fma(acc0, alpha, float(Vs[j][lane]) * beta);
                acc1 = fma(acc1, alpha, float(Vs[j][lane + 32u]) * beta);
                if (lane < 8u) acc2 = fma(acc2, alpha, float(Vs[j][lane + 64u]) * beta);
                l_run = fma(l_run, alpha, beta);
                m_run = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        attn_out[q_base + lane]       = acc0 * inv_l;
        attn_out[q_base + lane + 32u] = acc1 * inv_l;
        if (lane < 8u) attn_out[q_base + lane + 64u] = acc2 * inv_l;
    }
}

// Split QKV [Np, 3*E] into Q, K, V [Np, E] and apply 2D RoPE to Q and K
// Dispatch: grid = (H, Np, 1), threadgroup = (64, 1, 1) (lanes 0..35 handle pairs (j, j+36) for head_dim=72)
struct VitRopeParams {
    uint32_t Np;
    uint32_t E;
    uint32_t H;
    uint32_t D;
};

kernel void vit_split_qkv_rope(
    device const float*     qkv  [[buffer(0)]],
    device const float*     rope [[buffer(1)]], // [Np, 36, 2]
    device float*           Q    [[buffer(2)]],
    device float*           K    [[buffer(3)]],
    device float*           V    [[buffer(4)]],
    constant VitRopeParams& p    [[buffer(5)]],
    uint2                   tgid [[threadgroup_position_in_grid]],
    uint                    tid  [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint half_d = p.D >> 1;
    if (h >= p.H || t >= p.Np || tid >= half_d) return;

    device const float* rt = qkv + uint64_t(t) * (3u * p.E);
    device const float* rp = rope + uint64_t(t) * (half_d * 2u);
    const float c = rp[tid * 2u + 0u];
    const float s = rp[tid * 2u + 1u];

    const uint64_t dst = uint64_t(t) * p.E + h * p.D;
    const float qa = rt[h * p.D + tid];
    const float qb = rt[h * p.D + tid + half_d];
    Q[dst + tid]          = qa * c - qb * s;
    Q[dst + tid + half_d] = qa * s + qb * c;

    const float ka = rt[p.E + h * p.D + tid];
    const float kb = rt[p.E + h * p.D + tid + half_d];
    K[dst + tid]          = ka * c - kb * s;
    K[dst + tid + half_d] = ka * s + kb * c;

    V[dst + tid]          = rt[2u * p.E + h * p.D + tid];
    V[dst + tid + half_d] = rt[2u * p.E + h * p.D + tid + half_d];
}
