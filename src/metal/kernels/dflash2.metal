#include "common.metal"
#include <metal_simdgroup_matrix>

// ============================================================================
// DFlash2 Parallel Block-8 Speculative Drafter Metal Kernels (Apple Silicon)
// Full GPU execution: Q8_0/BF16 GEMM, RMSNorm, Dynamic Conv2, RoPE + Ring KV,
// Causal Sliding-Window GQA, Head INT8 Shortlist Top-16, and Candidate Walk!
// ============================================================================

struct DflashGemmParams {
    uint64_t w_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
};

// Batched Q8_0 GEMM for DFlash2 (4 rows per threadgroup, 128 threads, grid = ((N+3)/4, T, 1))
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

// Batched BF16 GEMM for DFlash2 (conv_a, conv_f, sel_h, or BF16 projections)
// grid = ((N+3)/4, T, 1), threadgroup = (128, 1, 1)
kernel void dflash2_gemm_bf16(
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

    device const uint16_t* wrow = (device const uint16_t*)(df_base + p.w_off) + uint64_t(row) * p.K;
    device const float*    xt   = X + uint64_t(t) * p.K;

    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(bf16_to_f32(wrow[k]), xt[k], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        Y[uint64_t(t) * p.N + row] = acc;
    }
}

// Hardware simdgroup_matrix MMA Q8_0 GEMM for DFlash2 (BM=16, BN=32, BK=32, vectorized + bank-conflict-free!)
// Dispatch: grid = ((N+31)/32, (T+15)/16, 1), threadgroup = (128, 1, 1)
kernel void dflash2_gemm_q8_0_mma(
    device const uchar*        df_base [[buffer(0)]],
    device const float*        X       [[buffer(1)]],
    device float*              Y       [[buffer(2)]],
    constant DflashGemmParams& p       [[buffer(3)]],
    uint2                      tgid    [[threadgroup_position_in_grid]],
    uint                       tid     [[thread_index_in_threadgroup]],
    uint                       sg      [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[16 * 40];
    threadgroup half  Bs[32 * 40];
    threadgroup float Cs[16 * 32];

    const uint n0 = tgid.x * 32u;
    const uint t0 = tgid.y * 16u;
    const uint sg_col = sg * 8u;

    simdgroup_float8x8 acc[2];
    acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint nb = p.K >> 5;
    const uint64_t row_bytes = uint64_t(nb) * 34u;
    device const uchar* w_base = df_base + p.w_off;

    const uint vr = tid >> 3;         // 0..15
    const uint vc = (tid & 7u) << 2;  // 0,4,...,28

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint blk_idx = k0 >> 5;
        const uint gk = k0 + vc;
        // 128 threads load 16x32 = 128 float4 vectors (1 vector/thread!)
        {
            const uint gt = t0 + vr;
            float4 xv = (gt < p.T && gk + 3u < p.K)
                ? *((device const float4*)(X + uint64_t(gt) * p.K + gk))
                : float4(0.0f);
            As[vr * 40u + vc + 0u] = half(xv.x);
            As[vr * 40u + vc + 1u] = half(xv.y);
            As[vr * 40u + vc + 2u] = half(xv.z);
            As[vr * 40u + vc + 3u] = half(xv.w);
        }
        // 128 threads load 32x32 Q8_0 as 256 char4 vectors (2 vectors/thread!)
        #pragma unroll
        for (uint half_r = 0u; half_r < 32u; half_r += 16u) {
            const uint r = vr + half_r;
            const uint gn = n0 + r;
            half4 wv = half4(0.0h);
            if (gn < p.N && gk + 3u < p.K) {
                device const uchar* bp = w_base + uint64_t(gn) * row_bytes + blk_idx * 34u;
                const half d = *((device const half*)bp);
                const char4 q4 = *((device const char4*)(bp + 2u + vc));
                wv = d * half4(q4);
            }
            Bs[(vc + 0u) * 40u + r] = wv.x;
            Bs[(vc + 1u) * 40u + r] = wv.y;
            Bs[(vc + 2u) * 40u + r] = wv.z;
            Bs[(vc + 3u) * 40u + r] = wv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0;
            simdgroup_load(a0, &As[0u * 40u + kk], 40);
            simdgroup_load(a1, &As[8u * 40u + kk], 40);
            simdgroup_load(b0, &Bs[kk * 40u + sg_col], 40);
            simdgroup_multiply_accumulate(acc[0], a0, b0, acc[0]);
            simdgroup_multiply_accumulate(acc[1], a1, b0, acc[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0], &Cs[0u * 32u + sg_col], 32);
    simdgroup_store(acc[1], &Cs[8u * 32u + sg_col], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            Y[uint64_t(gt) * p.N + gn] = Cs[idx];
        }
    }
}

// Hardware simdgroup_matrix MMA BF16 GEMM for DFlash2 (BM=16, BN=32, BK=32, vectorized + bank-conflict-free!)
// Dispatch: grid = ((N+31)/32, (T+15)/16, 1), threadgroup = (128, 1, 1)
kernel void dflash2_gemm_bf16_mma(
    device const uchar*        df_base [[buffer(0)]],
    device const float*        X       [[buffer(1)]],
    device float*              Y       [[buffer(2)]],
    constant DflashGemmParams& p       [[buffer(3)]],
    uint2                      tgid    [[threadgroup_position_in_grid]],
    uint                       tid     [[thread_index_in_threadgroup]],
    uint                       sg      [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[16 * 40];
    threadgroup half  Bs[32 * 40];
    threadgroup float Cs[16 * 32];

    const uint n0 = tgid.x * 32u;
    const uint t0 = tgid.y * 16u;
    const uint sg_col = sg * 8u;

    simdgroup_float8x8 acc[2];
    acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint16_t* W = (device const uint16_t*)(df_base + p.w_off);
    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 2;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint gk = k0 + vc;
        {
            const uint gt = t0 + vr;
            float4 xv = (gt < p.T && gk + 3u < p.K)
                ? *((device const float4*)(X + uint64_t(gt) * p.K + gk))
                : float4(0.0f);
            As[vr * 40u + vc + 0u] = half(xv.x);
            As[vr * 40u + vc + 1u] = half(xv.y);
            As[vr * 40u + vc + 2u] = half(xv.z);
            As[vr * 40u + vc + 3u] = half(xv.w);
        }
        #pragma unroll
        for (uint half_r = 0u; half_r < 32u; half_r += 16u) {
            const uint r = vr + half_r;
            const uint gn = n0 + r;
            ushort4 wv = (gn < p.N && gk + 3u < p.K)
                ? *((device const ushort4*)(W + uint64_t(gn) * p.K + gk))
                : ushort4(0);
            Bs[(vc + 0u) * 40u + r] = half(bf16_to_f32(wv.x));
            Bs[(vc + 1u) * 40u + r] = half(bf16_to_f32(wv.y));
            Bs[(vc + 2u) * 40u + r] = half(bf16_to_f32(wv.z));
            Bs[(vc + 3u) * 40u + r] = half(bf16_to_f32(wv.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0;
            simdgroup_load(a0, &As[0u * 40u + kk], 40);
            simdgroup_load(a1, &As[8u * 40u + kk], 40);
            simdgroup_load(b0, &Bs[kk * 40u + sg_col], 40);
            simdgroup_multiply_accumulate(acc[0], a0, b0, acc[0]);
            simdgroup_multiply_accumulate(acc[1], a1, b0, acc[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0], &Cs[0u * 32u + sg_col], 32);
    simdgroup_store(acc[1], &Cs[8u * 32u + sg_col], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            Y[uint64_t(gt) * p.N + gn] = Cs[idx];
        }
    }
}

// Dedicated BM=8, BN=32, BK=32 Q8_0 & BF16 MMA kernels for DFlash2 block-8 draft (zero wasted rows!)
kernel void dflash2_gemm_q8_0_t8(
    device const uchar*        df_base [[buffer(0)]],
    device const float*        X       [[buffer(1)]],
    device float*              Y       [[buffer(2)]],
    constant DflashGemmParams& p       [[buffer(3)]],
    uint2                      tgid    [[threadgroup_position_in_grid]],
    uint                       tid     [[thread_index_in_threadgroup]],
    uint                       sg      [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[8  * 40];
    threadgroup half  Bs[32 * 40];
    threadgroup float Cs[8  * 32];

    const uint n0 = tgid.x * 32u;
    const uint sg_col = sg * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint nb = p.K >> 5;
    const uint64_t row_bytes = uint64_t(nb) * 34u;
    device const uchar* w_base = df_base + p.w_off;
    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 2;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint blk_idx = k0 >> 5;
        const uint gk = k0 + vc;
        if (vr < 8u) {
            float4 xv = (vr < p.T && gk + 3u < p.K)
                ? *((device const float4*)(X + uint64_t(vr) * p.K + gk))
                : float4(0.0f);
            As[vr * 40u + vc + 0u] = half(xv.x);
            As[vr * 40u + vc + 1u] = half(xv.y);
            As[vr * 40u + vc + 2u] = half(xv.z);
            As[vr * 40u + vc + 3u] = half(xv.w);
        }
        #pragma unroll
        for (uint half_r = 0u; half_r < 32u; half_r += 16u) {
            const uint r = vr + half_r;
            const uint gn = n0 + r;
            half4 wv = half4(0.0h);
            if (gn < p.N && gk + 3u < p.K) {
                device const uchar* bp = w_base + uint64_t(gn) * row_bytes + blk_idx * 34u;
                const half d = *((device const half*)bp);
                const char4 q4 = *((device const char4*)(bp + 2u + vc));
                wv = d * half4(q4);
            }
            Bs[(vc + 0u) * 40u + r] = wv.x;
            Bs[(vc + 1u) * 40u + r] = wv.y;
            Bs[(vc + 2u) * 40u + r] = wv.z;
            Bs[(vc + 3u) * 40u + r] = wv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_f, b_f;
            simdgroup_load(a_f, &As[kk], 40);
            simdgroup_load(b_f, &Bs[kk * 40u + sg_col], 40);
            simdgroup_multiply_accumulate(acc, a_f, b_f, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &Cs[sg_col], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gn = n0 + c;
        if (r < p.T && gn < p.N) Y[uint64_t(r) * p.N + gn] = Cs[idx];
    }
}

kernel void dflash2_gemm_bf16_t8(
    device const uchar*        df_base [[buffer(0)]],
    device const float*        X       [[buffer(1)]],
    device float*              Y       [[buffer(2)]],
    constant DflashGemmParams& p       [[buffer(3)]],
    uint2                      tgid    [[threadgroup_position_in_grid]],
    uint                       tid     [[thread_index_in_threadgroup]],
    uint                       sg      [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[8  * 40];
    threadgroup half  Bs[32 * 40];
    threadgroup float Cs[8  * 32];

    const uint n0 = tgid.x * 32u;
    const uint sg_col = sg * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint16_t* W = (device const uint16_t*)(df_base + p.w_off);
    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 2;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint gk = k0 + vc;
        if (vr < 8u) {
            float4 xv = (vr < p.T && gk + 3u < p.K)
                ? *((device const float4*)(X + uint64_t(vr) * p.K + gk))
                : float4(0.0f);
            As[vr * 40u + vc + 0u] = half(xv.x);
            As[vr * 40u + vc + 1u] = half(xv.y);
            As[vr * 40u + vc + 2u] = half(xv.z);
            As[vr * 40u + vc + 3u] = half(xv.w);
        }
        #pragma unroll
        for (uint half_r = 0u; half_r < 32u; half_r += 16u) {
            const uint r = vr + half_r;
            const uint gn = n0 + r;
            ushort4 wv = (gn < p.N && gk + 3u < p.K)
                ? *((device const ushort4*)(W + uint64_t(gn) * p.K + gk))
                : ushort4(0);
            Bs[(vc + 0u) * 40u + r] = half(bf16_to_f32(wv.x));
            Bs[(vc + 1u) * 40u + r] = half(bf16_to_f32(wv.y));
            Bs[(vc + 2u) * 40u + r] = half(bf16_to_f32(wv.z));
            Bs[(vc + 3u) * 40u + r] = half(bf16_to_f32(wv.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a_f, b_f;
            simdgroup_load(a_f, &As[kk], 40);
            simdgroup_load(b_f, &Bs[kk * 40u + sg_col], 40);
            simdgroup_multiply_accumulate(acc, a_f, b_f, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &Cs[sg_col], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gn = n0 + c;
        if (r < p.T && gn < p.N) Y[uint64_t(r) * p.N + gn] = Cs[idx];
    }
}

// DFlash2 Embed Block: row 0 = Q8_0(anchor), rows 1..B-1 = Q8_0(mask_id)
// grid = (n_embd / 32, B, 1), threadgroup = (32, 1, 1)
struct DflashEmbedParams {
    uint32_t anchor_id;
    uint32_t mask_id;
    uint32_t n_embd;
    uint32_t B;
};

kernel void dflash2_embed_block(
    device const uchar*         embd_base [[buffer(0)]],
    device float*               x_out     [[buffer(1)]],
    constant DflashEmbedParams& p         [[buffer(2)]],
    uint2                       tgid      [[threadgroup_position_in_grid]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    const uint blk_i = tgid.x;
    const uint t = tgid.y;
    if (t >= p.B) return;

    const uint tok = (t == 0u) ? p.anchor_id : p.mask_id;
    const uint nb_per_row = p.n_embd / 32u;
    const uint64_t off = (uint64_t(tok) * nb_per_row + blk_i) * 34u;
    device const BlockQ8_0* blk = (device const BlockQ8_0*)(embd_base + off);
    x_out[uint64_t(t) * p.n_embd + blk_i * 32u + lane] = float(blk->d) * float(blk->qs[lane]);
}

// DFlash2 RMSNorm with raw BF16 weights (NO +1)
// grid = (T, 1, 1), threadgroup = (256, 1, 1)
struct DflashNormParams {
    uint64_t w_off;
    uint32_t T;
    uint32_t N;
    float    eps;
};

kernel void dflash2_rms_norm_bf16(
    device const float*        src     [[buffer(0)]],
    device const uchar*        df_base [[buffer(1)]],
    device float*              dst     [[buffer(2)]],
    constant DflashNormParams& p       [[buffer(3)]],
    uint                       t       [[threadgroup_position_in_grid]],
    uint                       tid     [[thread_index_in_threadgroup]],
    uint                       lane    [[thread_index_in_simdgroup]],
    uint                       sg      [[simdgroup_index_in_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float partials[8];
    device const float*    xt = src + uint64_t(t) * p.N;
    device float*          ot = dst + uint64_t(t) * p.N;
    device const uint16_t* w  = (device const uint16_t*)(df_base + p.w_off);

    float ss = 0.0f;
    for (uint i = tid; i < p.N; i += 256u) {
        const float v = xt[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? partials[lane] : 0.0f;
    tot = simd_sum(tot);
    const float inv = rsqrt(tot / float(p.N) + p.eps);

    for (uint i = tid; i < p.N; i += 256u) {
        ot[i] = xt[i] * inv * bf16_to_f32(w[i]);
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

// DFlash2 Q/K BF16 RMSNorm + NeoX RoPE (head_dim=128) + Circular Ring KV Write
// grid = (n_head + n_kv, T, 1), threadgroup = (128, 1, 1)
// When n_head == 0 (commit), only writes K and V into ring!
struct DflashQkRopeParams {
    uint64_t q_norm_off;
    uint64_t k_norm_off;
    int32_t  pos0;
    int32_t  cap;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_kv;
    float    theta;
    float    eps;
};

kernel void dflash2_qk_rope_ring(
    device float*               q       [[buffer(0)]],
    device const float*         k       [[buffer(1)]],
    device const float*         v       [[buffer(2)]],
    device const uchar*         df_base [[buffer(3)]],
    device half*                ring_k  [[buffer(4)]],
    device half*                ring_v  [[buffer(5)]],
    constant DflashQkRopeParams& p      [[buffer(6)]],
    uint2                       tgid    [[threadgroup_position_in_grid]],
    uint                        d       [[thread_index_in_threadgroup]],
    uint                        lane    [[thread_index_in_simdgroup]],
    uint                        sg      [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[128];
    threadgroup float partials[4];

    const uint j = tgid.x;
    const uint t = tgid.y;
    if (t >= p.T || d >= 128u) return;

    const bool is_q = (j < p.n_head);
    const uint h = is_q ? j : (j - p.n_head);
    if (!is_q && h >= p.n_kv) return;

    const uint aq = p.n_head * 128u;
    const uint kv = p.n_kv * 128u;

    const float x = is_q ? q[uint64_t(t) * aq + h * 128u + d]
                         : k[uint64_t(t) * kv + h * 128u + d];

    float ss = simd_sum(x * x);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = partials[0] + partials[1] + partials[2] + partials[3];
    const float inv = rsqrt(tot / 128.0f + p.eps);

    device const uint16_t* nw = (device const uint16_t*)(df_base + (is_q ? p.q_norm_off : p.k_norm_off));
    buf[d] = x * inv * bf16_to_f32(nw[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NeoX half-split RoPE across all 128 dims (half = 64)
    const uint pair = d & 63u;
    const float inv_freq = pow(p.theta, -2.0f * float(pair) / 128.0f);
    const float ang = float(p.pos0 + int(t)) * inv_freq;
    const float c = cos(ang);
    const float s = sin(ang);
    const float a = buf[pair];
    const float b = buf[pair + 64u];
    const float y = (d < 64u) ? (a * c - b * s) : (a * s + b * c);

    if (is_q) {
        q[uint64_t(t) * aq + h * 128u + d] = y;
    } else {
        const uint slot = uint((p.pos0 + int(t)) % p.cap);
        const uint64_t dst_off = uint64_t(slot) * kv + h * 128u + d;
        ring_k[dst_off] = half(y);
        ring_v[dst_off] = half(v[uint64_t(t) * kv + h * 128u + d]);
    }
}

// DFlash2 Causal Sliding-Window GQA (head_dim = 128, grid = (n_head, B, 1), tg = (128, 1, 1))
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
    device const float*       q        [[buffer(0)]],
    device const half*        ring_k   [[buffer(1)]],
    device const half*        ring_v   [[buffer(2)]],
    device float*             attn_out [[buffer(3)]],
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

// ============================================================================
// GPU Head INT8 Shortlist Top-16 Log-Probabilities + Rank-256 Candidate Walk
// ============================================================================

struct DflashHeadParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t D1;          // block - 1 (7)
    uint32_t n_embd;      // 2048
    uint32_t n_vocab;     // active shortlist size (e.g. 106,056) or full 248,320
    uint32_t use_list;    // 1 = index via active_vocab, 0 = 0..n_vocab-1
    uint32_t n_tiles;     // 256
};

struct PartialTop16 {
    float   max_v;
    float   sum_exp;
    int32_t ids[16];
    float   vals[16];
};

// Stage 1: grid = (n_tiles=256, D1=7, 1), threadgroup = (128, 1, 1) (4 simdgroups)
// Each simdgroup scans its strided slice of the tile's vocab rows, maintaining local top-16 + online lse.
kernel void dflash2_head_partial_topk16(
    device const uchar*       head_base    [[buffer(0)]],
    device const float*       x_fin        [[buffer(1)]], // [D1, 2048]
    device const uint32_t*    active_vocab [[buffer(2)]],
    device PartialTop16*      partials_out [[buffer(3)]], // [D1 * n_tiles]
    constant DflashHeadParams& p           [[buffer(4)]],
    uint2                     tgid         [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]],
    uint                      lane         [[thread_index_in_simdgroup]],
    uint                      sg           [[simdgroup_index_in_threadgroup]])
{
    // Zero register spill! Only lane 0 tracks top-16 in threadgroup memory (4 sg x 7 pos x 16 = 3.5 KiB!)
    // Reads lm_head INT8 weights ONCE across all D1<=7 draft positions!
    // Dispatch: grid = (n_tiles, 1, 1), threadgroup = (128, 1, 1)
    threadgroup float   tg_max[4][7];
    threadgroup float   tg_sum[4][7];
    threadgroup int32_t tg_ids[4][7][16];
    threadgroup float   tg_vals[4][7][16];
    threadgroup float   tg_minv[4][7];
    threadgroup uint    tg_mink[4][7];

    const uint tile = tgid.x;
    if (tile >= p.n_tiles) return;

    const uint per_tile = (p.n_vocab + p.n_tiles - 1u) / p.n_tiles;
    const uint i0 = tile * per_tile;
    const uint i1 = min(p.n_vocab, i0 + per_tile);
    const uint D1 = min(p.D1, 7u);

    if (lane == 0u) {
        for (uint d = 0u; d < D1; ++d) {
            tg_max[sg][d]  = -INFINITY;
            tg_sum[sg][d]  = 0.0f;
            tg_minv[sg][d] = -INFINITY;
            tg_mink[sg][d] = 0u;
            for (uint k = 0u; k < 16u; ++k) {
                tg_ids[sg][d][k]  = -1;
                tg_vals[sg][d][k] = -INFINITY;
            }
        }
    }

    device const int8_t* codes  = (device const int8_t*)(head_base + p.codes_off);
    device const float*  scales = (device const float*)(head_base + p.scales_off);
    const uint k4 = p.n_embd >> 2;

    for (uint idx = i0 + sg; idx < i1; idx += 4u) {
        const uint tok_id = (p.use_list != 0u) ? active_vocab[idx] : idx;
        device const char4* w4 = (device const char4*)(codes + uint64_t(tok_id) * p.n_embd);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f;
        device const float4* x0 = (device const float4*)(x_fin + 0u * p.n_embd);
        device const float4* x1 = (device const float4*)(x_fin + 1u * p.n_embd);
        device const float4* x2 = (device const float4*)(x_fin + 2u * p.n_embd);
        device const float4* x3 = (device const float4*)(x_fin + 3u * p.n_embd);
        device const float4* x4 = (device const float4*)(x_fin + 4u * p.n_embd);
        device const float4* x5 = (device const float4*)(x_fin + 5u * p.n_embd);
        device const float4* x6 = (device const float4*)(x_fin + 6u * p.n_embd);

        for (uint j = lane; j < k4; j += 32u) {
            const float4 wf = float4(w4[j]);
            if (D1 > 0u) acc0 += dot(wf, x0[j]);
            if (D1 > 1u) acc1 += dot(wf, x1[j]);
            if (D1 > 2u) acc2 += dot(wf, x2[j]);
            if (D1 > 3u) acc3 += dot(wf, x3[j]);
            if (D1 > 4u) acc4 += dot(wf, x4[j]);
            if (D1 > 5u) acc5 += dot(wf, x5[j]);
            if (D1 > 6u) acc6 += dot(wf, x6[j]);
        }
        const float sc = scales[tok_id];
        float lgs[7] = {
            simd_sum(acc0) * sc, simd_sum(acc1) * sc, simd_sum(acc2) * sc,
            simd_sum(acc3) * sc, simd_sum(acc4) * sc, simd_sum(acc5) * sc,
            simd_sum(acc6) * sc
        };
        if (lane == 0u) {
            for (uint d = 0u; d < D1; ++d) {
                const float lg = lgs[d];
                const float lm = tg_max[sg][d];
                if (lg > lm) {
                    if (lm > -INFINITY) tg_sum[sg][d] *= exp(lm - lg);
                    tg_max[sg][d] = lg;
                    tg_sum[sg][d] += 1.0f;
                } else {
                    tg_sum[sg][d] += exp(lg - lm);
                }
                if (lg > tg_minv[sg][d]) {
                    const uint mk = tg_mink[sg][d];
                    tg_ids[sg][d][mk]  = int32_t(tok_id);
                    tg_vals[sg][d][mk] = lg;
                    uint nk = 0u;
                    float nv = tg_vals[sg][d][0];
                    for (uint k = 1u; k < 16u; ++k) {
                        if (tg_vals[sg][d][k] < nv) { nv = tg_vals[sg][d][k]; nk = k; }
                    }
                    tg_minv[sg][d] = nv;
                    tg_mink[sg][d] = nk;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallelize merge across D1 threads (tid 0..D1-1) instead of single thread 0!
    if (tid < D1) {
        const uint d = tid;
        float gm = max(max(tg_max[0][d], tg_max[1][d]), max(tg_max[2][d], tg_max[3][d]));
        float gs = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_max[s][d] > -INFINITY) gs += tg_sum[s][d] * exp(tg_max[s][d] - gm);
        }
        int32_t mid[16];
        float   mval[16];
        for (uint k = 0u; k < 16u; ++k) { mid[k] = -1; mval[k] = -INFINITY; }
        for (uint s = 0u; s < 4u; ++s) {
            for (uint k = 0u; k < 16u; ++k) {
                const float v = tg_vals[s][d][k];
                const int32_t cid = tg_ids[s][d][k];
                if (cid < 0) continue;
                uint min_k = 0u;
                float min_v = mval[0];
                for (uint j = 1u; j < 16u; ++j) {
                    if (mval[j] < min_v) { min_v = mval[j]; min_k = j; }
                }
                if (v > min_v) { mid[min_k] = cid; mval[min_k] = v; }
            }
        }
        device PartialTop16& dst = partials_out[d * p.n_tiles + tile];
        dst.max_v   = gm;
        dst.sum_exp = gs;
        for (uint k = 0u; k < 16u; ++k) {
            dst.ids[k]  = mid[k];
            dst.vals[k] = mval[k];
        }
    }
}

// Stage 2: grid = (D1=7, 1, 1), threadgroup = (256, 1, 1)
// Merges all 256 tile partials into exact top-16 log-probabilities per draft position.
kernel void dflash2_head_merge_topk16(
    device const PartialTop16* partials_in [[buffer(0)]],
    device int32_t*            topk_ids    [[buffer(1)]], // [D1 * 16]
    device float*              topk_lp     [[buffer(2)]], // [D1 * 16]
    constant DflashHeadParams& p           [[buffer(3)]],
    uint                       row_p       [[threadgroup_position_in_grid]],
    uint                       tid         [[thread_index_in_threadgroup]],
    uint                       lane        [[thread_index_in_simdgroup]],
    uint                       sg          [[simdgroup_index_in_threadgroup]])
{
    if (row_p >= p.D1) return;
    threadgroup float red_m[8];
    threadgroup float red_s[8];

    device const PartialTop16* row_parts = partials_in + row_p * p.n_tiles;
    const float tm = (tid < p.n_tiles) ? row_parts[tid].max_v : -INFINITY;
    float sm = simd_max(tm);
    if (lane == 0u) red_m[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = (lane < 8u) ? red_m[lane] : -INFINITY;
    gm = simd_max(gm);

    const float ts = (tid < p.n_tiles && tm > -INFINITY) ? (row_parts[tid].sum_exp * exp(tm - gm)) : 0.0f;
    float ss = simd_sum(ts);
    if (lane == 0u) red_s[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gs = (lane < 8u) ? red_s[lane] : 0.0f;
    gs = simd_sum(gs);

    if (tid == 0u) {
        const float lse = gm + log(max(gs, 1e-30f));
        int32_t best_id[16];
        float   best_v[16];
        for (uint k = 0u; k < 16u; ++k) { best_id[k] = -1; best_v[k] = -INFINITY; }

        for (uint tile = 0u; tile < p.n_tiles; ++tile) {
            for (uint k = 0u; k < 16u; ++k) {
                const int32_t cid = row_parts[tile].ids[k];
                const float v = row_parts[tile].vals[k];
                if (cid < 0) continue;
                uint min_k = 0u;
                float min_v = best_v[0];
                for (uint j = 1u; j < 16u; ++j) {
                    if (best_v[j] < min_v) { min_v = best_v[j]; min_k = j; }
                }
                if (v > min_v) { best_id[min_k] = cid; best_v[min_k] = v; }
            }
        }
        // Sort descending
        for (uint i = 0u; i < 16u; ++i) {
            for (uint j = i + 1u; j < 16u; ++j) {
                if (best_v[j] > best_v[i]) {
                    float tv = best_v[i]; best_v[i] = best_v[j]; best_v[j] = tv;
                    int32_t ti = best_id[i]; best_id[i] = best_id[j]; best_id[j] = ti;
                }
            }
            topk_ids[row_p * 16u + i] = best_id[i];
            topk_lp[row_p * 16u + i]  = (best_id[i] >= 0) ? (best_v[i] - lse) : -INFINITY;
        }
    }
}

// Stage 3: Rank-256 Predecessor/Successor Bilinear Candidate Selector Walk
// grid = (1, 1, 1), threadgroup = (256, 1, 1) (rank = 256 -> 1 thread per rank dim!)
struct DflashWalkParams {
    uint64_t pred_off;
    uint64_t succ_off;
    int32_t  anchor;
    uint32_t D1;
    uint32_t top_k;
    uint32_t rank;
    uint32_t vocab_size;
};

kernel void dflash2_candidate_walk(
    device const int32_t*     topk_ids [[buffer(0)]], // [D1 * 16]
    device const float*       topk_lp  [[buffer(1)]], // [D1 * 16]
    device const float*       selh     [[buffer(2)]], // [D1 * rank]
    device const uchar*       df_base  [[buffer(3)]],
    device int32_t*           out_ids  [[buffer(4)]], // [D1]
    device float*             out_conf [[buffer(5)]], // [D1]
    constant DflashWalkParams& p       [[buffer(6)]],
    uint                      r        [[thread_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup float   partials[8];
    threadgroup float   scores[16];
    threadgroup int32_t prev_tg;

    device const uint16_t* pred_cb = (device const uint16_t*)(df_base + p.pred_off);
    device const uint16_t* succ_cb = (device const uint16_t*)(df_base + p.succ_off);

    if (r == 0u) prev_tg = p.anchor;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < p.D1; ++pos) {
        const int32_t prev = prev_tg;
        const float h_val = (r < p.rank) ? selh[pos * p.rank + r] : 0.0f;
        const float ph = (prev >= 0 && uint(prev) < p.vocab_size && r < p.rank)
                       ? (bf16_to_f32(pred_cb[uint64_t(prev) * p.rank + r]) * h_val)
                       : 0.0f;

        for (uint k = 0u; k < p.top_k; ++k) {
            const int32_t cand = topk_ids[pos * 16u + k];
            float term = 0.0f;
            if (cand >= 0 && uint(cand) < p.vocab_size && r < p.rank) {
                term = ph * bf16_to_f32(succ_cb[uint64_t(cand) * p.rank + r]);
            }
            float sum = simd_sum(term);
            if (lane == 0u) partials[sg] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (r == 0u) {
                float dot_v = partials[0] + partials[1] + partials[2] + partials[3]
                            + partials[4] + partials[5] + partials[6] + partials[7];
                scores[k] = (cand >= 0) ? (topk_lp[pos * 16u + k] + dot_v) : -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (r == 0u) {
            uint best_k = 0u;
            float best_s = -INFINITY;
            for (uint k = 0u; k < p.top_k; ++k) {
                if (scores[k] > best_s) { best_s = scores[k]; best_k = k; }
            }
            float z = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) {
                if (scores[k] > -INFINITY) z += exp(scores[k] - best_s);
            }
            const int32_t picked = topk_ids[pos * 16u + best_k];
            out_ids[pos]  = (picked >= 0) ? picked : 0;
            out_conf[pos] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            prev_tg = picked;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
