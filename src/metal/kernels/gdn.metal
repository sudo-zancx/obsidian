#include "common.metal"

// ============================================================================
// Gated DeltaNet (GDN) Metal Kernels (30 of 40 layers in Qwen4-35B-A3B)
// Bit-exact match to fused_gdn.cu and src/cpu/cpu_backend.cpp
// ============================================================================

struct GdnConvParams {
    uint64_t conv_w_off;
    uint32_t channels;  // 8192
    uint32_t qk_heads;  // 32 (16 Q + 16 K heads of 128)
    float    eps;       // 1e-6
};

// Kernel 1: Causal conv1d(k=4) + history shift + SiLU + L2-norm on Q & K heads
// Dispatch: grid = (channels / 128, 1, 1) = (64, 1, 1), threadgroup = (128, 1, 1)
kernel void gdn_conv_silu_l2(
    device float*            conv_hist  [[buffer(0)]], // [8192 * 3]
    device const float*      qkv        [[buffer(1)]], // [8192]
    device const uchar*      dense_base [[buffer(2)]],
    device float*            h_out      [[buffer(3)]], // [8192]
    constant GdnConvParams&  p          [[buffer(4)]],
    uint                     bid        [[threadgroup_position_in_grid]],
    uint                     tid        [[thread_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]],
    uint                     sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[4];
    const uint c = bid * 128u + tid;
    device const float* w = (device const float*)(dense_base + p.conv_w_off);

    const float v0 = conv_hist[c * 3u + 0u];
    const float v1 = conv_hist[c * 3u + 1u];
    const float v2 = conv_hist[c * 3u + 2u];
    const float x  = qkv[c];

    const float sum = fma(v0, w[c * 4u + 0u], fma(v1, w[c * 4u + 1u], fma(v2, w[c * 4u + 2u], x * w[c * 4u + 3u])));
    conv_hist[c * 3u + 0u] = v1;
    conv_hist[c * 3u + 1u] = v2;
    conv_hist[c * 3u + 2u] = x;

    float y = silu_f32(sum);
    if (bid < p.qk_heads) {
        float sq = simd_sum(y * y);
        if (lane == 0u) part[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrt(ss + p.eps);
    }
    h_out[c] = y;
}

// Kernel 2: Fused alpha/beta BF16 GEMV + sigmoid(beta) + softplus(alpha + dt) * ssm_a
// Dispatch: grid = ((2 * h_v + 3) / 4, 1, 1) = (16, 1, 1), threadgroup = (128, 1, 1)
struct GdnAbParams {
    uint64_t alpha_w_off;
    uint64_t beta_w_off;
    uint64_t dt_off;
    uint64_t ssm_a_off;
    uint32_t n_embd; // 2048
    uint32_t h_v;    // 32
};

kernel void gdn_ab_gate(
    device const float*    x          [[buffer(0)]],
    device const uchar*    dense_base [[buffer(1)]],
    device float*          gate_out   [[buffer(2)]], // [32]
    device float*          beta_out   [[buffer(3)]], // [32]
    constant GdnAbParams&  p          [[buffer(4)]],
    uint3                  tgid       [[threadgroup_position_in_grid]],
    uint                   lane       [[thread_index_in_simdgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    if (row >= 2u * p.h_v) return;

    const bool is_beta = (row >= p.h_v);
    const uint r = is_beta ? (row - p.h_v) : row;
    const uint64_t w_off = is_beta ? p.beta_w_off : p.alpha_w_off;

    device const ushort4* w4 = (device const ushort4*)(dense_base + w_off + uint64_t(r) * p.n_embd * 2u);
    device const float4* x4 = (device const float4*)x;
    const uint n4 = p.n_embd >> 2;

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
    if (lane == 0u) {
        if (is_beta) {
            beta_out[r] = sigmoid_f32(acc);
        } else {
            device const float* dt    = (device const float*)(dense_base + p.dt_off);
            device const float* ssm_a = (device const float*)(dense_base + p.ssm_a_off);
            const float v = acc + dt[r];
            const float sp = (v > 20.0f) ? v : log(1.0f + exp(v));
            gate_out[r] = sp * ssm_a[r];
        }
    }
}

// Kernel 3: Fused GDN 128x128 recurrent state update + output RMSNorm * ssm_norm * sigmoid(z)
// 1 threadgroup per V-head (32 threadgroups -> saturates M5 Max's 32/40 GPU cores cleanly!)
// Dispatch: grid = (h_v, 1, 1) = (32, 1, 1), threadgroup = (128, 4, 1) = 512 threads
struct GdnStepParams {
    uint64_t ssm_norm_off;
    uint32_t h_k; // 16
    uint32_t h_v; // 32
    float    eps; // 1e-6
};

kernel void gdn_step_norm(
    device float*            state      [[buffer(0)]], // [128 * h_v * 128]
    device const float*      h_in       [[buffer(1)]], // [q(16*128), k(16*128), v(32*128)]
    device const float*      gate       [[buffer(2)]], // [32]
    device const float*      beta       [[buffer(3)]], // [32]
    device const float*      z          [[buffer(4)]], // [32 * 128]
    device const uchar*      dense_base [[buffer(5)]],
    device float*            y_out      [[buffer(6)]], // [32 * 128]
    constant GdnStepParams&  p          [[buffer(7)]],
    uint2                    head2      [[threadgroup_position_in_grid]],
    uint2                    tid2       [[thread_position_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]],
    uint                     sg         [[simdgroup_index_in_threadgroup]])
{
    constexpr uint S = 128u;
    constexpr uint RG = 4u;
    constexpr uint RPG = 32u;

    threadgroup float sk[S], sq[S];
    threadgroup float red[RG][S];
    threadgroup float wsum[4];

    const uint head = head2.x;
    const uint col = tid2.x; // 0..127
    const uint rg  = tid2.y; // 0..3
    const uint tid = rg * S + col;
    const uint qh  = head % p.h_k;

    device const float* q_ptr = h_in;
    device const float* k_ptr = h_in + p.h_k * S;
    device const float* v_ptr = h_in + 2u * p.h_k * S;

    if (tid < S) {
        sq[tid] = q_ptr[qh * S + tid];
        sk[tid] = k_ptr[qh * S + tid];
    }

    float s_reg[RPG];
    const uint64_t row_stride = uint64_t(p.h_v) * S;
    device float* base = state + (uint64_t(rg * RPG) * p.h_v + head) * S + col;
    #pragma unroll
    for (uint r = 0u; r < RPG; ++r) s_reg[r] = base[uint64_t(r) * row_stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g = exp(gate[head]);
    float kv = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < RPG; ++r) kv = fma(s_reg[r], sk[rg * RPG + r], kv);
    red[rg][col] = kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
    const float delta = (v_ptr[head * S + col] - g * kv_col) * beta[head];

    float o_part = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < RPG; ++r) {
        s_reg[r] = fma(g, s_reg[r], sk[rg * RPG + r] * delta);
        o_part = fma(s_reg[r], sq[rg * RPG + r], o_part);
        base[uint64_t(r) * row_stride] = s_reg[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    red[rg][col] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rg == 0u) {
        const float oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrt(float(S));
        float sq_p = simd_sum(oc * oc);
        if (lane == 0u) wsum[sg] = sq_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrt(ss / float(S) + p.eps);
        device const float* gamma = (device const float*)(dense_base + p.ssm_norm_off);
        const float zz = z[head * S + col];
        y_out[head * S + col] = oc * scale * gamma[col] * sigmoid_f32(zz);
    }
}

// ============================================================================
// Batched GDN Prefill & Speculative Verify Kernels (Obsidian v0.6.0)
// Eliminates T-1 redundant 128x128 state DRAM load/stores per layer!
// ============================================================================

struct BatchedGdnConvParams {
    uint64_t conv_w_off;
    uint32_t T;
    uint32_t channels;  // 8192
    uint32_t qk_heads;  // 32
    float    eps;       // 1e-6
};

// Parallel causal conv1d(k=4) + SiLU + L2-norm across all T tokens (reads conv_hist read-only).
// Dispatch: grid = (channels / 128, T, 1), threadgroup = (128, 1, 1)
kernel void gdn_conv_silu_l2_batched(
    device const float*            conv_hist  [[buffer(0)]], // [8192 * 3]
    device const float*            qkv        [[buffer(1)]], // [T * 8192]
    device const uchar*            dense_base [[buffer(2)]],
    device float*                  h_out      [[buffer(3)]], // [T * 8192]
    constant BatchedGdnConvParams& p          [[buffer(4)]],
    uint2                          bid2       [[threadgroup_position_in_grid]],
    uint                           tid        [[thread_index_in_threadgroup]],
    uint                           lane       [[thread_index_in_simdgroup]],
    uint                           sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float part[4];
    const uint bid = bid2.x;
    const uint t   = bid2.y;
    if (t >= p.T) return;

    const uint c = bid * 128u + tid;
    const uint64_t ch = uint64_t(p.channels);
    device const float* w = (device const float*)(dense_base + p.conv_w_off);

    const float v0 = (t >= 3u) ? qkv[uint64_t(t - 3u) * ch + c] : conv_hist[c * 3u + t];
    const float v1 = (t >= 2u) ? qkv[uint64_t(t - 2u) * ch + c] : conv_hist[c * 3u + t + 1u];
    const float v2 = (t >= 1u) ? qkv[uint64_t(t - 1u) * ch + c] : conv_hist[c * 3u + t + 2u];
    const float x  = qkv[uint64_t(t) * ch + c];

    const float sum = fma(v0, w[c * 4u + 0u], fma(v1, w[c * 4u + 1u], fma(v2, w[c * 4u + 2u], x * w[c * 4u + 3u])));
    float y = silu_f32(sum);
    if (bid < p.qk_heads) {
        float sq = simd_sum(y * y);
        if (lane == 0u) part[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrt(ss + p.eps);
    }
    h_out[uint64_t(t) * ch + c] = y;
}

// Updates conv_hist[c*3 + 0..2] with the last 3 tokens after processing a batch of T tokens.
// Dispatch: grid = (channels / 256, 1, 1), threadgroup = (256, 1, 1)
kernel void gdn_conv_hist_update(
    device float*                  conv_hist [[buffer(0)]],
    device const float*            qkv       [[buffer(1)]],
    constant BatchedGdnConvParams& p         [[buffer(2)]],
    uint                           c         [[thread_position_in_grid]])
{
    if (c >= p.channels || p.T == 0u) return;
    const uint64_t ch = uint64_t(p.channels);
    const float h1 = conv_hist[c * 3u + 1u];
    const float h2 = conv_hist[c * 3u + 2u];

    float n0, n1, n2;
    if (p.T >= 3u) {
        n0 = qkv[uint64_t(p.T - 3u) * ch + c];
        n1 = qkv[uint64_t(p.T - 2u) * ch + c];
        n2 = qkv[uint64_t(p.T - 1u) * ch + c];
    } else if (p.T == 2u) {
        n0 = h2;
        n1 = qkv[0u * ch + c];
        n2 = qkv[1u * ch + c];
    } else {
        n0 = h1;
        n1 = h2;
        n2 = qkv[0u * ch + c];
    }
    conv_hist[c * 3u + 0u] = n0;
    conv_hist[c * 3u + 1u] = n1;
    conv_hist[c * 3u + 2u] = n2;
}

struct BatchedGdnAbParams {
    uint64_t alpha_w_off;
    uint64_t beta_w_off;
    uint64_t dt_off;
    uint64_t ssm_a_off;
    uint32_t T;
    uint32_t n_embd; // 2048
    uint32_t h_v;    // 32
};

// Parallel alpha/beta BF16 GEMM + sigmoid/softplus across all T tokens.
// Dispatch: grid = ((2 * h_v + 3) / 4, T, 1), threadgroup = (128, 1, 1)
kernel void gdn_ab_gate_batched(
    device const float*          x          [[buffer(0)]],
    device const uchar*          dense_base [[buffer(1)]],
    device float*                gate_out   [[buffer(2)]], // [T * 32]
    device float*                beta_out   [[buffer(3)]], // [T * 32]
    constant BatchedGdnAbParams& p          [[buffer(4)]],
    uint2                        tgid       [[threadgroup_position_in_grid]],
    uint                         lane       [[thread_index_in_simdgroup]],
    uint                         sg         [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + sg;
    const uint t   = tgid.y;
    if (row >= 2u * p.h_v || t >= p.T) return;

    const bool is_beta = (row >= p.h_v);
    const uint r = is_beta ? (row - p.h_v) : row;
    const uint64_t w_off = is_beta ? p.beta_w_off : p.alpha_w_off;

    device const ushort4* w4 = (device const ushort4*)(dense_base + w_off + uint64_t(r) * p.n_embd * 2u);
    device const float4*  x4 = (device const float4*)(x + uint64_t(t) * p.n_embd);
    const uint n4 = p.n_embd >> 2;

    float acc = 0.0f;
    for (uint j = lane; j < n4; j += 32u) {
        ushort4 wv = w4[j];
        float4  xv = x4[j];
        acc = fma(bf16_to_f32(wv.x), xv.x, acc);
        acc = fma(bf16_to_f32(wv.y), xv.y, acc);
        acc = fma(bf16_to_f32(wv.z), xv.z, acc);
        acc = fma(bf16_to_f32(wv.w), xv.w, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (is_beta) {
            beta_out[uint64_t(t) * p.h_v + r] = sigmoid_f32(acc);
        } else {
            device const float* dt    = (device const float*)(dense_base + p.dt_off);
            device const float* ssm_a = (device const float*)(dense_base + p.ssm_a_off);
            const float v = acc + dt[r];
            const float sp = (v > 20.0f) ? v : log(1.0f + exp(v));
            gate_out[uint64_t(t) * p.h_v + r] = sp * ssm_a[r];
        }
    }
}

struct BatchedGdnStepParams {
    uint64_t ssm_norm_off;
    uint32_t T;
    uint32_t h_k; // 16
    uint32_t h_v; // 32
    float    eps; // 1e-6
};

// Register-resident T-step GDN recurrence: loads 128x128 state ONCE, steps T tokens in registers, stores ONCE!
// Dispatch: grid = (h_v, 1, 1) = (32, 1, 1), threadgroup = (128, 4, 1) = 512 threads
kernel void gdn_step_norm_batched(
    device float*                  state      [[buffer(0)]], // [128 * h_v * 128]
    device const float*            h_in       [[buffer(1)]], // [T, (2*h_k + h_v) * 128]
    device const float*            gate       [[buffer(2)]], // [T, h_v]
    device const float*            beta       [[buffer(3)]], // [T, h_v]
    device const float*            z          [[buffer(4)]], // [T, h_v * 128]
    device const uchar*            dense_base [[buffer(5)]],
    device float*                  y_out      [[buffer(6)]], // [T, h_v * 128]
    constant BatchedGdnStepParams& p          [[buffer(7)]],
    uint2                          head2      [[threadgroup_position_in_grid]],
    uint2                          tid2       [[thread_position_in_threadgroup]],
    uint                           lane       [[thread_index_in_simdgroup]],
    uint                           sg         [[simdgroup_index_in_threadgroup]])
{
    constexpr uint S = 128u;
    constexpr uint RG = 4u;
    constexpr uint RPG = 32u;

    threadgroup float sk[S], sq[S];
    threadgroup float red[RG][S];
    threadgroup float wsum[4];

    const uint head = head2.x;
    const uint col  = tid2.x; // 0..127
    const uint rg   = tid2.y; // 0..3
    const uint tid  = rg * S + col;
    const uint qh   = head % p.h_k;

    const uint64_t h_stride   = uint64_t(2u * p.h_k + p.h_v) * S;
    const uint64_t v_stride   = uint64_t(p.h_v) * S;
    const uint64_t row_stride = uint64_t(p.h_v) * S;
    device float* base = state + (uint64_t(rg * RPG) * p.h_v + head) * S + col;
    device const float* gamma = (device const float*)(dense_base + p.ssm_norm_off);
    const float gamma_c = gamma[col];
    const float inv_sqrt_s = rsqrt(float(S));

    float s_reg[RPG];
    #pragma unroll
    for (uint r = 0u; r < RPG; ++r) s_reg[r] = base[uint64_t(r) * row_stride];

    for (uint t = 0u; t < p.T; ++t) {
        device const float* ht = h_in + uint64_t(t) * h_stride;
        device const float* q_ptr = ht;
        device const float* k_ptr = ht + p.h_k * S;
        device const float* v_ptr = ht + 2u * p.h_k * S;

        if (tid < S) {
            sq[tid] = q_ptr[qh * S + tid];
            sk[tid] = k_ptr[qh * S + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g = exp(gate[uint64_t(t) * p.h_v + head]);
        const float b = beta[uint64_t(t) * p.h_v + head];

        float kv = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < RPG; ++r) kv = fma(s_reg[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (v_ptr[head * S + col] - g * kv_col) * b;

        float o_part = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < RPG; ++r) {
            s_reg[r] = fma(g, s_reg[r], sk[rg * RPG + r] * delta);
            o_part = fma(s_reg[r], sq[rg * RPG + r], o_part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        red[rg][col] = o_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float oc = 0.0f;
        if (rg == 0u) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * inv_sqrt_s;
            float sq_p = simd_sum(oc * oc);
            if (lane == 0u) wsum[sg] = sq_p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rg == 0u) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrt(ss / float(S) + p.eps);
            const float zz = z[uint64_t(t) * v_stride + head * S + col];
            y_out[uint64_t(t) * v_stride + head * S + col] = oc * scale * gamma_c * sigmoid_f32(zz);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint r = 0u; r < RPG; ++r) base[uint64_t(r) * row_stride] = s_reg[r];
}
