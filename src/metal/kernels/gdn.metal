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
