#include "common.metal"

// ============================================================================
// Native NVFP4 Routed MoE Kernels for Apple Silicon M5 Max (36GB / 48GB+)
// Reads directly from the zero-copy mmap'd `experts` section (16.88 GiB)!
// Layout per expert blob (1,769,488 bytes):
//   gate:    [512 rows x 32 BlockNvfp4 (1152 B/row)] = 589,824 B
//   up:      [512 rows x 32 BlockNvfp4 (1152 B/row)] = 589,824 B
//   down:    [2048 rows x 8 BlockNvfp4 (288 B/row)]  = 589,824 B
//   trailer: float4 {s_gate, s_up, s_down, 0.0f}     =      16 B
// ============================================================================

struct MoeParams {
    uint64_t layer_off;
    uint64_t blob_bytes;
    uint32_t n_embd;      // 2048
    uint32_t n_ff;        // 512
    uint32_t k_experts;   // 8
    uint32_t _pad0;
};

struct MoeDownShexpParams {
    uint64_t layer_off;
    uint64_t blob_bytes;
    uint64_t sh_codes_off;
    uint64_t sh_scales_off;
    uint32_t n_embd;      // 2048
    uint32_t n_ff;        // 512
    uint32_t k_experts;   // 8
    uint32_t sh_ff;       // 512
};

// Fast 16-element sub-block dot: 8 bytes (two uint32_t) of packed FP4 nibbles x 16 floats (four float4)
inline float nvfp4_subblock_dot(uint32_t q0, uint32_t q1, device const float4* xs4) {
    const float4 x0 = xs4[0];
    const float4 x1 = xs4[1];
    const float4 x2 = xs4[2];
    const float4 x3 = xs4[3];

    const float4 lo0 = float4(
        kValuesFp4F[(q0 >>  0) & 0xFu],
        kValuesFp4F[(q0 >>  8) & 0xFu],
        kValuesFp4F[(q0 >> 16) & 0xFu],
        kValuesFp4F[(q0 >> 24) & 0xFu]
    );
    const float4 hi0 = float4(
        kValuesFp4F[(q0 >>  4) & 0xFu],
        kValuesFp4F[(q0 >> 12) & 0xFu],
        kValuesFp4F[(q0 >> 20) & 0xFu],
        kValuesFp4F[(q0 >> 28) & 0xFu]
    );
    const float4 lo1 = float4(
        kValuesFp4F[(q1 >>  0) & 0xFu],
        kValuesFp4F[(q1 >>  8) & 0xFu],
        kValuesFp4F[(q1 >> 16) & 0xFu],
        kValuesFp4F[(q1 >> 24) & 0xFu]
    );
    const float4 hi1 = float4(
        kValuesFp4F[(q1 >>  4) & 0xFu],
        kValuesFp4F[(q1 >> 12) & 0xFu],
        kValuesFp4F[(q1 >> 20) & 0xFu],
        kValuesFp4F[(q1 >> 28) & 0xFu]
    );
    return dot(lo0, x0) + dot(lo1, x1) + dot(hi0, x2) + dot(hi1, x3);
}

// Kernel 1: Fused Gate + Up + SwiGLU across all K=8 selected experts.
// Coalesced 32-bit uint loads + float4 activation loads + 1-cycle LUTs!
// Dispatch: grid = (n_ff / 4, k_experts, 1), threadgroup = (128, 1, 1)
kernel void nvfp4_moe_gate_up_swiglu(
    device const uchar*     experts_base [[buffer(0)]],
    device const float*     x            [[buffer(1)]], // [2048]
    device const int32_t*   top_ids      [[buffer(2)]], // [8]
    device float*           ff_act       [[buffer(3)]], // [8 * 512]
    constant MoeParams&     p            [[buffer(4)]],
    uint3                   tgid         [[threadgroup_position_in_grid]],
    uint                    tid          [[thread_index_in_threadgroup]],
    uint                    simd_lane    [[thread_index_in_simdgroup]],
    uint                    simd_id      [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint exp_slot = tgid.y;
    if (row >= p.n_ff || exp_slot >= p.k_experts) return;

    const int32_t eid = top_ids[exp_slot];
    const uint64_t blob_off = p.layer_off + uint64_t(eid) * p.blob_bytes;
    device const uchar* blob = experts_base + blob_off;

    const uint nb = p.n_embd >> 6; // 32 blocks
    const uint gu_row_bytes = nb * 36u;
    const uint64_t gu_mat_bytes = uint64_t(p.n_ff) * gu_row_bytes;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * (p.n_ff >> 6) * 36u;

    device const float* trailer = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_gate = trailer[0];
    const float s_up   = trailer[1];

    device const uchar* g_row = blob + uint64_t(row) * gu_row_bytes;
    device const uchar* u_row = blob + gu_mat_bytes + uint64_t(row) * gu_row_bytes;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (uint b = simd_lane; b < nb; b += 32u) {
        device const uchar* gb_ptr = g_row + b * 36u;
        device const uchar* ub_ptr = u_row + b * 36u;
        const uchar4 gd4 = *((device const uchar4*)gb_ptr);
        const uchar4 ud4 = *((device const uchar4*)ub_ptr);
        device const uint32_t* gq = (device const uint32_t*)(gb_ptr + 4u);
        device const uint32_t* uq = (device const uint32_t*)(ub_ptr + 4u);
        device const float4* xb4 = (device const float4*)(x + b * 64u);

        g_acc = fma(nvfp4_subblock_dot(gq[0], gq[1], xb4 +  0u), ue4m3_half_to_f32(gd4.x), g_acc);
        u_acc = fma(nvfp4_subblock_dot(uq[0], uq[1], xb4 +  0u), ue4m3_half_to_f32(ud4.x), u_acc);
        g_acc = fma(nvfp4_subblock_dot(gq[2], gq[3], xb4 +  4u), ue4m3_half_to_f32(gd4.y), g_acc);
        u_acc = fma(nvfp4_subblock_dot(uq[2], uq[3], xb4 +  4u), ue4m3_half_to_f32(ud4.y), u_acc);
        g_acc = fma(nvfp4_subblock_dot(gq[4], gq[5], xb4 +  8u), ue4m3_half_to_f32(gd4.z), g_acc);
        u_acc = fma(nvfp4_subblock_dot(uq[4], uq[5], xb4 +  8u), ue4m3_half_to_f32(ud4.z), u_acc);
        g_acc = fma(nvfp4_subblock_dot(gq[6], gq[7], xb4 + 12u), ue4m3_half_to_f32(gd4.w), g_acc);
        u_acc = fma(nvfp4_subblock_dot(uq[6], uq[7], xb4 + 12u), ue4m3_half_to_f32(ud4.w), u_acc);
    }

    g_acc = simd_sum(g_acc) * s_gate;
    u_acc = simd_sum(u_acc) * s_up;

    if (simd_lane == 0u) {
        ff_act[exp_slot * p.n_ff + row] = silu_f32(g_acc) * u_acc;
    }
}

// Kernel 2: Super-Fused Down projection + weighted router combine + Shared Expert Down * scalar gate!
// Eliminates 40x ffn_down_shexp dispatches, 40x shared_expert_scalar_gate dispatches,
// 40x shexp_out[2048] DRAM round-trips, AND 7 of 8 simd_sum reductions per row!
// Dispatch: grid = (n_embd / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void nvfp4_moe_down_combine(
    device const uchar*          experts_base [[buffer(0)]],
    device const float*          ff_act       [[buffer(1)]], // [8 * 512]
    device const int32_t*        top_ids      [[buffer(2)]], // [8]
    device const float*          top_w        [[buffer(3)]], // [8]
    device const uchar*          dense_i8     [[buffer(4)]], // ffn_down_shexp codes & scales
    device const float*          shexp_act    [[buffer(5)]], // [512] SwiGLU shared expert hidden
    device const float*          shexp_scalar [[buffer(6)]], // [1] sigmoid(dot(w_gate, mixed))
    device float*                block_out    [[buffer(7)]], // [2048]
    constant MoeDownShexpParams& p            [[buffer(8)]],
    uint3                        tgid         [[threadgroup_position_in_grid]],
    uint                         simd_lane    [[thread_index_in_simdgroup]],
    uint                         simd_id      [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    if (row >= p.n_embd) return;

    const uint nb_down = p.n_ff >> 6; // 8 blocks
    const uint down_row_bytes = nb_down * 36u;
    const uint64_t gu_mat_bytes = uint64_t(p.n_ff) * (p.n_embd >> 6) * 36u;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * down_row_bytes;

    // 32 lanes divide across (8 blocks x 4 sub-blocks = 32 sub-blocks!)
    const uint b = simd_lane >> 2;  // 0..7
    const uint s = simd_lane & 3u;  // 0..3

    // Accumulate weighted sub-block contributions across all K=8 experts BEFORE a single simd_sum!
    float lane_acc = 0.0f;
    for (uint e = 0u; e < p.k_experts; ++e) {
        const int32_t eid = top_ids[e];
        const float rw = top_w[e];
        device const uchar* blob = experts_base + p.layer_off + uint64_t(eid) * p.blob_bytes;
        device const float* trailer = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
        const float s_down = trailer[2];

        device const uchar* blk_ptr = blob + 2u * gu_mat_bytes + uint64_t(row) * down_row_bytes + b * 36u;
        const float d = ue4m3_half_to_f32(blk_ptr[s]);
        device const uint32_t* q_ptr = (device const uint32_t*)(blk_ptr + 4u + s * 8u);
        device const float4* xs4 = (device const float4*)(ff_act + e * p.n_ff + b * 64u + s * 16u);

        const float sub_sum = nvfp4_subblock_dot(q_ptr[0], q_ptr[1], xs4);
        lane_acc = fma(sub_sum * d * s_down, rw, lane_acc);
    }

    // Fuse INT8 ffn_down_shexp [n_embd, sh_ff] * shexp_scalar[0] directly into the same reduction!
    device const char4*  sw4 = (device const char4*)(dense_i8 + p.sh_codes_off + uint64_t(row) * p.sh_ff);
    device const float4* sx4 = (device const float4*)shexp_act;
    const uint sh_n4 = p.sh_ff >> 2;
    float sh_acc = 0.0f;
    if (sh_n4 == 128u) {
        sh_acc += dot(float4(sw4[simd_lane]),       sx4[simd_lane]);
        sh_acc += dot(float4(sw4[simd_lane + 32u]), sx4[simd_lane + 32u]);
        sh_acc += dot(float4(sw4[simd_lane + 64u]), sx4[simd_lane + 64u]);
        sh_acc += dot(float4(sw4[simd_lane + 96u]), sx4[simd_lane + 96u]);
    } else {
        for (uint j = simd_lane; j < sh_n4; j += 32u) {
            sh_acc += dot(float4(sw4[j]), sx4[j]);
        }
    }
    const float sh_scale = ((device const float*)(dense_i8 + p.sh_scales_off))[row] * shexp_scalar[0];
    lane_acc = fma(sh_acc, sh_scale, lane_acc);

    const float total = simd_sum(lane_acc);
    if (simd_lane == 0u) {
        block_out[row] = total;
    }
}
