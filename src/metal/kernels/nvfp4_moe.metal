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
};

// Kernel 1: Fused Gate + Up + SwiGLU across all K=8 selected experts.
// Dispatch: grid = (n_ff / 4, k_experts, 1), threadgroup = (128, 1, 1) -> 4 simdgroups (1 row per simdgroup)
// Each simdgroup (32 lanes) maps 1:1 to the 32 BlockNvfp4 blocks in a 2048-wide row!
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

    const uint nb = p.n_embd / 64u; // 32 blocks
    const uint gu_row_bytes = nb * 36u;
    const uint64_t gu_mat_bytes = uint64_t(p.n_ff) * gu_row_bytes;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * (p.n_ff / 64u) * 36u;

    device const float* trailer = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_gate = trailer[0];
    const float s_up   = trailer[1];

    device const BlockNvfp4* g_row = (device const BlockNvfp4*)(blob + uint64_t(row) * gu_row_bytes);
    device const BlockNvfp4* u_row = (device const BlockNvfp4*)(blob + gu_mat_bytes + uint64_t(row) * gu_row_bytes);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    // For n_embd=2048, nb=32 -> each lane handles exactly 1 block (64 elements) with zero loop overhead!
    for (uint b = simd_lane; b < nb; b += 32u) {
        const BlockNvfp4 gb = g_row[b];
        const BlockNvfp4 ub = u_row[b];
        device const float* xb = x + b * 64u;

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const float gd = ue4m3_half_to_f32(gb.d[s]);
            const float ud = ue4m3_half_to_f32(ub.d[s]);
            device const float* xs = xb + s * 16u;
            float gs = 0.0f;
            float us = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const float x0 = xs[j];
                const float x1 = xs[j + 8u];
                const uchar gbyte = gb.qs[s * 8u + j];
                const uchar ubyte = ub.qs[s * 8u + j];
                gs = fma(float(kValuesFp4[gbyte & 0x0Fu]), x0, gs);
                gs = fma(float(kValuesFp4[gbyte >> 4]),    x1, gs);
                us = fma(float(kValuesFp4[ubyte & 0x0Fu]), x0, us);
                us = fma(float(kValuesFp4[ubyte >> 4]),    x1, us);
            }
            g_acc = fma(gs, gd, g_acc);
            u_acc = fma(us, ud, u_acc);
        }
    }

    g_acc = simd_sum(g_acc) * s_gate;
    u_acc = simd_sum(u_acc) * s_up;

    if (simd_lane == 0u) {
        ff_act[exp_slot * p.n_ff + row] = silu_f32(g_acc) * u_acc;
    }
}

// Kernel 2: Fused Down projection + weighted router combine + plain shared expert add.
// Eliminates exp_parts[8 * 2048] intermediate writes completely!
// Dispatch: grid = (n_embd / 4, 1, 1), threadgroup = (128, 1, 1) -> 4 simdgroups (1 output feature per simdgroup)
kernel void nvfp4_moe_down_combine(
    device const uchar*     experts_base [[buffer(0)]],
    device const float*     ff_act       [[buffer(1)]], // [8 * 512]
    device const int32_t*   top_ids      [[buffer(2)]], // [8]
    device const float*     top_w        [[buffer(3)]], // [8]
    device const float*     shared_out   [[buffer(4)]], // [2048]
    device float*           block_out    [[buffer(5)]], // [2048]
    constant MoeParams&     p            [[buffer(6)]],
    uint3                   tgid         [[threadgroup_position_in_grid]],
    uint                    simd_lane    [[thread_index_in_simdgroup]],
    uint                    simd_id      [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    if (row >= p.n_embd) return;

    const uint nb_down = p.n_ff / 64u; // 8 blocks
    const uint down_row_bytes = nb_down * 36u;
    const uint64_t gu_mat_bytes = uint64_t(p.n_ff) * (p.n_embd / 64u) * 36u;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * down_row_bytes;

    // 32 lanes divide across (8 blocks x 4 sub-blocks = 32 sub-blocks!) -> PERFECT 1:1 lane mapping!
    const uint b = simd_lane >> 2;  // 0..7
    const uint s = simd_lane & 3u;  // 0..3

    float total_acc = 0.0f;
    for (uint e = 0u; e < p.k_experts; ++e) {
        const int32_t eid = top_ids[e];
        const float rw = top_w[e];
        device const uchar* blob = experts_base + p.layer_off + uint64_t(eid) * p.blob_bytes;
        device const float* trailer = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
        const float s_down = trailer[2];

        device const BlockNvfp4* d_row = (device const BlockNvfp4*)(blob + 2u * gu_mat_bytes + uint64_t(row) * down_row_bytes);
        const BlockNvfp4 db = d_row[b];
        const float d = ue4m3_half_to_f32(db.d[s]);
        device const float* xs = ff_act + e * p.n_ff + b * 64u + s * 16u;

        float sub_sum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uchar byte = db.qs[s * 8u + j];
            sub_sum = fma(float(kValuesFp4[byte & 0x0Fu]), xs[j],      sub_sum);
            sub_sum = fma(float(kValuesFp4[byte >> 4]),    xs[j + 8u], sub_sum);
        }
        const float exp_val = simd_sum(sub_sum * d) * s_down;
        total_acc = fma(exp_val, rw, total_acc);
    }

    if (simd_lane == 0u) {
        block_out[row] = total_acc + shared_out[row];
    }
}
