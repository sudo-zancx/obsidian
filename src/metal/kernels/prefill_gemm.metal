#include "common.metal"
#include <metal_simdgroup_matrix>
#ifdef OBSIDIAN_HAS_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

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

#ifdef OBSIDIAN_HAS_MPP
struct F32ToF16Params {
    uint32_t T;
    uint32_t T_pad;
    uint32_t K;
};

// Vectorized float4 -> half4 conversion with zero-padding to T_pad (multiple of 64) for direct MPP tensor DMA
// Dispatch: grid = ((T_pad * (K/4) + 255) / 256, 1, 1), threadgroup = (256, 1, 1)
kernel void f32_to_f16_pad(
    device const float4*    src [[buffer(0)]],
    device half4*           dst [[buffer(1)]],
    constant F32ToF16Params& p  [[buffer(2)]],
    uint                    gid [[thread_position_in_grid]])
{
    const uint k4 = p.K >> 2;
    const uint total = p.T_pad * k4;
    if (gid >= total) return;
    const uint t = gid / k4;
    dst[gid] = (t < p.T) ? half4(src[gid]) : half4(0.0h);
}

// Apple M5 Neural Accelerator Direct 64x128 INT8 GEMM (46.53 TFLOPs/s, ZERO threadgroup memory!)
// Consumes pre-converted device half X_f16 [T_pad, K] and raw device int8_t W [N, K] via hardware tensor DMA!
// Dispatch: grid = ((N + 127)/128, (T + 63)/64, 1), threadgroup = (128, 1, 1)
kernel void gemm_i8_direct_mpp(
    device const uchar*         sec_base [[buffer(0)]],
    device half*                X_f16    [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]])
{
    const uint n0 = tgid.x * 128u;
    const uint t0 = tgid.y * 64u;
    const uint T_pad = ((p.T + 63u) / 64u) * 64u;

    device int8_t* W = (device int8_t*)(sec_base + p.codes_off);
    device const float* S = (device const float*)(sec_base + p.scales_off);

    auto tX = tensor<device half,   dextents<int, 2>, tensor_inline>(X_f16, dextents<int, 2>(int(p.K), int(T_pad)));
    auto tW = tensor<device int8_t, dextents<int, 2>, tensor_inline>(W,     dextents<int, 2>(int(p.K), int(p.N)));
    auto sX = tX.slice<dynamic_extent, 64>(0, int(t0));
    auto sW = tW.slice<dynamic_extent, 128>(0, int(n0));

    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_extent, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();
    mm.run(sX, sW, acc);

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto coord = acc.get_multidimensional_index(i);
            const uint gn = n0 + uint(coord[0]);
            const uint gt = t0 + uint(coord[1]);
            if (gt < p.T && gn < p.N) {
                Y[uint64_t(gt) * p.N + gn] = acc[i] * S[gn];
            }
        }
    }
}

// Apple M5 Neural Accelerator 64x64x64 INT8 Batched GEMM via Metal 4 MPP matmul2d (128 threads, 16 KiB SRAM!)
// Dispatch: grid = ((N + 63)/64, (T + 63)/64, 1), threadgroup = (128, 1, 1)
kernel void gemm_i8_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]])
{
    threadgroup half AB_s[128 * 64]; // 16,384 B: As=[0..63], Bs=[64..127]; aliased as Cs[64*64] (16,384 B)
    threadgroup half* As = AB_s;
    threadgroup half* Bs = AB_s + 64u * 64u;

    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 64u;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    device const int8_t* W = (device const int8_t*)(sec_base + p.codes_off);
    device const float*  S = (device const float*)(sec_base + p.scales_off);

    const uint vr = tid >> 3;         // 0..15
    const uint vc = (tid & 7u) << 3;  // 0,8,16,...,56

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint gk = k0 + vc;
        #pragma unroll
        for (uint blk_r = 0u; blk_r < 64u; blk_r += 16u) {
            const uint r = vr + blk_r;
            const uint gt = t0 + r;
            const bool ok_x0 = (gt < p.T && gk + 3u < p.K);
            const bool ok_x1 = (gt < p.T && gk + 7u < p.K);
            const float4 xv0 = ok_x0 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk))      : float4(0.0f);
            const float4 xv1 = ok_x1 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk + 4u)) : float4(0.0f);
            threadgroup half* ad = As + r * 64u + vc;
            ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
            ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);

            const uint gn = n0 + r;
            const bool ok_w0 = (gn < p.N && gk + 3u < p.K);
            const bool ok_w1 = (gn < p.N && gk + 7u < p.K);
            const char4 wv0 = ok_w0 ? *((device const char4*)(W + uint64_t(gn) * p.K + gk))      : char4(0);
            const char4 wv1 = ok_w1 ? *((device const char4*)(W + uint64_t(gn) * p.K + gk + 4u)) : char4(0);
            threadgroup half* bd = Bs + r * 64u + vc;
            bd[0] = half(wv0.x); bd[1] = half(wv0.y); bd[2] = half(wv0.z); bd[3] = half(wv0.w);
            bd[4] = half(wv1.x); bd[5] = half(wv1.y); bd[6] = half(wv1.z); bd[7] = half(wv1.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(64, 64));
        auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 64));
        mm.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = (threadgroup float*)AB_s;
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(Cs, dextents<int, 2>(64, 64));
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 128u) {
        const uint r = idx >> 6;
        const uint c = idx & 63u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            Y[uint64_t(gt) * p.N + gn] = Cs[idx] * S[gn];
        }
    }
}

// Apple M5 Neural Accelerator 64x64x64 FP8 E4M3FN Batched GEMM via Metal 4 MPP matmul2d
// Dispatch: grid = ((N + 63)/64, (T + 63)/64, 1), threadgroup = (128, 1, 1)
kernel void gemm_fp8_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]])
{
    threadgroup half AB_s[128 * 64];
    threadgroup half* As = AB_s;
    threadgroup half* Bs = AB_s + 64u * 64u;

    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 64u;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    device const uchar*    W = sec_base + p.codes_off;
    device const uint16_t* S = (device const uint16_t*)(sec_base + p.scales_off);

    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 3;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint gk = k0 + vc;
        #pragma unroll
        for (uint blk_r = 0u; blk_r < 64u; blk_r += 16u) {
            const uint r = vr + blk_r;
            const uint gt = t0 + r;
            const bool ok_x0 = (gt < p.T && gk + 3u < p.K);
            const bool ok_x1 = (gt < p.T && gk + 7u < p.K);
            const float4 xv0 = ok_x0 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk))      : float4(0.0f);
            const float4 xv1 = ok_x1 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk + 4u)) : float4(0.0f);
            threadgroup half* ad = As + r * 64u + vc;
            ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
            ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);

            const uint gn = n0 + r;
            const bool ok_w0 = (gn < p.N && gk + 3u < p.K);
            const bool ok_w1 = (gn < p.N && gk + 7u < p.K);
            const uchar4 wv0 = ok_w0 ? *((device const uchar4*)(W + uint64_t(gn) * p.K + gk))      : uchar4(0);
            const uchar4 wv1 = ok_w1 ? *((device const uchar4*)(W + uint64_t(gn) * p.K + gk + 4u)) : uchar4(0);
            threadgroup half* bd = Bs + r * 64u + vc;
            bd[0] = kE4M3FnLut[wv0.x]; bd[1] = kE4M3FnLut[wv0.y]; bd[2] = kE4M3FnLut[wv0.z]; bd[3] = kE4M3FnLut[wv0.w];
            bd[4] = kE4M3FnLut[wv1.x]; bd[5] = kE4M3FnLut[wv1.y]; bd[6] = kE4M3FnLut[wv1.z]; bd[7] = kE4M3FnLut[wv1.w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(64, 64));
        auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 64));
        mm.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = (threadgroup float*)AB_s;
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(Cs, dextents<int, 2>(64, 64));
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 128u) {
        const uint r = idx >> 6;
        const uint c = idx & 63u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            float v = Cs[idx] * bf16_to_f32(S[gn]) * p.post_scale;
            if (p.apply_silu != 0u) v = silu_f32(v);
            Y[uint64_t(gt) * p.N + gn] = v;
        }
    }
}

// Apple M5 Neural Accelerator 64x64x64 BF16 Batched GEMM via Metal 4 MPP matmul2d
// Dispatch: grid = ((N + 63)/64, (T + 63)/64, 1), threadgroup = (128, 1, 1)
kernel void gemm_bf16_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]])
{
    threadgroup half AB_s[128 * 64];
    threadgroup half* As = AB_s;
    threadgroup half* Bs = AB_s + 64u * 64u;

    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 64u;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
        float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    device const uint16_t* W = (device const uint16_t*)(sec_base + p.codes_off);
    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 3;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint gk = k0 + vc;
        #pragma unroll
        for (uint blk_r = 0u; blk_r < 64u; blk_r += 16u) {
            const uint r = vr + blk_r;
            const uint gt = t0 + r;
            const bool ok_x0 = (gt < p.T && gk + 3u < p.K);
            const bool ok_x1 = (gt < p.T && gk + 7u < p.K);
            const float4 xv0 = ok_x0 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk))      : float4(0.0f);
            const float4 xv1 = ok_x1 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk + 4u)) : float4(0.0f);
            threadgroup half* ad = As + r * 64u + vc;
            ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
            ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);

            const uint gn = n0 + r;
            const bool ok_w0 = (gn < p.N && gk + 3u < p.K);
            const bool ok_w1 = (gn < p.N && gk + 7u < p.K);
            const ushort4 wv0 = ok_w0 ? *((device const ushort4*)(W + uint64_t(gn) * p.K + gk))      : ushort4(0);
            const ushort4 wv1 = ok_w1 ? *((device const ushort4*)(W + uint64_t(gn) * p.K + gk + 4u)) : ushort4(0);
            threadgroup half* bd = Bs + r * 64u + vc;
            bd[0] = half(bf16_to_f32(wv0.x)); bd[1] = half(bf16_to_f32(wv0.y));
            bd[2] = half(bf16_to_f32(wv0.z)); bd[3] = half(bf16_to_f32(wv0.w));
            bd[4] = half(bf16_to_f32(wv1.x)); bd[5] = half(bf16_to_f32(wv1.y));
            bd[6] = half(bf16_to_f32(wv1.z)); bd[7] = half(bf16_to_f32(wv1.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(64, 64));
        auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 64));
        mm.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = (threadgroup float*)AB_s;
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(Cs, dextents<int, 2>(64, 64));
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 128u) {
        const uint r = idx >> 6;
        const uint c = idx & 63u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            Y[uint64_t(gt) * p.N + gn] = Cs[idx];
        }
    }
}
#else
// Tiled 64x64x64 simdgroup_matrix INT8 Batched GEMM (256 threads = 8 simdgroups, 18 KiB aliased SRAM!)
// Coalesced non-transposed Bs + hardware transpose simdgroup_load -> 2x fewer barriers, 2x higher occupancy!
// Dispatch: grid = ((N + 63)/64, (T + 63)/64, 1), threadgroup = (256, 1, 1)
kernel void gemm_i8_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    constexpr uint STRIDE = 72u;
    threadgroup half AB_s[128 * STRIDE]; // 18,432 B: As=[0..63], Bs=[64..127]; aliased as Cs[64*64] (16,384 B)
    threadgroup half* As = AB_s;
    threadgroup half* Bs = AB_s + 64u * STRIDE;

    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 64u;
    const uint sg_row = (sg >> 2) * 32u; // 0 or 32
    const uint sg_col = (sg & 3u) * 16u; // 0, 16, 32, 48

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const int8_t* W = (device const int8_t*)(sec_base + p.codes_off);
    device const float*  S = (device const float*)(sec_base + p.scales_off);

    // 256 threads: vr=0..31, vc=0,8,16,...,56 -> 2 row passes x 8 elems/thread = 64x64 tile!
    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 3;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint gk = k0 + vc;
        #pragma unroll
        for (uint blk_r = 0u; blk_r < 64u; blk_r += 32u) {
            const uint r = vr + blk_r;
            const uint gt = t0 + r;
            const bool ok_x0 = (gt < p.T && gk + 3u < p.K);
            const bool ok_x1 = (gt < p.T && gk + 7u < p.K);
            const float4 xv0 = ok_x0 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk))      : float4(0.0f);
            const float4 xv1 = ok_x1 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk + 4u)) : float4(0.0f);
            threadgroup half* ad = As + r * STRIDE + vc;
            ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
            ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);

            const uint gn = n0 + r;
            const bool ok_w0 = (gn < p.N && gk + 3u < p.K);
            const bool ok_w1 = (gn < p.N && gk + 7u < p.K);
            const char4 wv0 = ok_w0 ? *((device const char4*)(W + uint64_t(gn) * p.K + gk))      : char4(0);
            const char4 wv1 = ok_w1 ? *((device const char4*)(W + uint64_t(gn) * p.K + gk + 4u)) : char4(0);
            threadgroup half* bd = Bs + r * STRIDE + vc;
            bd[0] = half(wv0.x); bd[1] = half(wv0.y); bd[2] = half(wv0.z); bd[3] = half(wv0.w);
            bd[4] = half(wv1.x); bd[5] = half(wv1.y); bd[6] = half(wv1.z); bd[7] = half(wv1.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a_frag[4], b_frag[2];
            simdgroup_load(a_frag[0], &As[(sg_row +  0u) * STRIDE + kk], STRIDE);
            simdgroup_load(a_frag[1], &As[(sg_row +  8u) * STRIDE + kk], STRIDE);
            simdgroup_load(a_frag[2], &As[(sg_row + 16u) * STRIDE + kk], STRIDE);
            simdgroup_load(a_frag[3], &As[(sg_row + 24u) * STRIDE + kk], STRIDE);
            simdgroup_load(b_frag[0], &Bs[(sg_col +  0u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_load(b_frag[1], &Bs[(sg_col +  8u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);

            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_multiply_accumulate(acc[i][0], a_frag[i], b_frag[0], acc[i][0]);
                simdgroup_multiply_accumulate(acc[i][1], a_frag[i], b_frag[1], acc[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = (threadgroup float*)AB_s;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        simdgroup_store(acc[i][0], &Cs[(sg_row + i * 8u) * 64u + (sg_col + 0u)], 64);
        simdgroup_store(acc[i][1], &Cs[(sg_row + i * 8u) * 64u + (sg_col + 8u)], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 256u) {
        const uint r = idx >> 6;
        const uint c = idx & 63u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            Y[uint64_t(gt) * p.N + gn] = Cs[r * 64u + c] * S[gn];
        }
    }
}

// Tiled 64x64x64 simdgroup_matrix FP8 E4M3FN Batched GEMM (256 threads = 8 simdgroups, 18 KiB aliased SRAM!)
// Dispatch: grid = ((N + 63)/64, (T + 63)/64, 1), threadgroup = (256, 1, 1)
kernel void gemm_fp8_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    constexpr uint STRIDE = 72u;
    threadgroup half AB_s[128 * STRIDE];
    threadgroup half* As = AB_s;
    threadgroup half* Bs = AB_s + 64u * STRIDE;

    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 64u;
    const uint sg_row = (sg >> 2) * 32u;
    const uint sg_col = (sg & 3u) * 16u;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uchar*    W = sec_base + p.codes_off;
    device const uint16_t* S = (device const uint16_t*)(sec_base + p.scales_off);

    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 3;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        const uint gk = k0 + vc;
        #pragma unroll
        for (uint blk_r = 0u; blk_r < 64u; blk_r += 32u) {
            const uint r = vr + blk_r;
            const uint gt = t0 + r;
            const bool ok_x0 = (gt < p.T && gk + 3u < p.K);
            const bool ok_x1 = (gt < p.T && gk + 7u < p.K);
            const float4 xv0 = ok_x0 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk))      : float4(0.0f);
            const float4 xv1 = ok_x1 ? *((device const float4*)(X + uint64_t(gt) * p.K + gk + 4u)) : float4(0.0f);
            threadgroup half* ad = As + r * STRIDE + vc;
            ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
            ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);

            const uint gn = n0 + r;
            const bool ok_w0 = (gn < p.N && gk + 3u < p.K);
            const bool ok_w1 = (gn < p.N && gk + 7u < p.K);
            const uchar4 wv0 = ok_w0 ? *((device const uchar4*)(W + uint64_t(gn) * p.K + gk))      : uchar4(0);
            const uchar4 wv1 = ok_w1 ? *((device const uchar4*)(W + uint64_t(gn) * p.K + gk + 4u)) : uchar4(0);
            threadgroup half* bd = Bs + r * STRIDE + vc;
            bd[0] = kE4M3FnLut[wv0.x]; bd[1] = kE4M3FnLut[wv0.y]; bd[2] = kE4M3FnLut[wv0.z]; bd[3] = kE4M3FnLut[wv0.w];
            bd[4] = kE4M3FnLut[wv1.x]; bd[5] = kE4M3FnLut[wv1.y]; bd[6] = kE4M3FnLut[wv1.z]; bd[7] = kE4M3FnLut[wv1.w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a_frag[4], b_frag[2];
            simdgroup_load(a_frag[0], &As[(sg_row +  0u) * STRIDE + kk], STRIDE);
            simdgroup_load(a_frag[1], &As[(sg_row +  8u) * STRIDE + kk], STRIDE);
            simdgroup_load(a_frag[2], &As[(sg_row + 16u) * STRIDE + kk], STRIDE);
            simdgroup_load(a_frag[3], &As[(sg_row + 24u) * STRIDE + kk], STRIDE);
            simdgroup_load(b_frag[0], &Bs[(sg_col +  0u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);
            simdgroup_load(b_frag[1], &Bs[(sg_col +  8u) * STRIDE + kk], STRIDE, ulong2(0, 0), true);

            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_multiply_accumulate(acc[i][0], a_frag[i], b_frag[0], acc[i][0]);
                simdgroup_multiply_accumulate(acc[i][1], a_frag[i], b_frag[1], acc[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = (threadgroup float*)AB_s;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        simdgroup_store(acc[i][0], &Cs[(sg_row + i * 8u) * 64u + (sg_col + 0u)], 64);
        simdgroup_store(acc[i][1], &Cs[(sg_row + i * 8u) * 64u + (sg_col + 8u)], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 256u) {
        const uint r = idx >> 6;
        const uint c = idx & 63u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            float v = Cs[r * 64u + c] * bf16_to_f32(S[gn]) * p.post_scale;
            if (p.apply_silu != 0u) v = silu_f32(v);
            Y[uint64_t(gt) * p.N + gn] = v;
        }
    }
}

// Tiled 32x32x32 simdgroup_matrix BF16 Batched GEMM (vectorized + bank-conflict-free!)
kernel void gemm_bf16_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[32 * 40];
    threadgroup half  Bs[32 * 40];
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
    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 2;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint gk = k0 + vc;
        #pragma unroll
        for (uint half_r = 0u; half_r < 32u; half_r += 16u) {
            const uint r = vr + half_r;
            const uint gt = t0 + r;
            float4 xv = (gt < p.T && gk + 3u < p.K)
                ? *((device const float4*)(X + uint64_t(gt) * p.K + gk))
                : float4(0.0f);
            As[r * 40u + vc + 0u] = half(xv.x);
            As[r * 40u + vc + 1u] = half(xv.y);
            As[r * 40u + vc + 2u] = half(xv.z);
            As[r * 40u + vc + 3u] = half(xv.w);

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
            simdgroup_half8x8 a_frag[2], b_frag[2];
            simdgroup_load(a_frag[0], &As[(sg_row + 0u) * 40u + kk], 40);
            simdgroup_load(a_frag[1], &As[(sg_row + 8u) * 40u + kk], 40);
            simdgroup_load(b_frag[0], &Bs[kk * 40u + (sg_col + 0u)], 40);
            simdgroup_load(b_frag[1], &Bs[kk * 40u + (sg_col + 8u)], 40);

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

#endif

// Dedicated BM=8, BN=32, BK=32 simdgroup_matrix kernel for Speculative Verify (T = 4..8)!
// Compact threadgroup footprint (As 640B + Bs 2.5KiB) maximizes 32-core M5 Max occupancy!
// Dispatch: grid = ((N + 31)/32, 1, 1), threadgroup = (128, 1, 1)
kernel void gemm_i8_t8(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[8  * 40];
    threadgroup half  Bs[32 * 40];
    threadgroup float Cs[8  * 32];

    const uint n0 = tgid.x * 32u;
    const uint sg_col = sg * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const int8_t* W = (device const int8_t*)(sec_base + p.codes_off);
    device const float*  S = (device const float*)(sec_base + p.scales_off);

    const uint vr = tid >> 3;         // 0..15
    const uint vc = (tid & 7u) << 2;  // 0,4,...,28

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
            char4 wv = (gn < p.N && gk + 3u < p.K)
                ? *((device const char4*)(W + uint64_t(gn) * p.K + gk))
                : char4(0);
            Bs[(vc + 0u) * 40u + r] = half(wv.x);
            Bs[(vc + 1u) * 40u + r] = half(wv.y);
            Bs[(vc + 2u) * 40u + r] = half(wv.z);
            Bs[(vc + 3u) * 40u + r] = half(wv.w);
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
        if (r < p.T && gn < p.N) {
            Y[uint64_t(r) * p.N + gn] = Cs[idx] * S[gn];
        }
    }
}

kernel void gemm_fp8_t8(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[8  * 40];
    threadgroup half  Bs[32 * 40];
    threadgroup float Cs[8  * 32];

    const uint n0 = tgid.x * 32u;
    const uint sg_col = sg * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uchar*    W = sec_base + p.codes_off;
    device const uint16_t* S = (device const uint16_t*)(sec_base + p.scales_off);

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
            uchar4 wv = (gn < p.N && gk + 3u < p.K)
                ? *((device const uchar4*)(W + uint64_t(gn) * p.K + gk))
                : uchar4(0);
            Bs[(vc + 0u) * 40u + r] = kE4M3FnLut[wv.x];
            Bs[(vc + 1u) * 40u + r] = kE4M3FnLut[wv.y];
            Bs[(vc + 2u) * 40u + r] = kE4M3FnLut[wv.z];
            Bs[(vc + 3u) * 40u + r] = kE4M3FnLut[wv.w];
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
        if (r < p.T && gn < p.N) {
            float v = Cs[idx] * bf16_to_f32(S[gn]) * p.post_scale;
            if (p.apply_silu != 0u) v = silu_f32(v);
            Y[uint64_t(r) * p.N + gn] = v;
        }
    }
}

kernel void gemm_bf16_t8(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  As[8  * 40];
    threadgroup half  Bs[32 * 40];
    threadgroup float Cs[8  * 32];

    const uint n0 = tgid.x * 32u;
    const uint sg_col = sg * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint16_t* W = (device const uint16_t*)(sec_base + p.codes_off);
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
        if (r < p.T && gn < p.N) {
            Y[uint64_t(r) * p.N + gn] = Cs[idx];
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

// Overwrite R_batch rows with projected float32 multimodal (vision) embeddings where vis_mask[t] != 0
// Dispatch: grid = (n_embd / 32, T, 1), threadgroup = (32, 1, 1)
kernel void embed_override_f32_batched(
    device const float*          vis_embds [[buffer(0)]], // [T, n_embd]
    device const uchar*          vis_mask  [[buffer(1)]], // [T]
    device float*                R_batch   [[buffer(2)]], // [T, hc * n_embd]
    constant BatchedEmbedParams& p         [[buffer(3)]],
    uint2                        tgid      [[threadgroup_position_in_grid]],
    uint                         lane      [[thread_index_in_simdgroup]])
{
    const uint t = tgid.y;
    if (t >= p.T || vis_mask[t] == 0u) return;
    const uint d = tgid.x * 32u + lane;
    if (d >= p.n_embd) return;
    const float v = vis_embds[uint64_t(t) * p.n_embd + d];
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
    const uint d4 = gid.x;
    const uint t  = gid.y;
    const uint n4 = p.n_embd >> 2;
    if (d4 >= n4 || t >= p.T) return;

    const uint64_t hcd4 = uint64_t(t) * (p.hc * n4);
    device const float4* xn4   = (device const float4*)xn_batch;
    device const float4* gate4 = (device const float4*)gate_batch;
    device float4*       out4  = (device float4*)mixed_b;
    float4 sum = float4(0.0f);
    for (uint c = 0u; c < p.hc; ++c) {
        const uint64_t idx = hcd4 + uint64_t(c) * n4 + d4;
        const float4 xv = xn4[idx];
        const float4 gv = gate4[idx];
        const float4 sg = float4(sigmoid_f32(gv.x), sigmoid_f32(gv.y), sigmoid_f32(gv.z), sigmoid_f32(gv.w));
        sum = fma(xv, sg, sum);
    }
    out4[uint64_t(t) * n4 + d4] = sum * (1.0f / float(p.hc));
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

// Fused Batched HC Residual Write + Next-Layer RMSNorm (eliminates 80x full R DRAM re-reads!)
// Dispatch: grid = (hc, T, 1), threadgroup = (256, 1, 1)
kernel void hc_gr_write_norm_batched(
    device float*             R_batch    [[buffer(0)]],
    device const float*       bo_batch   [[buffer(1)]],
    device const float*       inj_batch  [[buffer(2)]],
    device const uchar*       dense_base [[buffer(3)]],
    device float*             xn_batch   [[buffer(4)]],
    constant BatchedHcParams& p          [[buffer(5)]],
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
    device float*       rp = R_batch + base;
    device const float* bo = bo_batch + uint64_t(t) * p.n_embd;
    device float*       xn = xn_batch + base;
    device const float* gn = (device const float*)(dense_base + p.norm_off) + c * p.n_embd;
    const float w = 2.0f * sigmoid_f32(inj_batch[uint64_t(t) * p.hc + c] / float(p.hc));

    float ss = 0.0f;
    if (p.n_embd == 2048u) {
        device float4*       rp4 = (device float4*)rp;
        device const float4* bo4 = (device const float4*)bo;
        device float4*       xn4 = (device float4*)xn;
        device const float4* gn4 = (device const float4*)gn;
        const float4 r0 = fma(bo4[tid],        w, rp4[tid]);
        const float4 r1 = fma(bo4[tid + 256u], w, rp4[tid + 256u]);
        rp4[tid]        = r0;
        rp4[tid + 256u] = r1;
        ss = dot(r0, r0) + dot(r1, r1);
        ss = simd_sum(ss);
        if (lane == 0u) partials[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < 8u) ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        const float scale = rsqrt(tot / float(p.n_embd) + p.eps);
        xn4[tid]        = r0 * scale * gn4[tid];
        xn4[tid + 256u] = r1 * scale * gn4[tid + 256u];
    } else {
        for (uint d = tid; d < p.n_embd; d += 256u) {
            const float rv = fma(bo[d], w, rp[d]);
            rp[d] = rv;
            ss = fma(rv, rv, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) partials[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < 8u) ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        const float scale = rsqrt(tot / float(p.n_embd) + p.eps);

        for (uint d = tid; d < p.n_embd; d += 256u) {
            xn[d] = rp[d] * scale * gn[d];
        }
    }
}

// Fused Narrow BF16 Batched GEMM (4 tokens x 4 outputs per TG -> 4x lower X & W DRAM traffic!)
// Ideal for HC inject [T, 8192] x [4, 8192]^T where N <= 16 and K >= 1024.
// Dispatch: grid = ((N + 3)/4, (T + 3)/4, 1), threadgroup = (256, 1, 1)
kernel void gemm_bf16_narrow_batched(
    device const uchar*         sec_base [[buffer(0)]],
    device const float*         X        [[buffer(1)]],
    device float*               Y        [[buffer(2)]],
    constant BatchedGemmParams& p        [[buffer(3)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        lane     [[thread_index_in_simdgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[16][8];
    const uint n0 = tgid.x * 4u;
    const uint t0 = tgid.y * 4u;
    if (n0 >= p.N || t0 >= p.T) return;

    const uint n_cur = min(4u, p.N - n0);
    const uint t_cur = min(4u, p.T - t0);
    const uint n4 = p.K >> 2;

    device const ushort4* w0 = (device const ushort4*)(sec_base + p.codes_off + uint64_t(n0 + 0u) * p.K * 2u);
    device const ushort4* w1 = (n_cur > 1u) ? (device const ushort4*)(sec_base + p.codes_off + uint64_t(n0 + 1u) * p.K * 2u) : w0;
    device const ushort4* w2 = (n_cur > 2u) ? (device const ushort4*)(sec_base + p.codes_off + uint64_t(n0 + 2u) * p.K * 2u) : w0;
    device const ushort4* w3 = (n_cur > 3u) ? (device const ushort4*)(sec_base + p.codes_off + uint64_t(n0 + 3u) * p.K * 2u) : w0;

    device const float4* x0 = (device const float4*)(X + uint64_t(t0 + 0u) * p.K);
    device const float4* x1 = (t_cur > 1u) ? (device const float4*)(X + uint64_t(t0 + 1u) * p.K) : x0;
    device const float4* x2 = (t_cur > 2u) ? (device const float4*)(X + uint64_t(t0 + 2u) * p.K) : x0;
    device const float4* x3 = (t_cur > 3u) ? (device const float4*)(X + uint64_t(t0 + 3u) * p.K) : x0;

    float acc[4][4];
    #pragma unroll
    for (uint ti = 0u; ti < 4u; ++ti)
        for (uint ni = 0u; ni < 4u; ++ni)
            acc[ti][ni] = 0.0f;

    for (uint j = tid; j < n4; j += 256u) {
        const float4 xv0 = x0[j];
        const float4 xv1 = (t_cur > 1u) ? x1[j] : float4(0.0f);
        const float4 xv2 = (t_cur > 2u) ? x2[j] : float4(0.0f);
        const float4 xv3 = (t_cur > 3u) ? x3[j] : float4(0.0f);

        const ushort4 wu0 = w0[j];
        const float4 wf0 = float4(bf16_to_f32(wu0.x), bf16_to_f32(wu0.y), bf16_to_f32(wu0.z), bf16_to_f32(wu0.w));
        acc[0][0] += dot(xv0, wf0);
        acc[1][0] += dot(xv1, wf0);
        acc[2][0] += dot(xv2, wf0);
        acc[3][0] += dot(xv3, wf0);

        if (n_cur > 1u) {
            const ushort4 wu1 = w1[j];
            const float4 wf1 = float4(bf16_to_f32(wu1.x), bf16_to_f32(wu1.y), bf16_to_f32(wu1.z), bf16_to_f32(wu1.w));
            acc[0][1] += dot(xv0, wf1);
            acc[1][1] += dot(xv1, wf1);
            acc[2][1] += dot(xv2, wf1);
            acc[3][1] += dot(xv3, wf1);
        }
        if (n_cur > 2u) {
            const ushort4 wu2 = w2[j];
            const float4 wf2 = float4(bf16_to_f32(wu2.x), bf16_to_f32(wu2.y), bf16_to_f32(wu2.z), bf16_to_f32(wu2.w));
            acc[0][2] += dot(xv0, wf2);
            acc[1][2] += dot(xv1, wf2);
            acc[2][2] += dot(xv2, wf2);
            acc[3][2] += dot(xv3, wf2);
        }
        if (n_cur > 3u) {
            const ushort4 wu3 = w3[j];
            const float4 wf3 = float4(bf16_to_f32(wu3.x), bf16_to_f32(wu3.y), bf16_to_f32(wu3.z), bf16_to_f32(wu3.w));
            acc[0][3] += dot(xv0, wf3);
            acc[1][3] += dot(xv1, wf3);
            acc[2][3] += dot(xv2, wf3);
            acc[3][3] += dot(xv3, wf3);
        }
    }

    #pragma unroll
    for (uint ti = 0u; ti < 4u; ++ti) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            const float s_val = simd_sum(acc[ti][ni]);
            if (lane == 0u) partials[ti * 4u + ni][sg] = s_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint ti = tid >> 2;
        const uint ni = tid & 3u;
        if (ti < t_cur && ni < n_cur) {
            const float tot = partials[tid][0] + partials[tid][1] + partials[tid][2] + partials[tid][3]
                            + partials[tid][4] + partials[tid][5] + partials[tid][6] + partials[tid][7];
            Y[uint64_t(t0 + ti) * p.N + (n0 + ni)] = tot;
        }
    }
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

// Register-vectorized 16-element NVFP4 sub-block dot helper
inline float prefill_nvfp4_sub_dot(uint32_t q0, uint32_t q1, device const float4* xs4) {
    const float4 lo0 = float4(kValuesFp4F[(q0 >>  0) & 0xFu], kValuesFp4F[(q0 >>  8) & 0xFu],
                              kValuesFp4F[(q0 >> 16) & 0xFu], kValuesFp4F[(q0 >> 24) & 0xFu]);
    const float4 hi0 = float4(kValuesFp4F[(q0 >>  4) & 0xFu], kValuesFp4F[(q0 >> 12) & 0xFu],
                              kValuesFp4F[(q0 >> 20) & 0xFu], kValuesFp4F[(q0 >> 28) & 0xFu]);
    const float4 lo1 = float4(kValuesFp4F[(q1 >>  0) & 0xFu], kValuesFp4F[(q1 >>  8) & 0xFu],
                              kValuesFp4F[(q1 >> 16) & 0xFu], kValuesFp4F[(q1 >> 24) & 0xFu]);
    const float4 hi1 = float4(kValuesFp4F[(q1 >>  4) & 0xFu], kValuesFp4F[(q1 >> 12) & 0xFu],
                              kValuesFp4F[(q1 >> 20) & 0xFu], kValuesFp4F[(q1 >> 28) & 0xFu]);
    return dot(lo0, xs4[0]) + dot(lo1, xs4[1]) + dot(hi0, xs4[2]) + dot(hi1, xs4[3]);
}

// Grouped NVFP4 MoE Gate + Up + SwiGLU (Register-Vectorized Multi-Token GEMV!)
// Zero threadgroup memory, zero barriers, zero 16x16 padding waste; loads each active expert's weights
// ONCE per 4-token register tile via coalesced 32-bit loads!
// Dispatch: grid = (n_ff / 4, min(256, T * k_experts), 1), threadgroup = (128, 1, 1)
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
    uint                       lane           [[thread_index_in_simdgroup]],
    uint                       sg             [[simdgroup_index_in_threadgroup]])
{
    const uint eb = tgid.y;
    if (eb >= n_active_buf[0]) return;

    const uint row = tgid.x * 4u + sg;
    if (row >= p.n_ff) return;

    const uint exp_id  = active_experts[eb];
    const uint b_start = bucket_offsets[eb];
    const uint b_end   = bucket_offsets[eb + 1u];
    const uint m_tot   = b_end - b_start;

    const uint nb = p.n_embd >> 6; // 32 blocks (1 block per lane!)
    const uint64_t gu_row_bytes   = uint64_t(nb) * 36u;
    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * gu_row_bytes;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * uint64_t(p.n_ff >> 6) * 36u;
    device const uchar* blob      = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_gate = trailer[0];
    const float s_up   = trailer[1];

    device const uchar* g_row = blob + uint64_t(row) * gu_row_bytes;
    device const uchar* u_row = blob + gu_mat_bytes + uint64_t(row) * gu_row_bytes;

    // Fast path (nb <= 32, e.g. n_embd=2048 -> nb=32): 1 block per lane!
    // Load expert gate+up weights ONCE into registers across ALL m_tot tokens in this bucket!
    if (nb <= 32u) {
        float gd0 = 0.0f, gd1 = 0.0f, gd2 = 0.0f, gd3 = 0.0f;
        float ud0 = 0.0f, ud1 = 0.0f, ud2 = 0.0f, ud3 = 0.0f;
        uint32_t gq0 = 0u, gq1 = 0u, gq2 = 0u, gq3 = 0u, gq4 = 0u, gq5 = 0u, gq6 = 0u, gq7 = 0u;
        uint32_t uq0 = 0u, uq1 = 0u, uq2 = 0u, uq3 = 0u, uq4 = 0u, uq5 = 0u, uq6 = 0u, uq7 = 0u;
        if (lane < nb) {
            device const uchar* gb_ptr = g_row + lane * 36u;
            device const uchar* ub_ptr = u_row + lane * 36u;
            const uchar4 gd4 = *((device const uchar4*)gb_ptr);
            const uchar4 ud4 = *((device const uchar4*)ub_ptr);
            device const uint32_t* gq = (device const uint32_t*)(gb_ptr + 4u);
            device const uint32_t* uq = (device const uint32_t*)(ub_ptr + 4u);

            gd0 = ue4m3_half_to_f32(gd4.x); gd1 = ue4m3_half_to_f32(gd4.y);
            gd2 = ue4m3_half_to_f32(gd4.z); gd3 = ue4m3_half_to_f32(gd4.w);
            ud0 = ue4m3_half_to_f32(ud4.x); ud1 = ue4m3_half_to_f32(ud4.y);
            ud2 = ue4m3_half_to_f32(ud4.z); ud3 = ue4m3_half_to_f32(ud4.w);

            gq0 = gq[0]; gq1 = gq[1]; gq2 = gq[2]; gq3 = gq[3];
            gq4 = gq[4]; gq5 = gq[5]; gq6 = gq[6]; gq7 = gq[7];
            uq0 = uq[0]; uq1 = uq[1]; uq2 = uq[2]; uq3 = uq[3];
            uq4 = uq[4]; uq5 = uq[5]; uq6 = uq[6]; uq7 = uq[7];
        }

        for (uint m0 = 0u; m0 < m_tot; ++m0) {
            const uint tok = bucket_tokens[b_start + m0];
            float ga = 0.0f;
            float ua = 0.0f;
            if (lane < nb) {
                device const float4* xb4 = (device const float4*)(mixed_b + uint64_t(tok) * p.n_embd + lane * 64u);
                ga = fma(prefill_nvfp4_sub_dot(gq0, gq1, xb4 +  0u), gd0, ga);
                ua = fma(prefill_nvfp4_sub_dot(uq0, uq1, xb4 +  0u), ud0, ua);
                ga = fma(prefill_nvfp4_sub_dot(gq2, gq3, xb4 +  4u), gd1, ga);
                ua = fma(prefill_nvfp4_sub_dot(uq2, uq3, xb4 +  4u), ud1, ua);
                ga = fma(prefill_nvfp4_sub_dot(gq4, gq5, xb4 +  8u), gd2, ga);
                ua = fma(prefill_nvfp4_sub_dot(uq4, uq5, xb4 +  8u), ud2, ua);
                ga = fma(prefill_nvfp4_sub_dot(gq6, gq7, xb4 + 12u), gd3, ga);
                ua = fma(prefill_nvfp4_sub_dot(uq6, uq7, xb4 + 12u), ud3, ua);
            }
            const float gv = simd_sum(ga) * s_gate;
            const float uv = simd_sum(ua) * s_up;
            if (lane == 0u) {
                const uint slot = bucket_slots[b_start + m0];
                ff_act_b[(uint64_t(tok) * p.k_experts + slot) * p.n_ff + row] = silu_f32(gv) * uv;
            }
        }
        return;
    }

    // Generic fallback for nb > 32
    for (uint m0 = 0u; m0 < m_tot; m0 += 4u) {
        const uint m_cur = min(4u, m_tot - m0);
        uint toks[4];
        for (uint r = 0u; r < m_cur; ++r) toks[r] = bucket_tokens[b_start + m0 + r];

        float g_acc[4] = {0, 0, 0, 0};
        float u_acc[4] = {0, 0, 0, 0};

        for (uint b = lane; b < nb; b += 32u) {
            device const uchar* gb_ptr = g_row + b * 36u;
            device const uchar* ub_ptr = u_row + b * 36u;
            const uchar4 gd4 = *((device const uchar4*)gb_ptr);
            const uchar4 ud4 = *((device const uchar4*)ub_ptr);
            device const uint32_t* gq = (device const uint32_t*)(gb_ptr + 4u);
            device const uint32_t* uq = (device const uint32_t*)(ub_ptr + 4u);

            const float gd0 = ue4m3_half_to_f32(gd4.x), gd1 = ue4m3_half_to_f32(gd4.y);
            const float gd2 = ue4m3_half_to_f32(gd4.z), gd3 = ue4m3_half_to_f32(gd4.w);
            const float ud0 = ue4m3_half_to_f32(ud4.x), ud1 = ue4m3_half_to_f32(ud4.y);
            const float ud2 = ue4m3_half_to_f32(ud4.z), ud3 = ue4m3_half_to_f32(ud4.w);

            const uint32_t gq0 = gq[0], gq1 = gq[1], gq2 = gq[2], gq3 = gq[3];
            const uint32_t gq4 = gq[4], gq5 = gq[5], gq6 = gq[6], gq7 = gq[7];
            const uint32_t uq0 = uq[0], uq1 = uq[1], uq2 = uq[2], uq3 = uq[3];
            const uint32_t uq4 = uq[4], uq5 = uq[5], uq6 = uq[6], uq7 = uq[7];

            for (uint r = 0u; r < m_cur; ++r) {
                device const float4* xb4 = (device const float4*)(mixed_b + uint64_t(toks[r]) * p.n_embd + b * 64u);
                g_acc[r] = fma(prefill_nvfp4_sub_dot(gq0, gq1, xb4 +  0u), gd0, g_acc[r]);
                u_acc[r] = fma(prefill_nvfp4_sub_dot(uq0, uq1, xb4 +  0u), ud0, u_acc[r]);
                g_acc[r] = fma(prefill_nvfp4_sub_dot(gq2, gq3, xb4 +  4u), gd1, g_acc[r]);
                u_acc[r] = fma(prefill_nvfp4_sub_dot(uq2, uq3, xb4 +  4u), ud1, u_acc[r]);
                g_acc[r] = fma(prefill_nvfp4_sub_dot(gq4, gq5, xb4 +  8u), gd2, g_acc[r]);
                u_acc[r] = fma(prefill_nvfp4_sub_dot(uq4, uq5, xb4 +  8u), ud2, u_acc[r]);
                g_acc[r] = fma(prefill_nvfp4_sub_dot(gq6, gq7, xb4 + 12u), gd3, g_acc[r]);
                u_acc[r] = fma(prefill_nvfp4_sub_dot(uq6, uq7, xb4 + 12u), ud3, u_acc[r]);
            }
        }

        for (uint r = 0u; r < m_cur; ++r) {
            const float gv = simd_sum(g_acc[r]) * s_gate;
            const float uv = simd_sum(u_acc[r]) * s_up;
            if (lane == 0u) {
                const uint slot = bucket_slots[b_start + m0 + r];
                ff_act_b[(uint64_t(toks[r]) * p.k_experts + slot) * p.n_ff + row] = silu_f32(gv) * uv;
            }
        }
    }
}

// Grouped NVFP4 MoE Down projection (Register-Vectorized Multi-Token GEMV!)
// 32 lanes map 1:1 to the 32 sub-blocks (8 blocks x 4 sub-blocks = 512 elements); reads each expert ONCE!
// Dispatch: grid = (n_embd / 4, min(256, T * k_experts), 1), threadgroup = (128, 1, 1)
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
    uint                       lane           [[thread_index_in_simdgroup]],
    uint                       sg             [[simdgroup_index_in_threadgroup]])
{
    const uint eb = tgid.y;
    if (eb >= n_active_buf[0]) return;

    const uint row = tgid.x * 4u + sg;
    if (row >= p.n_embd) return;

    const uint exp_id  = active_experts[eb];
    const uint b_start = bucket_offsets[eb];
    const uint b_end   = bucket_offsets[eb + 1u];
    const uint m_tot   = b_end - b_start;

    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * uint64_t(p.n_embd >> 6) * 36u;
    const uint64_t down_row_bytes = uint64_t(p.n_ff >> 6) * 36u;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * down_row_bytes;
    device const uchar* blob      = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_down = trailer[2];

    const uint b = lane >> 2;  // 0..7
    const uint s = lane & 3u;  // 0..3
    device const uchar* blk_ptr = blob + 2u * gu_mat_bytes + uint64_t(row) * down_row_bytes + b * 36u;
    const float d = ue4m3_half_to_f32(blk_ptr[s]);
    device const uint32_t* q_ptr = (device const uint32_t*)(blk_ptr + 4u + s * 8u);
    const uint32_t q0 = q_ptr[0];
    const uint32_t q1 = q_ptr[1];

    // Weight q0, q1, d loaded ONCE in registers across ALL m_tot tokens in this expert's bucket!!
    for (uint m0 = 0u; m0 < m_tot; ++m0) {
        const uint tok  = bucket_tokens[b_start + m0];
        const uint slot = bucket_slots[b_start + m0];
        device const float4* xs4 = (device const float4*)(ff_act_b + (uint64_t(tok) * p.k_experts + slot) * p.n_ff + b * 64u + s * 16u);
        const float val = simd_sum(prefill_nvfp4_sub_dot(q0, q1, xs4) * d) * s_down;
        if (lane == 0u) {
            exp_parts_b[(uint64_t(tok) * p.k_experts + slot) * p.n_embd + row] = val;
        }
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
    const uint d4 = gid.x;
    const uint t  = gid.y;
    const uint n4 = p.n_embd >> 2;
    if (d4 >= n4 || t >= p.T) return;

    device const float4* ep4  = (device const float4*)exp_parts_b;
    device const float4* sh4  = (device const float4*)shexp_b;
    device float4*       out4 = (device float4*)out_b;
    float4 acc = sh4[uint64_t(t) * n4 + d4];
    for (uint s = 0u; s < p.k_experts; ++s) {
        const float w = top_w_b[uint64_t(t) * p.k_experts + s];
        acc = fma(ep4[(uint64_t(t) * p.k_experts + s) * n4 + d4], w, acc);
    }
    out4[uint64_t(t) * n4 + d4] = acc;
}

// ============================================================================
// True Hardware simdgroup_matrix (8x8 MMA) Grouped NVFP4 MoE Kernels (v0.12.0)
// Tiles M=32 tokens x N=32 outputs x K=64 (1 full BlockNvfp4 per step -> 2x fewer barriers,
// zero half-block re-reads, coalesced non-transposed Bs with hardware transpose simdgroup_load!)
// ============================================================================

inline void nvfp4_unpack_tile_32x64_rowmajor(
    device const uchar* mat_base,
    uint64_t            row_bytes,
    uint                n0,
    uint                N_max,
    uint                k0,
    uint                tid,
    threadgroup half*   Bs) // [32 * 72] indexed as Bs[n_local * 72 + k_local]
{
    constexpr uint STRIDE = 72u;
    const uint n_local = tid >> 2; // 0..31 (1 row per 4 threads)
    const uint sub     = tid & 3u; // 0..3  (1 complete 16-elem sub-block per thread!)
    const uint gn      = n0 + n_local;
    threadgroup half* dst = Bs + n_local * STRIDE + sub * 16u;

    if (gn < N_max) {
        const uint blk_idx = k0 >> 6;
        device const BlockNvfp4* blk = (device const BlockNvfp4*)(mat_base + uint64_t(gn) * row_bytes + uint64_t(blk_idx) * 36u);
        const half d = kUe4M3HalfLut[blk->d[sub] & 0x7Fu];
        device const uint32_t* q32 = (device const uint32_t*)(blk->qs + sub * 8u);
        const uint32_t q0 = q32[0];
        const uint32_t q1 = q32[1];
        dst[ 0] = kValuesFp4H[(q0 >>  0) & 0xFu] * d;
        dst[ 1] = kValuesFp4H[(q0 >>  8) & 0xFu] * d;
        dst[ 2] = kValuesFp4H[(q0 >> 16) & 0xFu] * d;
        dst[ 3] = kValuesFp4H[(q0 >> 24) & 0xFu] * d;
        dst[ 4] = kValuesFp4H[(q1 >>  0) & 0xFu] * d;
        dst[ 5] = kValuesFp4H[(q1 >>  8) & 0xFu] * d;
        dst[ 6] = kValuesFp4H[(q1 >> 16) & 0xFu] * d;
        dst[ 7] = kValuesFp4H[(q1 >> 24) & 0xFu] * d;
        dst[ 8] = kValuesFp4H[(q0 >>  4) & 0xFu] * d;
        dst[ 9] = kValuesFp4H[(q0 >> 12) & 0xFu] * d;
        dst[10] = kValuesFp4H[(q0 >> 20) & 0xFu] * d;
        dst[11] = kValuesFp4H[(q0 >> 28) & 0xFu] * d;
        dst[12] = kValuesFp4H[(q1 >>  4) & 0xFu] * d;
        dst[13] = kValuesFp4H[(q1 >> 12) & 0xFu] * d;
        dst[14] = kValuesFp4H[(q1 >> 20) & 0xFu] * d;
        dst[15] = kValuesFp4H[(q1 >> 28) & 0xFu] * d;
    } else {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) dst[j] = 0.0h;
    }
}

#ifdef OBSIDIAN_HAS_MPP
// Unpack 32x64 NVFP4 tile with 1/16 scale factor baked in so FP16 MPP accumulation NEVER overflows!
inline void nvfp4_unpack_tile_32x64_scaled(
    device const uchar* mat_base,
    uint64_t            row_bytes,
    uint                n0,
    uint                N_max,
    uint                k0,
    uint                tid,
    threadgroup half*   Bs)
{
    const uint n_local = tid >> 2;
    const uint sub     = tid & 3u;
    const uint gn      = n0 + n_local;
    threadgroup half* dst = Bs + n_local * 64u + sub * 16u;

    if (gn < N_max) {
        const uint blk_idx = k0 >> 6;
        device const BlockNvfp4* blk = (device const BlockNvfp4*)(mat_base + uint64_t(gn) * row_bytes + uint64_t(blk_idx) * 36u);
        const half d = kUe4M3HalfLut[blk->d[sub] & 0x7Fu] * 0.0625h;
        device const uint32_t* q32 = (device const uint32_t*)(blk->qs + sub * 8u);
        const uint32_t q0 = q32[0];
        const uint32_t q1 = q32[1];
        dst[ 0] = kValuesFp4H[(q0 >>  0) & 0xFu] * d;
        dst[ 1] = kValuesFp4H[(q0 >>  8) & 0xFu] * d;
        dst[ 2] = kValuesFp4H[(q0 >> 16) & 0xFu] * d;
        dst[ 3] = kValuesFp4H[(q0 >> 24) & 0xFu] * d;
        dst[ 4] = kValuesFp4H[(q1 >>  0) & 0xFu] * d;
        dst[ 5] = kValuesFp4H[(q1 >>  8) & 0xFu] * d;
        dst[ 6] = kValuesFp4H[(q1 >> 16) & 0xFu] * d;
        dst[ 7] = kValuesFp4H[(q1 >> 24) & 0xFu] * d;
        dst[ 8] = kValuesFp4H[(q0 >>  4) & 0xFu] * d;
        dst[ 9] = kValuesFp4H[(q0 >> 12) & 0xFu] * d;
        dst[10] = kValuesFp4H[(q0 >> 20) & 0xFu] * d;
        dst[11] = kValuesFp4H[(q0 >> 28) & 0xFu] * d;
        dst[12] = kValuesFp4H[(q1 >>  4) & 0xFu] * d;
        dst[13] = kValuesFp4H[(q1 >> 12) & 0xFu] * d;
        dst[14] = kValuesFp4H[(q1 >> 20) & 0xFu] * d;
        dst[15] = kValuesFp4H[(q1 >> 28) & 0xFu] * d;
    } else {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) dst[j] = 0.0h;
    }
}

inline void nvfp4_unpack_tile_64x64_scaled(
    device const uchar* mat_base,
    uint64_t            row_bytes,
    uint                n0,
    uint                N_max,
    uint                k0,
    uint                tid,
    threadgroup half*   Bs)
{
    const uint n_half = tid >> 2;
    const uint sub    = tid & 3u;
    const uint blk_idx = k0 >> 6;
    #pragma unroll
    for (uint pass = 0u; pass < 64u; pass += 32u) {
        const uint n_local = n_half + pass;
        const uint gn = n0 + n_local;
        threadgroup half* dst = Bs + n_local * 64u + sub * 16u;
        if (gn < N_max) {
            device const BlockNvfp4* blk = (device const BlockNvfp4*)(mat_base + uint64_t(gn) * row_bytes + uint64_t(blk_idx) * 36u);
            const half d = kUe4M3HalfLut[blk->d[sub] & 0x7Fu] * 0.0625h;
            device const uint32_t* q32 = (device const uint32_t*)(blk->qs + sub * 8u);
            const uint32_t q0 = q32[0];
            const uint32_t q1 = q32[1];
            dst[ 0] = kValuesFp4H[(q0 >>  0) & 0xFu] * d;
            dst[ 1] = kValuesFp4H[(q0 >>  8) & 0xFu] * d;
            dst[ 2] = kValuesFp4H[(q0 >> 16) & 0xFu] * d;
            dst[ 3] = kValuesFp4H[(q0 >> 24) & 0xFu] * d;
            dst[ 4] = kValuesFp4H[(q1 >>  0) & 0xFu] * d;
            dst[ 5] = kValuesFp4H[(q1 >>  8) & 0xFu] * d;
            dst[ 6] = kValuesFp4H[(q1 >> 16) & 0xFu] * d;
            dst[ 7] = kValuesFp4H[(q1 >> 24) & 0xFu] * d;
            dst[ 8] = kValuesFp4H[(q0 >>  4) & 0xFu] * d;
            dst[ 9] = kValuesFp4H[(q0 >> 12) & 0xFu] * d;
            dst[10] = kValuesFp4H[(q0 >> 20) & 0xFu] * d;
            dst[11] = kValuesFp4H[(q0 >> 28) & 0xFu] * d;
            dst[12] = kValuesFp4H[(q1 >>  4) & 0xFu] * d;
            dst[13] = kValuesFp4H[(q1 >> 12) & 0xFu] * d;
            dst[14] = kValuesFp4H[(q1 >> 20) & 0xFu] * d;
            dst[15] = kValuesFp4H[(q1 >> 28) & 0xFu] * d;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) dst[j] = 0.0h;
        }
    }
}

// Apple M5 Neural Accelerator Grouped NVFP4 MoE Gate + Up + SwiGLU (32x32x64, FP16-acc 51 TFLOPs/s, 12 KiB SRAM!)
// Dispatch: grid = ((n_ff + 31)/32, max_active, 1), threadgroup = (128, 1, 1)
kernel void nvfp4_moe_grouped_gu_hwmma(
    device const uchar*        experts_base   [[buffer(0)]],
    device const float*        mixed_b        [[buffer(1)]],
    device const uint32_t*     n_active_buf   [[buffer(2)]],
    device const uint32_t*     active_experts [[buffer(3)]],
    device const uint32_t*     bucket_offsets [[buffer(4)]],
    device const uint32_t*     bucket_tokens  [[buffer(5)]],
    device const uint32_t*     bucket_slots   [[buffer(6)]],
    device float*              ff_act_b       [[buffer(7)]],
    constant BatchedMoeParams& p              [[buffer(8)]],
    uint2                      tgid           [[threadgroup_position_in_grid]],
    uint                       tid            [[thread_index_in_threadgroup]])
{
    const uint eb = tgid.y;
    if (eb >= n_active_buf[0]) return;
    const uint n0 = tgid.x * 32u;
    if (n0 >= p.n_ff) return;

    const uint exp_id  = active_experts[eb];
    const uint b_start = bucket_offsets[eb];
    const uint b_end   = bucket_offsets[eb + 1u];
    const uint m_tot   = b_end - b_start;
    if (m_tot == 0u) return;

    const uint64_t gu_row_bytes   = uint64_t(p.n_embd >> 6) * 36u;
    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * gu_row_bytes;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * uint64_t(p.n_ff >> 6) * 36u;
    device const uchar* blob      = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_gate = trailer[0] * 16.0f;
    const float s_up   = trailer[1] * 16.0f;
    device const uchar* g_base = blob;
    device const uchar* u_base = blob + gu_mat_bytes;

    threadgroup half As[32 * 64];   // 4,096 B
    threadgroup half B_gu[64 * 64]; // 8,192 B: Bg=[0..31], Bu=[32..63]; aliased as Cg+Cu (4,096 B half!)
    threadgroup half* Bg = B_gu;
    threadgroup half* Bu = B_gu + 32u * 64u;
    threadgroup uint tok_tile[32];
    threadgroup uint slot_tile[32];

    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 3;

    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;

    for (uint m0 = 0u; m0 < m_tot; m0 += 32u) {
        const uint m_cur = min(32u, m_tot - m0);
        if (tid < m_cur) {
            tok_tile[tid]  = bucket_tokens[b_start + m0 + tid];
            slot_tile[tid] = bucket_slots[b_start + m0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cg = mm.get_destination_cooperative_tensor<
            tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
            tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
            half>();
        auto cu = mm.get_destination_cooperative_tensor<
            tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
            tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
            half>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) cg[i] = 0.0h;
            if (cu.is_valid_element(i)) cu[i] = 0.0h;
        }

        for (uint k0 = 0u; k0 < p.n_embd; k0 += 64u) {
            #pragma unroll
            for (uint half_r = 0u; half_r < 32u; half_r += 16u) {
                const uint r = vr + half_r;
                const bool ok = (r < m_cur);
                device const float* xp = ok ? (mixed_b + uint64_t(tok_tile[r]) * p.n_embd + k0 + vc) : nullptr;
                const float4 xv0 = ok ? *((device const float4*)(xp))      : float4(0.0f);
                const float4 xv1 = ok ? *((device const float4*)(xp + 4u)) : float4(0.0f);
                threadgroup half* ad = As + r * 64u + vc;
                ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
                ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);
            }

            nvfp4_unpack_tile_32x64_scaled(g_base, gu_row_bytes, n0, p.n_ff, k0, tid, Bg);
            nvfp4_unpack_tile_32x64_scaled(u_base, gu_row_bytes, n0, p.n_ff, k0, tid, Bu);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tA  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(64, 32));
            auto tBg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bg, dextents<int, 2>(64, 32));
            auto tBu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bu, dextents<int, 2>(64, 32));
            mm.run(tA, tBg, cg);
            mm.run(tA, tBu, cu);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup half* Cg = B_gu;
        threadgroup half* Cu = B_gu + 32u * 32u;
        auto tCg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Cg, dextents<int, 2>(32, 32));
        auto tCu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Cu, dextents<int, 2>(32, 32));
        cg.store(tCg);
        cu.store(tCu);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < m_cur * 32u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gn = n0 + c;
            if (gn < p.n_ff) {
                const float gv = float(Cg[idx]) * s_gate;
                const float uv = float(Cu[idx]) * s_up;
                const uint tok  = tok_tile[r];
                const uint slot = slot_tile[r];
                ff_act_b[(uint64_t(tok) * p.k_experts + slot) * p.n_ff + gn] = silu_f32(gv) * uv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Apple M5 Neural Accelerator Grouped NVFP4 MoE Down (32x64x64, FP16-acc 51 TFLOPs/s, 12 KiB SRAM!)
// Dispatch: grid = ((n_embd + 63)/64, max_active, 1), threadgroup = (128, 1, 1)
kernel void nvfp4_moe_grouped_down_hwmma(
    device const uchar*        experts_base   [[buffer(0)]],
    device const float*        ff_act_b       [[buffer(1)]],
    device const uint32_t*     n_active_buf   [[buffer(2)]],
    device const uint32_t*     active_experts [[buffer(3)]],
    device const uint32_t*     bucket_offsets [[buffer(4)]],
    device const uint32_t*     bucket_tokens  [[buffer(5)]],
    device const uint32_t*     bucket_slots   [[buffer(6)]],
    device float*              exp_parts_b    [[buffer(7)]],
    constant BatchedMoeParams& p              [[buffer(8)]],
    uint2                      tgid           [[threadgroup_position_in_grid]],
    uint                       tid            [[thread_index_in_threadgroup]])
{
    const uint eb = tgid.y;
    if (eb >= n_active_buf[0]) return;
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.n_embd) return;

    const uint exp_id  = active_experts[eb];
    const uint b_start = bucket_offsets[eb];
    const uint b_end   = bucket_offsets[eb + 1u];
    const uint m_tot   = b_end - b_start;
    if (m_tot == 0u) return;

    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * uint64_t(p.n_embd >> 6) * 36u;
    const uint64_t down_row_bytes = uint64_t(p.n_ff >> 6) * 36u;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * down_row_bytes;
    device const uchar* blob      = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_down = trailer[2] * 16.0f;
    device const uchar* d_base = blob + 2u * gu_mat_bytes;

    threadgroup half As[32 * 64]; // 4,096 B
    threadgroup half Bs[64 * 64]; // 8,192 B (aliased as Cs[32*64] half = 4,096 B in epilogue!)
    threadgroup uint tok_tile[32];
    threadgroup uint slot_tile[32];

    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 3;

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;

    for (uint m0 = 0u; m0 < m_tot; m0 += 32u) {
        const uint m_cur = min(32u, m_tot - m0);
        if (tid < m_cur) {
            tok_tile[tid]  = bucket_tokens[b_start + m0 + tid];
            slot_tile[tid] = bucket_slots[b_start + m0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto acc = mm.get_destination_cooperative_tensor<
            tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
            tensor<threadgroup half, dextents<int, 2>, tensor_inline>,
            half>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0h;
        }

        for (uint k0 = 0u; k0 < p.n_ff; k0 += 64u) {
            #pragma unroll
            for (uint half_r = 0u; half_r < 32u; half_r += 16u) {
                const uint r = vr + half_r;
                const bool ok = (r < m_cur);
                device const float* xp = ok ? (ff_act_b + (uint64_t(tok_tile[r]) * p.k_experts + slot_tile[r]) * p.n_ff + k0 + vc) : nullptr;
                const float4 xv0 = ok ? *((device const float4*)(xp))      : float4(0.0f);
                const float4 xv1 = ok ? *((device const float4*)(xp + 4u)) : float4(0.0f);
                threadgroup half* ad = As + r * 64u + vc;
                ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
                ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);
            }

            nvfp4_unpack_tile_64x64_scaled(d_base, down_row_bytes, n0, p.n_embd, k0, tid, Bs);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(64, 32));
            auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 64));
            mm.run(tA, tB, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup half* Cs = Bs;
        auto tC = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(Cs, dextents<int, 2>(64, 32));
        acc.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < m_cur * 64u; idx += 128u) {
            const uint r = idx >> 6;
            const uint c = idx & 63u;
            const uint gn = n0 + c;
            if (gn < p.n_embd) {
                const uint tok  = tok_tile[r];
                const uint slot = slot_tile[r];
                exp_parts_b[(uint64_t(tok) * p.k_experts + slot) * p.n_embd + gn] = float(Cs[idx]) * s_down;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#else
// Grouped NVFP4 MoE Gate + Up + SwiGLU via hardware simdgroup_matrix MMA (M=32, N=32, K=64!)
// Dispatch: grid = ((n_ff + 31)/32, min(256, T * k_experts), 1), threadgroup = (128, 1, 1)
kernel void nvfp4_moe_grouped_gu_hwmma(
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

    const uint n0 = tgid.x * 32u;
    if (n0 >= p.n_ff) return;

    const uint exp_id  = active_experts[eb];
    const uint b_start = bucket_offsets[eb];
    const uint b_end   = bucket_offsets[eb + 1u];
    const uint m_tot   = b_end - b_start;
    if (m_tot == 0u) return;

    const uint64_t gu_row_bytes   = uint64_t(p.n_embd >> 6) * 36u;
    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * gu_row_bytes;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * uint64_t(p.n_ff >> 6) * 36u;
    device const uchar* blob      = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_gate = trailer[0];
    const float s_up   = trailer[1];
    device const uchar* g_base = blob;
    device const uchar* u_base = blob + gu_mat_bytes;

    constexpr uint STRIDE = 72u;
    threadgroup half  As[32 * STRIDE];     // 4,608 B
    threadgroup half  B_gu[64 * STRIDE];   // 9,216 B: Bg=[0..31], Bu=[32..63]; aliased as Cg+Cu (4,096 B)
    threadgroup half* Bg = B_gu;
    threadgroup half* Bu = B_gu + 32u * STRIDE;
    threadgroup uint  tok_tile[32];
    threadgroup uint  slot_tile[32];

    // 128 threads: vr=0..15, vc=0,8,16,...,56 (2 float4 loads per thread -> 16x64 per pass)
    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 3;
    const uint sg_col = sg * 8u;

    for (uint m0 = 0u; m0 < m_tot; m0 += 32u) {
        const uint m_cur = min(32u, m_tot - m0);
        const bool has_hi = (m_cur > 16u);
        if (tid < m_cur) {
            tok_tile[tid]  = bucket_tokens[b_start + m0 + tid];
            slot_tile[tid] = bucket_slots[b_start + m0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc_g[4], acc_u[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            acc_g[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint k0 = 0u; k0 < p.n_embd; k0 += 64u) {
            {
                const bool ok = (vr < m_cur);
                device const float* xp = ok ? (mixed_b + uint64_t(tok_tile[vr]) * p.n_embd + k0 + vc) : nullptr;
                const float4 xv0 = ok ? *((device const float4*)(xp))      : float4(0.0f);
                const float4 xv1 = ok ? *((device const float4*)(xp + 4u)) : float4(0.0f);
                threadgroup half* ad = As + vr * STRIDE + vc;
                ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
                ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);
            }
            if (has_hi) {
                const uint r = vr + 16u;
                const bool ok = (r < m_cur);
                device const float* xp = ok ? (mixed_b + uint64_t(tok_tile[r]) * p.n_embd + k0 + vc) : nullptr;
                const float4 xv0 = ok ? *((device const float4*)(xp))      : float4(0.0f);
                const float4 xv1 = ok ? *((device const float4*)(xp + 4u)) : float4(0.0f);
                threadgroup half* ad = As + r * STRIDE + vc;
                ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
                ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);
            }

            nvfp4_unpack_tile_32x64_rowmajor(g_base, gu_row_bytes, n0, p.n_ff, k0, tid, Bg);
            nvfp4_unpack_tile_32x64_rowmajor(u_base, gu_row_bytes, n0, p.n_ff, k0, tid, Bu);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_hi) {
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, a2, a3, bg, bu;
                    simdgroup_load(a0, &As[ 0u * STRIDE + kk], STRIDE);
                    simdgroup_load(a1, &As[ 8u * STRIDE + kk], STRIDE);
                    simdgroup_load(a2, &As[16u * STRIDE + kk], STRIDE);
                    simdgroup_load(a3, &As[24u * STRIDE + kk], STRIDE);
                    simdgroup_load(bg, &Bg[sg_col * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                    simdgroup_load(bu, &Bu[sg_col * STRIDE + kk], STRIDE, ulong2(0, 0), true);

                    simdgroup_multiply_accumulate(acc_g[0], a0, bg, acc_g[0]);
                    simdgroup_multiply_accumulate(acc_g[1], a1, bg, acc_g[1]);
                    simdgroup_multiply_accumulate(acc_g[2], a2, bg, acc_g[2]);
                    simdgroup_multiply_accumulate(acc_g[3], a3, bg, acc_g[3]);
                    simdgroup_multiply_accumulate(acc_u[0], a0, bu, acc_u[0]);
                    simdgroup_multiply_accumulate(acc_u[1], a1, bu, acc_u[1]);
                    simdgroup_multiply_accumulate(acc_u[2], a2, bu, acc_u[2]);
                    simdgroup_multiply_accumulate(acc_u[3], a3, bu, acc_u[3]);
                }
            } else {
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, bg, bu;
                    simdgroup_load(a0, &As[0u * STRIDE + kk], STRIDE);
                    simdgroup_load(a1, &As[8u * STRIDE + kk], STRIDE);
                    simdgroup_load(bg, &Bg[sg_col * STRIDE + kk], STRIDE, ulong2(0, 0), true);
                    simdgroup_load(bu, &Bu[sg_col * STRIDE + kk], STRIDE, ulong2(0, 0), true);

                    simdgroup_multiply_accumulate(acc_g[0], a0, bg, acc_g[0]);
                    simdgroup_multiply_accumulate(acc_g[1], a1, bg, acc_g[1]);
                    simdgroup_multiply_accumulate(acc_u[0], a0, bu, acc_u[0]);
                    simdgroup_multiply_accumulate(acc_u[1], a1, bu, acc_u[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* Cg = (threadgroup float*)B_gu;
        threadgroup float* Cu = Cg + 16u * 32u;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint r_base = half_i * 16u;
            if (r_base >= m_cur) break;
            const uint rows_h = min(16u, m_cur - r_base);
            simdgroup_store(acc_g[half_i * 2u + 0u], &Cg[0u * 32u + sg_col], 32);
            simdgroup_store(acc_g[half_i * 2u + 1u], &Cg[8u * 32u + sg_col], 32);
            simdgroup_store(acc_u[half_i * 2u + 0u], &Cu[0u * 32u + sg_col], 32);
            simdgroup_store(acc_u[half_i * 2u + 1u], &Cu[8u * 32u + sg_col], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < rows_h * 32u; idx += 128u) {
                const uint r = idx >> 5;
                const uint c = idx & 31u;
                const uint gn = n0 + c;
                if (gn < p.n_ff) {
                    const float gv = Cg[r * 32u + c] * s_gate;
                    const float uv = Cu[r * 32u + c] * s_up;
                    const uint tok  = tok_tile[r_base + r];
                    const uint slot = slot_tile[r_base + r];
                    ff_act_b[(uint64_t(tok) * p.k_experts + slot) * p.n_ff + gn] = silu_f32(gv) * uv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Grouped NVFP4 MoE Down projection via hardware simdgroup_matrix MMA (M=32, N=32, K=64!)
// Dispatch: grid = ((n_embd + 31)/32, min(256, T * k_experts), 1), threadgroup = (128, 1, 1)
kernel void nvfp4_moe_grouped_down_hwmma(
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

    const uint n0 = tgid.x * 32u;
    if (n0 >= p.n_embd) return;

    const uint exp_id  = active_experts[eb];
    const uint b_start = bucket_offsets[eb];
    const uint b_end   = bucket_offsets[eb + 1u];
    const uint m_tot   = b_end - b_start;
    if (m_tot == 0u) return;

    const uint64_t gu_mat_bytes   = uint64_t(p.n_ff) * uint64_t(p.n_embd >> 6) * 36u;
    const uint64_t down_row_bytes = uint64_t(p.n_ff >> 6) * 36u;
    const uint64_t down_mat_bytes = uint64_t(p.n_embd) * down_row_bytes;
    device const uchar* blob      = experts_base + p.layer_off + uint64_t(exp_id) * p.blob_bytes;
    device const float* trailer   = (device const float*)(blob + 2u * gu_mat_bytes + down_mat_bytes);
    const float s_down = trailer[2];
    device const uchar* d_base = blob + 2u * gu_mat_bytes;

    constexpr uint STRIDE = 72u;
    threadgroup half As[32 * STRIDE]; // 4,608 B
    threadgroup half Bs[32 * STRIDE]; // 4,608 B (aliased as Cs[16*32] = 2,048 B in epilogue!)
    threadgroup uint tok_tile[32];
    threadgroup uint slot_tile[32];

    const uint vr = tid >> 3;
    const uint vc = (tid & 7u) << 3;
    const uint sg_col = sg * 8u;

    for (uint m0 = 0u; m0 < m_tot; m0 += 32u) {
        const uint m_cur = min(32u, m_tot - m0);
        const bool has_hi = (m_cur > 16u);
        if (tid < m_cur) {
            tok_tile[tid]  = bucket_tokens[b_start + m0 + tid];
            slot_tile[tid] = bucket_slots[b_start + m0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.n_ff; k0 += 64u) {
            {
                const bool ok = (vr < m_cur);
                device const float* xp = ok ? (ff_act_b + (uint64_t(tok_tile[vr]) * p.k_experts + slot_tile[vr]) * p.n_ff + k0 + vc) : nullptr;
                const float4 xv0 = ok ? *((device const float4*)(xp))      : float4(0.0f);
                const float4 xv1 = ok ? *((device const float4*)(xp + 4u)) : float4(0.0f);
                threadgroup half* ad = As + vr * STRIDE + vc;
                ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
                ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);
            }
            if (has_hi) {
                const uint r = vr + 16u;
                const bool ok = (r < m_cur);
                device const float* xp = ok ? (ff_act_b + (uint64_t(tok_tile[r]) * p.k_experts + slot_tile[r]) * p.n_ff + k0 + vc) : nullptr;
                const float4 xv0 = ok ? *((device const float4*)(xp))      : float4(0.0f);
                const float4 xv1 = ok ? *((device const float4*)(xp + 4u)) : float4(0.0f);
                threadgroup half* ad = As + r * STRIDE + vc;
                ad[0] = half(xv0.x); ad[1] = half(xv0.y); ad[2] = half(xv0.z); ad[3] = half(xv0.w);
                ad[4] = half(xv1.x); ad[5] = half(xv1.y); ad[6] = half(xv1.z); ad[7] = half(xv1.w);
            }

            nvfp4_unpack_tile_32x64_rowmajor(d_base, down_row_bytes, n0, p.n_embd, k0, tid, Bs);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_hi) {
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, a2, a3, b0;
                    simdgroup_load(a0, &As[ 0u * STRIDE + kk], STRIDE);
                    simdgroup_load(a1, &As[ 8u * STRIDE + kk], STRIDE);
                    simdgroup_load(a2, &As[16u * STRIDE + kk], STRIDE);
                    simdgroup_load(a3, &As[24u * STRIDE + kk], STRIDE);
                    simdgroup_load(b0, &Bs[sg_col * STRIDE + kk], STRIDE, ulong2(0, 0), true);

                    simdgroup_multiply_accumulate(acc[0], a0, b0, acc[0]);
                    simdgroup_multiply_accumulate(acc[1], a1, b0, acc[1]);
                    simdgroup_multiply_accumulate(acc[2], a2, b0, acc[2]);
                    simdgroup_multiply_accumulate(acc[3], a3, b0, acc[3]);
                }
            } else {
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, b0;
                    simdgroup_load(a0, &As[0u * STRIDE + kk], STRIDE);
                    simdgroup_load(a1, &As[8u * STRIDE + kk], STRIDE);
                    simdgroup_load(b0, &Bs[sg_col * STRIDE + kk], STRIDE, ulong2(0, 0), true);

                    simdgroup_multiply_accumulate(acc[0], a0, b0, acc[0]);
                    simdgroup_multiply_accumulate(acc[1], a1, b0, acc[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* Cs = (threadgroup float*)Bs;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint r_base = half_i * 16u;
            if (r_base >= m_cur) break;
            const uint rows_h = min(16u, m_cur - r_base);
            simdgroup_store(acc[half_i * 2u + 0u], &Cs[0u * 32u + sg_col], 32);
            simdgroup_store(acc[half_i * 2u + 1u], &Cs[8u * 32u + sg_col], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < rows_h * 32u; idx += 128u) {
                const uint r = idx >> 5;
                const uint c = idx & 31u;
                const uint gn = n0 + c;
                if (gn < p.n_embd) {
                    const uint tok  = tok_tile[r_base + r];
                    const uint slot = slot_tile[r_base + r];
                    exp_parts_b[(uint64_t(tok) * p.k_experts + slot) * p.n_embd + gn] = Cs[r * 32u + c] * s_down;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#endif
