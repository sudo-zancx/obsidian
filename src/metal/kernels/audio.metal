#include "common.metal"
#if defined(OBSIDIAN_HAS_MPP) && OBSIDIAN_HAS_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

struct AudioIm2ColParams {
    uint Cin;
    uint Tin;
    uint Tout;
    uint stride;
    uint is_row_major; // 0: input is [Cin, Tin] (mel), 1: input is [Tin, Cin] (after conv1)
};

struct AudioLnParams {
    uint64_t w_off;
    uint64_t b_off;
    uint     rows;
    uint     cols;
    float    eps;
};

struct AudioGemmParams {
    uint64_t w_off;
    uint64_t b_off;
    uint     T;
    uint     K;
    uint     N;
    uint     has_bias;
    uint     apply_gelu;
    uint     add_residual;
};

struct AudioAttnParams {
    uint  N;
    uint  E;
    uint  H;
    uint  D;
    float scale;
};

struct AudioStackParams {
    uint64_t norm_w_off;
    uint     n_enc;        // 1500
    uint     n_tok;        // trimmed real output tokens (1..188)
    uint     d_model;      // 1280
    uint     stack_factor; // 8
    float    eps;          // 1e-6
};

struct AudioSwigluParams {
    uint64_t norm_w_off;
    uint     n_tok;
    uint     half_dim;     // 2048
    float    eps;          // 1e-6
};

inline float gelu_erf_f32(float x) {
    // Abramowitz & Stegun 7.1.26 erf(z) approximation (max err < 1.5e-7)
    const float z = x * 0.7071067811865475f;
    const float az = fabs(z);
    const float t = 1.0f / (1.0f + 0.3275911f * az);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    const float erfv = copysign(1.0f - poly * exp(-az * az), z);
    return 0.5f * x * (1.0f + erfv);
}

// im2col for Conv1d(k=3, pad=1, stride=1 or 2) -> half [Tout_pad64, Cin * 3]
// Weight layout in GGUF is [Cout, Cin, 3] -> contiguous inner K = Cin*3 with index (ci*3 + k)
kernel void audio_im2col_f16(
    device const float*         X      [[buffer(0)]],
    device half*                Y_f16  [[buffer(1)]],
    constant AudioIm2ColParams& p      [[buffer(2)]],
    uint2                       gid    [[thread_position_in_grid]])
{
    const uint col = gid.x; // 0 .. Cin*3 - 1
    const uint t   = gid.y; // 0 .. Tout_pad64 - 1
    const uint K   = p.Cin * 3u;
    const uint T_pad = ((p.Tout + 63u) / 64u) * 64u;
    if (col >= K || t >= T_pad) return;
    if (t >= p.Tout) {
        Y_f16[uint64_t(t) * K + col] = half(0.0f);
        return;
    }
    const uint ci = col / 3u;
    const uint k  = col - ci * 3u;
    const int tin = int(t * p.stride) + int(k) - 1;
    float v = 0.0f;
    if (tin >= 0 && tin < int(p.Tin)) {
        if (p.is_row_major == 0u) {
            v = X[uint64_t(ci) * p.Tin + uint(tin)];
        } else {
            v = X[uint64_t(tin) * p.Cin + ci];
        }
    }
    Y_f16[uint64_t(t) * K + col] = half(v);
}

// Add Whisper learned sinusoidal/position embeddings a.position_embd.weight [1500, 1280]
kernel void audio_add_pos_embd(
    device const uchar* mm_base [[buffer(0)]],
    device float*       X       [[buffer(1)]],
    constant uint64_t&  pos_off [[buffer(2)]],
    constant uint2&     dims    [[buffer(3)]], // (T=1500, D=1280)
    uint2               gid     [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= dims.y || t >= dims.x) return;
    device const float* pos = (device const float*)(mm_base + pos_off);
    const uint64_t idx = uint64_t(t) * dims.y + c;
    X[idx] += pos[idx];
}

// Row-wise LayerNorm -> writes F32 OR half [rows_pad64, cols]
kernel void audio_layernorm_f16(
    device const uchar*     mm_base [[buffer(0)]],
    device const float*     X       [[buffer(1)]],
    device half*            Y_f16   [[buffer(2)]],
    constant AudioLnParams& p       [[buffer(3)]],
    uint                    row     [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]])
{
    const uint T_pad = ((p.rows + 63u) / 64u) * 64u;
    if (row >= T_pad) return;
    if (row >= p.rows) {
        for (uint c = tid; c < p.cols; c += 256u) {
            Y_f16[uint64_t(row) * p.cols + c] = half(0.0f);
        }
        return;
    }
    device const float* w = (device const float*)(mm_base + p.w_off);
    device const float* b = (device const float*)(mm_base + p.b_off);
    device const float* xr = X + uint64_t(row) * p.cols;
    device half* yr = Y_f16 + uint64_t(row) * p.cols;

    float sum = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) sum += xr[c];
    threadgroup float s_buf[8];
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = tot / float(p.cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = s_buf[0];

    float vsum = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        const float d = xr[c] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = s_buf[0];

    for (uint c = tid; c < p.cols; c += 256u) {
        yr[c] = half((xr[c] - mean) * inv * w[c] + b[c]);
    }
}

// Row-wise LayerNorm writing F32 (for post_ln)
kernel void audio_layernorm_f32(
    device const uchar*     mm_base [[buffer(0)]],
    device const float*     X       [[buffer(1)]],
    device float*           Y       [[buffer(2)]],
    constant AudioLnParams& p       [[buffer(3)]],
    uint                    row     [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]])
{
    if (row >= p.rows) return;
    device const float* w = (device const float*)(mm_base + p.w_off);
    device const float* b = (device const float*)(mm_base + p.b_off);
    device const float* xr = X + uint64_t(row) * p.cols;
    device float* yr = Y + uint64_t(row) * p.cols;

    float sum = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) sum += xr[c];
    threadgroup float s_buf[8];
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = tot / float(p.cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = s_buf[0];

    float vsum = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        const float d = xr[c] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = s_buf[0];

    for (uint c = tid; c < p.cols; c += 256u) {
        yr[c] = (xr[c] - mean) * inv * w[c] + b[c];
    }
}

// Convert F32 [T, K] -> half [T_pad64, K]
kernel void audio_f32_to_f16_pad(
    device const float* X     [[buffer(0)]],
    device half*        Y_f16 [[buffer(1)]],
    constant uint2&     dims  [[buffer(2)]], // (T, K)
    uint2               gid   [[thread_position_in_grid]])
{
    const uint k = gid.x;
    const uint t = gid.y;
    const uint T_pad = ((dims.x + 63u) / 64u) * 64u;
    if (k >= dims.y || t >= T_pad) return;
    Y_f16[uint64_t(t) * dims.y + k] = (t < dims.x) ? half(X[uint64_t(t) * dims.y + k]) : half(0.0f);
}

#if defined(OBSIDIAN_HAS_MPP) && OBSIDIAN_HAS_MPP
// Apple M5 Neural Accelerator Direct 64x64 FP16 GEMM (51 TFLOPs/s, ZERO SRAM!) + Fused Bias / GELU_ERF / Residual
// Dispatch: grid = (N/64, T_pad/64, 1), threadgroup = (128, 1, 1)
kernel void audio_gemm_f16_mpp(
    device const uchar*       mm_base [[buffer(0)]],
    device half*              X_f16   [[buffer(1)]],
    device float*             Y       [[buffer(2)]],
    constant AudioGemmParams& p       [[buffer(3)]],
    uint2                     tgid    [[threadgroup_position_in_grid]])
{
    const uint n0 = tgid.x * 64u;
    const uint t0 = tgid.y * 64u;
    const uint T_pad = ((p.T + 63u) / 64u) * 64u;

    device half* W = (device half*)(mm_base + p.w_off);
    device const float* B = (device const float*)(mm_base + p.b_off);

    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(X_f16, dextents<int, 2>(int(p.K), int(T_pad)));
    auto tW = tensor<device half, dextents<int, 2>, tensor_inline>(W,     dextents<int, 2>(int(p.K), int(p.N)));
    auto sX = tX.slice<dynamic_extent, 64>(0, int(t0));
    auto sW = tW.slice<dynamic_extent, 64>(0, int(n0));

    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_extent, false, true, false);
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
                float v = acc[i] + ((p.has_bias != 0u) ? B[gn] : 0.0f);
                if (p.apply_gelu != 0u) v = gelu_erf_f32(v);
                const uint64_t out_i = uint64_t(gt) * p.N + gn;
                if (p.add_residual != 0u) Y[out_i] += v;
                else                      Y[out_i] = v;
            }
        }
    }
}
#endif

// Universal Metal 3 simdgroup_matrix FP16 GEMM fallback (32x32 tiles, 128 threads)
// Dispatch: grid = ((N+31)/32, (T+31)/32, 1), threadgroup = (128, 1, 1)
kernel void audio_gemm_f16_mma(
    device const uchar*       mm_base [[buffer(0)]],
    device const half*        X_f16   [[buffer(1)]],
    device float*             Y       [[buffer(2)]],
    constant AudioGemmParams& p       [[buffer(3)]],
    uint2                     tgid    [[threadgroup_position_in_grid]],
    uint                      tid     [[thread_index_in_threadgroup]])
{
    threadgroup half As[32 * 32];
    threadgroup half Bs[32 * 32];
    const uint n0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg = tid >> 5;
    const uint sg_r = (sg >> 1) * 16u;
    const uint sg_c = (sg & 1u) * 16u;

    device const half* W = (device const half*)(mm_base + p.w_off);
    device const float* B = (device const float*)(mm_base + p.b_off);

    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);
    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gt = t0 + r;
            const uint gn = n0 + r;
            const uint gk = k0 + c;
            As[r * 32u + c] = (gt < p.T && gk < p.K) ? X_f16[uint64_t(gt) * p.K + gk] : half(0.0f);
            Bs[c * 32u + r] = (gn < p.N && gk < p.K) ? W[uint64_t(gn) * p.K + gk]     : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_r + 0u) * 32u + kk, 32u);
            simdgroup_load(a1, As + (sg_r + 8u) * 32u + kk, 32u);
            simdgroup_load(b0, Bs + kk * 32u + (sg_c + 0u), 32u);
            simdgroup_load(b1, Bs + kk * 32u + (sg_c + 8u), 32u);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32 * 32];
    simdgroup_store(c00, Cs + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);
    simdgroup_store(c01, Cs + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);
    simdgroup_store(c10, Cs + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);
    simdgroup_store(c11, Cs + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gt = t0 + r;
        const uint gn = n0 + c;
        if (gt < p.T && gn < p.N) {
            float v = Cs[idx] + ((p.has_bias != 0u) ? B[gn] : 0.0f);
            if (p.apply_gelu != 0u) v = gelu_erf_f32(v);
            const uint64_t out_i = uint64_t(gt) * p.N + gn;
            if (p.add_residual != 0u) Y[out_i] += v;
            else                      Y[out_i] = v;
        }
    }
}

// Fast bidirectional multi-head attention for Whisper Encoder (N=1500, H=20, D=64)
// 1 simdgroup (32 threads) per query row, 4 simdgroups (128 threads) per threadgroup = 4 query rows per TG!
// Dispatch: grid = (H, (N+3)/4, 1), threadgroup = (128, 1, 1)
kernel void audio_attn_bidirectional(
    device const float*       Q   [[buffer(0)]],
    device const float*       K   [[buffer(1)]],
    device const float*       V   [[buffer(2)]],
    device half*              Out [[buffer(3)]], // writes half [N_pad64, E] directly for O-proj!
    constant AudioAttnParams& p   [[buffer(4)]],
    uint2                     tgid [[threadgroup_position_in_grid]],
    uint                      tid  [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint qi = tgid.y * 4u + sg;
    if (h >= p.H) return;

    const uint N_pad = ((p.N + 63u) / 64u) * 64u;
    const uint h_off = h * p.D; // D = 64

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < p.N) {
        device const float* qp = Q + uint64_t(qi) * p.E + h_off;
        q0 = qp[lane] * p.scale;
        q1 = qp[lane + 32u] * p.scale;
    }

    // Tile K and V in threadgroup memory (16 keys at a time: 16 * 64 * 2 * 2B = 4 KiB!)
    threadgroup half Ks[16 * 64];
    threadgroup half Vs[16 * 64];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (uint k_base = 0; k_base < p.N; k_base += 16u) {
        // Cooperatively load 16 K and V vectors (16 * 64 = 1024 floats / 128 threads = 8 floats/thread)
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint ki = idx >> 6;
            const uint d  = idx & 63u;
            const uint gk = k_base + ki;
            if (gk < p.N) {
                const uint64_t off = uint64_t(gk) * p.E + h_off + d;
                Ks[idx] = half(K[off]);
                Vs[idx] = half(V[off]);
            } else {
                Ks[idx] = half(0.0f);
                Vs[idx] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (qi < p.N) {
            const uint k_end = min(16u, p.N - k_base);
            for (uint ki = 0; ki < k_end; ++ki) {
                const uint base = ki * 64u;
                float dot = q0 * float(Ks[base + lane]) + q1 * float(Ks[base + lane + 32u]);
                dot = simd_sum(dot);
                const float new_m = max(m_max, dot);
                const float alpha = exp(m_max - new_m);
                const float w = exp(dot - new_m);
                o0 = o0 * alpha + w * float(Vs[base + lane]);
                o1 = o1 * alpha + w * float(Vs[base + lane + 32u]);
                l_sum = l_sum * alpha + w;
                m_max = new_m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qi < p.N) {
        const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device half* op = Out + uint64_t(qi) * p.E + h_off;
        op[lane]       = half(o0 * inv);
        op[lane + 32u] = half(o1 * inv);
    } else if (qi < N_pad) {
        device half* op = Out + uint64_t(qi) * p.E + h_off;
        op[lane]       = half(0.0f);
        op[lane + 32u] = half(0.0f);
    }
}

// Ultravox v0.6 Stage 1: Stack 8 consecutive [1280] frames -> [n_tok, 10240] + RMSNorm(eps=1e-6) -> half [n_pad64, 10240]
// Dispatch: grid = (n_pad64, 1, 1), threadgroup = (256, 1, 1)
kernel void audio_ultravox_stack_rmsnorm(
    device const uchar*        mm_base [[buffer(0)]],
    device const float*        Enc     [[buffer(1)]], // [1500, 1280]
    device half*               Y_f16   [[buffer(2)]], // [n_pad64, 10240]
    constant AudioStackParams& p       [[buffer(3)]],
    uint                       row     [[threadgroup_position_in_grid]],
    uint                       tid     [[thread_index_in_threadgroup]])
{
    const uint stride = p.d_model * p.stack_factor; // 10240
    const uint T_pad = ((p.n_tok + 63u) / 64u) * 64u;
    if (row >= T_pad) return;
    if (row >= p.n_tok) {
        for (uint c = tid; c < stride; c += 256u) Y_f16[uint64_t(row) * stride + c] = half(0.0f);
        return;
    }

    device const float* w = (device const float*)(mm_base + p.norm_w_off);
    const uint base_frame = row * p.stack_factor;
    float ss = 0.0f;
    for (uint c = tid; c < stride; c += 256u) {
        const uint f = base_frame + (c / p.d_model);
        const uint d = c % p.d_model;
        const float v = (f < p.n_enc) ? Enc[uint64_t(f) * p.d_model + d] : 0.0f;
        ss += v * v;
    }
    threadgroup float s_buf[8];
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = rsqrt(tot / float(stride) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = s_buf[0];

    for (uint c = tid; c < stride; c += 256u) {
        const uint f = base_frame + (c / p.d_model);
        const uint d = c % p.d_model;
        const float v = (f < p.n_enc) ? Enc[uint64_t(f) * p.d_model + d] : 0.0f;
        Y_f16[uint64_t(row) * stride + c] = half(v * inv * w[c]);
    }
}

// Ultravox v0.6 Stage 2: Swapped SwiGLU (first_half * silu(second_half)) + RMSNorm(eps=1e-6) -> half [n_pad64, 2048]
// Dispatch: grid = (n_pad64, 1, 1), threadgroup = (256, 1, 1)
kernel void audio_ultravox_swiglu_rmsnorm(
    device const uchar*         mm_base [[buffer(0)]],
    device const float*         X       [[buffer(1)]], // [n_tok, 4096]
    device half*                Y_f16   [[buffer(2)]], // [n_pad64, 2048]
    constant AudioSwigluParams& p       [[buffer(3)]],
    uint                        row     [[threadgroup_position_in_grid]],
    uint                        tid     [[thread_index_in_threadgroup]])
{
    const uint H = p.half_dim; // 2048
    const uint T_pad = ((p.n_tok + 63u) / 64u) * 64u;
    if (row >= T_pad) return;
    if (row >= p.n_tok) {
        for (uint c = tid; c < H; c += 256u) Y_f16[uint64_t(row) * H + c] = half(0.0f);
        return;
    }

    device const float* w = (device const float*)(mm_base + p.norm_w_off);
    device const float* xr = X + uint64_t(row) * (H * 2u);

    float ss = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        const float a = xr[c];
        const float b = xr[c + H];
        const float v = a * (b / (1.0f + exp(-b))); // exact ggml_swiglu_swapped!
        ss += v * v;
    }
    threadgroup float s_buf[8];
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = s_buf[0];

    for (uint c = tid; c < H; c += 256u) {
        const float a = xr[c];
        const float b = xr[c + H];
        const float v = a * (b / (1.0f + exp(-b)));
        Y_f16[uint64_t(row) * H + c] = half(v * inv * w[c]);
    }
}
