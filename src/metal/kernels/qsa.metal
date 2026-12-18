#include "common.metal"
#include <metal_simdgroup_matrix>

// ============================================================================
// QSA (Query-Sparse Attention) + FWHT-256 NVFP4 / INT8 / FP16 KV Cache Kernels
// 10 of 40 layers (l % 4 == 3) - Constant-time O(2048) decode up to 1M context!
// ============================================================================

// Interleaved 3D M-RoPE lookup (Qwen4 IMRoPE sections 11/11/10/0 -> pair % 3 selects t, h, w)
inline int mrope_coord(device const int32_t* tab, int mrope_len, int mrope_delta, int cell, uint pair) {
    if (mrope_len <= 0) return cell;
    if (cell >= 0 && cell < mrope_len) return tab[uint64_t(cell) * 3u + (pair % 3u)];
    return cell + mrope_delta;
}

struct NormRopeParams {
    uint64_t norm_off;
    uint32_t n_rows;
    uint32_t head_dim; // 256 or 128
    uint32_t n_rot;    // 64
    int32_t  pos;
    float    theta_base;
    float    eps;
    uint32_t src_stride; // 2*head_dim when splitting q_full -> q_cur, else head_dim
    int32_t  mrope_len;
    int32_t  mrope_delta;
    uint32_t _pad0;
};

// Fused Q/K split + RMSNorm + NeoX Interleaved 3D M-RoPE (head_dim <= 256 -> 1 threadgroup per head, 256 threads)
kernel void qsa_norm_rope(
    device const float*      src        [[buffer(0)]],
    device const uchar*      dense_base [[buffer(1)]],
    device float*            dst        [[buffer(2)]],
    constant NormRopeParams& p          [[buffer(3)]],
    device const int32_t*    mrope_tab  [[buffer(4)]],
    uint                     row        [[threadgroup_position_in_grid]],
    uint                     tid        [[thread_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]],
    uint                     sg         [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.n_rows) return;
    threadgroup float buf[256];
    threadgroup float partials[8];

    const uint d = tid;
    float x = (d < p.head_dim) ? src[row * p.src_stride + d] : 0.0f;
    float ss = simd_sum(x * x);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < (p.head_dim + 31u) / 32u) ? partials[lane] : 0.0f;
    tot = simd_sum(tot);
    const float scale = rsqrt(tot / float(p.head_dim) + p.eps);

    device const float* gamma = (device const float*)(dense_base + p.norm_off);
    if (d < p.head_dim) buf[d] = x * scale * gamma[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d < p.head_dim) {
        float y = buf[d];
        const uint half_rot = p.n_rot >> 1;
        if (d < p.n_rot) {
            const uint pair = d % half_rot;
            const float theta_scale = pow(p.theta_base, -2.0f / float(p.n_rot));
            const int mp = mrope_coord(mrope_tab, p.mrope_len, p.mrope_delta, p.pos, pair);
            const float ang = float(mp) * pow(theta_scale, float(pair));
            const float c = cos(ang);
            const float s = sin(ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            y = (d < half_rot) ? (a * c - b * s) : (a * s + b * c);
        }
        dst[row * p.head_dim + d] = y;
    }
}

// KV append: FP16
struct KvAppendParams {
    int32_t  pos;
    uint32_t n_kv_heads; // 2
    uint32_t head_dim;   // 256
};

kernel void qsa_kv_append_fp16(
    device const float*      k_cur  [[buffer(0)]],
    device const float*      v_cur  [[buffer(1)]],
    device half*             k_pool [[buffer(2)]],
    device half*             v_pool [[buffer(3)]],
    constant KvAppendParams& p      [[buffer(4)]],
    uint2                    gid    [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint h = gid.y;
    if (d >= p.head_dim || h >= p.n_kv_heads) return;
    const uint64_t idx = (uint64_t(p.pos) * p.n_kv_heads + h) * p.head_dim + d;
    k_pool[idx] = half(k_cur[h * p.head_dim + d]);
    v_pool[idx] = half(v_cur[h * p.head_dim + d]);
}

// Helper: encode 16 floats into 1 NVFP4 sub-block (UE4M3 scale + 8 bytes E2M1 nibbles)
inline uint8_t encode_e2m1(float v, float inv_s) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float av = fabs(v) * inv_s;
    uint8_t c = 0u;
    if      (av < 0.25f) c = 0u;
    else if (av < 0.75f) c = 1u;
    else if (av < 1.25f) c = 2u;
    else if (av < 1.75f) c = 3u;
    else if (av < 2.50f) c = 4u;
    else if (av < 3.50f) c = 5u;
    else if (av < 5.00f) c = 6u;
    else                 c = 7u;
    return sign | c;
}

inline uint8_t find_ue4m3_scale(float amax) {
    float target = amax / 6.0f;
    if (target <= 0.0f) return 0u;
    uint lo = 1u, hi = 126u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (2.0f * ue4m3_half_to_f32(uint8_t(mid)) < target) lo = mid + 1u;
        else hi = mid;
    }
    return uint8_t(lo);
}

// KV append: FWHT-256 rotated NVFP4 (144 bytes/head -> 5.63 GiB for 1M context!)
// Dispatch: grid = (n_kv_heads, 2, 1) [y=0 for K, y=1 for V], threadgroup = (256, 1, 1)
kernel void qsa_kv_append_nvfp4(
    device const float*      k_cur  [[buffer(0)]],
    device const float*      v_cur  [[buffer(1)]],
    device uchar*            k_pool [[buffer(2)]],
    device uchar*            v_pool [[buffer(3)]],
    constant KvAppendParams& p      [[buffer(4)]],
    uint2                    tgid   [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]])
{
    threadgroup float tg[256];
    const uint h = tgid.x;
    const bool is_v = (tgid.y == 1u);
    device const float* src = (is_v ? v_cur : k_cur) + h * 256u;
    tg[tid] = src[tid];
    tg_fwht256(tg, tid);

    // 16 sub-blocks of 16 values: first 16 threads pack each sub-block cleanly
    if (tid < 16u) {
        const uint blk_i = tid >> 2;
        const uint sub_i = tid & 3u;
        const uint base  = tid * 16u;
        float amax = 0.0f;
        for (uint j = 0u; j < 16u; ++j) amax = max(amax, fabs(tg[base + j]));
        const uint8_t sc = find_ue4m3_scale(amax);
        const float real_s = 2.0f * ue4m3_half_to_f32(sc);
        const float inv_s = (real_s > 0.0f) ? (1.0f / real_s) : 0.0f;

        const uint64_t row = uint64_t(p.pos) * p.n_kv_heads + h;
        device BlockNvfp4* blk = (device BlockNvfp4*)((is_v ? v_pool : k_pool) + row * 144u + blk_i * 36u);
        blk->d[sub_i] = sc;
        for (uint j = 0u; j < 8u; ++j) {
            uint8_t lo = encode_e2m1(tg[base + j],      inv_s);
            uint8_t hi = encode_e2m1(tg[base + j + 8u], inv_s);
            blk->qs[sub_i * 8u + j] = lo | (hi << 4);
        }
    }
}

// QSA Indexer block-4 append (exact match to native_qsa_indexer_body.inc!)
// Dispatch: grid = (1, 1, 1), threadgroup = (128, 1, 1)
struct IdxAppendParams {
    uint64_t ikn_off;
    int32_t  pos;
    float    theta_base;
    float    eps;
    int32_t  mrope_len;
    int32_t  mrope_delta;
    uint32_t _pad0;
};

kernel void qsa_indexer_append(
    device const float*       idx_raw    [[buffer(0)]],
    device const uchar*       dense_base [[buffer(1)]],
    device float*             idx_tail   [[buffer(2)]], // [3 * 128]
    device float*             idx_dead   [[buffer(3)]], // [128]
    device float*             idx_pooled [[buffer(4)]], // [max_blocks * 128]
    constant IdxAppendParams& p          [[buffer(5)]],
    device const int32_t*     mrope_tab  [[buffer(6)]],
    uint                      d          [[thread_index_in_threadgroup]],
    uint                      lane       [[thread_index_in_simdgroup]],
    uint                      sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float vals[128];
    threadgroup float partials[4];

    const int slot = p.pos % 4;
    const float incoming = float(half(idx_raw[d]));
    if (slot < 3) idx_tail[slot * 128 + int(d)] = incoming;
    if (p.pos != 0 && slot != 3) return;

    float sum = (p.pos == 0) ? incoming : idx_tail[d];
    for (int j = 1; j < 4; ++j) {
        sum += (p.pos == 0 || j == 3) ? incoming : idx_tail[j * 128 + int(d)];
    }
    const float mean = 0.25f * sum;

    float ss = simd_sum(mean * mean);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = partials[0] + partials[1] + partials[2] + partials[3];
    const float scale = rsqrt(tot / 128.0f + p.eps);

    device const float* gamma = (device const float*)(dense_base + p.ikn_off);
    vals[d] = mean * scale * gamma[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = vals[d];
    const int b = p.pos / 4;
    const int rpos = (p.pos == 0) ? 0 : (4 * b);
    if (d < 64u) {
        const uint pair = d % 32u;
        const float theta_scale = pow(p.theta_base, -2.0f / 64.0f);
        const int mp = (p.pos == 0) ? 0 : mrope_coord(mrope_tab, p.mrope_len, p.mrope_delta, rpos, pair);
        const float ang = float(mp) * pow(theta_scale, float(pair));
        const float c = cos(ang), s = sin(ang);
        const float a = vals[pair], z = vals[pair + 32u];
        y = (d < 32u) ? (a * c - z * s) : (a * s + z * c);
    }
    idx_pooled[uint64_t(b) * 128u + d] = y;
    if (p.pos == 0) idx_dead[d] = y;
    else idx_pooled[uint64_t(b + 1) * 128u + d] = idx_dead[d];
}

// ============================================================================
// Batched QSA Norm+RoPE, KV Append & Indexer Append Kernels (Obsidian v0.7.0)
// Eliminates O(T) serial per-token kernel dispatches across all 10 QSA layers!
// ============================================================================

struct BatchedNormRopeParams {
    uint64_t norm_off;
    uint32_t T;
    uint32_t n_rows;
    uint32_t head_dim; // 256 or 128
    uint32_t n_rot;    // 64
    int32_t  pos0;
    float    theta_base;
    float    eps;
    uint32_t src_stride;     // per-row stride in floats
    uint32_t tok_src_stride; // per-token stride in src (floats)
    uint32_t tok_dst_stride; // per-token stride in dst (floats)
    int32_t  min_pos_exclusive; // skip tokens with (pos0 + t + 1) <= min_pos_exclusive (0 = run all)
    int32_t  mrope_len;
    int32_t  mrope_delta;
    uint32_t _pad0;
};

// Dispatch: grid = (n_rows, T, 1), threadgroup = (head_dim, 1, 1) [256 or 128]
kernel void qsa_norm_rope_batched(
    device const float*             src        [[buffer(0)]],
    device const uchar*             dense_base [[buffer(1)]],
    device float*                   dst        [[buffer(2)]],
    constant BatchedNormRopeParams& p          [[buffer(3)]],
    device const int32_t*           mrope_tab  [[buffer(4)]],
    uint2                           tgid       [[threadgroup_position_in_grid]],
    uint                            tid        [[thread_index_in_threadgroup]],
    uint                            lane       [[thread_index_in_simdgroup]],
    uint                            sg         [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid.x;
    const uint t   = tgid.y;
    if (row >= p.n_rows || t >= p.T) return;
    const int cur_p = p.pos0 + int(t);
    if (p.min_pos_exclusive > 0 && (cur_p + 1) <= p.min_pos_exclusive) return;

    threadgroup float buf[256];
    threadgroup float partials[8];

    const uint d = tid;
    const uint64_t src_off = uint64_t(t) * p.tok_src_stride + uint64_t(row) * p.src_stride;
    const uint64_t dst_off = uint64_t(t) * p.tok_dst_stride + uint64_t(row) * p.head_dim;

    float x = (d < p.head_dim) ? src[src_off + d] : 0.0f;
    float ss = simd_sum(x * x);
    if (lane == 0u) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < (p.head_dim + 31u) / 32u) ? partials[lane] : 0.0f;
    tot = simd_sum(tot);
    const float scale = rsqrt(tot / float(p.head_dim) + p.eps);

    device const float* gamma = (device const float*)(dense_base + p.norm_off);
    if (d < p.head_dim) buf[d] = x * scale * gamma[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d < p.head_dim) {
        float y = buf[d];
        const uint half_rot = p.n_rot >> 1;
        if (d < p.n_rot) {
            const uint pair = d % half_rot;
            const float theta_scale = pow(p.theta_base, -2.0f / float(p.n_rot));
            const int mp = mrope_coord(mrope_tab, p.mrope_len, p.mrope_delta, cur_p, pair);
            const float ang = float(mp) * pow(theta_scale, float(pair));
            const float c = cos(ang);
            const float s = sin(ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            y = (d < half_rot) ? (a * c - b * s) : (a * s + b * c);
        }
        dst[dst_off + d] = y;
    }
}

struct BatchedKvAppendParams {
    int32_t  pos0;
    uint32_t T;
    uint32_t n_kv_heads; // 2
    uint32_t head_dim;   // 256
};

// Dispatch: grid = (1, n_kv_heads, T), threadgroup = (256, 1, 1)
kernel void qsa_kv_append_fp16_batched(
    device const float*             k_cur  [[buffer(0)]],
    device const float*             v_cur  [[buffer(1)]],
    device half*                    k_pool [[buffer(2)]],
    device half*                    v_pool [[buffer(3)]],
    constant BatchedKvAppendParams& p      [[buffer(4)]],
    uint3                           gid    [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (d >= p.head_dim || h >= p.n_kv_heads || t >= p.T) return;
    const uint64_t src_i = (uint64_t(t) * p.n_kv_heads + h) * p.head_dim + d;
    const uint64_t dst_i = (uint64_t(p.pos0 + int(t)) * p.n_kv_heads + h) * p.head_dim + d;
    k_pool[dst_i] = half(k_cur[src_i]);
    v_pool[dst_i] = half(v_cur[src_i]);
}

// Dispatch: grid = (n_kv_heads, 2, T), threadgroup = (256, 1, 1)
kernel void qsa_kv_append_nvfp4_batched(
    device const float*             k_cur  [[buffer(0)]],
    device const float*             v_cur  [[buffer(1)]],
    device uchar*                   k_pool [[buffer(2)]],
    device uchar*                   v_pool [[buffer(3)]],
    constant BatchedKvAppendParams& p      [[buffer(4)]],
    uint3                           tgid   [[threadgroup_position_in_grid]],
    uint                            tid    [[thread_index_in_threadgroup]])
{
    threadgroup float tg[256];
    const uint h = tgid.x;
    const bool is_v = (tgid.y == 1u);
    const uint t = tgid.z;
    if (h >= p.n_kv_heads || t >= p.T) return;

    device const float* src = (is_v ? v_cur : k_cur) + (uint64_t(t) * p.n_kv_heads + h) * 256u;
    tg[tid] = src[tid];
    tg_fwht256(tg, tid);

    if (tid < 16u) {
        const uint blk_i = tid >> 2;
        const uint sub_i = tid & 3u;
        const uint base  = tid * 16u;
        float amax = 0.0f;
        for (uint j = 0u; j < 16u; ++j) amax = max(amax, fabs(tg[base + j]));
        const uint8_t sc = find_ue4m3_scale(amax);
        const float real_s = 2.0f * ue4m3_half_to_f32(sc);
        const float inv_s = (real_s > 0.0f) ? (1.0f / real_s) : 0.0f;

        const uint64_t row = uint64_t(p.pos0 + int(t)) * p.n_kv_heads + h;
        device BlockNvfp4* blk = (device BlockNvfp4*)((is_v ? v_pool : k_pool) + row * 144u + blk_i * 36u);
        blk->d[sub_i] = sc;
        for (uint j = 0u; j < 8u; ++j) {
            uint8_t lo = encode_e2m1(tg[base + j],      inv_s);
            uint8_t hi = encode_e2m1(tg[base + j + 8u], inv_s);
            blk->qs[sub_i * 8u + j] = lo | (hi << 4);
        }
    }
}

struct BatchedIdxAppendParams {
    uint64_t ikn_off;
    int32_t  pos0;
    uint32_t T;
    float    theta_base;
    float    eps;
    int32_t  mrope_len;
    int32_t  mrope_delta;
};

// Single-threadgroup batched block-4 indexer append across T tokens (register-resident tail!).
// Dispatch: grid = (1, 1, 1), threadgroup = (128, 1, 1)
kernel void qsa_indexer_append_batched(
    device const float*              idx_raw    [[buffer(0)]], // [T * 128]
    device const uchar*              dense_base [[buffer(1)]],
    device float*                    idx_tail   [[buffer(2)]], // [3 * 128]
    device float*                    idx_dead   [[buffer(3)]], // [128]
    device float*                    idx_pooled [[buffer(4)]], // [max_blocks * 128]
    constant BatchedIdxAppendParams& p          [[buffer(5)]],
    device const int32_t*            mrope_tab  [[buffer(6)]],
    uint                             d          [[thread_index_in_threadgroup]],
    uint                             lane       [[thread_index_in_simdgroup]],
    uint                             sg         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float vals[128];
    threadgroup float partials[4];

    float t0 = idx_tail[0 * 128 + int(d)];
    float t1 = idx_tail[1 * 128 + int(d)];
    float t2 = idx_tail[2 * 128 + int(d)];
    float dead = idx_dead[d];
    device const float* gamma = (device const float*)(dense_base + p.ikn_off);
    const float g_d = gamma[d];
    const float theta_scale = pow(p.theta_base, -2.0f / 64.0f);
    const float pair_pow = (d < 64u) ? pow(theta_scale, float(d % 32u)) : 0.0f;

    for (uint ti = 0u; ti < p.T; ++ti) {
        const int cur_p = p.pos0 + int(ti);
        const int slot = cur_p % 4;
        const float incoming = float(half(idx_raw[uint64_t(ti) * 128u + d]));
        if (slot == 0) t0 = incoming;
        else if (slot == 1) t1 = incoming;
        else if (slot == 2) t2 = incoming;

        if (cur_p != 0 && slot != 3) continue;

        const float mean = (cur_p == 0) ? incoming : (0.25f * (t0 + t1 + t2 + incoming));
        float ss = simd_sum(mean * mean);
        if (lane == 0u) partials[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = partials[0] + partials[1] + partials[2] + partials[3];
        const float scale = rsqrt(tot / 128.0f + p.eps);

        vals[d] = mean * scale * g_d;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float y = vals[d];
        const int b = cur_p / 4;
        const int rpos = (cur_p == 0) ? 0 : (4 * b);
        if (d < 64u) {
            const uint pair = d % 32u;
            const int mp = (cur_p == 0) ? 0 : mrope_coord(mrope_tab, p.mrope_len, p.mrope_delta, rpos, pair);
            const float ang = float(mp) * pair_pow;
            const float c = cos(ang), s = sin(ang);
            const float a = vals[pair], z = vals[pair + 32u];
            y = (d < 32u) ? (a * c - z * s) : (a * s + z * c);
        }
        idx_pooled[uint64_t(b) * 128u + d] = y;
        if (cur_p == 0) {
            dead = y;
        } else {
            idx_pooled[uint64_t(b + 1) * 128u + d] = dead;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    idx_tail[0 * 128 + int(d)] = t0;
    idx_tail[1 * 128 + int(d)] = t1;
    idx_tail[2 * 128 + int(d)] = t2;
    idx_dead[d] = dead;
}

// QSA Indexer block scoring: scores[b] = sum_{h=0..3} relu(dot(q_idx[h], pooled[b]))
// Dispatch: grid = ((n_bid + 4) / 4, 1, 1), threadgroup = (128, 1, 1) -> 4 simdgroups (1 block per simdgroup)
struct IdxScoreParams {
    int32_t n_kv;
    int32_t n_bid;
};

kernel void qsa_indexer_score(
    device const float*      idx_pooled [[buffer(0)]],
    device const float*      idx_dead   [[buffer(1)]],
    device const float*      idx_q      [[buffer(2)]], // [4 * 128]
    device float*            scores     [[buffer(3)]],
    constant IdxScoreParams& p          [[buffer(4)]],
    uint3                    tgid       [[threadgroup_position_in_grid]],
    uint                     lane       [[thread_index_in_simdgroup]],
    uint                     sg         [[simdgroup_index_in_threadgroup]])
{
    const int b = int(tgid.x * 4u + sg);
    if (b > p.n_bid) return;

    device const float4* k4 = (device const float4*)((b == p.n_bid) ? idx_dead : (idx_pooled + uint64_t(b) * 128u));
    const float4 kv = k4[lane]; // 32 lanes * 4 = 128 floats!

    float total = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        device const float4* q4 = (device const float4*)(idx_q + h * 128u);
        const float4 qv = q4[lane];
        float d = simd_sum(dot(kv, qv));
        if (d > 0.0f) total += d;
    }
    if (lane == 0u) {
        if (b == p.n_bid && (p.n_kv % 4) != 0) total += 1e9f;
        scores[b] = total;
    }
}

// GPU Radix Top-K Block Selector for QSA (eliminates ALL CPU-GPU syncs at >2048 context!)
// Converts IEEE-754 float scores to order-preserving uint32 keys, finds the exact threshold
// via 4x 8-bit radix histogram passes in 1 threadgroup of 256 threads, then emits up to
// `top_k` (2048) token cell IDs (expanding each selected 4-token block to its 4 cells).
// Dispatch: grid = (1, 1, 1), threadgroup = (256, 1, 1)
struct IdxSelectParams {
    int32_t n_kv;
    int32_t n_blocks; // n_bid + 1
    int32_t top_k;    // 2048
};

inline uint32_t float_to_ordered_u32(float f) {
    const float v = f + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t u = as_type<uint32_t>(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void qsa_indexer_select_topk(
    device const float*       scores  [[buffer(0)]],
    device int32_t*           sel_ids [[buffer(1)]],
    constant IdxSelectParams& p       [[buffer(2)]],
    uint                      tid     [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup int         s_a[256];
    threadgroup int         s_b[256];
    threadgroup uint        s_digit;
    threadgroup int         s_above;

    const int n_kv = p.n_kv;
    const int n_bid = n_kv / 4;
    const int nb = n_bid + 1;
    const int width = p.top_k;
    if (n_kv <= width) {
        for (int j = int(tid); j < n_kv; j += 256) sel_ids[j] = j;
        return;
    }

    const int per = (nb + 255) / 256;
    const int b0 = int(tid) * per;
    const int b1 = min(b0 + per, nb);

    // 4-pass MSB-first 8-bit cell-weighted radix select (matches Basalt block_topk_kernel exactly)
    uint prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const int w = (b < n_bid) ? 4 : (n_kv - n_bid * 4);
            if (w <= 0) continue;
            const uint k = float_to_ordered_u32(scores[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], uint(w), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int cum = above;
            int d = 255;
            for (; d > 0; --d) {
                const int c = int(atomic_load_explicit(&hist[d], memory_order_relaxed));
                if (cum + c >= width) break;
                cum += c;
            }
            s_digit = uint(d);
            s_above = cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= (s_digit << shift);
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Deterministic ascending-index tie-breaking (zero atomic race at temp=0)
    const uint thr = prefix;
    const int eq_budget = width - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const int w = (b < n_bid) ? 4 : (n_kv - n_bid * 4);
        if (w <= 0) continue;
        const uint k = float_to_ordered_u32(scores[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int eq_before = s_b[tid];
    int my_eq = clamp(eq_budget - eq_before, 0, eq);
    const int sel = gt + my_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_a[tid] = sel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int a = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int wpos = s_a[tid];
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const int w = (b < n_bid) ? 4 : (n_kv - n_bid * 4);
        if (w <= 0) continue;
        const uint k = float_to_ordered_u32(scores[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) sel_ids[wpos++] = b * 4 + c;
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) sel_ids[wpos++] = b * 4 + c;
        }
    }
}

// Fused Online-Softmax FlashAttention GQA Decode + Inverse FWHT-256 + Q-Gate!
// Supports FP16 (kv_fmt=0) AND FWHT-rotated NVFP4 (kv_fmt=2)!
// Dispatch: grid = (n_heads, 1, 1) = (16, 1, 1), threadgroup = (256, 1, 1)
// (1 thread per head_dim element d=0..255 -> holds entire q[256] & acc[256] in registers/tg!)
struct QsaAttnParams {
    uint32_t n_heads;    // 16
    uint32_t n_kv_heads; // 2
    uint32_t head_dim;   // 256
    uint32_t n_sel;      // <= 2048
    uint32_t kv_fmt;     // 0=FP16, 2=NVFP4-FWHT
    uint32_t use_ids;    // 0=0..n_sel-1 contiguous, 1=sel_ids[i]
    float    scale;      // 1/16 = 0.0625
};

kernel void qsa_decode_attn_gqa(
    device const float*     q_cur    [[buffer(0)]], // [16 * 256]
    device const float*     q_full   [[buffer(1)]], // [16 * 512]
    device const uchar*     k_pool   [[buffer(2)]],
    device const uchar*     v_pool   [[buffer(3)]],
    device const int32_t*   sel_ids  [[buffer(4)]],
    device float*           attn_out [[buffer(5)]], // [16 * 256]
    constant QsaAttnParams& p        [[buffer(6)]],
    uint                    head     [[threadgroup_position_in_grid]],
    uint                    tid      [[thread_index_in_threadgroup]],
    uint                    lane     [[thread_index_in_simdgroup]],
    uint                    sg       [[simdgroup_index_in_threadgroup]])
{
    threadgroup float q_tg[256];
    threadgroup float out_tg[256];
    threadgroup float partials[8];

    const uint gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint kvh = head / gqa_ratio;

    q_tg[tid] = q_cur[head * 256u + tid];
    if (p.kv_fmt == 2u) {
        tg_fwht256(q_tg, tid); // <Hq, Hk> = <q, k>
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float qv = q_tg[tid];
    float acc = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    bool first_valid = true;

    // Precompute NVFP4 block/sub-block indices for lane tid=0..255
    const uint blk_i = tid >> 6;         // 0..3
    const uint sub_i = (tid >> 4) & 3u;  // 0..3
    const uint in_sub = tid & 15u;       // 0..15
    const uint byte_j = in_sub & 7u;     // 0..7
    const bool hi_nib = (in_sub >= 8u);

    for (uint i = 0u; i < p.n_sel; ++i) {
        const int32_t raw_cell = (p.use_ids != 0u) ? sel_ids[i] : int32_t(i);
        if (raw_cell < 0) continue;
        const uint cell = uint(raw_cell);
        const uint64_t row = uint64_t(cell) * p.n_kv_heads + kvh;

        float kv = 0.0f;
        float vv = 0.0f;
        if (p.kv_fmt == 0u) {
            device const half* kp = (device const half*)k_pool + row * 256u;
            device const half* vp = (device const half*)v_pool + row * 256u;
            kv = float(kp[tid]);
            vv = float(vp[tid]);
        } else {
            device const BlockNvfp4* kb = (device const BlockNvfp4*)(k_pool + row * 144u + blk_i * 36u);
            device const BlockNvfp4* vb = (device const BlockNvfp4*)(v_pool + row * 144u + blk_i * 36u);
            const uchar kbyte = kb->qs[sub_i * 8u + byte_j];
            const uchar vbyte = vb->qs[sub_i * 8u + byte_j];
            const uchar knib = hi_nib ? (kbyte >> 4) : (kbyte & 0x0Fu);
            const uchar vnib = hi_nib ? (vbyte >> 4) : (vbyte & 0x0Fu);
            kv = ue4m3_half_to_f32(kb->d[sub_i]) * float(kValuesFp4[knib]);
            vv = ue4m3_half_to_f32(vb->d[sub_i]) * float(kValuesFp4[vnib]);
        }

        // Dot product across all 256 dims via 8 simdgroups
        float dp = simd_sum(qv * kv);
        if (lane == 0u) partials[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = (partials[0] + partials[1] + partials[2] + partials[3]
                           + partials[4] + partials[5] + partials[6] + partials[7]) * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax update (fast-math safe, zero -INFINITY)
        const float m_new = first_valid ? score : max(m_run, score);
        const float alpha = first_valid ? 0.0f : exp(m_run - m_new);
        const float beta  = exp(score - m_new);
        acc   = fma(acc, alpha, vv * beta);
        l_run = fma(l_run, alpha, beta);
        m_run = m_new;
        first_valid = false;
    }

    out_tg[tid] = (l_run > 0.0f) ? (acc / l_run) : 0.0f;
    if (p.kv_fmt == 2u) {
        tg_fwht256(out_tg, tid); // inverse FWHT
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Apply sigmoid output gate from q_full[head * 512 + 256 + tid]
    const float raw_g = q_full[head * 512u + 256u + tid];
    attn_out[head * 256u + tid] = out_tg[tid] * sigmoid_f32(raw_g);
}

// ============================================================================
// GQA-Shared Split-K Flash-Decoding for QSA (Obsidian v0.7.2)
// Shares each KV load/dequant across all 8 GQA query heads (8x less KV traffic!)
// AND splits the 2048-key loop across 16 parallel chunks per KV head (32 TGs =
// 100% 32-core M5 Max saturation + 1 double-buffered barrier/key -> 16x fewer barriers!)
// ============================================================================
struct QsaSplitAttnParams {
    uint32_t n_heads;    // 16
    uint32_t n_kv_heads; // 2
    uint32_t head_dim;   // 256
    uint32_t n_sel;      // <= 2048
    uint32_t kv_fmt;     // 0=FP16, 2=NVFP4-FWHT
    uint32_t use_ids;    // 0=contiguous, 1=sel_ids[i]
    uint32_t n_splits;   // 16
    float    scale;      // 1/16 = 0.0625
};

// Dispatch: grid = (n_kv_heads=2, n_splits=16, 1), threadgroup = (256, 1, 1)
kernel void qsa_decode_attn_gqa_splitk(
    device const float*          q_cur     [[buffer(0)]], // [16 * 256]
    device const uchar*          k_pool    [[buffer(1)]],
    device const uchar*          v_pool    [[buffer(2)]],
    device const int32_t*        sel_ids   [[buffer(3)]],
    device float*                split_out [[buffer(4)]], // [16 * n_splits * 256]
    device float*                split_ml  [[buffer(5)]], // [16 * n_splits * 2]
    constant QsaSplitAttnParams& p         [[buffer(6)]],
    uint2                        tgid      [[threadgroup_position_in_grid]],
    uint                         tid       [[thread_index_in_threadgroup]],
    uint                         lane      [[thread_index_in_simdgroup]],
    uint                         sg        [[simdgroup_index_in_threadgroup]])
{
    threadgroup float q_tg[256];
    threadgroup float partials[2][64]; // double-buffered [8 GQA heads x 8 simdgroups] -> 1 barrier/key!

    const uint kvh = tgid.x;
    const uint sp  = tgid.y;
    if (kvh >= p.n_kv_heads || sp >= p.n_splits) return;

    const uint h_base = kvh * 8u;
    float qv[8];
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        q_tg[tid] = q_cur[(h_base + g) * 256u + tid];
        if (p.kv_fmt == 2u) {
            tg_fwht256(q_tg, tid);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        qv[g] = q_tg[tid];
    }

    float acc[8];
    float m_run[8];
    float l_run[8];
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        acc[g] = 0.0f;
        m_run[g] = -1e30f;
        l_run[g] = 0.0f;
    }

    const uint i0 = (sp * p.n_sel) / p.n_splits;
    const uint i1 = ((sp + 1u) * p.n_sel) / p.n_splits;

    const uint blk_i  = tid >> 6;
    const uint sub_i  = (tid >> 4) & 3u;
    const uint in_sub = tid & 15u;
    const uint byte_j = in_sub & 7u;
    const bool hi_nib = (in_sub >= 8u);

    uint valid_iter = 0u;
    for (uint i = i0; i < i1; ++i) {
        const int32_t raw_cell = (p.use_ids != 0u) ? sel_ids[i] : int32_t(i);
        if (raw_cell < 0) continue;
        const uint cell = uint(raw_cell);
        const uint64_t row = uint64_t(cell) * p.n_kv_heads + kvh;

        // Single KV load + dequant shared across all 8 GQA query heads
        float kv = 0.0f;
        float vv = 0.0f;
        if (p.kv_fmt == 0u) {
            device const half* kp = (device const half*)k_pool + row * 256u;
            device const half* vp = (device const half*)v_pool + row * 256u;
            kv = float(kp[tid]);
            vv = float(vp[tid]);
        } else {
            device const BlockNvfp4* kb = (device const BlockNvfp4*)(k_pool + row * 144u + blk_i * 36u);
            device const BlockNvfp4* vb = (device const BlockNvfp4*)(v_pool + row * 144u + blk_i * 36u);
            const uchar kbyte = kb->qs[sub_i * 8u + byte_j];
            const uchar vbyte = vb->qs[sub_i * 8u + byte_j];
            const uchar knib = hi_nib ? (kbyte >> 4) : (kbyte & 0x0Fu);
            const uchar vnib = hi_nib ? (vbyte >> 4) : (vbyte & 0x0Fu);
            kv = ue4m3_half_to_f32(kb->d[sub_i]) * float(kValuesFp4[knib]);
            vv = ue4m3_half_to_f32(vb->d[sub_i]) * float(kValuesFp4[vnib]);
        }

        const uint bidx = valid_iter & 1u;
        ++valid_iter;
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const float dp = simd_sum(qv[g] * kv);
            if (lane == 0u) partials[bidx][g * 8u + sg] = dp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint base = g * 8u;
            const float score = (partials[bidx][base + 0u] + partials[bidx][base + 1u]
                               + partials[bidx][base + 2u] + partials[bidx][base + 3u]
                               + partials[bidx][base + 4u] + partials[bidx][base + 5u]
                               + partials[bidx][base + 6u] + partials[bidx][base + 7u]) * p.scale;
            const bool first = (l_run[g] == 0.0f);
            const float m_new = first ? score : max(m_run[g], score);
            const float alpha = first ? 0.0f : exp(m_run[g] - m_new);
            const float beta  = exp(score - m_new);
            acc[g]   = fma(acc[g], alpha, vv * beta);
            l_run[g] = fma(l_run[g], alpha, beta);
            m_run[g] = m_new;
        }
    }

    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        const uint head = h_base + g;
        split_out[(head * p.n_splits + sp) * 256u + tid] = acc[g];
        if (tid == 0u) {
            split_ml[(head * p.n_splits + sp) * 2u + 0u] = m_run[g];
            split_ml[(head * p.n_splits + sp) * 2u + 1u] = l_run[g];
        }
    }
}

// Merge split-K partials + Inverse FWHT-256 + Sigmoid Q-Gate
// Dispatch: grid = (n_heads=16, 1, 1), threadgroup = (256, 1, 1)
kernel void qsa_decode_attn_gqa_merge(
    device const float*          split_out [[buffer(0)]], // [16 * n_splits * 256]
    device const float*          split_ml  [[buffer(1)]], // [16 * n_splits * 2]
    device const float*          q_full    [[buffer(2)]], // [16 * 512]
    device float*                attn_out  [[buffer(3)]], // [16 * 256]
    constant QsaSplitAttnParams& p         [[buffer(4)]],
    uint                         head      [[threadgroup_position_in_grid]],
    uint                         tid       [[thread_index_in_threadgroup]])
{
    threadgroup float out_tg[256];
    if (head >= p.n_heads) return;

    float m_max = -1e30f;
    bool any_valid = false;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const uint ml_off = (head * p.n_splits + sp) * 2u;
        const float l_sp = split_ml[ml_off + 1u];
        if (l_sp > 0.0f) {
            const float m_sp = split_ml[ml_off + 0u];
            m_max = any_valid ? max(m_max, m_sp) : m_sp;
            any_valid = true;
        }
    }

    float acc = 0.0f;
    float l_tot = 0.0f;
    if (any_valid) {
        for (uint sp = 0u; sp < p.n_splits; ++sp) {
            const uint ml_off = (head * p.n_splits + sp) * 2u;
            const float l_sp = split_ml[ml_off + 1u];
            if (l_sp > 0.0f) {
                const float m_sp = split_ml[ml_off + 0u];
                const float w = exp(m_sp - m_max);
                acc   = fma(split_out[(head * p.n_splits + sp) * 256u + tid], w, acc);
                l_tot = fma(l_sp, w, l_tot);
            }
        }
    }

    out_tg[tid] = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    if (p.kv_fmt == 2u) {
        tg_fwht256(out_tg, tid);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float raw_g = q_full[head * 512u + 256u + tid];
    attn_out[head * 256u + tid] = out_tg[tid] * sigmoid_f32(raw_g);
}

// ============================================================================
// 32-Core Parallel Batched QSA Prefill Kernels (T tokens in parallel!)
// ============================================================================
struct BatchedIdxScoreParams {
    int32_t  pos0;
    uint32_t T;
    int32_t  top_k;
    uint32_t score_stride; // >= (pos0 + T) / 4 + 2
};

// Dispatch: grid = ((n_bid_max + 4) / 4, T, 1), threadgroup = (128, 1, 1)
kernel void qsa_indexer_score_batched(
    device const float*             idx_pooled [[buffer(0)]],
    device const float*             idx_dead   [[buffer(1)]],
    device const float*             idx_q_b    [[buffer(2)]], // [T, 4 * 128]
    device float*                   scores_b   [[buffer(3)]], // [T, score_stride]
    constant BatchedIdxScoreParams& p          [[buffer(4)]],
    uint3                           tgid       [[threadgroup_position_in_grid]],
    uint                            lane       [[thread_index_in_simdgroup]],
    uint                            sg         [[simdgroup_index_in_threadgroup]])
{
    const uint t = tgid.y;
    if (t >= p.T) return;
    const int n_kv = p.pos0 + int(t) + 1;
    if (n_kv <= p.top_k) return;
    const int n_bid = n_kv / 4;
    const int b = int(tgid.x * 4u + sg);
    if (b > n_bid) return;

    device const float4* k4 = (device const float4*)((b == n_bid) ? idx_dead : (idx_pooled + uint64_t(b) * 128u));
    const float4 kv = k4[lane];

    device const float* q_row = idx_q_b + uint64_t(t) * (4u * 128u);
    float total = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        device const float4* q4 = (device const float4*)(q_row + h * 128u);
        const float4 qv = q4[lane];
        float d = simd_sum(dot(kv, qv));
        if (d > 0.0f) total += d;
    }
    if (lane == 0u) {
        if (b == n_bid && (n_kv % 4) != 0) total += 1e9f;
        scores_b[uint64_t(t) * p.score_stride + uint64_t(b)] = total;
    }
}

// Dispatch: grid = (1, T, 1), threadgroup = (256, 1, 1) -> all T tokens select top-2048 simultaneously!
kernel void qsa_indexer_select_topk_batched(
    device const float*             scores_b  [[buffer(0)]], // [T, score_stride]
    device int32_t*                 sel_ids_b [[buffer(1)]], // [T, top_k]
    constant BatchedIdxScoreParams& p         [[buffer(2)]],
    uint2                           tgid      [[threadgroup_position_in_grid]],
    uint                            tid       [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup int         s_a[256];
    threadgroup int         s_b[256];
    threadgroup uint        s_digit;
    threadgroup int         s_above;

    const uint t = tgid.y;
    if (t >= p.T) return;
    const int n_kv = p.pos0 + int(t) + 1;
    const int width = p.top_k;
    if (n_kv <= width) return;

    const int n_bid = n_kv / 4;
    const int nb = n_bid + 1;
    device const float* scores = scores_b + uint64_t(t) * p.score_stride;
    device int32_t* sel_ids    = sel_ids_b + uint64_t(t) * uint64_t(width);

    const int per = (nb + 255) / 256;
    const int b0 = int(tid) * per;
    const int b1 = min(b0 + per, nb);

    uint prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const int w = (b < n_bid) ? 4 : (n_kv - n_bid * 4);
            if (w <= 0) continue;
            const uint k = float_to_ordered_u32(scores[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], uint(w), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int cum = above;
            int d = 255;
            for (; d > 0; --d) {
                const int c = int(atomic_load_explicit(&hist[d], memory_order_relaxed));
                if (cum + c >= width) break;
                cum += c;
            }
            s_digit = uint(d);
            s_above = cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= (s_digit << shift);
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    const int eq_budget = width - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const int w = (b < n_bid) ? 4 : (n_kv - n_bid * 4);
        if (w <= 0) continue;
        const uint k = float_to_ordered_u32(scores[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int eq_before = s_b[tid];
    int my_eq = clamp(eq_budget - eq_before, 0, eq);
    const int sel = gt + my_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_a[tid] = sel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int a = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int wpos = s_a[tid];
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const int w = (b < n_bid) ? 4 : (n_kv - n_bid * 4);
        if (w <= 0) continue;
        const uint k = float_to_ordered_u32(scores[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) sel_ids[wpos++] = b * 4 + c;
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) sel_ids[wpos++] = b * 4 + c;
        }
    }
}

struct BatchedQsaAttnParams {
    uint32_t T;
    int32_t  pos0;
    uint32_t n_heads;    // 16
    uint32_t n_kv_heads; // 2
    uint32_t head_dim;   // 256
    uint32_t top_k;      // 2048
    uint32_t kv_fmt;     // 0=FP16, 2=NVFP4-FWHT
    float    scale;      // 1/16
};

// Dispatch: grid = (n_heads, T, 1) = (16, 32, 1) = 512 TGs -> 100% 32-core M5 Max saturation!
kernel void qsa_prefill_attn_gqa(
    device const float*            q_cur_b   [[buffer(0)]], // [T, 16 * 256]
    device const float*            q_full_b  [[buffer(1)]], // [T, 16 * 512]
    device const uchar*            k_pool    [[buffer(2)]],
    device const uchar*            v_pool    [[buffer(3)]],
    device const int32_t*          sel_ids_b [[buffer(4)]], // [T, top_k]
    device float*                  attn_out  [[buffer(5)]], // [T, 16 * 256]
    constant BatchedQsaAttnParams& p         [[buffer(6)]],
    uint2                          tgid      [[threadgroup_position_in_grid]],
    uint                           tid       [[thread_index_in_threadgroup]],
    uint                           lane      [[thread_index_in_simdgroup]],
    uint                           sg        [[simdgroup_index_in_threadgroup]])
{
    threadgroup float q_tg[256];
    threadgroup float out_tg[256];
    threadgroup float partials[8];

    const uint head = tgid.x;
    const uint t    = tgid.y;
    if (head >= p.n_heads || t >= p.T) return;

    const uint gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint kvh = head / gqa_ratio;

    const uint64_t q_off  = uint64_t(t) * (p.n_heads * 256u) + head * 256u;
    const uint64_t qf_off = uint64_t(t) * (p.n_heads * 512u) + head * 512u;

    q_tg[tid] = q_cur_b[q_off + tid];
    if (p.kv_fmt == 2u) {
        tg_fwht256(q_tg, tid);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float qv = q_tg[tid];
    float acc = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    bool first_valid = true;

    const int n_kv = p.pos0 + int(t) + 1;
    const bool use_ids = (n_kv > int(p.top_k));
    const uint n_sel = use_ids ? p.top_k : uint(n_kv);
    device const int32_t* sel_ids = sel_ids_b + uint64_t(t) * uint64_t(p.top_k);

    const uint blk_i = tid >> 6;
    const uint sub_i = (tid >> 4) & 3u;
    const uint in_sub = tid & 15u;
    const uint byte_j = in_sub & 7u;
    const bool hi_nib = (in_sub >= 8u);

    for (uint i = 0u; i < n_sel; ++i) {
        const int32_t raw_cell = use_ids ? sel_ids[i] : int32_t(i);
        if (raw_cell < 0) continue;
        const uint cell = uint(raw_cell);
        const uint64_t row = uint64_t(cell) * p.n_kv_heads + kvh;

        float kv = 0.0f;
        float vv = 0.0f;
        if (p.kv_fmt == 0u) {
            device const half* kp = (device const half*)k_pool + row * 256u;
            device const half* vp = (device const half*)v_pool + row * 256u;
            kv = float(kp[tid]);
            vv = float(vp[tid]);
        } else {
            device const BlockNvfp4* kb = (device const BlockNvfp4*)(k_pool + row * 144u + blk_i * 36u);
            device const BlockNvfp4* vb = (device const BlockNvfp4*)(v_pool + row * 144u + blk_i * 36u);
            const uchar kbyte = kb->qs[sub_i * 8u + byte_j];
            const uchar vbyte = vb->qs[sub_i * 8u + byte_j];
            const uchar knib = hi_nib ? (kbyte >> 4) : (kbyte & 0x0Fu);
            const uchar vnib = hi_nib ? (vbyte >> 4) : (vbyte & 0x0Fu);
            kv = ue4m3_half_to_f32(kb->d[sub_i]) * float(kValuesFp4[knib]);
            vv = ue4m3_half_to_f32(vb->d[sub_i]) * float(kValuesFp4[vnib]);
        }

        float dp = simd_sum(qv * kv);
        if (lane == 0u) partials[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = (partials[0] + partials[1] + partials[2] + partials[3]
                           + partials[4] + partials[5] + partials[6] + partials[7]) * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float m_new = first_valid ? score : max(m_run, score);
        const float alpha = first_valid ? 0.0f : exp(m_run - m_new);
        const float beta  = exp(score - m_new);
        acc   = fma(acc, alpha, vv * beta);
        l_run = fma(l_run, alpha, beta);
        m_run = m_new;
        first_valid = false;
    }

    out_tg[tid] = (l_run > 0.0f) ? (acc / l_run) : 0.0f;
    if (p.kv_fmt == 2u) {
        tg_fwht256(out_tg, tid);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float raw_g = q_full_b[qf_off + 256u + tid];
    attn_out[q_off + tid] = out_tg[tid] * sigmoid_f32(raw_g);
}


// ============================================================================
// Hardware simdgroup_matrix GQA-8 FlashAttention Prefill Kernel (v0.12.0)
// Shares 1 KV load + dequant across all 8 GQA query heads (8x lower DRAM traffic!)
// Tiles BK=32 KV cells per step -> 1 NVFP4 block (64 dims) per thread, 0 inner-loop barriers!
// Dispatch: grid = (n_kv_heads=2, T, 1), threadgroup = (128, 1, 1)
// ============================================================================
inline void qsa_unpack_kv32(
    device const uchar*        pool,
    uint                       kv_fmt,
    uint                       n_kv_heads,
    uint                       kvh,
    threadgroup const int32_t* cells,
    uint                       tid,
    threadgroup half*          KV_s) // [32 * 264]
{
    constexpr uint KV_STRIDE = 264u;
    const uint r = tid >> 2; // 0..31 (row in block)
    const uint b = tid & 3u; // 0..3  (64-dim block in 0..255)
    const int32_t raw_cell = cells[r];
    threadgroup half* dst = KV_s + r * KV_STRIDE + b * 64u;

    if (raw_cell < 0) {
        #pragma unroll
        for (uint j = 0u; j < 64u; ++j) dst[j] = 0.0h;
        return;
    }

    const uint64_t row = uint64_t(uint(raw_cell)) * n_kv_heads + kvh;
    if (kv_fmt == 0u) {
        device const half4* src4 = (device const half4*)((device const half*)pool + row * 256u + b * 64u);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const half4 v = src4[j];
            dst[j * 4u + 0u] = v.x;
            dst[j * 4u + 1u] = v.y;
            dst[j * 4u + 2u] = v.z;
            dst[j * 4u + 3u] = v.w;
        }
    } else {
        device const BlockNvfp4* blk = (device const BlockNvfp4*)(pool + row * 144u + b * 36u);
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const half d = kUe4M3HalfLut[blk->d[sub] & 0x7Fu];
            device const uint32_t* q32 = (device const uint32_t*)(blk->qs + sub * 8u);
            const uint32_t q0 = q32[0];
            const uint32_t q1 = q32[1];
            const uint base = sub * 16u;
            dst[base +  0u] = kValuesFp4H[(q0 >>  0) & 0xFu] * d;
            dst[base +  1u] = kValuesFp4H[(q0 >>  8) & 0xFu] * d;
            dst[base +  2u] = kValuesFp4H[(q0 >> 16) & 0xFu] * d;
            dst[base +  3u] = kValuesFp4H[(q0 >> 24) & 0xFu] * d;
            dst[base +  4u] = kValuesFp4H[(q1 >>  0) & 0xFu] * d;
            dst[base +  5u] = kValuesFp4H[(q1 >>  8) & 0xFu] * d;
            dst[base +  6u] = kValuesFp4H[(q1 >> 16) & 0xFu] * d;
            dst[base +  7u] = kValuesFp4H[(q1 >> 24) & 0xFu] * d;
            dst[base +  8u] = kValuesFp4H[(q0 >>  4) & 0xFu] * d;
            dst[base +  9u] = kValuesFp4H[(q0 >> 12) & 0xFu] * d;
            dst[base + 10u] = kValuesFp4H[(q0 >> 20) & 0xFu] * d;
            dst[base + 11u] = kValuesFp4H[(q0 >> 28) & 0xFu] * d;
            dst[base + 12u] = kValuesFp4H[(q1 >>  4) & 0xFu] * d;
            dst[base + 13u] = kValuesFp4H[(q1 >> 12) & 0xFu] * d;
            dst[base + 14u] = kValuesFp4H[(q1 >> 20) & 0xFu] * d;
            dst[base + 15u] = kValuesFp4H[(q1 >> 28) & 0xFu] * d;
        }
    }
}

kernel void qsa_prefill_attn_gqa_mma(
    device const float*            q_cur_b   [[buffer(0)]], // [T, 16 * 256]
    device const float*            q_full_b  [[buffer(1)]], // [T, 16 * 512]
    device const uchar*            k_pool    [[buffer(2)]],
    device const uchar*            v_pool    [[buffer(3)]],
    device const int32_t*          sel_ids_b [[buffer(4)]], // [T, top_k]
    device float*                  attn_out  [[buffer(5)]], // [T, 16 * 256]
    constant BatchedQsaAttnParams& p         [[buffer(6)]],
    uint2                          tgid      [[threadgroup_position_in_grid]],
    uint                           tid       [[thread_index_in_threadgroup]],
    uint                           lane      [[thread_index_in_simdgroup]],
    uint                           sg        [[simdgroup_index_in_threadgroup]])
{
    constexpr uint KV_STRIDE = 264u;
    threadgroup half    KV_s[32 * KV_STRIDE]; // 16,896 B (shared K then V tile)
    threadgroup half    Q_s[8 * KV_STRIDE];   //  4,224 B (8 GQA heads x 256)
    threadgroup float   O_s[8 * 256];         //  8,192 B (exact F32 output accumulators)
    threadgroup float   S_s[8 * 32];          //  1,024 B (8 heads x 32 keys scores)
    threadgroup half    P_s[8 * 32];          //    512 B (8 heads x 32 keys softmax probs)
    threadgroup int32_t cells[32];            //    128 B
    threadgroup float   m_tg[8];              //     32 B
    threadgroup float   l_tg[8];              //     32 B
    threadgroup float   alpha_tg[8];          //     32 B

    const uint kvh = tgid.x;
    const uint t   = tgid.y;
    if (kvh >= p.n_kv_heads || t >= p.T) return;

    const uint h_base = kvh * 8u;

    // 1. Load & FWHT-256 all 8 GQA query heads for (kvh, t) using O_s[0..255] as scratch
    for (uint g = 0u; g < 8u; ++g) {
        const uint64_t q_off = uint64_t(t) * (p.n_heads * 256u) + (h_base + g) * 256u;
        O_s[tid]        = q_cur_b[q_off + tid];
        O_s[tid + 128u] = q_cur_b[q_off + tid + 128u];
        if (p.kv_fmt == 2u) {
            tg_fwht256_128(O_s, tid);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        Q_s[g * KV_STRIDE + tid]        = half(O_s[tid]);
        Q_s[g * KV_STRIDE + tid + 128u] = half(O_s[tid + 128u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Zero O_s[8 * 256] and initialize online softmax state
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        O_s[g * 256u + tid]        = 0.0f;
        O_s[g * 256u + tid + 128u] = 0.0f;
    }
    if (tid < 8u) {
        m_tg[tid] = -1e30f;
        l_tg[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int  n_kv    = p.pos0 + int(t) + 1;
    const bool use_ids = (n_kv > int(p.top_k));
    const uint n_sel   = use_ids ? p.top_k : uint(n_kv);
    device const int32_t* sel_ids = sel_ids_b + uint64_t(t) * uint64_t(p.top_k);

    // 2. Main FlashAttention loop in BK=32 blocks
    for (uint i0 = 0u; i0 < n_sel; i0 += 32u) {
        const uint blk_len = min(32u, n_sel - i0);
        if (tid < 32u) {
            cells[tid] = (tid < blk_len) ? (use_ids ? sel_ids[i0 + tid] : int32_t(i0 + tid)) : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2A. Cooperative K load + dequant into KV_s[32][264]
        qsa_unpack_kv32(k_pool, p.kv_fmt, p.n_kv_heads, kvh, cells, tid, KV_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2B. Hardware MMA: S[8x32] = Q[8x256] * K^T[256x32] (each sg owns 1 8x8 tile)
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint sg_k0 = sg * 8u;
        #pragma unroll
        for (uint kk = 0u; kk < 256u; kk += 8u) {
            simdgroup_half8x8 q_f, k_f;
            simdgroup_load(q_f, &Q_s[kk], KV_STRIDE);
            simdgroup_load(k_f, &KV_s[sg_k0 * KV_STRIDE + kk], KV_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc, q_f, k_f, s_acc);
        }
        simdgroup_store(s_acc, &S_s[sg_k0], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2C. Online Softmax across all 8 heads (4 simdgroups x 2 heads each, 32 lanes = 32 keys)
        const bool valid_k = (cells[lane] >= 0);
        #pragma unroll
        for (uint gh = 0u; gh < 2u; ++gh) {
            const uint h = sg * 2u + gh;
            const float sc = valid_k ? (S_s[h * 32u + lane] * p.scale) : -1e30f;
            const float m_blk = simd_max(sc);
            const float m_old = m_tg[h];
            const float l_old = l_tg[h];
            const bool  has_old = (l_old > 0.0f);
            const float m_new = has_old ? max(m_old, m_blk) : m_blk;
            const float alpha = has_old ? exp(m_old - m_new) : 0.0f;
            const float pv    = (valid_k && m_new > -1e29f) ? exp(sc - m_new) : 0.0f;
            const float l_blk = simd_sum(pv);
            P_s[h * 32u + lane] = half(pv);
            if (lane == 0u) {
                alpha_tg[h] = alpha;
                m_tg[h]     = m_new;
                l_tg[h]     = fma(l_old, alpha, l_blk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2D. Rescale O_s in-place + cooperative V load into KV_s[32][264]
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const float a = alpha_tg[g];
            if (a != 1.0f) {
                O_s[g * 256u + tid]        *= a;
                O_s[g * 256u + tid + 128u] *= a;
            }
        }
        qsa_unpack_kv32(v_pool, p.kv_fmt, p.n_kv_heads, kvh, cells, tid, KV_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2E. Hardware MMA: O[8x256] += P[8x32] * V[32x256] (each sg owns 64 cols = two 4-tile passes)
        #pragma unroll
        for (uint c4 = 0u; c4 < 2u; ++c4) {
            const uint col0 = sg * 64u + c4 * 32u;
            simdgroup_float8x8 o_acc[4];
            simdgroup_load(o_acc[0], &O_s[col0 +  0u], 256);
            simdgroup_load(o_acc[1], &O_s[col0 +  8u], 256);
            simdgroup_load(o_acc[2], &O_s[col0 + 16u], 256);
            simdgroup_load(o_acc[3], &O_s[col0 + 24u], 256);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 p_f, v0, v1, v2, v3;
                simdgroup_load(p_f, &P_s[kk], 32);
                simdgroup_load(v0, &KV_s[kk * KV_STRIDE + col0 +  0u], KV_STRIDE);
                simdgroup_load(v1, &KV_s[kk * KV_STRIDE + col0 +  8u], KV_STRIDE);
                simdgroup_load(v2, &KV_s[kk * KV_STRIDE + col0 + 16u], KV_STRIDE);
                simdgroup_load(v3, &KV_s[kk * KV_STRIDE + col0 + 24u], KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[0], p_f, v0, o_acc[0]);
                simdgroup_multiply_accumulate(o_acc[1], p_f, v1, o_acc[1]);
                simdgroup_multiply_accumulate(o_acc[2], p_f, v2, o_acc[2]);
                simdgroup_multiply_accumulate(o_acc[3], p_f, v3, o_acc[3]);
            }

            simdgroup_store(o_acc[0], &O_s[col0 +  0u], 256);
            simdgroup_store(o_acc[1], &O_s[col0 +  8u], 256);
            simdgroup_store(o_acc[2], &O_s[col0 + 16u], 256);
            simdgroup_store(o_acc[3], &O_s[col0 + 24u], 256);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Normalize, Inverse FWHT-256, Q-Gate, and Store
    for (uint g = 0u; g < 8u; ++g) {
        const float inv_l = (l_tg[g] > 0.0f) ? (1.0f / l_tg[g]) : 0.0f;
        threadgroup float* og = &O_s[g * 256u];
        og[tid]        *= inv_l;
        og[tid + 128u] *= inv_l;
        if (p.kv_fmt == 2u) {
            tg_fwht256_128(og, tid);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint head = h_base + g;
        const uint64_t q_off  = uint64_t(t) * (p.n_heads * 256u) + head * 256u;
        const uint64_t qf_off = uint64_t(t) * (p.n_heads * 512u) + head * 512u;
        attn_out[q_off + tid]        = og[tid]        * sigmoid_f32(q_full_b[qf_off + 256u + tid]);
        attn_out[q_off + tid + 128u] = og[tid + 128u] * sigmoid_f32(q_full_b[qf_off + 256u + tid + 128u]);
    }
}
