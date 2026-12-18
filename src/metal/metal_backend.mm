#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>

#include "obsidian/backend.hpp"
#include "obsidian/dflash2.hpp"
#include "obsidian/quant.hpp"
#include "obsidian/vision.hpp"
#include "obsidian/audio.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

#include <mach/mach.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace obsidian {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static constexpr int kMaxBatch = 1024; // Batched prefill chunk (1024 tokens -> zero swap, full M5 Neural Accelerator!)

// Parameter structs matching the Metal shaders byte-for-byte
struct MoeParams {
    uint64_t layer_off;
    uint64_t blob_bytes;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t k_experts;
    uint32_t _pad0;
};

struct MoeDownShexpParams {
    uint64_t layer_off;
    uint64_t blob_bytes;
    uint64_t sh_codes_off;
    uint64_t sh_scales_off;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t k_experts;
    uint32_t sh_ff;
};

struct BatchedMoeParams {
    uint64_t layer_off;
    uint64_t blob_bytes;
    uint32_t T;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t k_experts;
};

struct GemvParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t n_in;
    uint32_t n_out;
};

struct FusedTwoI8Params {
    uint64_t codes1_off;
    uint64_t scales1_off;
    uint64_t codes2_off;
    uint64_t scales2_off;
    uint32_t n_in;
    uint32_t n_out1;
    uint32_t n_out2;
    uint32_t _pad0;
};

struct FusedThreeI8Params {
    uint64_t codes1_off;
    uint64_t scales1_off;
    uint64_t codes2_off;
    uint64_t scales2_off;
    uint64_t codes3_off;
    uint64_t scales3_off;
    uint32_t n_in;
    uint32_t n_out1;
    uint32_t n_out2;
    uint32_t n_out3;
};

struct HcDownInjectParams {
    uint64_t down_codes_off;
    uint64_t down_scales_off;
    uint64_t inject_w_off;
    uint32_t hcd;
    uint32_t hc_lr;
    uint32_t n_inject;
    float    post_scale;
};

struct HcUpMixParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t cols;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t _pad0;
};

struct BatchedGemmParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    float    post_scale;
    uint32_t apply_silu;
};

struct Fp8GemvParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t cols;
    uint32_t rows;
    float    post_scale;
    uint32_t apply_silu;
};

struct HcParams {
    uint64_t norm_off;
    uint32_t n_embd;
    uint32_t hc;
    float    eps;
};

struct BatchedHcParams {
    uint64_t norm_off;
    uint32_t T;
    uint32_t n_embd;
    uint32_t hc;
    float    eps;
};

struct GdnConvParams {
    uint64_t conv_w_off;
    uint32_t channels;
    uint32_t qk_heads;
    float    eps;
};

struct GdnAbParams {
    uint64_t alpha_w_off;
    uint64_t beta_w_off;
    uint64_t dt_off;
    uint64_t ssm_a_off;
    uint32_t n_embd;
    uint32_t h_v;
};

struct GdnStepParams {
    uint64_t ssm_norm_off;
    uint32_t h_k;
    uint32_t h_v;
    float    eps;
};

struct BatchedGdnConvParams {
    uint64_t conv_w_off;
    uint32_t T;
    uint32_t channels;
    uint32_t qk_heads;
    float    eps;
};

struct BatchedGdnAbParams {
    uint64_t alpha_w_off;
    uint64_t beta_w_off;
    uint64_t dt_off;
    uint64_t ssm_a_off;
    uint32_t T;
    uint32_t n_embd;
    uint32_t h_v;
};

struct BatchedGdnStepParams {
    uint64_t ssm_norm_off;
    uint32_t T;
    uint32_t h_k;
    uint32_t h_v;
    float    eps;
};

struct BatchedNormRopeParams {
    uint64_t norm_off;
    uint32_t T;
    uint32_t n_rows;
    uint32_t head_dim;
    uint32_t n_rot;
    int32_t  pos0;
    float    theta_base;
    float    eps;
    uint32_t src_stride;
    uint32_t tok_src_stride;
    uint32_t tok_dst_stride;
    int32_t  min_pos_exclusive;
    int32_t  mrope_len;
    int32_t  mrope_delta;
    uint32_t _pad0;
};

struct BatchedKvAppendParams {
    int32_t  pos0;
    uint32_t T;
    uint32_t n_kv_heads;
    uint32_t head_dim;
};

struct BatchedIdxAppendParams {
    uint64_t ikn_off;
    int32_t  pos0;
    uint32_t T;
    float    theta_base;
    float    eps;
    int32_t  mrope_len;
    int32_t  mrope_delta;
};

struct NormRopeParams {
    uint64_t norm_off;
    uint32_t n_rows;
    uint32_t head_dim;
    uint32_t n_rot;
    int32_t  pos;
    float    theta_base;
    float    eps;
    uint32_t src_stride;
    int32_t  mrope_len;
    int32_t  mrope_delta;
    uint32_t _pad0;
};

struct KvAppendParams {
    int32_t  pos;
    uint32_t n_kv_heads;
    uint32_t head_dim;
};

struct IdxAppendParams {
    uint64_t ikn_off;
    int32_t  pos;
    float    theta_base;
    float    eps;
    int32_t  mrope_len;
    int32_t  mrope_delta;
    uint32_t _pad0;
};

struct IdxScoreParams {
    int32_t n_kv;
    int32_t n_bid;
};

struct IdxSelectParams {
    int32_t n_kv;
    int32_t n_blocks;
    int32_t top_k;
};

struct BatchedIdxScoreParams {
    int32_t  pos0;
    uint32_t T;
    int32_t  top_k;
    uint32_t score_stride;
};

struct BatchedQsaAttnParams {
    uint32_t T;
    int32_t  pos0;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t top_k;
    uint32_t kv_fmt;
    float    scale;
};

struct QsaAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t n_sel;
    uint32_t kv_fmt;
    uint32_t use_ids;
    float    scale;
};

struct QsaSplitAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t n_sel;
    uint32_t kv_fmt;
    uint32_t use_ids;
    uint32_t n_splits;
    float    scale;
};

struct EmbedParams {
    uint32_t token_id;
    uint32_t n_embd;
    uint32_t hc;
};

struct BatchedEmbedParams {
    uint32_t T;
    uint32_t n_embd;
    uint32_t hc;
};

struct PleParams {
    uint64_t norm_key_off;
    uint64_t norm_query_off;
    uint64_t norm_conv_off;
    uint64_t conv1d_off;
    uint32_t n_embd;
    uint32_t hc;
    float    eps;
};

struct SharedGateParams {
    uint64_t w_off;
    uint32_t n_embd;
};

struct BatchedSharedGateParams {
    uint64_t w_off;
    uint32_t T;
    uint32_t n_embd;
};

struct FusedShexpParams {
    uint64_t g_codes_off;
    uint64_t g_scales_off;
    uint64_t u_codes_off;
    uint64_t u_scales_off;
    uint64_t gate_w_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t has_gate;
};

struct TapCopyParams {
    uint32_t T;
    uint32_t n_embd;
    uint32_t tap_slot;
    uint32_t n_targets;
};

struct MoeBucketParams {
    uint32_t T;
    uint32_t k_experts;
    uint32_t n_experts;
};

// Vision Metal parameter structs (matching vision.metal byte-for-byte)
struct VitLnParams {
    uint64_t w_off;
    uint64_t b_off;
    uint32_t rows;
    uint32_t cols;
    float    eps;
};

struct VitGemmParams {
    uint64_t w_off;
    uint64_t b_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t apply_gelu;
    uint32_t add_residual;
};

struct VitAttnParams {
    uint32_t Np;
    uint32_t E;
    uint32_t H;
    uint32_t D;
    float    scale;
};

struct AudioIm2ColParams {
    uint32_t Cin;
    uint32_t Tin;
    uint32_t Tout;
    uint32_t stride;
    uint32_t is_row_major;
};

struct AudioLnParams {
    uint64_t w_off;
    uint64_t b_off;
    uint32_t rows;
    uint32_t cols;
    float    eps;
};

struct AudioGemmParams {
    uint64_t w_off;
    uint64_t b_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
    uint32_t has_bias;
    uint32_t apply_gelu;
    uint32_t add_residual;
};

struct AudioAttnParams {
    uint32_t N;
    uint32_t E;
    uint32_t H;
    uint32_t D;
    float    scale;
};

struct AudioStackParams {
    uint64_t norm_w_off;
    uint32_t n_enc;
    uint32_t n_tok;
    uint32_t d_model;
    uint32_t stack_factor;
    float    eps;
};

struct AudioSwigluParams {
    uint64_t norm_w_off;
    uint32_t n_tok;
    uint32_t half_dim;
    float    eps;
};

struct VitRopeParams {
    uint32_t Np;
    uint32_t E;
    uint32_t H;
    uint32_t D;
};

// DFlash2 GPU Metal parameter structs (matching dflash2.metal byte-for-byte)
struct DflashGemmParams {
    uint64_t w_off;
    uint32_t T;
    uint32_t K;
    uint32_t N;
};

struct DflashEmbedParams {
    uint32_t anchor_id;
    uint32_t mask_id;
    uint32_t n_embd;
    uint32_t B;
};

struct DflashNormParams {
    uint64_t w_off;
    uint32_t T;
    uint32_t N;
    float    eps;
};

struct DynConv2Params {
    uint64_t base_off;
    uint32_t T;
    uint32_t H;
    uint32_t group;
    uint32_t d_off;
    uint32_t add_mode;
};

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

struct DflashHeadParams {
    uint64_t codes_off;
    uint64_t scales_off;
    uint32_t D1;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t use_list;
    uint32_t n_tiles;
};

struct PartialTop16Host {
    float   max_v;
    float   sum_exp;
    int32_t ids[16];
    float   vals[16];
};

struct DflashWalkParams {
    uint64_t pred_off;
    uint64_t succ_off;
    int32_t  anchor;
    uint32_t D1;
    uint32_t top_k;
    uint32_t rank;
    uint32_t vocab_size;
};

static id<MTLBuffer> wrap_or_copy(id<MTLDevice> dev, const void* ptr, uint64_t bytes, uint64_t avail_bytes, const char* label) {
    const size_t pg = static_cast<size_t>(getpagesize()); // 16384 on Apple Silicon
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uint64_t aligned_len = ((bytes + pg - 1) / pg) * pg;

    // Zero-copy Unified Memory wrapping when page-aligned (.basalt v2 sections are 2 MiB aligned)
    if ((addr % pg) == 0 && aligned_len <= avail_bytes && aligned_len <= dev.maxBufferLength) {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                                 length:static_cast<NSUInteger>(aligned_len)
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (b != nil) {
            b.label = [NSString stringWithUTF8String:label];
            return b;
        }
    }
    id<MTLBuffer> b = [dev newBufferWithBytes:ptr
                                       length:static_cast<NSUInteger>(bytes)
                                      options:MTLResourceStorageModeShared];
    if (b != nil) b.label = [NSString stringWithUTF8String:label];
    return b;
}

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, uint64_t bytes, const char* label) {
    id<MTLBuffer> b = [dev newBufferWithLength:static_cast<NSUInteger>(std::max<uint64_t>(bytes, 256))
                                       options:MTLResourceStorageModeShared];
    if (b != nil) {
        b.label = [NSString stringWithUTF8String:label];
        std::memset(b.contents, 0, b.length);
    }
    return b;
}

struct MetalQsaState {
    id<MTLDevice> dev = nil;
    KvFormat kv_fmt = KvFormat::NVFP4;
    int max_ctx = 0;
    int capacity = 0;
    int n_kv_heads = 2;
    int head_dim = 256;
    int idx_dim = 128;

    id<MTLBuffer> k_pool = nil;
    id<MTLBuffer> v_pool = nil;
    id<MTLBuffer> idx_tail = nil;   // [3 * 128]
    id<MTLBuffer> idx_dead = nil;   // [128]
    id<MTLBuffer> idx_pooled = nil; // [(cap/4 + 2) * 128]

    uint64_t row_bytes() const {
        return (kv_fmt == KvFormat::FP16) ? (static_cast<uint64_t>(head_dim) * 2ull) : 144ull;
    }

    bool init(id<MTLDevice> d, int max_c, int init_c, KvFormat fmt, int n_kv, int hd, int idim) {
        if (!d || max_c <= 0) return false;
        dev = d;
        kv_fmt = (fmt == KvFormat::INT8) ? KvFormat::NVFP4 : fmt;
        max_ctx = max_c;
        n_kv_heads = n_kv;
        head_dim = hd;
        idx_dim = idim;
        capacity = 0;
        idx_tail = alloc_shared(dev, static_cast<uint64_t>(3 * idx_dim) * 4, "qsa_idx_tail");
        idx_dead = alloc_shared(dev, static_cast<uint64_t>(idx_dim) * 4, "qsa_idx_dead");
        if (!idx_tail || !idx_dead) return false;
        return ensure_capacity(std::min(max_c, std::max(init_c, 4096)));
    }

    bool ensure_capacity(int need) {
        if (need <= capacity) return true;
        if (max_ctx <= 0 || need > max_ctx) return false;
        int new_cap = std::min(max_ctx, std::max(capacity, 8192));
        while (new_cap < need) {
            if (new_cap >= max_ctx / 2) {
                new_cap = max_ctx;
                break;
            }
            new_cap *= 2;
        }

        const uint64_t kv_bytes = static_cast<uint64_t>(new_cap) * n_kv_heads * row_bytes();
        const uint64_t pool_bytes = static_cast<uint64_t>(new_cap / 4 + 2) * idx_dim * 4;

        id<MTLBuffer> nk = alloc_shared(dev, kv_bytes, "qsa_k_pool");
        id<MTLBuffer> nv = alloc_shared(dev, kv_bytes, "qsa_v_pool");
        id<MTLBuffer> np = alloc_shared(dev, pool_bytes, "qsa_idx_pooled");
        if (!nk || !nv || !np) return false;

        if (k_pool && capacity > 0) {
            const uint64_t old_kv = static_cast<uint64_t>(capacity) * n_kv_heads * row_bytes();
            std::memcpy(nk.contents, k_pool.contents, static_cast<size_t>(old_kv));
            std::memcpy(nv.contents, v_pool.contents, static_cast<size_t>(old_kv));
            const uint64_t old_p = static_cast<uint64_t>(capacity / 4 + 2) * idx_dim * 4;
            std::memcpy(np.contents, idx_pooled.contents, static_cast<size_t>(old_p));
        }
        k_pool = nk;
        v_pool = nv;
        idx_pooled = np;
        capacity = new_cap;
        return true;
    }

    void reset() {
        if (idx_tail)   std::memset(idx_tail.contents,   0, idx_tail.length);
        if (idx_dead)   std::memset(idx_dead.contents,   0, idx_dead.length);
        if (idx_pooled) std::memset(idx_pooled.contents, 0, idx_pooled.length);
    }

    uint64_t bytes_used() const {
        return (k_pool ? k_pool.length : 0) + (v_pool ? v_pool.length : 0) + (idx_pooled ? idx_pooled.length : 0);
    }
};

struct MetalSession : public SessionHandle {
    ModelConfig cfg;
    id<MTLDevice> dev_ref = nil;
    id<MTLCommandQueue> queue_ref = nil;
    int cur_pos = 0;
    int32_t ple_prev[2] = {-1, -1};

    // Lazy-allocated GPU prefix checkpoints: [0]=system prompt end, [1]=last turn end (~63 MiB each, 0.14ms blit!)
    struct PrefixCkpt {
        bool allocated = false;
        int32_t ple_prev[2] = {-1, -1};
        std::vector<id<MTLBuffer>> gdn_state;
        std::vector<id<MTLBuffer>> gdn_conv;
        std::vector<id<MTLBuffer>> qsa_tail;
        std::vector<id<MTLBuffer>> qsa_dead;
        id<MTLBuffer> ple_hist = nil;
    };
    static constexpr int kMaxCkpts = 4;
    PrefixCkpt ckpt[kMaxCkpts];
    id<MTLBuffer> idx_scores_b = nil;
    uint32_t idx_scores_b_stride = 0;
    id<MTLBuffer> mrope_tab = nil;
    int mrope_cap = 0;
    int mrope_len = 0;
    int mrope_delta = 0;

    // Per-layer persistent states
    std::vector<id<MTLBuffer>> gdn_state; // [30] of [128 * 32 * 128 * 4]
    std::vector<id<MTLBuffer>> gdn_conv;  // [30] of [8192 * 3 * 4]
    std::vector<MetalQsaState> qsa;       // [10]
    id<MTLBuffer> ple_hist = nil;         // [8192 * 9 * 4]

    // Pre-verify recurrent snapshot + replay buffers (compact: ~68 MiB total)
    std::vector<id<MTLBuffer>> snap_gdn_state;
    std::vector<id<MTLBuffer>> snap_gdn_conv;
    std::vector<id<MTLBuffer>> snap_qsa_tail;
    std::vector<id<MTLBuffer>> snap_qsa_dead;
    id<MTLBuffer> snap_ple_hist = nil;
    std::vector<id<MTLBuffer>> replay_qkv;      // [30] of [8 * 8192 * 4]
    std::vector<id<MTLBuffer>> replay_gdn_gate; // [30] of [8 * 32 * 4]
    std::vector<id<MTLBuffer>> replay_gdn_beta; // [30] of [8 * 32 * 4]
    std::vector<id<MTLBuffer>> replay_z_gdn;    // [30] of [8 * 4096 * 4]
    std::vector<id<MTLBuffer>> replay_idx_raw;  // [10] of [8 * 128 * 4]
    id<MTLBuffer> replay_ple_norm = nil;        // [8 * 8192 * 4]

    // Batched scratch buffers (sized for up to kMaxBatch = 32 tokens)
    id<MTLBuffer> tok_ids_b = nil;
    id<MTLBuffer> vis_embds = nil; // [kMaxBatch * n_embd * 4]
    id<MTLBuffer> vis_mask  = nil; // [kMaxBatch]
    id<MTLBuffer> R = nil, xn = nil, hc_lo = nil, hc_gate = nil, mixed = nil, block_out = nil, inject = nil;
    id<MTLBuffer> ple_emb = nil, ple_key = nil, ple_val = nil, ple_gated = nil, ple_norm = nil;
    id<MTLBuffer> qkv = nil, h_gdn = nil, z_gdn = nil, y_gdn = nil, gdn_gate = nil, gdn_beta = nil;
    id<MTLBuffer> q_full = nil, q_cur = nil, k_cur = nil, v_cur = nil, idx_raw = nil, idx_q = nil;
    id<MTLBuffer> idx_scores = nil, sel_ids = nil, attn_out = nil;
    id<MTLBuffer> qsa_split_out = nil, qsa_split_ml = nil;
    static constexpr uint32_t kQsaSplitK = 16u;
    id<MTLBuffer> router_logits = nil, top_ids = nil, top_w = nil;
    id<MTLBuffer> shexp_gate = nil, shexp_up = nil, shexp_out = nil, ff_act = nil;
    id<MTLBuffer> moe_n_active = nil, moe_active_exp = nil, moe_bucket_off = nil, moe_bucket_tok = nil, moe_bucket_slot = nil, exp_parts_b = nil;
    id<MTLBuffer> logits_buf = nil; // [8 * vocab_size * 4] for batched verify (or 1 row for decode)
    id<MTLBuffer> taps_buf = nil;   // [kMaxBatch * 8 * n_embd * 4]

    bool init(id<MTLDevice> dev, id<MTLCommandQueue> queue, const ModelConfig& c, int max_ctx, KvFormat kv_fmt, int init_cells) {
        dev_ref = dev;
        queue_ref = queue;
        cfg = c;
        const int n_gdn = cfg.n_gdn_layers();
        const int n_qsa = cfg.n_qsa_layers();
        gdn_state.resize(n_gdn);
        gdn_conv.resize(n_gdn);
        snap_gdn_state.resize(n_gdn);
        snap_gdn_conv.resize(n_gdn);
        replay_qkv.resize(n_gdn);
        replay_gdn_gate.resize(n_gdn);
        replay_gdn_beta.resize(n_gdn);
        replay_z_gdn.resize(n_gdn);
        for (int i = 0; i < n_gdn; ++i) {
            const uint64_t sb = static_cast<uint64_t>(cfg.ssm_state_size) * cfg.ssm_v_heads * cfg.ssm_state_size * 4;
            const uint64_t cb = static_cast<uint64_t>(cfg.ssm_conv_ch) * (cfg.ssm_conv_kernel - 1) * 4;
            gdn_state[i]      = alloc_shared(dev, sb, "gdn_state");
            gdn_conv[i]       = alloc_shared(dev, cb, "gdn_conv");
            snap_gdn_state[i] = alloc_shared(dev, sb, "snap_gdn_state");
            snap_gdn_conv[i]  = alloc_shared(dev, cb, "snap_gdn_conv");
            replay_qkv[i]      = alloc_shared(dev, static_cast<uint64_t>(8 * cfg.ssm_conv_ch) * 4, "replay_qkv");
            replay_gdn_gate[i] = alloc_shared(dev, static_cast<uint64_t>(8 * cfg.ssm_v_heads) * 4, "replay_gate");
            replay_gdn_beta[i] = alloc_shared(dev, static_cast<uint64_t>(8 * cfg.ssm_v_heads) * 4, "replay_beta");
            replay_z_gdn[i]    = alloc_shared(dev, static_cast<uint64_t>(8 * cfg.ssm_value_dim) * 4, "replay_z");
            if (!gdn_state[i] || !gdn_conv[i] || !snap_gdn_state[i] || !snap_gdn_conv[i] ||
                !replay_qkv[i] || !replay_gdn_gate[i] || !replay_gdn_beta[i] || !replay_z_gdn[i]) return false;
        }
        qsa.resize(n_qsa);
        snap_qsa_tail.resize(n_qsa);
        snap_qsa_dead.resize(n_qsa);
        replay_idx_raw.resize(n_qsa);
        for (int i = 0; i < n_qsa; ++i) {
            if (!qsa[i].init(dev, max_ctx, init_cells, kv_fmt, cfg.n_kv_heads, cfg.head_dim, cfg.idx_dim)) return false;
            snap_qsa_tail[i]  = alloc_shared(dev, static_cast<uint64_t>(3 * cfg.idx_dim) * 4, "snap_qsa_tail");
            snap_qsa_dead[i]  = alloc_shared(dev, static_cast<uint64_t>(cfg.idx_dim) * 4, "snap_qsa_dead");
            replay_idx_raw[i] = alloc_shared(dev, static_cast<uint64_t>(8 * cfg.idx_dim) * 4, "replay_idx_raw");
            if (!snap_qsa_tail[i] || !snap_qsa_dead[i] || !replay_idx_raw[i]) return false;
        }

        const uint64_t HCD = static_cast<uint64_t>(cfg.hc) * cfg.n_embd;
        const uint64_t B   = static_cast<uint64_t>(kMaxBatch);
        ple_hist        = alloc_shared(dev, HCD * PleConsts::kHistory * 4, "ple_hist");
        snap_ple_hist   = alloc_shared(dev, HCD * PleConsts::kHistory * 4, "snap_ple_hist");
        replay_ple_norm = alloc_shared(dev, 8ull * HCD * 4, "replay_ple_norm");

        tok_ids_b = alloc_shared(dev, B * 4, "tok_ids_b");
        vis_embds = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_embd) * 4, "vis_embds");
        vis_mask  = alloc_shared(dev, B, "vis_mask");
        R         = alloc_shared(dev, B * HCD * 4, "R");
        xn        = alloc_shared(dev, B * HCD * 4, "xn");
        hc_lo     = alloc_shared(dev, B * static_cast<uint64_t>(cfg.hc_lr) * 4, "hc_lo");
        hc_gate   = alloc_shared(dev, B * HCD * 4, "hc_gate");
        mixed     = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_embd) * 4, "mixed");
        block_out = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_embd) * 4, "block_out");
        inject    = alloc_shared(dev, B * static_cast<uint64_t>(cfg.hc) * 4, "inject");

        ple_emb   = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_embd) * 4, "ple_emb");
        ple_key   = alloc_shared(dev, B * HCD * 4, "ple_key");
        ple_val   = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_embd) * 4, "ple_val");
        ple_gated = alloc_shared(dev, B * HCD * 4, "ple_gated");
        ple_norm  = alloc_shared(dev, B * HCD * 4, "ple_norm");

        qkv       = alloc_shared(dev, B * static_cast<uint64_t>(cfg.ssm_conv_ch) * 4, "qkv");
        h_gdn     = alloc_shared(dev, B * static_cast<uint64_t>(cfg.ssm_conv_ch) * 4, "h_gdn");
        z_gdn     = alloc_shared(dev, B * static_cast<uint64_t>(cfg.ssm_value_dim) * 4, "z_gdn");
        y_gdn     = alloc_shared(dev, B * static_cast<uint64_t>(cfg.ssm_value_dim) * 4, "y_gdn");
        gdn_gate  = alloc_shared(dev, B * static_cast<uint64_t>(cfg.ssm_v_heads) * 4, "gdn_gate");
        gdn_beta  = alloc_shared(dev, B * static_cast<uint64_t>(cfg.ssm_v_heads) * 4, "gdn_beta");

        q_full     = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_heads) * 2 * cfg.head_dim * 4, "q_full");
        q_cur      = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim * 4, "q_cur");
        k_cur      = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim * 4, "k_cur");
        v_cur      = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim * 4, "v_cur");
        idx_raw    = alloc_shared(dev, B * static_cast<uint64_t>(cfg.idx_dim) * 4, "idx_raw");
        idx_q      = alloc_shared(dev, B * static_cast<uint64_t>(cfg.idx_heads) * cfg.idx_dim * 4, "idx_q");
        idx_scores = alloc_shared(dev, static_cast<uint64_t>(max_ctx / 4 + 4) * 4, "idx_scores");
        sel_ids    = alloc_shared(dev, B * static_cast<uint64_t>(cfg.idx_top_k) * 4, "sel_ids");
        attn_out   = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim * 4, "attn_out");
        qsa_split_out = alloc_shared(dev, static_cast<uint64_t>(cfg.n_heads) * kQsaSplitK * cfg.head_dim * 4, "qsa_split_out");
        qsa_split_ml  = alloc_shared(dev, static_cast<uint64_t>(cfg.n_heads) * kQsaSplitK * 2 * 4, "qsa_split_ml");

        router_logits = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_experts) * 4, "router_logits");
        top_ids       = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_experts_used) * 4, "top_ids");
        top_w         = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_experts_used) * 4, "top_w");
        shexp_gate    = alloc_shared(dev, B * static_cast<uint64_t>(cfg.shared_ff) * 4, "shexp_gate");
        shexp_up      = alloc_shared(dev, B * static_cast<uint64_t>(cfg.shared_ff) * 4, "shexp_up");
        shexp_out     = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_embd) * 4, "shexp_out");
        ff_act        = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_experts_used) * cfg.moe_ff * 4, "ff_act");
        moe_n_active    = alloc_shared(dev, 64, "moe_n_active");
        moe_active_exp  = alloc_shared(dev, static_cast<uint64_t>(cfg.n_experts) * 4, "moe_active_exp");
        moe_bucket_off  = alloc_shared(dev, static_cast<uint64_t>(cfg.n_experts + 1) * 4, "moe_bucket_off");
        moe_bucket_tok  = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_experts_used) * 4, "moe_bucket_tok");
        moe_bucket_slot = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_experts_used) * 4, "moe_bucket_slot");
        exp_parts_b     = alloc_shared(dev, B * static_cast<uint64_t>(cfg.n_experts_used) * cfg.n_embd * 4, "exp_parts_b");
        logits_buf    = alloc_shared(dev, 8ull * static_cast<uint64_t>(cfg.vocab_size) * 4, "logits_b");
        taps_buf      = alloc_shared(dev, B * 8ull * static_cast<uint64_t>(cfg.n_embd) * 4, "taps_b");
        mrope_cap     = 4096;
        mrope_tab     = alloc_shared(dev, static_cast<uint64_t>(mrope_cap) * 3ull * 4ull, "mrope_tab");
        mrope_len     = 0;
        mrope_delta   = 0;
        return ple_hist && snap_ple_hist && replay_ple_norm && mrope_tab && qsa_split_out && qsa_split_ml &&
               tok_ids_b && R && xn && hc_lo && hc_gate && mixed && block_out && inject &&
               ple_emb && ple_key && ple_val && ple_gated && ple_norm &&
               qkv && h_gdn && z_gdn && y_gdn && gdn_gate && gdn_beta &&
               q_full && q_cur && k_cur && v_cur && idx_raw && idx_q && idx_scores && sel_ids && attn_out &&
               router_logits && top_ids && top_w && shexp_gate && shexp_up && shexp_out && ff_act &&
               moe_n_active && moe_active_exp && moe_bucket_off && moe_bucket_tok && moe_bucket_slot && exp_parts_b &&
               logits_buf && taps_buf;
    }

    void reset() override {
        cur_pos = 0;
        ple_prev[0] = -1;
        ple_prev[1] = -1;
        mrope_len = 0;
        mrope_delta = 0;
        for (auto b : gdn_state) std::memset(b.contents, 0, b.length);
        for (auto b : gdn_conv)  std::memset(b.contents, 0, b.length);
        for (auto& q : qsa)      q.reset();
        if (ple_hist) std::memset(ple_hist.contents, 0, ple_hist.length);
    }

    void set_mrope(const int32_t* pos_thw, int n_cells, int tail_delta) override {
        if (!pos_thw || n_cells <= 0) {
            mrope_len = 0;
            mrope_delta = 0;
            return;
        }
        if (n_cells > mrope_cap) {
            int new_cap = std::max(mrope_cap, 4096);
            while (new_cap < n_cells) new_cap *= 2;
            id<MTLBuffer> nb = alloc_shared(dev_ref, static_cast<uint64_t>(new_cap) * 3ull * 4ull, "mrope_tab");
            if (!nb) {
                mrope_len = 0;
                mrope_delta = 0;
                return;
            }
            mrope_tab = nb;
            mrope_cap = new_cap;
        }
        std::memcpy(mrope_tab.contents, pos_thw, static_cast<size_t>(n_cells) * 3u * sizeof(int32_t));
        mrope_len = n_cells;
        mrope_delta = tail_delta;
    }

    bool ensure_idx_scores_b(uint32_t need_stride) {
        if (idx_scores_b && idx_scores_b_stride >= need_stride) return true;
        uint32_t ns = std::max<uint32_t>(need_stride, 2048u);
        ns = ((ns + 255u) / 256u) * 256u;
        id<MTLBuffer> nb = alloc_shared(dev_ref, static_cast<uint64_t>(kMaxBatch) * ns * 4ull, "idx_scores_b");
        if (!nb) return false;
        idx_scores_b = nb;
        idx_scores_b_stride = ns;
        return true;
    }

    bool save_checkpoint(int ckpt_id) override {
        @autoreleasepool {
            if (ckpt_id < 0 || ckpt_id >= kMaxCkpts || !dev_ref || !queue_ref) return false;
            auto& ck = ckpt[ckpt_id];
            const size_t n_gdn = gdn_state.size();
            const size_t n_qsa = qsa.size();
            if (!ck.allocated) {
                ck.gdn_state.resize(n_gdn);
                ck.gdn_conv.resize(n_gdn);
                ck.qsa_tail.resize(n_qsa);
                ck.qsa_dead.resize(n_qsa);
                for (size_t i = 0; i < n_gdn; ++i) {
                    ck.gdn_state[i] = alloc_shared(dev_ref, gdn_state[i].length, "ckpt_gdn_state");
                    ck.gdn_conv[i]  = alloc_shared(dev_ref, gdn_conv[i].length,  "ckpt_gdn_conv");
                    if (!ck.gdn_state[i] || !ck.gdn_conv[i]) return false;
                }
                for (size_t i = 0; i < n_qsa; ++i) {
                    ck.qsa_tail[i] = alloc_shared(dev_ref, qsa[i].idx_tail.length, "ckpt_qsa_tail");
                    ck.qsa_dead[i] = alloc_shared(dev_ref, qsa[i].idx_dead.length, "ckpt_qsa_dead");
                    if (!ck.qsa_tail[i] || !ck.qsa_dead[i]) return false;
                }
                ck.ple_hist = alloc_shared(dev_ref, ple_hist.length, "ckpt_ple_hist");
                if (!ck.ple_hist) return false;
                ck.allocated = true;
            }
            ck.ple_prev[0] = ple_prev[0];
            ck.ple_prev[1] = ple_prev[1];
            id<MTLCommandBuffer> cb = [queue_ref commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (size_t i = 0; i < n_gdn; ++i) {
                [blit copyFromBuffer:gdn_state[i] sourceOffset:0 toBuffer:ck.gdn_state[i] destinationOffset:0 size:gdn_state[i].length];
                [blit copyFromBuffer:gdn_conv[i]  sourceOffset:0 toBuffer:ck.gdn_conv[i]  destinationOffset:0 size:gdn_conv[i].length];
            }
            for (size_t i = 0; i < n_qsa; ++i) {
                [blit copyFromBuffer:qsa[i].idx_tail sourceOffset:0 toBuffer:ck.qsa_tail[i] destinationOffset:0 size:qsa[i].idx_tail.length];
                [blit copyFromBuffer:qsa[i].idx_dead sourceOffset:0 toBuffer:ck.qsa_dead[i] destinationOffset:0 size:qsa[i].idx_dead.length];
            }
            [blit copyFromBuffer:ple_hist sourceOffset:0 toBuffer:ck.ple_hist destinationOffset:0 size:ple_hist.length];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return cb.status != MTLCommandBufferStatusError;
        }
    }

    bool restore_checkpoint(int ckpt_id, int target_pos) override {
        @autoreleasepool {
            if (ckpt_id < 0 || ckpt_id >= kMaxCkpts || !ckpt[ckpt_id].allocated || !queue_ref) return false;
            auto& ck = ckpt[ckpt_id];
            const size_t n_gdn = gdn_state.size();
            const size_t n_qsa = qsa.size();
            id<MTLCommandBuffer> cb = [queue_ref commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (size_t i = 0; i < n_gdn; ++i) {
                [blit copyFromBuffer:ck.gdn_state[i] sourceOffset:0 toBuffer:gdn_state[i] destinationOffset:0 size:gdn_state[i].length];
                [blit copyFromBuffer:ck.gdn_conv[i]  sourceOffset:0 toBuffer:gdn_conv[i]  destinationOffset:0 size:gdn_conv[i].length];
            }
            for (size_t i = 0; i < n_qsa; ++i) {
                [blit copyFromBuffer:ck.qsa_tail[i] sourceOffset:0 toBuffer:qsa[i].idx_tail destinationOffset:0 size:qsa[i].idx_tail.length];
                [blit copyFromBuffer:ck.qsa_dead[i] sourceOffset:0 toBuffer:qsa[i].idx_dead destinationOffset:0 size:qsa[i].idx_dead.length];
            }
            [blit copyFromBuffer:ck.ple_hist sourceOffset:0 toBuffer:ple_hist destinationOffset:0 size:ple_hist.length];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) return false;
            ple_prev[0] = ck.ple_prev[0];
            ple_prev[1] = ck.ple_prev[1];
            cur_pos = target_pos;
            return true;
        }
    }

    bool clone_checkpoint_from(const SessionHandle& src_h, int ckpt_id, int target_pos) override {
        @autoreleasepool {
            const auto& src = static_cast<const MetalSession&>(src_h);
            if (&src == this) return restore_checkpoint(ckpt_id, target_pos);
            if (ckpt_id < 0 || ckpt_id >= kMaxCkpts || !src.ckpt[ckpt_id].allocated || !dev_ref || !queue_ref || target_pos <= 0) {
                return false;
            }
            const auto& sck = src.ckpt[ckpt_id];
            const size_t n_gdn = gdn_state.size();
            const size_t n_qsa = qsa.size();
            if (sck.gdn_state.size() != n_gdn || src.qsa.size() != n_qsa) return false;

            for (size_t i = 0; i < n_qsa; ++i) {
                if (!qsa[i].ensure_capacity(target_pos)) return false;
            }

            auto& dck = ckpt[ckpt_id];
            if (!dck.allocated) {
                dck.gdn_state.resize(n_gdn);
                dck.gdn_conv.resize(n_gdn);
                dck.qsa_tail.resize(n_qsa);
                dck.qsa_dead.resize(n_qsa);
                for (size_t i = 0; i < n_gdn; ++i) {
                    dck.gdn_state[i] = alloc_shared(dev_ref, gdn_state[i].length, "ckpt_gdn_state");
                    dck.gdn_conv[i]  = alloc_shared(dev_ref, gdn_conv[i].length,  "ckpt_gdn_conv");
                    if (!dck.gdn_state[i] || !dck.gdn_conv[i]) return false;
                }
                for (size_t i = 0; i < n_qsa; ++i) {
                    dck.qsa_tail[i] = alloc_shared(dev_ref, qsa[i].idx_tail.length, "ckpt_qsa_tail");
                    dck.qsa_dead[i] = alloc_shared(dev_ref, qsa[i].idx_dead.length, "ckpt_qsa_dead");
                    if (!dck.qsa_tail[i] || !dck.qsa_dead[i]) return false;
                }
                dck.ple_hist = alloc_shared(dev_ref, ple_hist.length, "ckpt_ple_hist");
                if (!dck.ple_hist) return false;
                dck.allocated = true;
            }

            id<MTLCommandBuffer> cb = [queue_ref commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (size_t i = 0; i < n_gdn; ++i) {
                [blit copyFromBuffer:sck.gdn_state[i] sourceOffset:0 toBuffer:gdn_state[i]     destinationOffset:0 size:gdn_state[i].length];
                [blit copyFromBuffer:sck.gdn_conv[i]  sourceOffset:0 toBuffer:gdn_conv[i]      destinationOffset:0 size:gdn_conv[i].length];
                [blit copyFromBuffer:sck.gdn_state[i] sourceOffset:0 toBuffer:dck.gdn_state[i] destinationOffset:0 size:gdn_state[i].length];
                [blit copyFromBuffer:sck.gdn_conv[i]  sourceOffset:0 toBuffer:dck.gdn_conv[i]  destinationOffset:0 size:gdn_conv[i].length];
            }
            for (size_t i = 0; i < n_qsa; ++i) {
                [blit copyFromBuffer:sck.qsa_tail[i] sourceOffset:0 toBuffer:qsa[i].idx_tail     destinationOffset:0 size:qsa[i].idx_tail.length];
                [blit copyFromBuffer:sck.qsa_dead[i] sourceOffset:0 toBuffer:qsa[i].idx_dead     destinationOffset:0 size:qsa[i].idx_dead.length];
                [blit copyFromBuffer:sck.qsa_tail[i] sourceOffset:0 toBuffer:dck.qsa_tail[i]     destinationOffset:0 size:qsa[i].idx_tail.length];
                [blit copyFromBuffer:sck.qsa_dead[i] sourceOffset:0 toBuffer:dck.qsa_dead[i]     destinationOffset:0 size:qsa[i].idx_dead.length];

                const uint64_t kv_bytes = static_cast<uint64_t>(target_pos) * static_cast<uint64_t>(qsa[i].n_kv_heads) * qsa[i].row_bytes();
                const uint64_t pool_bytes = static_cast<uint64_t>(target_pos / 4 + 1) * static_cast<uint64_t>(qsa[i].idx_dim) * 4ull;
                if (kv_bytes > 0 && kv_bytes <= src.qsa[i].k_pool.length && kv_bytes <= qsa[i].k_pool.length) {
                    [blit copyFromBuffer:src.qsa[i].k_pool sourceOffset:0 toBuffer:qsa[i].k_pool destinationOffset:0 size:static_cast<NSUInteger>(kv_bytes)];
                    [blit copyFromBuffer:src.qsa[i].v_pool sourceOffset:0 toBuffer:qsa[i].v_pool destinationOffset:0 size:static_cast<NSUInteger>(kv_bytes)];
                }
                if (pool_bytes > 0 && pool_bytes <= src.qsa[i].idx_pooled.length && pool_bytes <= qsa[i].idx_pooled.length) {
                    [blit copyFromBuffer:src.qsa[i].idx_pooled sourceOffset:0 toBuffer:qsa[i].idx_pooled destinationOffset:0 size:static_cast<NSUInteger>(pool_bytes)];
                }
            }
            [blit copyFromBuffer:sck.ple_hist sourceOffset:0 toBuffer:ple_hist     destinationOffset:0 size:ple_hist.length];
            [blit copyFromBuffer:sck.ple_hist sourceOffset:0 toBuffer:dck.ple_hist destinationOffset:0 size:ple_hist.length];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) return false;

            cur_pos = target_pos;
            ple_prev[0] = sck.ple_prev[0];
            ple_prev[1] = sck.ple_prev[1];
            dck.ple_prev[0] = sck.ple_prev[0];
            dck.ple_prev[1] = sck.ple_prev[1];
            return true;
        }
    }

    int current_pos() const override { return cur_pos; }
    int kv_capacity() const override { return qsa.empty() ? 0 : qsa[0].capacity; }
    uint64_t kv_bytes_used() const override {
        uint64_t tot = 0;
        for (const auto& q : qsa) tot += q.bytes_used();
        return tot;
    }
};

class MetalBackend : public ComputeBackend {
public:
    std::string name() const override {
        if (!dev_) return "Apple Metal (uninitialized)";
        return std::string("Apple Metal (") + [dev_.name UTF8String] + ")";
    }

    bool init(Qwen4Model& model, std::string& err) override {
        @autoreleasepool {
            model_ = &model;
            dev_ = MTLCreateSystemDefaultDevice();
            if (!dev_) { err = "MTLCreateSystemDefaultDevice returned nil"; return false; }
            queue_ = [dev_ newCommandQueue];
            if (!queue_) { err = "newCommandQueue failed"; return false; }

            const double rec_gib = static_cast<double>(dev_.recommendedMaxWorkingSetSize) / double(1ull << 30);
            const double max_buf_gib = static_cast<double>(dev_.maxBufferLength) / double(1ull << 30);
            std::printf("[obsidian-metal] Device: %s | Unified=%s | RecommendedWorkingSet=%.1f GiB | MaxBuffer=%.1f GiB\n",
                [dev_.name UTF8String], dev_.hasUnifiedMemory ? "YES" : "NO", rec_gib, max_buf_gib);
            if (rec_gib < 23.0) {
                std::printf("[obsidian-metal] TIP: Run `sudo sysctl iogpu.wired_limit_mb=30720` (36GB) or `40960` (48GB) for full GPU residency.\n");
            }
            std::fflush(stdout);

            NSError* nserr = nil;
            const char* force_src = std::getenv("OBSIDIAN_METAL_SRC");
            NSString* exe_dir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
            libs_.clear();
            lib_ = nil;

            if (!force_src || force_src[0] == '\0') {
                NSArray<NSString*>* candidates = @[
                    [exe_dir stringByAppendingPathComponent:@"obsidian.metallib"],
                    @"./obsidian.metallib",
                    @"./bin/obsidian.metallib",
                    @"./build/obsidian.metallib",
                ];
                for (NSString* path in candidates) {
                    if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
                        NSURL* url = [NSURL fileURLWithPath:path];
                        lib_ = [dev_ newLibraryWithURL:url error:&nserr];
                        if (lib_) { libs_.push_back(lib_); break; }
                    }
                }
            }

            if (libs_.empty()) {
                // Runtime Metal shader compilation (works on CLT-only Macs with zero Xcode!)
                NSMutableArray<NSString*>* kdirs = [NSMutableArray array];
                if (force_src && force_src[0] != '\0') {
                    [kdirs addObject:[NSString stringWithUTF8String:force_src]];
                }
#ifdef OBSIDIAN_METAL_KERNELS_DIR
                [kdirs addObject:@OBSIDIAN_METAL_KERNELS_DIR];
#endif
                [kdirs addObject:@"./src/metal/kernels"];
                [kdirs addObject:@"../src/metal/kernels"];
                [kdirs addObject:[exe_dir stringByAppendingPathComponent:@"../src/metal/kernels"]];

                NSString* kdir = nil;
                for (NSString* d in kdirs) {
                    NSString* cmn = [d stringByAppendingPathComponent:@"common.metal"];
                    if ([[NSFileManager defaultManager] fileExistsAtPath:cmn]) { kdir = d; break; }
                }
                if (!kdir) {
                    err = "failed to load obsidian.metallib and could not locate src/metal/kernels/common.metal";
                    return false;
                }
                NSString* common_src = [NSString stringWithContentsOfFile:[kdir stringByAppendingPathComponent:@"common.metal"]
                                                               encoding:NSUTF8StringEncoding error:&nserr];
                if (!common_src) {
                    err = "failed to read common.metal: " + std::string(nserr ? [[nserr localizedDescription] UTF8String] : "");
                    return false;
                }
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                opts.languageVersion = MTLLanguageVersion3_1;
                has_mpp_ = false;
                if (@available(macOS 26.0, *)) {
                    const bool disable_mpp = (std::getenv("OBSIDIAN_NO_MPP") != nullptr && std::getenv("OBSIDIAN_NO_MPP")[0] == '1');
                    if (!disable_mpp) {
                        MTLCompileOptions* m4 = [[MTLCompileOptions alloc] init];
                        m4.languageVersion = (MTLLanguageVersion)0x40000;
                        NSError* probe_err = nil;
                        NSString* probe_src = @"#include <metal_stdlib>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal; using namespace mpp::tensor_ops;\nkernel void _mpp_probe(device half* a [[buffer(0)]]) { (void)a; }\n";
                        id<MTLLibrary> probe_lib = [dev_ newLibraryWithSource:probe_src options:m4 error:&probe_err];
                        if (probe_lib) {
                            opts.languageVersion = (MTLLanguageVersion)0x40000;
                            opts.preprocessorMacros = @{ @"OBSIDIAN_HAS_MPP": @1 };
                            has_mpp_ = true;
                        }
                    }
                }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
                if (@available(macOS 15.0, *)) {
                    opts.mathMode = MTLMathModeFast;
                } else
#endif
                {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
                }
                NSArray<NSString*>* shader_names = @[
                    @"nvfp4_moe", @"dense_i8_fp8", @"gdn", @"qsa",
                    @"ple_router", @"prefill_gemm", @"dflash2", @"vision", @"audio"
                ];
                const auto tc0 = Clock::now();
                for (NSString* sn in shader_names) {
                    NSString* fpath = [kdir stringByAppendingPathComponent:[sn stringByAppendingString:@".metal"]];
                    NSString* body = [NSString stringWithContentsOfFile:fpath encoding:NSUTF8StringEncoding error:&nserr];
                    if (!body) {
                        err = "failed to read " + std::string([fpath UTF8String]);
                        return false;
                    }
                    NSString* inlined = [body stringByReplacingOccurrencesOfString:@"#include \"common.metal\""
                                                                        withString:common_src];
                    NSError* ce = nil;
                    id<MTLLibrary> slib = [dev_ newLibraryWithSource:inlined options:opts error:&ce];
                    if (!slib) {
                        err = "runtime Metal compile failed for " + std::string([sn UTF8String]) + ".metal: " +
                              std::string(ce ? [[ce localizedDescription] UTF8String] : "unknown");
                        return false;
                    }
                    libs_.push_back(slib);
                }
                lib_ = libs_.front();
                std::printf("[obsidian-metal] Runtime-compiled %zu Metal shaders from %s in %.1f ms\n",
                            libs_.size(), [kdir UTF8String], ms_since(tc0));
                std::fflush(stdout);
            }

            auto make_pso = [&](const char* fn, __strong id<MTLComputePipelineState>& out) -> bool {
                NSString* nsfn = [NSString stringWithUTF8String:fn];
                id<MTLFunction> f = nil;
                for (id<MTLLibrary> l : libs_) {
                    f = [l newFunctionWithName:nsfn];
                    if (f) break;
                }
                if (!f) { err = std::string("missing Metal function: ") + fn; return false; }
                NSError* pe = nil;
                out = [dev_ newComputePipelineStateWithFunction:f error:&pe];
                if (!out) { err = std::string("PSO compile failed for ") + fn + ": " + [[pe localizedDescription] UTF8String]; return false; }
                return true;
            };

            // Single-token decode PSOs
            if (!make_pso("embed_q8_0_broadcast",     pso_embed_))        return false;
            if (!make_pso("hc_rms_norm_streams",      pso_hc_norm_))      return false;
            if (!make_pso("gemv_fp8_row",             pso_gemv_fp8_))     return false;
            if (!make_pso("gemv_fp8_multi",           pso_gemv_fp8_m_))   return false;
            if (!make_pso("gemv_fp8_wide_multi",      pso_gemv_fp8_wm_))  return false;
            if (!make_pso("hc_pre_gated_mix",         pso_hc_mix_))       return false;
            if (!make_pso("hc_gr_write",              pso_hc_write_))     return false;
            if (!make_pso("hc_down_inject_fused",     pso_hc_down_inj_))  return false;
            if (!make_pso("hc_up_fused_mix",          pso_hc_up_mix_))    return false;
            if (!make_pso("hc_write_norm_fused",      pso_hc_write_norm_))return false;
            if (!make_pso("gemv_i8_row",              pso_gemv_i8_))      return false;
            if (!make_pso("gemv_i8_pair_row",         pso_gemv_i8_pair_)) return false;
            if (!make_pso("gemv_i8_triple_row",       pso_gemv_i8_tri_))  return false;
            if (!make_pso("gemv_i8_multi",            pso_gemv_i8_m_))    return false;
            if (!make_pso("gemv_i8_wide_multi",       pso_gemv_i8_wm_))   return false;
            if (!make_pso("shexp_gate_up_swiglu_i8",  pso_shexp_fused_))  return false;
            if (!make_pso("gemv_bf16_row",            pso_gemv_bf16_))    return false;
            if (!make_pso("gemv_bf16_multi",          pso_gemv_bf16_m_))  return false;
            if (!make_pso("gemv_bf16_wide",           pso_gemv_bf16_w_))  return false;
            if (!make_pso("ple_norm_gate",            pso_ple_norm_))     return false;
            if (!make_pso("ple_conv_residual_shift",  pso_ple_conv_))     return false;
            if (!make_pso("gdn_conv_silu_l2",         pso_gdn_conv_))     return false;
            if (!make_pso("gdn_ab_gate",              pso_gdn_ab_))       return false;
            if (!make_pso("gdn_step_norm",            pso_gdn_step_))     return false;
            if (!make_pso("gdn_conv_silu_l2_batched", pso_gdn_conv_b_))   return false;
            if (!make_pso("gdn_conv_hist_update",     pso_gdn_hist_upd_)) return false;
            if (!make_pso("gdn_ab_gate_batched",      pso_gdn_ab_b_))     return false;
            if (!make_pso("gdn_step_norm_batched",    pso_gdn_step_b_))   return false;
            if (!make_pso("qsa_norm_rope",            pso_qsa_norm_rope_))return false;
            if (!make_pso("qsa_kv_append_fp16",       pso_kv_app_fp16_))  return false;
            if (!make_pso("qsa_kv_append_nvfp4",      pso_kv_app_nvfp4_)) return false;
            if (!make_pso("qsa_indexer_append",       pso_idx_append_))   return false;
            if (!make_pso("qsa_norm_rope_batched",    pso_qsa_norm_rope_b_)) return false;
            if (!make_pso("qsa_kv_append_fp16_batched",  pso_kv_app_fp16_b_))  return false;
            if (!make_pso("qsa_kv_append_nvfp4_batched", pso_kv_app_nvfp4_b_)) return false;
            if (!make_pso("qsa_indexer_append_batched",  pso_idx_append_b_))   return false;
            if (!make_pso("qsa_indexer_score",        pso_idx_score_))    return false;
            if (!make_pso("qsa_indexer_select_topk",  pso_idx_select_))   return false;
            if (!make_pso("qsa_decode_attn_gqa",      pso_qsa_attn_))     return false;
            if (!make_pso("qsa_decode_attn_gqa_splitk", pso_qsa_attn_splitk_)) return false;
            if (!make_pso("qsa_decode_attn_gqa_merge",  pso_qsa_attn_merge_))  return false;
            if (!make_pso("qsa_indexer_score_batched",       pso_idx_score_b_))  return false;
            if (!make_pso("qsa_indexer_select_topk_batched", pso_idx_select_b_)) return false;
            if (!make_pso("qsa_prefill_attn_gqa",            pso_qsa_attn_b_))   return false;
            if (!make_pso("qsa_prefill_attn_gqa_mma",        pso_qsa_attn_b_mma_)) return false;
            if (!make_pso("router_softmax_topk8",     pso_router_))       return false;
            if (!make_pso("swiglu_inplace",           pso_swiglu_))       return false;
            if (!make_pso("shared_expert_scalar_gate",pso_shexp_gate_))   return false;
            if (!make_pso("nvfp4_moe_gate_up_swiglu", pso_moe_gu_))       return false;
            if (!make_pso("nvfp4_moe_down_combine",   pso_moe_down_))     return false;

            // Batched simdgroup_matrix prefill & speculative verify PSOs
            if (!make_pso("gemm_i8_batched",              pso_gemm_i8_b_))    return false;
            if (has_mpp_) {
                if (!make_pso("f32_to_f16_pad",               pso_f32_to_f16_))       return false;
                if (!make_pso("gemm_i8_direct_mpp",           pso_gemm_i8_direct_mpp_)) return false;
                buf_x_f16_ = alloc_shared(dev_, uint64_t(kMaxBatch) * 8192ull * 2ull, "shared_x_f16");
                if (!buf_x_f16_) { err = "failed to allocate shared x_f16 buffer"; return false; }
            }
            if (!make_pso("gemm_fp8_batched",             pso_gemm_fp8_b_))   return false;
            if (!make_pso("gemm_bf16_batched",            pso_gemm_bf16_b_))  return false;
            if (!make_pso("gemm_i8_t8",                   pso_gemm_i8_t8_))   return false;
            if (!make_pso("gemm_fp8_t8",                  pso_gemm_fp8_t8_))  return false;
            if (!make_pso("gemm_bf16_t8",                 pso_gemm_bf16_t8_)) return false;
            if (!make_pso("embed_q8_0_batched",           pso_embed_b_))      return false;
            if (!make_pso("embed_override_f32_batched",   pso_embed_vis_))    return false;
            if (!make_pso("vit_layernorm_f32",            pso_vit_ln_))       return false;
            if (!make_pso("vit_gemm_bf16_bias_mma",       pso_vit_gemm_))     return false;
            if (has_mpp_) {
                if (!make_pso("vit_f32_to_bf16_pad",      pso_vit_f32_to_bf16_)) return false;
                if (!make_pso("vit_gemm_bf16_direct_mpp", pso_vit_gemm_direct_)) return false;
            }
            if (!make_pso("vit_attn_bidirectional",       pso_vit_attn_))     return false;
            if (!make_pso("vit_split_qkv_rope",           pso_vit_rope_))     return false;
            if (!make_pso("audio_im2col_f16",             pso_aud_im2col_))   return false;
            if (!make_pso("audio_add_pos_embd",           pso_aud_pos_))      return false;
            if (!make_pso("audio_layernorm_f16",          pso_aud_ln_f16_))   return false;
            if (!make_pso("audio_layernorm_f32",          pso_aud_ln_f32_))   return false;
            if (!make_pso("audio_f32_to_f16_pad",         pso_aud_to_f16_))   return false;
            if (!make_pso("audio_gemm_f16_mma",           pso_aud_gemm_mma_)) return false;
            if (has_mpp_) {
                if (!make_pso("audio_gemm_f16_mpp",       pso_aud_gemm_mpp_)) return false;
            }
            if (!make_pso("audio_attn_bidirectional",     pso_aud_attn_))     return false;
            if (!make_pso("audio_ultravox_stack_rmsnorm", pso_aud_stack_))    return false;
            if (!make_pso("audio_ultravox_swiglu_rmsnorm",pso_aud_swiglu_))   return false;
            if (!make_pso("hc_rms_norm_batched",          pso_hc_norm_b_))    return false;
            if (!make_pso("hc_pre_gated_mix_batched",     pso_hc_mix_b_))     return false;
            if (!make_pso("hc_gr_write_batched",          pso_hc_write_b_))   return false;
            if (!make_pso("hc_gr_write_norm_batched",     pso_hc_write_norm_b_)) return false;
            if (!make_pso("gemm_bf16_narrow_batched",     pso_gemm_bf16_narrow_)) return false;
            if (!make_pso("router_softmax_topk8_batched", pso_router_b_))     return false;
            if (!make_pso("swiglu_batched",               pso_swiglu_b_))     return false;
            if (!make_pso("shared_expert_gate_batched",   pso_shexp_gate_b_)) return false;
            if (!make_pso("nvfp4_moe_batched_gu",         pso_moe_gu_b_))     return false;
            if (!make_pso("nvfp4_moe_batched_down",       pso_moe_down_b_))   return false;
            if (!make_pso("moe_build_expert_buckets",     pso_moe_buckets_))  return false;
            if (!make_pso("nvfp4_moe_grouped_gu_mma",     pso_moe_grp_gu_))   return false;
            if (!make_pso("nvfp4_moe_grouped_down_mma",   pso_moe_grp_down_)) return false;
            if (!make_pso("nvfp4_moe_grouped_gu_hwmma",   pso_moe_grp_gu_hw_))   return false;
            if (!make_pso("nvfp4_moe_grouped_down_hwmma", pso_moe_grp_down_hw_)) return false;
            if (!make_pso("moe_combine_batched",          pso_moe_combine_))  return false;
            if (!make_pso("copy_tap_rows_batched",        pso_tap_copy_b_))   return false;

            // GPU DFlash2 speculative drafter PSOs (scalar + hardware simdgroup_matrix MMA)
            if (!make_pso("dflash2_gemm_q8_0",            pso_df_q8_))        return false;
            if (!make_pso("dflash2_gemm_bf16",            pso_df_bf16_))      return false;
            if (!make_pso("dflash2_gemm_q8_0_mma",        pso_df_q8_mma_))    return false;
            if (!make_pso("dflash2_gemm_bf16_mma",        pso_df_bf16_mma_))  return false;
            if (!make_pso("dflash2_gemm_q8_0_t8",         pso_df_q8_t8_))     return false;
            if (!make_pso("dflash2_gemm_bf16_t8",         pso_df_bf16_t8_))   return false;
            if (!make_pso("dflash2_embed_block",          pso_df_embed_))     return false;
            if (!make_pso("dflash2_rms_norm_bf16",        pso_df_norm_))      return false;
            if (!make_pso("dflash2_dyn_conv2",            pso_df_conv2_))     return false;
            if (!make_pso("dflash2_qk_rope_ring",         pso_df_qk_rope_))   return false;
            if (!make_pso("dflash2_gqa_window",           pso_df_gqa_))       return false;
            if (!make_pso("dflash2_head_partial_topk16",  pso_df_head_p1_))   return false;
            if (!make_pso("dflash2_head_merge_topk16",    pso_df_head_p2_))   return false;
            if (!make_pso("dflash2_candidate_walk",       pso_df_walk_))      return false;

            // Wrap all weight sections directly as zero-copy Unified Memory MTLBuffers
            auto avail_from = [&](const uint8_t* p, uint64_t sz) -> uint64_t {
                const uint8_t* base = model_->file().mmap_base();
                if (!base || p < base) return sz;
                const uint64_t off = static_cast<uint64_t>(p - base);
                return (off < model_->file().file_size()) ? (model_->file().file_size() - off) : sz;
            };
            buf_dense_    = wrap_or_copy(dev_, model_->dense_base(),      model_->dense_bytes(),      avail_from(model_->dense_base(), model_->dense_bytes()), "dense");
            buf_dense_i8_ = wrap_or_copy(dev_, model_->dense_i8_base(),   model_->dense_i8_bytes(),   avail_from(model_->dense_i8_base(), model_->dense_i8_bytes()), "dense_i8");
            buf_hc_fp8_   = wrap_or_copy(dev_, model_->hc_fp8_base(),     model_->hc_fp8_bytes(),     avail_from(model_->hc_fp8_base(), model_->hc_fp8_bytes()), "hc_fp8");
            buf_head_i8_  = wrap_or_copy(dev_, model_->head_i8_base(),    model_->head_i8_bytes(),    avail_from(model_->head_i8_base(), model_->head_i8_bytes()), "head_i8");
            buf_embd_     = wrap_or_copy(dev_, model_->token_embd_ptr(),  model_->token_embd_bytes(), model_->token_embd_bytes(), "token_embd");
            buf_experts_  = wrap_or_copy(dev_, model_->experts_base(),    model_->experts_bytes(),    avail_from(model_->experts_base(), model_->experts_bytes()), "experts_nvfp4");

            if (!buf_dense_ || !buf_dense_i8_ || !buf_hc_fp8_ || !buf_head_i8_ || !buf_embd_ || !buf_experts_) {
                err = "failed to create Metal weight buffers (check recommendedMaxWorkingSetSize / sysctl iogpu.wired_limit_mb)";
                return false;
            }
            return true;
        }
    }

    std::unique_ptr<SessionHandle> create_session(int max_ctx, KvFormat kv_fmt, std::string& err) override {
        @autoreleasepool {
            auto s = std::make_unique<MetalSession>();
            if (!s->init(dev_, queue_, model_->config(), max_ctx, kv_fmt, model_->plan().kv_initial_cells)) {
                err = "failed to allocate Metal session buffers";
                return nullptr;
            }
            return s;
        }
    }

    // Unified single-command-buffer batched forward pass (T = 1..32).
    // Uses zero-sync GPU Radix Top-2048 QSA and simdgroup_matrix tiled GEMM when T > 1.
    bool forward_batch_internal(
        MetalSession& s,
        const int32_t* tokens,
        int T,
        int pos0,
        bool emit_all_logits,
        bool emit_last_logits,
        bool save_replay_inputs,
        float* out_logits,
        const TapCapture* taps,
        std::string& err,
        const VisualEmbedSpan* visual_spans = nullptr,
        int n_visual_spans = 0)
    {
        @autoreleasepool {
            const auto& cfg = model_->config();
            if (T <= 0 || T > kMaxBatch) {
                err = "invalid batch size T=" + std::to_string(T);
                return false;
            }
            if (emit_all_logits && T > 8) {
                err = "emit_all_logits requires T <= 8";
                return false;
            }
            if (pos0 < 0) {
                err = "invalid negative pos0";
                return false;
            }
            for (int t = 0; t < T; ++t) {
                if (tokens[t] < 0 || tokens[t] >= cfg.vocab_size) {
                    err = "token id out of range: " + std::to_string(tokens[t]);
                    return false;
                }
            }
            const uint32_t H   = static_cast<uint32_t>(cfg.n_embd);
            const uint32_t HC  = static_cast<uint32_t>(cfg.hc);
            const uint32_t HCD = HC * H;

            for (auto& q : s.qsa) {
                if (!q.ensure_capacity(pos0 + T)) { err = "elastic KV growth OOM or context exceeded"; return false; }
            }

            // Copy token IDs & parallel multi-threaded NVMe PLE gather for all T tokens into Unified Memory
            std::memcpy(s.tok_ids_b.contents, tokens, static_cast<size_t>(T) * sizeof(int32_t));
            int32_t ple_win[2] = {s.ple_prev[0], s.ple_prev[1]};
            float* ple_dst = static_cast<float*>(s.ple_emb.contents);
            model_->ple_reader().gather_batch(tokens, T, ple_win, ple_dst);
            if (T >= 2) {
                ple_win[0] = tokens[T - 2];
                ple_win[1] = tokens[T - 1];
            } else if (T == 1) {
                ple_win[0] = ple_win[1];
                ple_win[1] = tokens[0];
            }

            const bool prof = (std::getenv("OBSIDIAN_PROFILE") != nullptr && std::getenv("OBSIDIAN_PROFILE")[0] == '1');
            double t_embed = 0, t_ple = 0, t_hc = 0, t_gdn_proj = 0, t_gdn_rec = 0;
            double t_qsa_proj = 0, t_qsa_attn = 0, t_shexp = 0, t_moe = 0, t_head = 0;

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            if (!cb) { err = "Metal commandBuffer creation failed"; return false; }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) { err = "Metal computeCommandEncoder creation failed"; return false; }

            auto prof_flush = [&](double& bucket) {
                if (!prof) return;
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.GPUEndTime > cb.GPUStartTime) {
                    bucket += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                }
                cb = [queue_ commandBuffer];
                enc = [cb computeCommandEncoder];
            };

            auto dispatch = [&](id<MTLComputePipelineState> pso, MTLSize tg_cnt, MTLSize tg_sz) {
                [enc setComputePipelineState:pso];
                [enc dispatchThreadgroups:tg_cnt threadsPerThreadgroup:tg_sz];
            };

            auto enc_gemm_i8 = [&](id<MTLBuffer> sec, const I8MatrixView& w, id<MTLBuffer> x, uint64_t x_off, id<MTLBuffer> y, uint64_t y_off, int rows_t) {
                if (rows_t <= 8 && w.n_out <= 512 && w.n_in >= 1024) {
                    BatchedGemmParams p{w.codes_section_off, w.scales_section_off, uint32_t(rows_t), uint32_t(w.n_in), uint32_t(w.n_out), 1.0f, 0u};
                    [enc setBuffer:sec offset:0 atIndex:0];
                    [enc setBuffer:x   offset:x_off atIndex:1];
                    [enc setBuffer:y   offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemv_i8_wm_, MTLSizeMake(w.n_out, 1, 1), MTLSizeMake(128, 1, 1));
                } else if (rows_t == 1) {
                    GemvParams p{w.codes_section_off, w.scales_section_off, uint32_t(w.n_in), uint32_t(w.n_out)};
                    [enc setBuffer:sec offset:0 atIndex:0];
                    [enc setBuffer:x   offset:x_off atIndex:1];
                    [enc setBuffer:y   offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemv_i8_, MTLSizeMake((w.n_out + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1));
                } else if (rows_t <= 8) {
                    BatchedGemmParams p{w.codes_section_off, w.scales_section_off, uint32_t(rows_t), uint32_t(w.n_in), uint32_t(w.n_out), 1.0f, 0u};
                    [enc setBuffer:sec offset:0 atIndex:0];
                    [enc setBuffer:x   offset:x_off atIndex:1];
                    [enc setBuffer:y   offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    if (rows_t >= 4 && w.n_out >= 16384) {
                        dispatch(pso_gemm_i8_t8_, MTLSizeMake((w.n_out + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        dispatch(pso_gemv_i8_m_, MTLSizeMake((w.n_out + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                    }
                } else if (has_mpp_ && (w.n_out % 128 == 0) && (w.n_in % 4 == 0) && (uint64_t(((rows_t + 63) / 64) * 64) * uint64_t(w.n_in) * 2ull <= buf_x_f16_.length)) {
                    const uint32_t t_pad = uint32_t(((rows_t + 63) / 64) * 64);
                    struct F32ToF16Params { uint32_t T, T_pad, K; } cp{uint32_t(rows_t), t_pad, uint32_t(w.n_in)};
                    [enc setBuffer:x          offset:x_off atIndex:0];
                    [enc setBuffer:buf_x_f16_ offset:0     atIndex:1];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                    const uint32_t total4 = t_pad * (uint32_t(w.n_in) >> 2);
                    dispatch(pso_f32_to_f16_, MTLSizeMake((total4 + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));

                    BatchedGemmParams p{w.codes_section_off, w.scales_section_off, uint32_t(rows_t), uint32_t(w.n_in), uint32_t(w.n_out), 1.0f, 0u};
                    [enc setBuffer:sec        offset:0 atIndex:0];
                    [enc setBuffer:buf_x_f16_ offset:0 atIndex:1];
                    [enc setBuffer:y          offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemm_i8_direct_mpp_, MTLSizeMake(uint32_t(w.n_out) / 128u, t_pad / 64u, 1), MTLSizeMake(128, 1, 1));
                } else {
                    BatchedGemmParams p{w.codes_section_off, w.scales_section_off, uint32_t(rows_t), uint32_t(w.n_in), uint32_t(w.n_out), 1.0f, 0u};
                    [enc setBuffer:sec offset:0 atIndex:0];
                    [enc setBuffer:x   offset:x_off atIndex:1];
                    [enc setBuffer:y   offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemm_i8_b_, MTLSizeMake((w.n_out + 63) / 64, (rows_t + 63) / 64, 1), MTLSizeMake(has_mpp_ ? 128 : 256, 1, 1));
                }
            };

            auto enc_gemm_bf16 = [&](uint64_t w_off, uint32_t n_in, uint32_t n_out, id<MTLBuffer> x, uint64_t x_off, id<MTLBuffer> y, uint64_t y_off, int rows_t) {
                if (n_out <= 16u && n_in >= 1024u) {
                    BatchedGemmParams p{w_off, 0, uint32_t(rows_t), n_in, n_out, 1.0f, 0u};
                    [enc setBuffer:buf_dense_ offset:0 atIndex:0];
                    [enc setBuffer:x          offset:x_off atIndex:1];
                    [enc setBuffer:y          offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    if (rows_t >= 8) {
                        dispatch(pso_gemm_bf16_narrow_, MTLSizeMake((n_out + 3u) / 4u, (uint32_t(rows_t) + 3u) / 4u, 1), MTLSizeMake(256, 1, 1));
                    } else {
                        dispatch(pso_gemv_bf16_w_, MTLSizeMake(n_out, rows_t, 1), MTLSizeMake(256, 1, 1));
                    }
                } else if (rows_t == 1) {
                    GemvParams p{w_off, 0, n_in, n_out};
                    [enc setBuffer:buf_dense_ offset:0 atIndex:0];
                    [enc setBuffer:x          offset:x_off atIndex:1];
                    [enc setBuffer:y          offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemv_bf16_, MTLSizeMake((n_out + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                } else if (rows_t <= 8) {
                    BatchedGemmParams p{w_off, 0, uint32_t(rows_t), n_in, n_out, 1.0f, 0u};
                    [enc setBuffer:buf_dense_ offset:0 atIndex:0];
                    [enc setBuffer:x          offset:x_off atIndex:1];
                    [enc setBuffer:y          offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemv_bf16_m_, MTLSizeMake((n_out + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                } else {
                    BatchedGemmParams p{w_off, 0, uint32_t(rows_t), n_in, n_out, 1.0f, 0u};
                    [enc setBuffer:buf_dense_ offset:0 atIndex:0];
                    [enc setBuffer:x          offset:x_off atIndex:1];
                    [enc setBuffer:y          offset:y_off atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemm_bf16_b_, has_mpp_ ? MTLSizeMake((n_out + 63) / 64, (rows_t + 63) / 64, 1) : MTLSizeMake((n_out + 31) / 32, (rows_t + 31) / 32, 1), MTLSizeMake(128, 1, 1));
                }
            };

            auto enc_gemm_fp8 = [&](const Fp8MatrixView& w, id<MTLBuffer> x, id<MTLBuffer> y, float post_scale, uint32_t silu, int rows_t) {
                if (rows_t <= 8 && w.rows <= 512 && w.cols >= 1024) {
                    BatchedGemmParams p{w.codes_section_off, w.scales_section_off, uint32_t(rows_t), uint32_t(w.cols), uint32_t(w.rows), post_scale, silu};
                    [enc setBuffer:buf_hc_fp8_ offset:0 atIndex:0];
                    [enc setBuffer:x           offset:0 atIndex:1];
                    [enc setBuffer:y           offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemv_fp8_wm_, MTLSizeMake(w.rows, 1, 1), MTLSizeMake(128, 1, 1));
                } else if (rows_t == 1) {
                    Fp8GemvParams p{w.codes_section_off, w.scales_section_off, uint32_t(w.cols), uint32_t(w.rows), post_scale, silu};
                    [enc setBuffer:buf_hc_fp8_ offset:0 atIndex:0];
                    [enc setBuffer:x           offset:0 atIndex:1];
                    [enc setBuffer:y           offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemv_fp8_, MTLSizeMake((w.rows + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                } else if (rows_t <= 8) {
                    BatchedGemmParams p{w.codes_section_off, w.scales_section_off, uint32_t(rows_t), uint32_t(w.cols), uint32_t(w.rows), post_scale, silu};
                    [enc setBuffer:buf_hc_fp8_ offset:0 atIndex:0];
                    [enc setBuffer:x           offset:0 atIndex:1];
                    [enc setBuffer:y           offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    if (rows_t >= 4 && w.rows > 512) {
                        dispatch(pso_gemm_fp8_t8_, MTLSizeMake((w.rows + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        dispatch(pso_gemv_fp8_m_, MTLSizeMake((w.rows + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                    }
                } else {
                    BatchedGemmParams p{w.codes_section_off, w.scales_section_off, uint32_t(rows_t), uint32_t(w.cols), uint32_t(w.rows), post_scale, silu};
                    [enc setBuffer:buf_hc_fp8_ offset:0 atIndex:0];
                    [enc setBuffer:x           offset:0 atIndex:1];
                    [enc setBuffer:y           offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    dispatch(pso_gemm_fp8_b_, MTLSizeMake((w.rows + 63) / 64, (rows_t + 63) / 64, 1), MTLSizeMake(has_mpp_ ? 128 : 256, 1, 1));
                }
            };

            bool xn_ready = false;

            auto enc_gr_read = [&](const DenseTensorView& wn, const Fp8MatrixView& wd,
                                   const Fp8MatrixView& wu, const DenseTensorView* wi) {
                if (T == 1) {
                    if (!xn_ready) {
                        HcParams hp{wn.section_off, H, HC, cfg.rms_eps};
                        [enc setBuffer:s.R        offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_ offset:0 atIndex:1];
                        [enc setBuffer:s.xn       offset:0 atIndex:2];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                        dispatch(pso_hc_norm_, MTLSizeMake(HC, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    xn_ready = false;

                    const uint32_t n_inj = (wi != nullptr) ? HC : 0u;
                    HcDownInjectParams dip{
                        wd.codes_section_off,
                        wd.scales_section_off,
                        (wi != nullptr) ? wi->section_off : 0ull,
                        HCD,
                        uint32_t(wd.rows),
                        n_inj,
                        1.0f / float(HC)
                    };
                    [enc setBuffer:buf_hc_fp8_ offset:0 atIndex:0];
                    [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                    [enc setBuffer:s.xn        offset:0 atIndex:2];
                    [enc setBuffer:s.hc_lo     offset:0 atIndex:3];
                    [enc setBuffer:s.inject    offset:0 atIndex:4];
                    [enc setBytes:&dip length:sizeof(dip) atIndex:5];
                    dispatch(pso_hc_down_inj_, MTLSizeMake(uint32_t(wd.rows) + n_inj, 1, 1), MTLSizeMake(128, 1, 1));

                    HcUpMixParams ump{wu.codes_section_off, wu.scales_section_off, uint32_t(wu.cols), H, HC, 0u};
                    [enc setBuffer:buf_hc_fp8_ offset:0 atIndex:0];
                    [enc setBuffer:s.hc_lo     offset:0 atIndex:1];
                    [enc setBuffer:s.xn        offset:0 atIndex:2];
                    [enc setBuffer:s.mixed     offset:0 atIndex:3];
                    [enc setBytes:&ump length:sizeof(ump) atIndex:4];
                    dispatch(pso_hc_up_mix_, MTLSizeMake((H + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                    return;
                }

                BatchedHcParams hp{wn.section_off, uint32_t(T), H, HC, cfg.rms_eps};
                if (!xn_ready) {
                    [enc setBuffer:s.R        offset:0 atIndex:0];
                    [enc setBuffer:buf_dense_ offset:0 atIndex:1];
                    [enc setBuffer:s.xn       offset:0 atIndex:2];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                    dispatch(pso_hc_norm_b_, MTLSizeMake(HC, T, 1), MTLSizeMake(256, 1, 1));
                }
                xn_ready = false;

                enc_gemm_fp8(wd, s.xn, s.hc_lo, 1.0f / float(HC), 1u, T);
                enc_gemm_fp8(wu, s.hc_lo, s.hc_gate, 1.0f, 0u, T);

                [enc setBuffer:s.xn      offset:0 atIndex:0];
                [enc setBuffer:s.hc_gate offset:0 atIndex:1];
                [enc setBuffer:s.mixed   offset:0 atIndex:2];
                [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                dispatch(pso_hc_mix_b_, MTLSizeMake(((H >> 2) + 255) / 256, T, 1), MTLSizeMake(256, 1, 1));

                if (wi != nullptr) {
                    enc_gemm_bf16(wi->section_off, HCD, HC, s.xn, 0, s.inject, 0, T);
                }
            };

            auto enc_gr_write = [&](const DenseTensorView* next_norm = nullptr) {
                if (T == 1) {
                    if (next_norm != nullptr) {
                        HcParams hp{next_norm->section_off, H, HC, cfg.rms_eps};
                        [enc setBuffer:s.R         offset:0 atIndex:0];
                        [enc setBuffer:s.block_out offset:0 atIndex:1];
                        [enc setBuffer:s.inject    offset:0 atIndex:2];
                        [enc setBuffer:buf_dense_  offset:0 atIndex:3];
                        [enc setBuffer:s.xn        offset:0 atIndex:4];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:5];
                        dispatch(pso_hc_write_norm_, MTLSizeMake(HC, 1, 1), MTLSizeMake(256, 1, 1));
                        xn_ready = true;
                    } else {
                        HcParams hp{0, H, HC, cfg.rms_eps};
                        [enc setBuffer:s.R         offset:0 atIndex:0];
                        [enc setBuffer:s.block_out offset:0 atIndex:1];
                        [enc setBuffer:s.inject    offset:0 atIndex:2];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                        dispatch(pso_hc_write_, MTLSizeMake(HCD / 256, 1, 1), MTLSizeMake(256, 1, 1));
                        xn_ready = false;
                    }
                } else {
                    if (next_norm != nullptr) {
                        BatchedHcParams hp{next_norm->section_off, uint32_t(T), H, HC, cfg.rms_eps};
                        [enc setBuffer:s.R         offset:0 atIndex:0];
                        [enc setBuffer:s.block_out offset:0 atIndex:1];
                        [enc setBuffer:s.inject    offset:0 atIndex:2];
                        [enc setBuffer:buf_dense_  offset:0 atIndex:3];
                        [enc setBuffer:s.xn        offset:0 atIndex:4];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:5];
                        dispatch(pso_hc_write_norm_b_, MTLSizeMake(HC, T, 1), MTLSizeMake(256, 1, 1));
                        xn_ready = true;
                    } else {
                        BatchedHcParams hp{0, uint32_t(T), H, HC, cfg.rms_eps};
                        [enc setBuffer:s.R         offset:0 atIndex:0];
                        [enc setBuffer:s.block_out offset:0 atIndex:1];
                        [enc setBuffer:s.inject    offset:0 atIndex:2];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                        dispatch(pso_hc_write_b_, MTLSizeMake(HCD / 256, T, 1), MTLSizeMake(256, 1, 1));
                        xn_ready = false;
                    }
                }
            };

            // Populate visual embedding override mask/payload if any token in [pos0, pos0+T) is visual
            bool has_visual_override = false;
            if (visual_spans && n_visual_spans > 0) {
                uint8_t* vmask = static_cast<uint8_t*>(s.vis_mask.contents);
                float* vemb = static_cast<float*>(s.vis_embds.contents);
                std::memset(vmask, 0, static_cast<size_t>(T));
                for (int t = 0; t < T; ++t) {
                    const int abs_pos = pos0 + t;
                    for (int si = 0; si < n_visual_spans; ++si) {
                        const auto& vs = visual_spans[si];
                        if (abs_pos >= vs.token_pos && abs_pos < vs.token_pos + vs.n_tokens && vs.embeddings) {
                            vmask[t] = 1;
                            std::memcpy(vemb + static_cast<size_t>(t) * H,
                                        vs.embeddings + static_cast<size_t>(abs_pos - vs.token_pos) * H,
                                        static_cast<size_t>(H) * sizeof(float));
                            has_visual_override = true;
                            break;
                        }
                    }
                }
            }

            // 1. Embedding gather + broadcast across T tokens
            if (T == 1) {
                EmbedParams ep{uint32_t(tokens[0]), H, HC};
                [enc setBuffer:buf_embd_ offset:0 atIndex:0];
                [enc setBuffer:s.R       offset:0 atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                dispatch(pso_embed_, MTLSizeMake(H / 32, 1, 1), MTLSizeMake(32, 1, 1));
            } else {
                BatchedEmbedParams ep{uint32_t(T), H, HC};
                [enc setBuffer:buf_embd_   offset:0 atIndex:0];
                [enc setBuffer:s.tok_ids_b offset:0 atIndex:1];
                [enc setBuffer:s.R         offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                dispatch(pso_embed_b_, MTLSizeMake(H / 32, T, 1), MTLSizeMake(32, 1, 1));
            }
            if (has_visual_override) {
                BatchedEmbedParams ep{uint32_t(T), H, HC};
                [enc setBuffer:s.vis_embds offset:0 atIndex:0];
                [enc setBuffer:s.vis_mask  offset:0 atIndex:1];
                [enc setBuffer:s.R         offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                dispatch(pso_embed_vis_, MTLSizeMake(H / 32, T, 1), MTLSizeMake(32, 1, 1));
            }
            prof_flush(t_embed);

            // 2. Main 40-layer loop (ALL 40 layers in ONE single Metal command buffer!)
            for (int l = 0; l < cfg.n_layers; ++l) {
                // Layer 1 PLE block
                if (l == cfg.ple_layer) {
                    const auto& pw = model_->ple_weights();
                    enc_gemm_bf16(pw.key.section_off,   H, HCD, s.ple_emb, 0, s.ple_key, 0, T);
                    enc_gemm_bf16(pw.value.section_off, H, H,   s.ple_emb, 0, s.ple_val, 0, T);

                    PleParams pp{pw.norm_key.section_off, pw.norm_query.section_off,
                                 pw.norm_conv.section_off, pw.conv1d_f16.section_off, H, HC, cfg.rms_eps};
                    for (int t = 0; t < T; ++t) {
                        const uint64_t off_h   = static_cast<uint64_t>(t) * H * 4;
                        const uint64_t off_hcd = static_cast<uint64_t>(t) * HCD * 4;
                        [enc setBuffer:s.ple_key   offset:off_hcd atIndex:0];
                        [enc setBuffer:s.ple_val   offset:off_h   atIndex:1];
                        [enc setBuffer:s.R         offset:off_hcd atIndex:2];
                        [enc setBuffer:buf_dense_  offset:0       atIndex:3];
                        [enc setBuffer:s.ple_gated offset:off_hcd atIndex:4];
                        [enc setBuffer:s.ple_norm  offset:off_hcd atIndex:5];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                        dispatch(pso_ple_norm_, MTLSizeMake(HC, 1, 1), MTLSizeMake(256, 1, 1));

                        [enc setBuffer:s.R         offset:off_hcd atIndex:0];
                        [enc setBuffer:s.ple_gated offset:off_hcd atIndex:1];
                        [enc setBuffer:s.ple_norm  offset:off_hcd atIndex:2];
                        [enc setBuffer:s.ple_hist  offset:0       atIndex:3];
                        [enc setBuffer:buf_dense_  offset:0       atIndex:4];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                        dispatch(pso_ple_conv_, MTLSizeMake(HCD / 256, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (save_replay_inputs) {
                        [enc endEncoding];
                        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                        [blit copyFromBuffer:s.ple_norm sourceOffset:0 toBuffer:s.replay_ple_norm destinationOffset:0 size:static_cast<NSUInteger>(T * HCD * 4)];
                        [blit endEncoding];
                        enc = [cb computeCommandEncoder];
                    }
                    prof_flush(t_ple);
                }

                const LayerWeights& lw = model_->layer(l);

                // Half 1: Attention / GDN mixer
                enc_gr_read(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject);
                prof_flush(t_hc);

                // DFlash2 tap capture directly on GPU (supports zero-readback gpu_only mode!)
                if (taps && (taps->out_taps || taps->gpu_only) && taps->target_layers) {
                    for (int k = 0; k < taps->n_targets; ++k) {
                        if (taps->target_layers[k] + 1 == l) {
                            TapCopyParams tcp{uint32_t(T), H, uint32_t(k), uint32_t(taps->n_targets)};
                            [enc setBuffer:s.mixed    offset:0 atIndex:0];
                            [enc setBuffer:s.taps_buf offset:0 atIndex:1];
                            [enc setBytes:&tcp length:sizeof(tcp) atIndex:2];
                            dispatch(pso_tap_copy_b_, MTLSizeMake(H / 256, T, 1), MTLSizeMake(256, 1, 1));
                        }
                    }
                }

                if (!lw.is_qsa) {
                    const int gi = cfg.gdn_ordinal(l);
                    // Fused dual INT8 projection (T=1) or batched simdgroup_matrix GEMM (T>1)
                    if (T == 1 && lw.attn_qkv.n_in == lw.attn_gate.n_in) {
                        FusedTwoI8Params fp{
                            lw.attn_qkv.codes_section_off,  lw.attn_qkv.scales_section_off,
                            lw.attn_gate.codes_section_off, lw.attn_gate.scales_section_off,
                            uint32_t(lw.attn_qkv.n_in), uint32_t(lw.attn_qkv.n_out), uint32_t(lw.attn_gate.n_out), 0u
                        };
                        [enc setBuffer:buf_dense_i8_ offset:0 atIndex:0];
                        [enc setBuffer:s.mixed       offset:0 atIndex:1];
                        [enc setBuffer:s.qkv         offset:0 atIndex:2];
                        [enc setBuffer:s.z_gdn       offset:0 atIndex:3];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                        dispatch(pso_gemv_i8_pair_, MTLSizeMake((lw.attn_qkv.n_out + lw.attn_gate.n_out + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        enc_gemm_i8(buf_dense_i8_, lw.attn_qkv,  s.mixed, 0, s.qkv,   0, T);
                        enc_gemm_i8(buf_dense_i8_, lw.attn_gate, s.mixed, 0, s.z_gdn, 0, T);
                    }
                    prof_flush(t_gdn_proj);

                    if (T == 1) {
                        GdnConvParams cp{lw.ssm_conv1d.section_off, uint32_t(cfg.ssm_conv_ch), uint32_t(2 * cfg.ssm_k_heads), cfg.rms_eps};
                        GdnAbParams abp{lw.ssm_alpha.section_off, lw.ssm_beta.section_off, lw.ssm_dt_bias.section_off, lw.ssm_a.section_off, H, uint32_t(cfg.ssm_v_heads)};
                        GdnStepParams sp{lw.ssm_norm.section_off, uint32_t(cfg.ssm_k_heads), uint32_t(cfg.ssm_v_heads), cfg.rms_eps};

                        [enc setBuffer:s.gdn_conv[gi] offset:0 atIndex:0];
                        [enc setBuffer:s.qkv          offset:0 atIndex:1];
                        [enc setBuffer:buf_dense_     offset:0 atIndex:2];
                        [enc setBuffer:s.h_gdn        offset:0 atIndex:3];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                        dispatch(pso_gdn_conv_, MTLSizeMake(cfg.ssm_conv_ch / 128, 1, 1), MTLSizeMake(128, 1, 1));

                        [enc setBuffer:s.mixed    offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_ offset:0 atIndex:1];
                        [enc setBuffer:s.gdn_gate offset:0 atIndex:2];
                        [enc setBuffer:s.gdn_beta offset:0 atIndex:3];
                        [enc setBytes:&abp length:sizeof(abp) atIndex:4];
                        dispatch(pso_gdn_ab_, MTLSizeMake((2 * cfg.ssm_v_heads + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));

                        [enc setBuffer:s.gdn_state[gi] offset:0 atIndex:0];
                        [enc setBuffer:s.h_gdn         offset:0 atIndex:1];
                        [enc setBuffer:s.gdn_gate      offset:0 atIndex:2];
                        [enc setBuffer:s.gdn_beta      offset:0 atIndex:3];
                        [enc setBuffer:s.z_gdn         offset:0 atIndex:4];
                        [enc setBuffer:buf_dense_      offset:0 atIndex:5];
                        [enc setBuffer:s.y_gdn         offset:0 atIndex:6];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        dispatch(pso_gdn_step_, MTLSizeMake(cfg.ssm_v_heads, 1, 1), MTLSizeMake(128, 4, 1));
                    } else {
                        // Fused batched GDN (v0.6.0): 4 dispatches total + register-resident T-step state update!
                        BatchedGdnConvParams bcp{lw.ssm_conv1d.section_off, uint32_t(T), uint32_t(cfg.ssm_conv_ch), uint32_t(2 * cfg.ssm_k_heads), cfg.rms_eps};
                        BatchedGdnAbParams babp{lw.ssm_alpha.section_off, lw.ssm_beta.section_off, lw.ssm_dt_bias.section_off, lw.ssm_a.section_off, uint32_t(T), H, uint32_t(cfg.ssm_v_heads)};
                        BatchedGdnStepParams bsp{lw.ssm_norm.section_off, uint32_t(T), uint32_t(cfg.ssm_k_heads), uint32_t(cfg.ssm_v_heads), cfg.rms_eps};

                        [enc setBuffer:s.gdn_conv[gi] offset:0 atIndex:0];
                        [enc setBuffer:s.qkv          offset:0 atIndex:1];
                        [enc setBuffer:buf_dense_     offset:0 atIndex:2];
                        [enc setBuffer:s.h_gdn        offset:0 atIndex:3];
                        [enc setBytes:&bcp length:sizeof(bcp) atIndex:4];
                        dispatch(pso_gdn_conv_b_, MTLSizeMake(cfg.ssm_conv_ch / 128, T, 1), MTLSizeMake(128, 1, 1));

                        [enc setBuffer:s.gdn_conv[gi] offset:0 atIndex:0];
                        [enc setBuffer:s.qkv          offset:0 atIndex:1];
                        [enc setBytes:&bcp length:sizeof(bcp) atIndex:2];
                        dispatch(pso_gdn_hist_upd_, MTLSizeMake(cfg.ssm_conv_ch / 256, 1, 1), MTLSizeMake(256, 1, 1));

                        [enc setBuffer:s.mixed    offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_ offset:0 atIndex:1];
                        [enc setBuffer:s.gdn_gate offset:0 atIndex:2];
                        [enc setBuffer:s.gdn_beta offset:0 atIndex:3];
                        [enc setBytes:&babp length:sizeof(babp) atIndex:4];
                        dispatch(pso_gdn_ab_b_, MTLSizeMake((2 * cfg.ssm_v_heads + 3) / 4, T, 1), MTLSizeMake(128, 1, 1));

                        [enc setBuffer:s.gdn_state[gi] offset:0 atIndex:0];
                        [enc setBuffer:s.h_gdn         offset:0 atIndex:1];
                        [enc setBuffer:s.gdn_gate      offset:0 atIndex:2];
                        [enc setBuffer:s.gdn_beta      offset:0 atIndex:3];
                        [enc setBuffer:s.z_gdn         offset:0 atIndex:4];
                        [enc setBuffer:buf_dense_      offset:0 atIndex:5];
                        [enc setBuffer:s.y_gdn         offset:0 atIndex:6];
                        [enc setBytes:&bsp length:sizeof(bsp) atIndex:7];
                        dispatch(pso_gdn_step_b_, MTLSizeMake(cfg.ssm_v_heads, 1, 1), MTLSizeMake(128, 4, 1));
                    }

                    if (save_replay_inputs) {
                        [enc endEncoding];
                        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                        [blit copyFromBuffer:s.qkv      sourceOffset:0 toBuffer:s.replay_qkv[gi]      destinationOffset:0 size:static_cast<NSUInteger>(T * cfg.ssm_conv_ch * 4)];
                        [blit copyFromBuffer:s.gdn_gate sourceOffset:0 toBuffer:s.replay_gdn_gate[gi] destinationOffset:0 size:static_cast<NSUInteger>(T * cfg.ssm_v_heads * 4)];
                        [blit copyFromBuffer:s.gdn_beta sourceOffset:0 toBuffer:s.replay_gdn_beta[gi] destinationOffset:0 size:static_cast<NSUInteger>(T * cfg.ssm_v_heads * 4)];
                        [blit copyFromBuffer:s.z_gdn    sourceOffset:0 toBuffer:s.replay_z_gdn[gi]    destinationOffset:0 size:static_cast<NSUInteger>(T * cfg.ssm_value_dim * 4)];
                        [blit endEncoding];
                        enc = [cb computeCommandEncoder];
                    }

                    // Batched output projection via simdgroup_matrix GEMM!
                    prof_flush(t_gdn_rec);
                    enc_gemm_i8(buf_dense_i8_, lw.ssm_out, s.y_gdn, 0, s.block_out, 0, T);
                    prof_flush(t_gdn_proj);
                } else {
                    const int qi = cfg.qsa_ordinal(l);
                    MetalQsaState& qs = s.qsa[qi];

                    // Fused triple Q/K/V projection (T=1) or batched multi-token GEMV/GEMM (T>1)
                    enc_gemm_bf16(lw.idx_k_proj.section_off, H, uint32_t(cfg.idx_dim), s.mixed, 0, s.idx_raw, 0, T);
                    if (T == 1 && lw.attn_q.n_in == lw.attn_k.n_in && lw.attn_k.n_in == lw.attn_v.n_in) {
                        FusedThreeI8Params tp{
                            lw.attn_q.codes_section_off, lw.attn_q.scales_section_off,
                            lw.attn_k.codes_section_off, lw.attn_k.scales_section_off,
                            lw.attn_v.codes_section_off, lw.attn_v.scales_section_off,
                            uint32_t(lw.attn_q.n_in), uint32_t(lw.attn_q.n_out),
                            uint32_t(lw.attn_k.n_out), uint32_t(lw.attn_v.n_out)
                        };
                        [enc setBuffer:buf_dense_i8_ offset:0 atIndex:0];
                        [enc setBuffer:s.mixed       offset:0 atIndex:1];
                        [enc setBuffer:s.q_full      offset:0 atIndex:2];
                        [enc setBuffer:s.k_cur       offset:0 atIndex:3];
                        [enc setBuffer:s.v_cur       offset:0 atIndex:4];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:5];
                        dispatch(pso_gemv_i8_tri_, MTLSizeMake((lw.attn_q.n_out + lw.attn_k.n_out + lw.attn_v.n_out + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        enc_gemm_i8(buf_dense_i8_, lw.attn_k, s.mixed, 0, s.k_cur,  0, T);
                        enc_gemm_i8(buf_dense_i8_, lw.attn_v, s.mixed, 0, s.v_cur,  0, T);
                        enc_gemm_i8(buf_dense_i8_, lw.attn_q, s.mixed, 0, s.q_full, 0, T);
                    }
                    prof_flush(t_qsa_proj);

                    if (save_replay_inputs) {
                        [enc endEncoding];
                        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                        [blit copyFromBuffer:s.idx_raw sourceOffset:0 toBuffer:s.replay_idx_raw[qi] destinationOffset:0 size:static_cast<NSUInteger>(T * cfg.idx_dim * 4)];
                        [blit endEncoding];
                        enc = [cb computeCommandEncoder];
                    }

                    if (T == 1) {
                        const int cur_p = pos0;
                        NormRopeParams krp{lw.attn_k_norm.section_off, uint32_t(cfg.n_kv_heads), uint32_t(cfg.head_dim),
                                           uint32_t(cfg.rope_dim), cur_p, cfg.rope_theta, cfg.rms_eps, uint32_t(cfg.head_dim),
                                           s.mrope_len, s.mrope_delta, 0u};
                        [enc setBuffer:s.k_cur     offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                        [enc setBuffer:s.k_cur     offset:0 atIndex:2];
                        [enc setBytes:&krp length:sizeof(krp) atIndex:3];
                        [enc setBuffer:s.mrope_tab offset:0 atIndex:4];
                        dispatch(pso_qsa_norm_rope_, MTLSizeMake(cfg.n_kv_heads, 1, 1), MTLSizeMake(256, 1, 1));

                        KvAppendParams kap{cur_p, uint32_t(cfg.n_kv_heads), uint32_t(cfg.head_dim)};
                        [enc setBuffer:s.k_cur   offset:0 atIndex:0];
                        [enc setBuffer:s.v_cur   offset:0 atIndex:1];
                        [enc setBuffer:qs.k_pool offset:0 atIndex:2];
                        [enc setBuffer:qs.v_pool offset:0 atIndex:3];
                        [enc setBytes:&kap length:sizeof(kap) atIndex:4];
                        if (qs.kv_fmt == KvFormat::FP16) {
                            dispatch(pso_kv_app_fp16_, MTLSizeMake(1, cfg.n_kv_heads, 1), MTLSizeMake(256, 1, 1));
                        } else {
                            dispatch(pso_kv_app_nvfp4_, MTLSizeMake(cfg.n_kv_heads, 2, 1), MTLSizeMake(256, 1, 1));
                        }

                        IdxAppendParams iap{lw.idx_k_norm.section_off, cur_p, cfg.rope_theta, cfg.rms_eps,
                                            s.mrope_len, s.mrope_delta, 0u};
                        [enc setBuffer:s.idx_raw    offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_   offset:0 atIndex:1];
                        [enc setBuffer:qs.idx_tail  offset:0 atIndex:2];
                        [enc setBuffer:qs.idx_dead  offset:0 atIndex:3];
                        [enc setBuffer:qs.idx_pooled offset:0 atIndex:4];
                        [enc setBytes:&iap length:sizeof(iap) atIndex:5];
                        [enc setBuffer:s.mrope_tab  offset:0 atIndex:6];
                        dispatch(pso_idx_append_, MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));

                        NormRopeParams qrp{lw.attn_q_norm.section_off, uint32_t(cfg.n_heads), uint32_t(cfg.head_dim),
                                           uint32_t(cfg.rope_dim), cur_p, cfg.rope_theta, cfg.rms_eps, uint32_t(2 * cfg.head_dim),
                                           s.mrope_len, s.mrope_delta, 0u};
                        [enc setBuffer:s.q_full    offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                        [enc setBuffer:s.q_cur     offset:0 atIndex:2];
                        [enc setBytes:&qrp length:sizeof(qrp) atIndex:3];
                        [enc setBuffer:s.mrope_tab offset:0 atIndex:4];
                        dispatch(pso_qsa_norm_rope_, MTLSizeMake(cfg.n_heads, 1, 1), MTLSizeMake(256, 1, 1));

                        const int n_kv = cur_p + 1;
                        uint32_t n_sel = static_cast<uint32_t>(n_kv);
                        uint32_t use_ids = 0u;

                        if (n_kv > cfg.idx_top_k) {
                            enc_gemm_bf16(lw.idx_q_proj.section_off, H, uint32_t(cfg.idx_heads * cfg.idx_dim), s.mixed, 0, s.idx_q, 0, 1);
                            NormRopeParams iqrp{lw.idx_q_norm.section_off, uint32_t(cfg.idx_heads), uint32_t(cfg.idx_dim),
                                                uint32_t(cfg.rope_dim), cur_p, cfg.rope_theta, cfg.rms_eps, uint32_t(cfg.idx_dim),
                                                s.mrope_len, s.mrope_delta, 0u};
                            [enc setBuffer:s.idx_q     offset:0 atIndex:0];
                            [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                            [enc setBuffer:s.idx_q     offset:0 atIndex:2];
                            [enc setBytes:&iqrp length:sizeof(iqrp) atIndex:3];
                            [enc setBuffer:s.mrope_tab offset:0 atIndex:4];
                            dispatch(pso_qsa_norm_rope_, MTLSizeMake(cfg.idx_heads, 1, 1), MTLSizeMake(128, 1, 1));

                            const int n_bid = n_kv / 4;
                            IdxScoreParams isp{n_kv, n_bid};
                            [enc setBuffer:qs.idx_pooled offset:0 atIndex:0];
                            [enc setBuffer:qs.idx_dead   offset:0 atIndex:1];
                            [enc setBuffer:s.idx_q       offset:0 atIndex:2];
                            [enc setBuffer:s.idx_scores  offset:0 atIndex:3];
                            [enc setBytes:&isp length:sizeof(isp) atIndex:4];
                            dispatch(pso_idx_score_, MTLSizeMake((n_bid + 4) / 4, 1, 1), MTLSizeMake(128, 1, 1));

                            IdxSelectParams selp{n_kv, n_bid + 1, cfg.idx_top_k};
                            [enc setBuffer:s.idx_scores offset:0 atIndex:0];
                            [enc setBuffer:s.sel_ids    offset:0 atIndex:1];
                            [enc setBytes:&selp length:sizeof(selp) atIndex:2];
                            dispatch(pso_idx_select_, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

                            n_sel = static_cast<uint32_t>(cfg.idx_top_k);
                            use_ids = 1u;
                        }

                        if (cfg.n_heads / cfg.n_kv_heads == 8 && n_sel >= 32u) {
                            QsaSplitAttnParams sap{uint32_t(cfg.n_heads), uint32_t(cfg.n_kv_heads), uint32_t(cfg.head_dim),
                                                   n_sel, (qs.kv_fmt == KvFormat::FP16) ? 0u : 2u, use_ids,
                                                   MetalSession::kQsaSplitK,
                                                   1.0f / std::sqrt(float(cfg.head_dim))};
                            [enc setBuffer:s.q_cur         offset:0 atIndex:0];
                            [enc setBuffer:qs.k_pool       offset:0 atIndex:1];
                            [enc setBuffer:qs.v_pool       offset:0 atIndex:2];
                            [enc setBuffer:s.sel_ids       offset:0 atIndex:3];
                            [enc setBuffer:s.qsa_split_out offset:0 atIndex:4];
                            [enc setBuffer:s.qsa_split_ml  offset:0 atIndex:5];
                            [enc setBytes:&sap length:sizeof(sap) atIndex:6];
                            dispatch(pso_qsa_attn_splitk_, MTLSizeMake(cfg.n_kv_heads, MetalSession::kQsaSplitK, 1), MTLSizeMake(256, 1, 1));

                            [enc setBuffer:s.qsa_split_out offset:0 atIndex:0];
                            [enc setBuffer:s.qsa_split_ml  offset:0 atIndex:1];
                            [enc setBuffer:s.q_full        offset:0 atIndex:2];
                            [enc setBuffer:s.attn_out      offset:0 atIndex:3];
                            [enc setBytes:&sap length:sizeof(sap) atIndex:4];
                            dispatch(pso_qsa_attn_merge_, MTLSizeMake(cfg.n_heads, 1, 1), MTLSizeMake(256, 1, 1));
                        } else {
                            QsaAttnParams ap{uint32_t(cfg.n_heads), uint32_t(cfg.n_kv_heads), uint32_t(cfg.head_dim),
                                             n_sel, (qs.kv_fmt == KvFormat::FP16) ? 0u : 2u, use_ids,
                                             1.0f / std::sqrt(float(cfg.head_dim))};
                            [enc setBuffer:s.q_cur    offset:0 atIndex:0];
                            [enc setBuffer:s.q_full   offset:0 atIndex:1];
                            [enc setBuffer:qs.k_pool  offset:0 atIndex:2];
                            [enc setBuffer:qs.v_pool  offset:0 atIndex:3];
                            [enc setBuffer:s.sel_ids  offset:0 atIndex:4];
                            [enc setBuffer:s.attn_out offset:0 atIndex:5];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                            dispatch(pso_qsa_attn_, MTLSizeMake(cfg.n_heads, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                    } else {
                        // Fully batched QSA Norm+RoPE (with 3D M-RoPE), KV append & indexer append
                        const bool need_indexer = (pos0 + T > cfg.idx_top_k);
                        if (need_indexer) {
                            enc_gemm_bf16(lw.idx_q_proj.section_off, H, uint32_t(cfg.idx_heads * cfg.idx_dim), s.mixed, 0, s.idx_q, 0, T);
                        }

                        BatchedNormRopeParams bkrp{
                            lw.attn_k_norm.section_off, uint32_t(T), uint32_t(cfg.n_kv_heads), uint32_t(cfg.head_dim),
                            uint32_t(cfg.rope_dim), pos0, cfg.rope_theta, cfg.rms_eps,
                            uint32_t(cfg.head_dim), uint32_t(cfg.n_kv_heads * cfg.head_dim),
                            uint32_t(cfg.n_kv_heads * cfg.head_dim), 0,
                            s.mrope_len, s.mrope_delta, 0u
                        };
                        [enc setBuffer:s.k_cur     offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                        [enc setBuffer:s.k_cur     offset:0 atIndex:2];
                        [enc setBytes:&bkrp length:sizeof(bkrp) atIndex:3];
                        [enc setBuffer:s.mrope_tab offset:0 atIndex:4];
                        dispatch(pso_qsa_norm_rope_b_, MTLSizeMake(cfg.n_kv_heads, T, 1), MTLSizeMake(256, 1, 1));

                        BatchedKvAppendParams bkap{pos0, uint32_t(T), uint32_t(cfg.n_kv_heads), uint32_t(cfg.head_dim)};
                        [enc setBuffer:s.k_cur   offset:0 atIndex:0];
                        [enc setBuffer:s.v_cur   offset:0 atIndex:1];
                        [enc setBuffer:qs.k_pool offset:0 atIndex:2];
                        [enc setBuffer:qs.v_pool offset:0 atIndex:3];
                        [enc setBytes:&bkap length:sizeof(bkap) atIndex:4];
                        if (qs.kv_fmt == KvFormat::FP16) {
                            dispatch(pso_kv_app_fp16_b_, MTLSizeMake(1, cfg.n_kv_heads, T), MTLSizeMake(256, 1, 1));
                        } else {
                            dispatch(pso_kv_app_nvfp4_b_, MTLSizeMake(cfg.n_kv_heads, 2, T), MTLSizeMake(256, 1, 1));
                        }

                        BatchedIdxAppendParams biap{lw.idx_k_norm.section_off, pos0, uint32_t(T), cfg.rope_theta, cfg.rms_eps,
                                                    s.mrope_len, s.mrope_delta};
                        [enc setBuffer:s.idx_raw    offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_   offset:0 atIndex:1];
                        [enc setBuffer:qs.idx_tail  offset:0 atIndex:2];
                        [enc setBuffer:qs.idx_dead  offset:0 atIndex:3];
                        [enc setBuffer:qs.idx_pooled offset:0 atIndex:4];
                        [enc setBytes:&biap length:sizeof(biap) atIndex:5];
                        [enc setBuffer:s.mrope_tab  offset:0 atIndex:6];
                        dispatch(pso_idx_append_b_, MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));

                        BatchedNormRopeParams bqrp{
                            lw.attn_q_norm.section_off, uint32_t(T), uint32_t(cfg.n_heads), uint32_t(cfg.head_dim),
                            uint32_t(cfg.rope_dim), pos0, cfg.rope_theta, cfg.rms_eps,
                            uint32_t(2 * cfg.head_dim), uint32_t(cfg.n_heads * 2 * cfg.head_dim),
                            uint32_t(cfg.n_heads * cfg.head_dim), 0,
                            s.mrope_len, s.mrope_delta, 0u
                        };
                        [enc setBuffer:s.q_full    offset:0 atIndex:0];
                        [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                        [enc setBuffer:s.q_cur     offset:0 atIndex:2];
                        [enc setBytes:&bqrp length:sizeof(bqrp) atIndex:3];
                        [enc setBuffer:s.mrope_tab offset:0 atIndex:4];
                        dispatch(pso_qsa_norm_rope_b_, MTLSizeMake(cfg.n_heads, T, 1), MTLSizeMake(256, 1, 1));

                        if (need_indexer) {
                            BatchedNormRopeParams biqrp{
                                lw.idx_q_norm.section_off, uint32_t(T), uint32_t(cfg.idx_heads), uint32_t(cfg.idx_dim),
                                uint32_t(cfg.rope_dim), pos0, cfg.rope_theta, cfg.rms_eps,
                                uint32_t(cfg.idx_dim), uint32_t(cfg.idx_heads * cfg.idx_dim),
                                uint32_t(cfg.idx_heads * cfg.idx_dim), cfg.idx_top_k,
                                s.mrope_len, s.mrope_delta, 0u
                            };
                            [enc setBuffer:s.idx_q     offset:0 atIndex:0];
                            [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                            [enc setBuffer:s.idx_q     offset:0 atIndex:2];
                            [enc setBytes:&biqrp length:sizeof(biqrp) atIndex:3];
                            [enc setBuffer:s.mrope_tab offset:0 atIndex:4];
                            dispatch(pso_qsa_norm_rope_b_, MTLSizeMake(cfg.idx_heads, T, 1), MTLSizeMake(128, 1, 1));
                        }

                        if (need_indexer) {
                            const int n_bid_max = (pos0 + T) / 4;
                            if (!s.ensure_idx_scores_b(static_cast<uint32_t>(n_bid_max + 2))) {
                                [enc endEncoding];
                                err = "failed to allocate batched indexer scores buffer";
                                return false;
                            }
                            BatchedIdxScoreParams bisp{pos0, uint32_t(T), cfg.idx_top_k, s.idx_scores_b_stride};
                            [enc setBuffer:qs.idx_pooled  offset:0 atIndex:0];
                            [enc setBuffer:qs.idx_dead    offset:0 atIndex:1];
                            [enc setBuffer:s.idx_q        offset:0 atIndex:2];
                            [enc setBuffer:s.idx_scores_b offset:0 atIndex:3];
                            [enc setBytes:&bisp length:sizeof(bisp) atIndex:4];
                            dispatch(pso_idx_score_b_, MTLSizeMake((n_bid_max + 4) / 4, T, 1), MTLSizeMake(128, 1, 1));

                            [enc setBuffer:s.idx_scores_b offset:0 atIndex:0];
                            [enc setBuffer:s.sel_ids      offset:0 atIndex:1];
                            [enc setBytes:&bisp length:sizeof(bisp) atIndex:2];
                            dispatch(pso_idx_select_b_, MTLSizeMake(1, T, 1), MTLSizeMake(256, 1, 1));
                        }

                        BatchedQsaAttnParams bap{uint32_t(T), pos0, uint32_t(cfg.n_heads), uint32_t(cfg.n_kv_heads),
                                                 uint32_t(cfg.head_dim), uint32_t(cfg.idx_top_k),
                                                 (qs.kv_fmt == KvFormat::FP16) ? 0u : 2u,
                                                 1.0f / std::sqrt(float(cfg.head_dim))};
                        [enc setBuffer:s.q_cur    offset:0 atIndex:0];
                        [enc setBuffer:s.q_full   offset:0 atIndex:1];
                        [enc setBuffer:qs.k_pool  offset:0 atIndex:2];
                        [enc setBuffer:qs.v_pool  offset:0 atIndex:3];
                        [enc setBuffer:s.sel_ids  offset:0 atIndex:4];
                        [enc setBuffer:s.attn_out offset:0 atIndex:5];
                        [enc setBytes:&bap length:sizeof(bap) atIndex:6];
                        if (cfg.n_kv_heads > 0 && (cfg.n_heads / cfg.n_kv_heads) == 8 && cfg.head_dim == 256) {
                            dispatch(pso_qsa_attn_b_mma_, MTLSizeMake(cfg.n_kv_heads, T, 1), MTLSizeMake(128, 1, 1));
                        } else {
                            dispatch(pso_qsa_attn_b_, MTLSizeMake(cfg.n_heads, T, 1), MTLSizeMake(256, 1, 1));
                        }
                    }

                    prof_flush(t_qsa_attn);
                    enc_gemm_i8(buf_dense_i8_, lw.attn_output, s.attn_out, 0, s.block_out, 0, T);
                    prof_flush(t_qsa_proj);
                }
                enc_gr_write(&lw.hc_ffn_norm);

                // Half 2: MoE FFN (Router + Shared Expert + Fused NVFP4 Routed Experts)
                enc_gr_read(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject);
                prof_flush(t_hc);

                enc_gemm_bf16(lw.ffn_gate_inp.section_off, H, uint32_t(cfg.n_experts), s.mixed, 0, s.router_logits, 0, T);
                [enc setBuffer:s.router_logits offset:0 atIndex:0];
                [enc setBuffer:s.top_ids       offset:0 atIndex:1];
                [enc setBuffer:s.top_w         offset:0 atIndex:2];
                if (T == 1) dispatch(pso_router_,   MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
                else        dispatch(pso_router_b_, MTLSizeMake(T, 1, 1), MTLSizeMake(32, 1, 1));

                // Shared expert:
                // T == 1: fuse Gate+Up+SwiGLU + scalar gate into ONE dispatch, and fuse Down into nvfp4_moe_down_combine!
                //         (eliminates 80 dispatches/tok + 40x shexp_out DRAM round-trips!)
                // T == 2..8: fused Gate+Up+SwiGLU + gemv_i8_multi Down + batched scalar gate
                if (T == 1) {
                    FusedShexpParams fsp{
                        lw.ffn_gate_shexp.codes_section_off, lw.ffn_gate_shexp.scales_section_off,
                        lw.ffn_up_shexp.codes_section_off,   lw.ffn_up_shexp.scales_section_off,
                        lw.ffn_gate_inp_shexp.section_off,
                        1u, H, uint32_t(cfg.shared_ff), 1u
                    };
                    [enc setBuffer:buf_dense_i8_ offset:0 atIndex:0];
                    [enc setBuffer:s.mixed       offset:0 atIndex:1];
                    [enc setBuffer:s.shexp_gate  offset:0 atIndex:2];
                    [enc setBytes:&fsp length:sizeof(fsp) atIndex:3];
                    [enc setBuffer:buf_dense_    offset:0 atIndex:4];
                    [enc setBuffer:s.shexp_out   offset:0 atIndex:5]; // s.shexp_out[0] holds scalar gate!
                    dispatch(pso_shexp_fused_, MTLSizeMake(cfg.shared_ff + 1, 1, 1), MTLSizeMake(128, 1, 1));
                } else if (T <= 8) {
                    FusedShexpParams fsp{
                        lw.ffn_gate_shexp.codes_section_off, lw.ffn_gate_shexp.scales_section_off,
                        lw.ffn_up_shexp.codes_section_off,   lw.ffn_up_shexp.scales_section_off,
                        0ull,
                        uint32_t(T), H, uint32_t(cfg.shared_ff), 0u
                    };
                    [enc setBuffer:buf_dense_i8_ offset:0 atIndex:0];
                    [enc setBuffer:s.mixed       offset:0 atIndex:1];
                    [enc setBuffer:s.shexp_gate  offset:0 atIndex:2];
                    [enc setBytes:&fsp length:sizeof(fsp) atIndex:3];
                    [enc setBuffer:buf_dense_    offset:0 atIndex:4];
                    [enc setBuffer:s.shexp_out   offset:0 atIndex:5];
                    dispatch(pso_shexp_fused_, MTLSizeMake(cfg.shared_ff, 1, 1), MTLSizeMake(128, 1, 1));
                    enc_gemm_i8(buf_dense_i8_, lw.ffn_down_shexp, s.shexp_gate, 0, s.shexp_out, 0, T);
                    BatchedSharedGateParams sgp{lw.ffn_gate_inp_shexp.section_off, uint32_t(T), H};
                    [enc setBuffer:s.mixed     offset:0 atIndex:0];
                    [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                    [enc setBuffer:s.shexp_out offset:0 atIndex:2];
                    [enc setBytes:&sgp length:sizeof(sgp) atIndex:3];
                    dispatch(pso_shexp_gate_b_, MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                } else {
                    enc_gemm_i8(buf_dense_i8_, lw.ffn_gate_shexp, s.mixed, 0, s.shexp_gate, 0, T);
                    enc_gemm_i8(buf_dense_i8_, lw.ffn_up_shexp,   s.mixed, 0, s.shexp_up,   0, T);
                    [enc setBuffer:s.shexp_gate offset:0 atIndex:0];
                    [enc setBuffer:s.shexp_up   offset:0 atIndex:1];
                    dispatch(pso_swiglu_b_, MTLSizeMake((T * cfg.shared_ff) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                    enc_gemm_i8(buf_dense_i8_, lw.ffn_down_shexp, s.shexp_gate, 0, s.shexp_out, 0, T);
                    BatchedSharedGateParams sgp{lw.ffn_gate_inp_shexp.section_off, uint32_t(T), H};
                    [enc setBuffer:s.mixed     offset:0 atIndex:0];
                    [enc setBuffer:buf_dense_  offset:0 atIndex:1];
                    [enc setBuffer:s.shexp_out offset:0 atIndex:2];
                    [enc setBytes:&sgp length:sizeof(sgp) atIndex:3];
                    dispatch(pso_shexp_gate_b_, MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                }
                prof_flush(t_shexp);

                // Routed NVFP4 experts (T=1 super-fused with shexp down, T<4 direct, T>=4 grouped!)
                if (T == 1) {
                    MoeParams mp{lw.experts_section_off, lw.expert_blob_bytes, H, uint32_t(cfg.moe_ff), uint32_t(cfg.n_experts_used), 0u};
                    [enc setBuffer:buf_experts_ offset:0 atIndex:0];
                    [enc setBuffer:s.mixed      offset:0 atIndex:1];
                    [enc setBuffer:s.top_ids    offset:0 atIndex:2];
                    [enc setBuffer:s.ff_act     offset:0 atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                    dispatch(pso_moe_gu_, MTLSizeMake(cfg.moe_ff / 4, cfg.n_experts_used, 1), MTLSizeMake(128, 1, 1));

                    MoeDownShexpParams mdp{
                        lw.experts_section_off, lw.expert_blob_bytes,
                        lw.ffn_down_shexp.codes_section_off, lw.ffn_down_shexp.scales_section_off,
                        H, uint32_t(cfg.moe_ff), uint32_t(cfg.n_experts_used), uint32_t(cfg.shared_ff)
                    };
                    [enc setBuffer:buf_experts_  offset:0 atIndex:0];
                    [enc setBuffer:s.ff_act      offset:0 atIndex:1];
                    [enc setBuffer:s.top_ids     offset:0 atIndex:2];
                    [enc setBuffer:s.top_w       offset:0 atIndex:3];
                    [enc setBuffer:buf_dense_i8_ offset:0 atIndex:4];
                    [enc setBuffer:s.shexp_gate  offset:0 atIndex:5];
                    [enc setBuffer:s.shexp_out   offset:0 atIndex:6];
                    [enc setBuffer:s.block_out   offset:0 atIndex:7];
                    [enc setBytes:&mdp length:sizeof(mdp) atIndex:8];
                    dispatch(pso_moe_down_, MTLSizeMake(H / 4, 1, 1), MTLSizeMake(128, 1, 1));
                } else if (T < 4) {
                    BatchedMoeParams mp{lw.experts_section_off, lw.expert_blob_bytes, uint32_t(T), H, uint32_t(cfg.moe_ff), uint32_t(cfg.n_experts_used)};
                    [enc setBuffer:buf_experts_ offset:0 atIndex:0];
                    [enc setBuffer:s.mixed      offset:0 atIndex:1];
                    [enc setBuffer:s.top_ids    offset:0 atIndex:2];
                    [enc setBuffer:s.ff_act     offset:0 atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                    dispatch(pso_moe_gu_b_, MTLSizeMake(cfg.moe_ff / 4, cfg.n_experts_used, T), MTLSizeMake(128, 1, 1));

                    [enc setBuffer:buf_experts_ offset:0 atIndex:0];
                    [enc setBuffer:s.ff_act     offset:0 atIndex:1];
                    [enc setBuffer:s.top_ids    offset:0 atIndex:2];
                    [enc setBuffer:s.top_w      offset:0 atIndex:3];
                    [enc setBuffer:s.shexp_out  offset:0 atIndex:4];
                    [enc setBuffer:s.block_out  offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    dispatch(pso_moe_down_b_, MTLSizeMake(H / 4, T, 1), MTLSizeMake(128, 1, 1));
                } else {
                    // T >= 4 (speculative verify W=8 & prefill T=32): compact unique active experts & run hardware MMA!
                    MoeBucketParams bp{uint32_t(T), uint32_t(cfg.n_experts_used), uint32_t(cfg.n_experts)};
                    [enc setBuffer:s.top_ids         offset:0 atIndex:0];
                    [enc setBuffer:s.moe_n_active    offset:0 atIndex:1];
                    [enc setBuffer:s.moe_active_exp  offset:0 atIndex:2];
                    [enc setBuffer:s.moe_bucket_off  offset:0 atIndex:3];
                    [enc setBuffer:s.moe_bucket_tok  offset:0 atIndex:4];
                    [enc setBuffer:s.moe_bucket_slot offset:0 atIndex:5];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:6];
                    dispatch(pso_moe_buckets_, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

                    const int max_active = std::min(cfg.n_experts, T * cfg.n_experts_used);
                    BatchedMoeParams mp{lw.experts_section_off, lw.expert_blob_bytes, uint32_t(T), H, uint32_t(cfg.moe_ff), uint32_t(cfg.n_experts_used)};

                    [enc setBuffer:buf_experts_      offset:0 atIndex:0];
                    [enc setBuffer:s.mixed           offset:0 atIndex:1];
                    [enc setBuffer:s.moe_n_active    offset:0 atIndex:2];
                    [enc setBuffer:s.moe_active_exp  offset:0 atIndex:3];
                    [enc setBuffer:s.moe_bucket_off  offset:0 atIndex:4];
                    [enc setBuffer:s.moe_bucket_tok  offset:0 atIndex:5];
                    [enc setBuffer:s.moe_bucket_slot offset:0 atIndex:6];
                    [enc setBuffer:s.ff_act          offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    if (T >= 64) {
                        dispatch(pso_moe_grp_gu_hw_, MTLSizeMake((cfg.moe_ff + 31) / 32, max_active, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        dispatch(pso_moe_grp_gu_, MTLSizeMake(cfg.moe_ff / 4, max_active, 1), MTLSizeMake(128, 1, 1));
                    }

                    [enc setBuffer:buf_experts_      offset:0 atIndex:0];
                    [enc setBuffer:s.ff_act          offset:0 atIndex:1];
                    [enc setBuffer:s.moe_n_active    offset:0 atIndex:2];
                    [enc setBuffer:s.moe_active_exp  offset:0 atIndex:3];
                    [enc setBuffer:s.moe_bucket_off  offset:0 atIndex:4];
                    [enc setBuffer:s.moe_bucket_tok  offset:0 atIndex:5];
                    [enc setBuffer:s.moe_bucket_slot offset:0 atIndex:6];
                    [enc setBuffer:s.exp_parts_b     offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    if (T >= 64) {
                        dispatch(pso_moe_grp_down_hw_, MTLSizeMake(has_mpp_ ? ((H + 63) / 64) : ((H + 31) / 32), max_active, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        dispatch(pso_moe_grp_down_, MTLSizeMake(H / 4, max_active, 1), MTLSizeMake(128, 1, 1));
                    }

                    [enc setBuffer:s.exp_parts_b offset:0 atIndex:0];
                    [enc setBuffer:s.top_w       offset:0 atIndex:1];
                    [enc setBuffer:s.shexp_out   offset:0 atIndex:2];
                    [enc setBuffer:s.block_out   offset:0 atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                    dispatch(pso_moe_combine_, MTLSizeMake(((H >> 2) + 255) / 256, T, 1), MTLSizeMake(256, 1, 1));
                }
                prof_flush(t_moe);

                const DenseTensorView* next_norm = nullptr;
                if (l + 1 < cfg.n_layers) {
                    if (l + 1 != cfg.ple_layer) {
                        next_norm = &model_->layer(l + 1).hc_attn_norm;
                    }
                } else if (emit_all_logits || emit_last_logits) {
                    next_norm = &model_->output_hc_norm;
                }
                enc_gr_write(next_norm);
                prof_flush(t_hc);
            }

            // 3. Output Head
            if (emit_all_logits || emit_last_logits) {
                enc_gr_read(model_->output_hc_norm, model_->output_hc_down, model_->output_hc_up, nullptr);
                prof_flush(t_hc);
                if (emit_all_logits) {
                    enc_gemm_i8(buf_head_i8_, model_->lm_head, s.mixed, 0, s.logits_buf, 0, T);
                } else {
                    const uint64_t last_off = static_cast<uint64_t>(T - 1) * H * 4;
                    enc_gemm_i8(buf_head_i8_, model_->lm_head, s.mixed, last_off, s.logits_buf, 0, 1);
                }
                prof_flush(t_head);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                err = std::string("Metal command buffer error: ") + [[cb.error localizedDescription] UTF8String];
                return false;
            }
            if (prof) {
                const double tot = t_embed + t_ple + t_hc + t_gdn_proj + t_gdn_rec + t_qsa_proj + t_qsa_attn + t_shexp + t_moe + t_head;
                std::printf("[profile T=%2d pos=%4d] GPU_tot=%6.2fms | hc=%5.2f gdn_proj=%5.2f gdn_rec=%5.2f qsa_proj=%5.2f qsa_attn=%5.2f shexp=%5.2f moe=%6.2f head=%5.2f ple=%4.2f\n",
                            T, pos0, tot, t_hc, t_gdn_proj, t_gdn_rec, t_qsa_proj, t_qsa_attn, t_shexp, t_moe, t_head, t_ple);
                std::fflush(stdout);
            }

            s.ple_prev[0] = ple_win[0];
            s.ple_prev[1] = ple_win[1];
            s.cur_pos = pos0 + T;

            if (out_logits != nullptr) {
                const size_t n_rows = emit_all_logits ? static_cast<size_t>(T) : 1u;
                std::memcpy(out_logits, s.logits_buf.contents, n_rows * static_cast<size_t>(cfg.vocab_size) * sizeof(float));
            }
            if (taps && !taps->gpu_only && taps->out_taps && taps->n_targets > 0) {
                const int copy_rows = std::min(T, taps->max_rows);
                const size_t bytes = static_cast<size_t>(copy_rows) * static_cast<size_t>(taps->n_targets) * H * sizeof(float);
                std::memcpy(taps->out_taps, s.taps_buf.contents, bytes);
            }
            return true;
        }
    }

    bool forward_token(
        SessionHandle& handle,
        int32_t token_id,
        int pos,
        float* out_logits,
        StepStats* stats,
        std::string& err,
        const TapCapture* taps = nullptr) override
    {
        const auto t0 = Clock::now();
        auto& s = static_cast<MetalSession&>(handle);
        if (!forward_batch_internal(s, &token_id, 1, pos, false, out_logits != nullptr, false, out_logits, taps, err)) {
            return false;
        }
        if (stats) stats->total_ms = ms_since(t0);
        return true;
    }

    bool forward_token_zerocopy(
        SessionHandle& handle,
        int32_t token_id,
        int pos,
        const float*& out_logits_ptr,
        StepStats* stats,
        std::string& err,
        const TapCapture* taps = nullptr) override
    {
        const auto t0 = Clock::now();
        auto& s = static_cast<MetalSession&>(handle);
        if (!forward_batch_internal(s, &token_id, 1, pos, false, true, false, nullptr, taps, err)) {
            return false;
        }
        out_logits_ptr = static_cast<const float*>(s.logits_buf.contents);
        if (stats) stats->total_ms = ms_since(t0);
        return true;
    }

    bool forward_prompt(
        SessionHandle& handle,
        const int32_t* tokens,
        int n_tokens,
        int pos0,
        float* out_last_logits,
        StepStats* stats,
        std::string& err,
        const TapCapture* taps = nullptr,
        const VisualEmbedSpan* visual_spans = nullptr,
        int n_visual_spans = 0,
        const std::atomic<bool>* cancel_flag = nullptr) override
    {
        const auto t0 = Clock::now();
        auto& s = static_cast<MetalSession&>(handle);
        const int tap_start = (taps && taps->out_taps && taps->max_rows > 0)
            ? std::max(0, n_tokens - taps->max_rows)
            : n_tokens;
        const size_t tap_stride = (taps && taps->n_targets > 0)
            ? static_cast<size_t>(taps->n_targets) * static_cast<size_t>(model_->config().n_embd)
            : 0;

        for (int i = 0; i < n_tokens; i += kMaxBatch) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                err = "request cancelled by client during prefill";
                return false;
            }
            const int chunk = std::min(kMaxBatch, n_tokens - i);
            const bool is_last = (i + chunk >= n_tokens);
            std::vector<float> chunk_taps;
            TapCapture ct{};
            const TapCapture* tap_ptr = nullptr;
            if (taps && taps->out_taps && (i + chunk) > tap_start) {
                chunk_taps.resize(static_cast<size_t>(chunk) * tap_stride);
                ct.target_layers = taps->target_layers;
                ct.n_targets = taps->n_targets;
                ct.out_taps = chunk_taps.data();
                ct.max_rows = chunk;
                tap_ptr = &ct;
            }
            if (!forward_batch_internal(s, tokens + i, chunk, pos0 + i, false, is_last && (out_last_logits != nullptr),
                                        false, is_last ? out_last_logits : nullptr, tap_ptr, err,
                                        visual_spans, n_visual_spans)) {
                return false;
            }
            if (tap_ptr) {
                for (int r = 0; r < chunk; ++r) {
                    const int gi = i + r;
                    if (gi >= tap_start) {
                        std::memcpy(taps->out_taps + static_cast<size_t>(gi - tap_start) * tap_stride,
                                    chunk_taps.data() + static_cast<size_t>(r) * tap_stride,
                                    tap_stride * sizeof(float));
                    }
                }
            }
        }
        if (stats) stats->total_ms = ms_since(t0);
        return true;
    }

    // True batched speculative verification (W <= 8):
    // 1. Snapshot pre-verify recurrent state (GDN state/conv, PLE hist, QSA idx tail)
    // 2. Run ALL W candidate tokens in ONE batched simdgroup_matrix command buffer!
    // 3. Evaluate accept_cb(t, logits_t) to find exact accepted count `k` (1 <= k <= W).
    // 4. If k < W, restore snapshot and replay ONLY lightweight recurrent state steps for `0..k-1` (~0.06 ms)!
    bool forward_verify(
        SessionHandle& handle,
        const int32_t* tokens,
        int n_tokens,
        int pos0,
        const std::function<bool(int, const float*)>& accept_cb,
        int& out_accepted,
        std::string& err,
        const TapCapture* taps = nullptr) override
    {
        @autoreleasepool {
            out_accepted = 0;
            if (n_tokens <= 0) return true;
            auto& s = static_cast<MetalSession&>(handle);
            const auto& cfg = model_->config();
            const int W = std::min(n_tokens, 8);

            // 1. Snapshot recurrent states on GPU via MTLBlitCommandEncoder (async, ~0.2 ms at 460 GB/s!)
            const int32_t saved_ple_prev[2] = {s.ple_prev[0], s.ple_prev[1]};
            const int n_gdn = cfg.n_gdn_layers();
            const int n_qsa = cfg.n_qsa_layers();
            {
                id<MTLCommandBuffer> scb = [queue_ commandBuffer];
                id<MTLBlitCommandEncoder> blit = [scb blitCommandEncoder];
                for (int i = 0; i < n_gdn; ++i) {
                    [blit copyFromBuffer:s.gdn_state[i] sourceOffset:0 toBuffer:s.snap_gdn_state[i] destinationOffset:0 size:s.gdn_state[i].length];
                    [blit copyFromBuffer:s.gdn_conv[i]  sourceOffset:0 toBuffer:s.snap_gdn_conv[i]  destinationOffset:0 size:s.gdn_conv[i].length];
                }
                for (int i = 0; i < n_qsa; ++i) {
                    [blit copyFromBuffer:s.qsa[i].idx_tail sourceOffset:0 toBuffer:s.snap_qsa_tail[i] destinationOffset:0 size:s.qsa[i].idx_tail.length];
                    [blit copyFromBuffer:s.qsa[i].idx_dead sourceOffset:0 toBuffer:s.snap_qsa_dead[i] destinationOffset:0 size:s.qsa[i].idx_dead.length];
                }
                [blit copyFromBuffer:s.ple_hist sourceOffset:0 toBuffer:s.snap_ple_hist destinationOffset:0 size:s.ple_hist.length];
                [blit endEncoding];
                [scb commit]; // GPU queue executes strictly before the verify command buffer (zero CPU stall!)
            }

            auto restore_snapshot = [&]() {
                id<MTLCommandBuffer> rcb = [queue_ commandBuffer];
                id<MTLBlitCommandEncoder> blit = [rcb blitCommandEncoder];
                for (int i = 0; i < n_gdn; ++i) {
                    [blit copyFromBuffer:s.snap_gdn_state[i] sourceOffset:0 toBuffer:s.gdn_state[i] destinationOffset:0 size:s.gdn_state[i].length];
                    [blit copyFromBuffer:s.snap_gdn_conv[i]  sourceOffset:0 toBuffer:s.gdn_conv[i]  destinationOffset:0 size:s.gdn_conv[i].length];
                }
                for (int i = 0; i < n_qsa; ++i) {
                    [blit copyFromBuffer:s.snap_qsa_tail[i] sourceOffset:0 toBuffer:s.qsa[i].idx_tail destinationOffset:0 size:s.qsa[i].idx_tail.length];
                    [blit copyFromBuffer:s.snap_qsa_dead[i] sourceOffset:0 toBuffer:s.qsa[i].idx_dead destinationOffset:0 size:s.qsa[i].idx_dead.length];
                }
                [blit copyFromBuffer:s.snap_ple_hist sourceOffset:0 toBuffer:s.ple_hist destinationOffset:0 size:s.ple_hist.length];
                [blit endEncoding];
                [rcb commit];
                [rcb waitUntilCompleted];
                s.ple_prev[0] = saved_ple_prev[0];
                s.ple_prev[1] = saved_ple_prev[1];
                s.cur_pos = pos0;
            };

            // 2. Run ALL W tokens in ONE batched GPU forward pass (zero-copy Unified Memory logits!)
            if (!forward_batch_internal(s, tokens, W, pos0, true, false, true, nullptr, taps, err)) {
                restore_snapshot();
                return false;
            }

            // 3. Determine exact accepted prefix length directly from Unified Memory s.logits_buf!
            const float* logits_ptr = static_cast<const float*>(s.logits_buf.contents);
            for (int t = 0; t < W; ++t) {
                out_accepted = t + 1;
                if (!accept_cb(t, logits_ptr + static_cast<size_t>(t) * cfg.vocab_size)) {
                    break;
                }
            }

            // 4. If all W tokens were accepted, recurrent state is ALREADY exact!
            if (out_accepted == W) {
                return true;
            }

            // 5. Partial acceptance (out_accepted < W): fuse snapshot restore + batched GDN/QSA replay
            //    into ONE single Metal command buffer (zero extra CPU-GPU sync stall!).
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            if (!cb) { err = "Metal replay commandBuffer creation failed"; return false; }
            {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (int i = 0; i < n_gdn; ++i) {
                    [blit copyFromBuffer:s.snap_gdn_state[i] sourceOffset:0 toBuffer:s.gdn_state[i] destinationOffset:0 size:s.gdn_state[i].length];
                    [blit copyFromBuffer:s.snap_gdn_conv[i]  sourceOffset:0 toBuffer:s.gdn_conv[i]  destinationOffset:0 size:s.gdn_conv[i].length];
                }
                for (int i = 0; i < n_qsa; ++i) {
                    [blit copyFromBuffer:s.snap_qsa_tail[i] sourceOffset:0 toBuffer:s.qsa[i].idx_tail destinationOffset:0 size:s.qsa[i].idx_tail.length];
                    [blit copyFromBuffer:s.snap_qsa_dead[i] sourceOffset:0 toBuffer:s.qsa[i].idx_dead destinationOffset:0 size:s.qsa[i].idx_dead.length];
                }
                [blit endEncoding];
            }

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) { err = "Metal replay computeCommandEncoder creation failed"; return false; }
            auto dispatch = [&](id<MTLComputePipelineState> pso, MTLSize tg_cnt, MTLSize tg_sz) {
                [enc setComputePipelineState:pso];
                [enc dispatchThreadgroups:tg_cnt threadsPerThreadgroup:tg_sz];
            };

            for (int l = 0; l < cfg.n_layers; ++l) {
                const LayerWeights& lw = model_->layer(l);
                if (!lw.is_qsa) {
                    const int gi = cfg.gdn_ordinal(l);
                    BatchedGdnConvParams bcp{lw.ssm_conv1d.section_off, uint32_t(out_accepted), uint32_t(cfg.ssm_conv_ch), uint32_t(2 * cfg.ssm_k_heads), cfg.rms_eps};
                    BatchedGdnStepParams bsp{lw.ssm_norm.section_off, uint32_t(out_accepted), uint32_t(cfg.ssm_k_heads), uint32_t(cfg.ssm_v_heads), cfg.rms_eps};

                    [enc setBuffer:s.gdn_conv[gi]   offset:0 atIndex:0];
                    [enc setBuffer:s.replay_qkv[gi] offset:0 atIndex:1];
                    [enc setBuffer:buf_dense_       offset:0 atIndex:2];
                    [enc setBuffer:s.h_gdn          offset:0 atIndex:3];
                    [enc setBytes:&bcp length:sizeof(bcp) atIndex:4];
                    dispatch(pso_gdn_conv_b_, MTLSizeMake(cfg.ssm_conv_ch / 128, out_accepted, 1), MTLSizeMake(128, 1, 1));

                    [enc setBuffer:s.gdn_conv[gi]   offset:0 atIndex:0];
                    [enc setBuffer:s.replay_qkv[gi] offset:0 atIndex:1];
                    [enc setBytes:&bcp length:sizeof(bcp) atIndex:2];
                    dispatch(pso_gdn_hist_upd_, MTLSizeMake(cfg.ssm_conv_ch / 256, 1, 1), MTLSizeMake(256, 1, 1));

                    [enc setBuffer:s.gdn_state[gi]       offset:0 atIndex:0];
                    [enc setBuffer:s.h_gdn               offset:0 atIndex:1];
                    [enc setBuffer:s.replay_gdn_gate[gi] offset:0 atIndex:2];
                    [enc setBuffer:s.replay_gdn_beta[gi] offset:0 atIndex:3];
                    [enc setBuffer:s.replay_z_gdn[gi]    offset:0 atIndex:4];
                    [enc setBuffer:buf_dense_            offset:0 atIndex:5];
                    [enc setBuffer:s.y_gdn               offset:0 atIndex:6];
                    [enc setBytes:&bsp length:sizeof(bsp) atIndex:7];
                    dispatch(pso_gdn_step_b_, MTLSizeMake(cfg.ssm_v_heads, 1, 1), MTLSizeMake(128, 4, 1));
                } else {
                    const int qi = cfg.qsa_ordinal(l);
                    MetalQsaState& qs = s.qsa[qi];
                    BatchedIdxAppendParams biap{lw.idx_k_norm.section_off, pos0, uint32_t(out_accepted), cfg.rope_theta, cfg.rms_eps,
                                                s.mrope_len, s.mrope_delta};
                    [enc setBuffer:s.replay_idx_raw[qi] offset:0 atIndex:0];
                    [enc setBuffer:buf_dense_           offset:0 atIndex:1];
                    [enc setBuffer:qs.idx_tail          offset:0 atIndex:2];
                    [enc setBuffer:qs.idx_dead          offset:0 atIndex:3];
                    [enc setBuffer:qs.idx_pooled        offset:0 atIndex:4];
                    [enc setBytes:&biap length:sizeof(biap) atIndex:5];
                    [enc setBuffer:s.mrope_tab          offset:0 atIndex:6];
                    dispatch(pso_idx_append_b_, MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
                }
            }
            [enc endEncoding];
            [cb commit];

            // Overlap 72 KiB PLE history restore + CPU replay while GPU executes the replay command buffer!
            const uint32_t HCD = static_cast<uint32_t>(cfg.hc * cfg.n_embd);
            float* ph = static_cast<float*>(s.ple_hist.contents);
            std::memcpy(ph, s.snap_ple_hist.contents, s.ple_hist.length);
            const float* pn = static_cast<const float*>(s.replay_ple_norm.contents);
            for (int t = 0; t < out_accepted; ++t) {
                const float* pnt = pn + static_cast<size_t>(t) * HCD;
                for (uint32_t c = 0; c < HCD; ++c) {
                    float* col = ph + static_cast<size_t>(c) * PleConsts::kHistory;
                    for (int r = 0; r + 1 < PleConsts::kHistory; ++r) col[r] = col[r + 1];
                    col[PleConsts::kHistory - 1] = pnt[c];
                }
            }

            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                restore_snapshot();
                err = std::string("Metal replay command buffer error: ") + [[cb.error localizedDescription] UTF8String];
                return false;
            }

            s.ple_prev[0] = saved_ple_prev[0];
            s.ple_prev[1] = saved_ple_prev[1];
            for (int t = 0; t < out_accepted; ++t) {
                s.ple_prev[0] = s.ple_prev[1];
                s.ple_prev[1] = tokens[t];
            }
            s.cur_pos = pos0 + out_accepted;
            return true;
        }
    }

    // ========================================================================
    // Full GPU Metal DFlash2 Speculative Drafter (~1.8 ms/round on M5 Max GPU)
    // ========================================================================
    bool init_dflash2_gpu(const Dflash2Drafter& df, std::string& err) override {
        @autoreleasepool {
            if (!df.loaded() || !dev_) return false;
            df_ = &df;
            const auto& dc = df.config();
            const int N = model_->config().n_embd;
            const int B = dc.block;
            const int D1 = B - 1;
            const int AQ = dc.n_head * dc.head_dim;
            const int KV = dc.n_kv * dc.head_dim;
            const int groups = N / dc.conv_group;
            const int cap = df.ring_cap();

            const uint8_t* base = model_->file().mmap_base();
            uint64_t avail = df.section_bytes();
            if (base && df.section_base() >= base) {
                const uint64_t off = static_cast<uint64_t>(df.section_base() - base);
                if (off < model_->file().file_size()) avail = model_->file().file_size() - off;
            }
            buf_df_weights_ = wrap_or_copy(dev_, df.section_base(), df.section_bytes(), avail, "dflash2_weights");
            if (!buf_df_weights_) { err = "dflash2-metal: failed to wrap dflash2 section"; return false; }

            df_ring_k_.resize(static_cast<size_t>(dc.layers));
            df_ring_v_.resize(static_cast<size_t>(dc.layers));
            const uint64_t ring_bytes = static_cast<uint64_t>(cap) * static_cast<uint64_t>(KV) * 2ull;
            for (int l = 0; l < dc.layers; ++l) {
                df_ring_k_[l] = alloc_shared(dev_, ring_bytes, "df_ring_k");
                df_ring_v_[l] = alloc_shared(dev_, ring_bytes, "df_ring_v");
                if (!df_ring_k_[l] || !df_ring_v_[l]) { err = "dflash2-metal: ring OOM"; return false; }
            }

            const int max_commit = std::max(64, B);
            df_taps_in_  = alloc_shared(dev_, static_cast<uint64_t>(max_commit) * df.tap_dim() * 4, "df_taps_in");
            df_ctx_      = alloc_shared(dev_, static_cast<uint64_t>(max_commit) * N * 4, "df_ctx");
            df_ctx_n_    = alloc_shared(dev_, static_cast<uint64_t>(max_commit) * N * 4, "df_ctx_n");
            df_x_        = alloc_shared(dev_, static_cast<uint64_t>(B) * N * 4, "df_x");
            df_xn_       = alloc_shared(dev_, static_cast<uint64_t>(B) * N * 4, "df_xn");
            df_dyn_      = alloc_shared(dev_, static_cast<uint64_t>(B) * 4 * groups * 4, "df_dyn");
            df_conv_out_ = alloc_shared(dev_, static_cast<uint64_t>(B) * N * 4, "df_conv_out");
            df_q_        = alloc_shared(dev_, static_cast<uint64_t>(B) * AQ * 4, "df_q");
            df_kb_       = alloc_shared(dev_, static_cast<uint64_t>(max_commit) * KV * 4, "df_kb");
            df_vb_       = alloc_shared(dev_, static_cast<uint64_t>(max_commit) * KV * 4, "df_vb");
            df_attn_out_ = alloc_shared(dev_, static_cast<uint64_t>(B) * AQ * 4, "df_attn_out");
            df_tmp_      = alloc_shared(dev_, static_cast<uint64_t>(B) * N * 4, "df_tmp");
            df_gate_     = alloc_shared(dev_, static_cast<uint64_t>(B) * dc.ff * 4, "df_gate");
            df_up_       = alloc_shared(dev_, static_cast<uint64_t>(B) * dc.ff * 4, "df_up");
            df_selh_     = alloc_shared(dev_, static_cast<uint64_t>(D1) * dc.rank * 4, "df_selh");
            df_vocab_    = alloc_shared(dev_, static_cast<uint64_t>(model_->config().vocab_size) * 4, "df_vocab");
            df_partials_ = alloc_shared(dev_, static_cast<uint64_t>(D1) * 256ull * sizeof(PartialTop16Host), "df_partials");
            df_topk_ids_ = alloc_shared(dev_, static_cast<uint64_t>(D1) * 16ull * 4, "df_topk_ids");
            df_topk_lp_  = alloc_shared(dev_, static_cast<uint64_t>(D1) * 16ull * 4, "df_topk_lp");
            df_out_ids_  = alloc_shared(dev_, static_cast<uint64_t>(D1) * 4, "df_out_ids");
            df_out_conf_ = alloc_shared(dev_, static_cast<uint64_t>(D1) * 4, "df_out_conf");

            if (!df_taps_in_ || !df_ctx_ || !df_ctx_n_ || !df_x_ || !df_xn_ || !df_dyn_ || !df_conv_out_ ||
                !df_q_ || !df_kb_ || !df_vb_ || !df_attn_out_ || !df_tmp_ || !df_gate_ || !df_up_ ||
                !df_selh_ || !df_vocab_ || !df_partials_ || !df_topk_ids_ || !df_topk_lp_ ||
                !df_out_ids_ || !df_out_conf_) {
                err = "dflash2-metal: scratch buffer allocation failed (OOM)";
                df_ = nullptr;
                return false;
            }

            df_has_committed_ = false;
            df_min_pos_ = 0;
            df_vocab_uploaded_ = 0;
            std::printf("[obsidian-metal] GPU DFlash2 initialized (zero-copy %.1f MiB, %d layers, block=%d)\n",
                        static_cast<double>(df.section_bytes()) / double(1ull << 20), dc.layers, dc.block);
            std::fflush(stdout);
            return true;
        }
    }

    void reset_dflash2_gpu() override {
        df_has_committed_ = false;
        df_min_pos_ = 0;
        df_vocab_uploaded_ = 0;
        for (auto b : df_ring_k_) if (b) std::memset(b.contents, 0, b.length);
        for (auto b : df_ring_v_) if (b) std::memset(b.contents, 0, b.length);
    }

    bool dflash2_commit_buffer_gpu(id<MTLBuffer> taps_buf, int n_tokens, int pos0, std::string& err) {
        @autoreleasepool {
            if (!df_ || !taps_buf || n_tokens <= 0) return true;
            const auto& dc = df_->config();
            const uint32_t N = static_cast<uint32_t>(model_->config().n_embd);
            const uint32_t K_fc = static_cast<uint32_t>(df_->tap_dim());
            const int cap = df_->ring_cap();

            if (!df_has_committed_) { df_min_pos_ = pos0; df_has_committed_ = true; }
            else { df_min_pos_ = std::min(df_min_pos_, pos0); }

            for (int off = 0; off < n_tokens; off += 64) {
                const int chunk = std::min(64, n_tokens - off);
                const uint64_t taps_byte_off = static_cast<uint64_t>(off) * K_fc * sizeof(float);

                id<MTLCommandBuffer> cb = [queue_ commandBuffer];
                if (!cb) { err = "dflash2_commit_gpu: commandBuffer creation failed"; return false; }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) { err = "dflash2_commit_gpu: computeCommandEncoder creation failed"; return false; }

                auto enc_df_mat = [&](const Dflash2Mat& m, id<MTLBuffer> X, uint64_t x_off, id<MTLBuffer> Y, int T) {
                    DflashGemmParams gp{m.section_off, uint32_t(T), uint32_t(m.cols), uint32_t(m.rows)};
                    [enc setBuffer:buf_df_weights_ offset:0 atIndex:0];
                    [enc setBuffer:X offset:x_off atIndex:1];
                    [enc setBuffer:Y offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    if (T >= 4 && T <= 8) {
                        [enc setComputePipelineState:(m.type == Dflash2WeightType::Q8_0 ? pso_df_q8_t8_ : pso_df_bf16_t8_)];
                        [enc dispatchThreadgroups:MTLSizeMake((m.rows + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (T > 8) {
                        [enc setComputePipelineState:(m.type == Dflash2WeightType::Q8_0 ? pso_df_q8_mma_ : pso_df_bf16_mma_)];
                        [enc dispatchThreadgroups:MTLSizeMake((m.rows + 31) / 32, (T + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:(m.type == Dflash2WeightType::Q8_0 ? pso_df_q8_ : pso_df_bf16_)];
                        [enc dispatchThreadgroups:MTLSizeMake((m.rows + 3) / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                };

                enc_df_mat(df_->fc_mat(), taps_buf, taps_byte_off, df_ctx_, chunk);

                DflashNormParams np{df_->hidden_norm_off(), uint32_t(chunk), N, dc.eps};
                [enc setBuffer:df_ctx_         offset:0 atIndex:0];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:1];
                [enc setBuffer:df_ctx_n_       offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc setComputePipelineState:pso_df_norm_];
                [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                for (int l = 0; l < dc.layers; ++l) {
                    const auto& L = df_->layers()[l];
                    enc_df_mat(L.k, df_ctx_n_, 0, df_kb_, chunk);
                    enc_df_mat(L.v, df_ctx_n_, 0, df_vb_, chunk);

                    DflashQkRopeParams rp{0, L.k_norm_off, pos0 + off, cap, uint32_t(chunk), 0u, uint32_t(dc.n_kv), dc.rope_theta, dc.eps};
                    [enc setBuffer:df_q_           offset:0 atIndex:0];
                    [enc setBuffer:df_kb_          offset:0 atIndex:1];
                    [enc setBuffer:df_vb_          offset:0 atIndex:2];
                    [enc setBuffer:buf_df_weights_ offset:0 atIndex:3];
                    [enc setBuffer:df_ring_k_[l]   offset:0 atIndex:4];
                    [enc setBuffer:df_ring_v_[l]   offset:0 atIndex:5];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                    [enc setComputePipelineState:pso_df_qk_rope_];
                    [enc dispatchThreadgroups:MTLSizeMake(dc.n_kv, chunk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc endEncoding];
                [cb commit];
                if (n_tokens > 64 || taps_buf == df_taps_in_) {
                    [cb waitUntilCompleted];
                    if (cb.status == MTLCommandBufferStatusError) {
                        err = std::string("dflash2_commit_gpu error: ") + [[cb.error localizedDescription] UTF8String];
                        return false;
                    }
                }
            }
            return true;
        }
    }

    bool dflash2_commit_gpu(const float* taps, int n_tokens, int pos0, std::string& err) override {
        @autoreleasepool {
            if (!df_ || !taps || n_tokens <= 0) return true;
            const uint32_t K_fc = static_cast<uint32_t>(df_->tap_dim());
            for (int off = 0; off < n_tokens; off += 64) {
                const int chunk = std::min(64, n_tokens - off);
                std::memcpy(df_taps_in_.contents,
                            taps + static_cast<size_t>(off) * K_fc,
                            static_cast<size_t>(chunk) * K_fc * sizeof(float));
                if (!dflash2_commit_buffer_gpu(df_taps_in_, chunk, pos0 + off, err)) return false;
            }
            return true;
        }
    }

    // Zero-readback GPU commit: consumes taps directly from MetalSession::taps_buf on GPU!
    bool dflash2_commit_session_taps_gpu(SessionHandle& handle, int n_tokens, int pos0, std::string& err) override {
        auto& s = static_cast<MetalSession&>(handle);
        return dflash2_commit_buffer_gpu(s.taps_buf, n_tokens, pos0, err);
    }

    bool dflash2_draft_gpu(
        int32_t anchor,
        int pos,
        const uint32_t* active_vocab,
        int n_vocab,
        std::vector<int32_t>& out_ids,
        std::vector<float>& out_conf,
        std::string& err) override
    {
        @autoreleasepool {
            if (!df_) return false;
            const auto& dc = df_->config();
            const uint32_t N = static_cast<uint32_t>(model_->config().n_embd);
            const uint32_t B = static_cast<uint32_t>(dc.block);
            const uint32_t D1 = B - 1u;
            const uint32_t groups = N / static_cast<uint32_t>(dc.conv_group);
            const int cap = df_->ring_cap();

            // Incrementally append any new context tokens into Unified Memory shortlist buffer
            const int max_v = model_->config().vocab_size;
            const int clamped_vocab = (active_vocab && n_vocab > 0) ? std::min(n_vocab, max_v) : 0;
            if (clamped_vocab < df_vocab_uploaded_) df_vocab_uploaded_ = 0;
            if (active_vocab && clamped_vocab > df_vocab_uploaded_) {
                uint32_t* dst = static_cast<uint32_t*>(df_vocab_.contents);
                std::memcpy(dst + df_vocab_uploaded_,
                            active_vocab + df_vocab_uploaded_,
                            static_cast<size_t>(clamped_vocab - df_vocab_uploaded_) * sizeof(uint32_t));
                df_vocab_uploaded_ = clamped_vocab;
            }

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            if (!cb) { err = "dflash2_draft_gpu: commandBuffer creation failed"; return false; }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) { err = "dflash2_draft_gpu: computeCommandEncoder creation failed"; return false; }

            auto enc_df_mat = [&](const Dflash2Mat& m, id<MTLBuffer> X, uint64_t x_off, id<MTLBuffer> Y, uint32_t T) {
                DflashGemmParams gp{m.section_off, T, uint32_t(m.cols), uint32_t(m.rows)};
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:0];
                [enc setBuffer:X offset:x_off atIndex:1];
                [enc setBuffer:Y offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                if (T >= 4u && T <= 8u) {
                    [enc setComputePipelineState:(m.type == Dflash2WeightType::Q8_0 ? pso_df_q8_t8_ : pso_df_bf16_t8_)];
                    [enc dispatchThreadgroups:MTLSizeMake((m.rows + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (T > 8u) {
                    [enc setComputePipelineState:(m.type == Dflash2WeightType::Q8_0 ? pso_df_q8_mma_ : pso_df_bf16_mma_)];
                    [enc dispatchThreadgroups:MTLSizeMake((m.rows + 31) / 32, (T + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:(m.type == Dflash2WeightType::Q8_0 ? pso_df_q8_ : pso_df_bf16_)];
                    [enc dispatchThreadgroups:MTLSizeMake((m.rows + 3) / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            };

            // 1. Embed [anchor, mask x (B-1)]
            {
                DflashEmbedParams ep{uint32_t(anchor), uint32_t(dc.mask_id), N, B};
                [enc setBuffer:buf_embd_ offset:0 atIndex:0];
                [enc setBuffer:df_x_     offset:0 atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc setComputePipelineState:pso_df_embed_];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            const int eff_min = df_has_committed_ ? std::min(df_min_pos_, pos) : pos;

            // 2. All 5 DFlash2 layers in ONE Metal command buffer
            for (int l = 0; l < dc.layers; ++l) {
                const auto& L = df_->layers()[l];

                // Attention half
                DflashNormParams np{L.attn_norm_off, B, N, dc.eps};
                [enc setBuffer:df_x_           offset:0 atIndex:0];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:1];
                [enc setBuffer:df_xn_          offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc setComputePipelineState:pso_df_norm_];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_df_mat(L.conv_a, df_xn_, 0, df_dyn_, B);

                DynConv2Params cp1{L.base_a_off, B, N, uint32_t(dc.conv_group), 0u, 0u};
                [enc setBuffer:df_xn_          offset:0 atIndex:0];
                [enc setBuffer:df_dyn_         offset:0 atIndex:1];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:2];
                [enc setBuffer:df_conv_out_    offset:0 atIndex:3];
                [enc setBytes:&cp1 length:sizeof(cp1) atIndex:4];
                [enc setComputePipelineState:pso_df_conv2_];
                [enc dispatchThreadgroups:MTLSizeMake(N / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_df_mat(L.q, df_conv_out_, 0, df_q_,  B);
                enc_df_mat(L.k, df_conv_out_, 0, df_kb_, B);
                enc_df_mat(L.v, df_conv_out_, 0, df_vb_, B);

                DflashQkRopeParams rp{L.q_norm_off, L.k_norm_off, pos, cap, B, uint32_t(dc.n_head), uint32_t(dc.n_kv), dc.rope_theta, dc.eps};
                [enc setBuffer:df_q_           offset:0 atIndex:0];
                [enc setBuffer:df_kb_          offset:0 atIndex:1];
                [enc setBuffer:df_vb_          offset:0 atIndex:2];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:3];
                [enc setBuffer:df_ring_k_[l]   offset:0 atIndex:4];
                [enc setBuffer:df_ring_v_[l]   offset:0 atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                [enc setComputePipelineState:pso_df_qk_rope_];
                [enc dispatchThreadgroups:MTLSizeMake(dc.n_head + dc.n_kv, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                DflashGqaParams gp{pos, eff_min, dc.window, cap, B, uint32_t(dc.n_head), uint32_t(dc.n_kv), dc.causal ? 1u : 0u, 1.0f / std::sqrt(float(dc.head_dim))};
                [enc setBuffer:df_q_         offset:0 atIndex:0];
                [enc setBuffer:df_ring_k_[l] offset:0 atIndex:1];
                [enc setBuffer:df_ring_v_[l] offset:0 atIndex:2];
                [enc setBuffer:df_attn_out_  offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc setComputePipelineState:pso_df_gqa_];
                [enc dispatchThreadgroups:MTLSizeMake(dc.n_head, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                enc_df_mat(L.o, df_attn_out_, 0, df_tmp_, B);

                DynConv2Params cp2{L.base_a_off + 2ull * N * 2ull, B, N, uint32_t(dc.conv_group), 2u * groups, 1u};
                [enc setBuffer:df_tmp_         offset:0 atIndex:0];
                [enc setBuffer:df_dyn_         offset:0 atIndex:1];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:2];
                [enc setBuffer:df_x_           offset:0 atIndex:3];
                [enc setBytes:&cp2 length:sizeof(cp2) atIndex:4];
                [enc setComputePipelineState:pso_df_conv2_];
                [enc dispatchThreadgroups:MTLSizeMake(N / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // MLP half
                DflashNormParams np2{L.post_norm_off, B, N, dc.eps};
                [enc setBuffer:df_x_           offset:0 atIndex:0];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:1];
                [enc setBuffer:df_xn_          offset:0 atIndex:2];
                [enc setBytes:&np2 length:sizeof(np2) atIndex:3];
                [enc setComputePipelineState:pso_df_norm_];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_df_mat(L.conv_f, df_xn_, 0, df_dyn_, B);

                DynConv2Params cp3{L.base_f_off, B, N, uint32_t(dc.conv_group), 0u, 0u};
                [enc setBuffer:df_xn_          offset:0 atIndex:0];
                [enc setBuffer:df_dyn_         offset:0 atIndex:1];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:2];
                [enc setBuffer:df_conv_out_    offset:0 atIndex:3];
                [enc setBytes:&cp3 length:sizeof(cp3) atIndex:4];
                [enc setComputePipelineState:pso_df_conv2_];
                [enc dispatchThreadgroups:MTLSizeMake(N / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_df_mat(L.gate, df_conv_out_, 0, df_gate_, B);
                enc_df_mat(L.up,   df_conv_out_, 0, df_up_,   B);

                [enc setBuffer:df_gate_ offset:0 atIndex:0];
                [enc setBuffer:df_up_   offset:0 atIndex:1];
                [enc setComputePipelineState:pso_swiglu_b_];
                [enc dispatchThreadgroups:MTLSizeMake((B * dc.ff) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_df_mat(L.down, df_gate_, 0, df_tmp_, B);

                DynConv2Params cp4{L.base_f_off + 2ull * N * 2ull, B, N, uint32_t(dc.conv_group), 2u * groups, 1u};
                [enc setBuffer:df_tmp_         offset:0 atIndex:0];
                [enc setBuffer:df_dyn_         offset:0 atIndex:1];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:2];
                [enc setBuffer:df_x_           offset:0 atIndex:3];
                [enc setBytes:&cp4 length:sizeof(cp4) atIndex:4];
                [enc setComputePipelineState:pso_df_conv2_];
                [enc dispatchThreadgroups:MTLSizeMake(N / 256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 3. Final norm on rows 1..B-1
            {
                DflashNormParams np{df_->norm_off(), D1, N, dc.eps};
                [enc setBuffer:df_x_           offset:static_cast<NSUInteger>(N * 4) atIndex:0];
                [enc setBuffer:buf_df_weights_ offset:0 atIndex:1];
                [enc setBuffer:df_xn_          offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc setComputePipelineState:pso_df_norm_];
                [enc dispatchThreadgroups:MTLSizeMake(D1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 4. Selector hidden projection [D1, 256]
            enc_df_mat(df_->sel_h_mat(), df_xn_, 0, df_selh_, D1);

            // 5. GPU Head INT8 Shortlist Top-16 (2 stages)
            const bool use_list = (active_vocab != nullptr && clamped_vocab > 0);
            const uint32_t scored_n = use_list ? uint32_t(clamped_vocab) : uint32_t(model_->config().vocab_size);
            DflashHeadParams hp{model_->lm_head.codes_section_off, model_->lm_head.scales_section_off,
                                D1, N, scored_n, use_list ? 1u : 0u, 256u};
            [enc setBuffer:buf_head_i8_ offset:0 atIndex:0];
            [enc setBuffer:df_xn_       offset:0 atIndex:1];
            [enc setBuffer:df_vocab_    offset:0 atIndex:2];
            [enc setBuffer:df_partials_ offset:0 atIndex:3];
            [enc setBytes:&hp length:sizeof(hp) atIndex:4];
            [enc setComputePipelineState:pso_df_head_p1_];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setBuffer:df_partials_ offset:0 atIndex:0];
            [enc setBuffer:df_topk_ids_ offset:0 atIndex:1];
            [enc setBuffer:df_topk_lp_  offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc setComputePipelineState:pso_df_head_p2_];
            [enc dispatchThreadgroups:MTLSizeMake(D1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 6. GPU Candidate Selector Walk
            DflashWalkParams wp{df_->pred_cb_off(), df_->succ_cb_off(), anchor, D1, uint32_t(dc.top_k),
                                uint32_t(dc.rank), uint32_t(model_->config().vocab_size)};
            [enc setBuffer:df_topk_ids_    offset:0 atIndex:0];
            [enc setBuffer:df_topk_lp_     offset:0 atIndex:1];
            [enc setBuffer:df_selh_        offset:0 atIndex:2];
            [enc setBuffer:buf_df_weights_ offset:0 atIndex:3];
            [enc setBuffer:df_out_ids_     offset:0 atIndex:4];
            [enc setBuffer:df_out_conf_    offset:0 atIndex:5];
            [enc setBytes:&wp length:sizeof(wp) atIndex:6];
            [enc setComputePipelineState:pso_df_walk_];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                err = std::string("dflash2_draft_gpu error: ") + [[cb.error localizedDescription] UTF8String];
                return false;
            }

            out_ids.resize(D1);
            out_conf.resize(D1);
            std::memcpy(out_ids.data(),  df_out_ids_.contents,  D1 * sizeof(int32_t));
            std::memcpy(out_conf.data(), df_out_conf_.contents, D1 * sizeof(float));
            return true;
        }
    }


    // ========================================================================
    // GPU-Accelerated Native Audio Encoder (Whisper-Large-V3-Turbo + Ultravox 0.6!)
    // ========================================================================
    bool init_audio_gpu(const AudioEncoder& ae, std::string& err) override {
        @autoreleasepool {
            if (!ae.loaded() || !ae.data_base() || ae.data_bytes() == 0) {
                err = "audio GPU: encoder not loaded";
                return false;
            }
            buf_audio_mmproj_ = wrap_or_copy(dev_, ae.data_base(), ae.data_bytes(), ae.data_bytes(), "audio_mmproj");
            if (!buf_audio_mmproj_) {
                err = "audio GPU: failed to wrap mmproj weights";
                return false;
            }
            const auto& c = ae.cfg();
            const size_t T_mel = static_cast<size_t>(c.max_source_pos * 2); // 3000
            const size_t T_enc = static_cast<size_t>(c.max_source_pos);     // 1500
            const size_t T_mel_pad = ((T_mel + 63u) / 64u) * 64u;           // 3008
            const size_t T_enc_pad = ((T_enc + 63u) / 64u) * 64u;           // 1536
            const size_t N_max_tok = ((T_enc + static_cast<size_t>(c.stack_factor) - 1u) / static_cast<size_t>(c.stack_factor)); // 188
            const size_t N_tok_pad = ((N_max_tok + 63u) / 64u) * 64u;       // 192
            const size_t D = static_cast<size_t>(c.d_model);                // 1280
            const size_t F = static_cast<size_t>(c.ffn_dim);                // 5120
            const size_t S = D * static_cast<size_t>(c.stack_factor);       // 10240
            const size_t P = static_cast<size_t>(c.proj_dim);               // 2048
            const size_t PM = static_cast<size_t>(c.proj_mid);              // 4096

            auto mk = [&](size_t bytes) -> id<MTLBuffer> {
                return [dev_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            };
            aud_mel_    = mk(static_cast<size_t>(c.n_mel) * T_mel * sizeof(float));
            aud_col_    = mk(std::max(T_mel_pad * static_cast<size_t>(c.n_mel) * 3u, T_enc_pad * D * 3u) * sizeof(uint16_t));
            aud_c1_     = mk(T_mel * D * sizeof(float));
            aud_x_      = mk(T_enc * D * sizeof(float));
            aud_ln_f16_ = mk(T_enc_pad * D * sizeof(uint16_t));
            aud_q_      = mk(T_enc * D * sizeof(float));
            aud_k_      = mk(T_enc * D * sizeof(float));
            aud_v_      = mk(T_enc * D * sizeof(float));
            aud_ao_     = mk(T_enc_pad * D * sizeof(uint16_t));
            aud_ff_     = mk(T_enc * F * sizeof(float));
            aud_ff_f16_ = mk(T_enc_pad * F * sizeof(uint16_t));
            aud_post_   = mk(T_enc * D * sizeof(float));
            aud_stk_f16_= mk(N_tok_pad * S * sizeof(uint16_t));
            aud_m1_     = mk(N_max_tok * PM * sizeof(float));
            aud_m1_f16_ = mk(N_tok_pad * P * sizeof(uint16_t));
            aud_out_    = mk(N_max_tok * P * sizeof(float));

            if (!aud_mel_ || !aud_col_ || !aud_c1_ || !aud_x_ || !aud_ff_ || !aud_out_) {
                err = "audio GPU: failed to allocate scratch buffers";
                return false;
            }
            std::printf("[obsidian-metal] Native Audio GPU active (%.1f MiB zero-copy Ultravox-0.6 + Whisper-v3-turbo, %s FP16)\n",
                        static_cast<double>(ae.data_bytes()) / double(1ull << 20),
                        (has_mpp_ ? "Metal 4 MPP" : "simdgroup_matrix"));
            std::fflush(stdout);
            return true;
        }
    }

    bool encode_audio_gpu(
        const AudioEncoder& ae,
        const float* mel_128x3000,
        int n_real_frames,
        EncodedImage& out,
        std::string& err) override
    {
        @autoreleasepool {
            if (!buf_audio_mmproj_) {
                if (!init_audio_gpu(ae, err)) return false;
            }
            const auto& c = ae.cfg();
            const uint32_t T_mel_full = static_cast<uint32_t>(c.max_source_pos * 2); // 3000
            const uint32_t T_enc_full = static_cast<uint32_t>(c.max_source_pos);     // 1500
            const int n_enc_real_pre = (std::max(1, n_real_frames) + 1) / 2;
            // Dynamic active window: align real frames + 64 tail context to 64 (min 128, max 1500) -> 10-40x faster on 0.5-5s clips!
            const uint32_t T_enc = std::min<uint32_t>(T_enc_full, std::max<uint32_t>(128u, ((static_cast<uint32_t>(n_enc_real_pre) + 64u + 63u) / 64u) * 64u));
            const uint32_t T_mel = std::min<uint32_t>(T_mel_full, T_enc * 2u);
            const uint32_t T_enc_pad = ((T_enc + 63u) / 64u) * 64u;
            const uint32_t D = static_cast<uint32_t>(c.d_model);                // 1280
            const uint32_t F = static_cast<uint32_t>(c.ffn_dim);                // 5120
            const uint32_t H = static_cast<uint32_t>(c.n_heads);                // 20
            const uint32_t HD = D / H;                                          // 64
            const uint32_t P = static_cast<uint32_t>(c.proj_dim);               // 2048
            const uint32_t PM = static_cast<uint32_t>(c.proj_mid);              // 4096
            const uint32_t S = D * static_cast<uint32_t>(c.stack_factor);       // 10240

            const int n_enc_real = (std::max(1, n_real_frames) + 1) / 2;
            const uint32_t n_tok = static_cast<uint32_t>(std::clamp(
                (n_enc_real + c.stack_factor - 1) / c.stack_factor,
                1,
                (c.max_source_pos + c.stack_factor - 1) / c.stack_factor));
            const uint32_t n_tok_pad = ((n_tok + 63u) / 64u) * 64u;

            {
                float* dst_mel = static_cast<float*>(aud_mel_.contents);
                for (int m = 0; m < c.n_mel; ++m) {
                    std::memcpy(dst_mel + static_cast<size_t>(m) * T_mel,
                                mel_128x3000 + static_cast<size_t>(m) * T_mel_full,
                                static_cast<size_t>(T_mel) * sizeof(float));
                }
            }

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            if (!cb) { err = "audio GPU: commandBuffer failed"; return false; }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) { err = "audio GPU: computeCommandEncoder failed"; return false; }

            auto enc_gemm = [&](const AudioTensorView& w, const AudioTensorView* b, id<MTLBuffer> X_f16, id<MTLBuffer> Y,
                                uint32_t T, uint32_t K, uint32_t N, bool gelu, bool resid) {
                AudioGemmParams gp{w.byte_off, b ? b->byte_off : 0ull, T, K, N, b ? 1u : 0u, gelu ? 1u : 0u, resid ? 1u : 0u};
                [enc setBuffer:buf_audio_mmproj_ offset:0 atIndex:0];
                [enc setBuffer:X_f16 offset:0 atIndex:1];
                [enc setBuffer:Y offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                if (has_mpp_ && pso_aud_gemm_mpp_ && (N % 64u == 0u) && (K % 64u == 0u)) {
                    [enc setComputePipelineState:pso_aud_gemm_mpp_];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, (T + 63u) / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_aud_gemm_mma_];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (T + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            };

            // 1. Conv1d.1 (128 -> 1280, k=3, s=1, pad=1) + bias + GELU_ERF
            {
                AudioIm2ColParams ip{static_cast<uint32_t>(c.n_mel), T_mel, T_mel, 1u, 0u};
                const uint32_t K1 = static_cast<uint32_t>(c.n_mel) * 3u;
                const uint32_t T_mel_pad = ((T_mel + 63u) / 64u) * 64u;
                [enc setComputePipelineState:pso_aud_im2col_];
                [enc setBuffer:aud_mel_ offset:0 atIndex:0];
                [enc setBuffer:aud_col_ offset:0 atIndex:1];
                [enc setBytes:&ip length:sizeof(ip) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(K1, T_mel_pad, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                enc_gemm(ae.conv1_w(), &ae.conv1_b(), aud_col_, aud_c1_, T_mel, K1, D, true, false);
            }

            // 2. Conv1d.2 (1280 -> 1280, k=3, s=2, pad=1) + bias + GELU_ERF + pos_embd
            {
                AudioIm2ColParams ip{D, T_mel, T_enc, 2u, 1u};
                const uint32_t K2 = D * 3u;
                [enc setComputePipelineState:pso_aud_im2col_];
                [enc setBuffer:aud_c1_ offset:0 atIndex:0];
                [enc setBuffer:aud_col_ offset:0 atIndex:1];
                [enc setBytes:&ip length:sizeof(ip) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(K2, T_enc_pad, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                enc_gemm(ae.conv2_w(), &ae.conv2_b(), aud_col_, aud_x_, T_enc, K2, D, true, false);

                uint64_t pos_off = ae.pos_embd().byte_off;
                uint32_t pdims[2] = {T_enc, D};
                [enc setComputePipelineState:pso_aud_pos_];
                [enc setBuffer:buf_audio_mmproj_ offset:0 atIndex:0];
                [enc setBuffer:aud_x_ offset:0 atIndex:1];
                [enc setBytes:&pos_off length:sizeof(pos_off) atIndex:2];
                [enc setBytes:pdims length:sizeof(pdims) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, T_enc, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }

            // 3. 32 Whisper-Large-V3-Turbo Encoder Transformer Layers
            for (int l = 0; l < c.n_layers; ++l) {
                const auto& lv = ae.layers()[static_cast<size_t>(l)];

                // LN1 -> half [1536, 1280]
                AudioLnParams lp1{lv.ln1_w.byte_off, lv.ln1_b.byte_off, T_enc, D, c.ln_eps};
                [enc setComputePipelineState:pso_aud_ln_f16_];
                [enc setBuffer:buf_audio_mmproj_ offset:0 atIndex:0];
                [enc setBuffer:aud_x_ offset:0 atIndex:1];
                [enc setBuffer:aud_ln_f16_ offset:0 atIndex:2];
                [enc setBytes:&lp1 length:sizeof(lp1) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T_enc_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Q, K (no bias), V
                enc_gemm(lv.q_w, &lv.q_b, aud_ln_f16_, aud_q_, T_enc, D, D, false, false);
                enc_gemm(lv.k_w, nullptr, aud_ln_f16_, aud_k_, T_enc, D, D, false, false);
                enc_gemm(lv.v_w, &lv.v_b, aud_ln_f16_, aud_v_, T_enc, D, D, false, false);

                // Bidirectional Multi-Head Attention -> half [1536, 1280]
                AudioAttnParams ap{T_enc, D, H, HD, 1.0f / std::sqrt(static_cast<float>(HD))};
                [enc setComputePipelineState:pso_aud_attn_];
                [enc setBuffer:aud_q_ offset:0 atIndex:0];
                [enc setBuffer:aud_k_ offset:0 atIndex:1];
                [enc setBuffer:aud_v_ offset:0 atIndex:2];
                [enc setBuffer:aud_ao_ offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T_enc + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // O-proj + residual into aud_x_
                enc_gemm(lv.o_w, &lv.o_b, aud_ao_, aud_x_, T_enc, D, D, false, true);

                // LN2 -> half [1536, 1280]
                AudioLnParams lp2{lv.ln2_w.byte_off, lv.ln2_b.byte_off, T_enc, D, c.ln_eps};
                [enc setComputePipelineState:pso_aud_ln_f16_];
                [enc setBuffer:buf_audio_mmproj_ offset:0 atIndex:0];
                [enc setBuffer:aud_x_ offset:0 atIndex:1];
                [enc setBuffer:aud_ln_f16_ offset:0 atIndex:2];
                [enc setBytes:&lp2 length:sizeof(lp2) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T_enc_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // FFN up + GELU_ERF -> aud_ff_ [1500, 5120] -> half [1536, 5120]
                enc_gemm(lv.ffn_up_w, &lv.ffn_up_b, aud_ln_f16_, aud_ff_, T_enc, D, F, true, false);
                uint32_t fdims[2] = {T_enc, F};
                [enc setComputePipelineState:pso_aud_to_f16_];
                [enc setBuffer:aud_ff_ offset:0 atIndex:0];
                [enc setBuffer:aud_ff_f16_ offset:0 atIndex:1];
                [enc setBytes:fdims length:sizeof(fdims) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(F, T_enc_pad, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                // FFN down + residual into aud_x_
                enc_gemm(lv.ffn_down_w, &lv.ffn_down_b, aud_ff_f16_, aud_x_, T_enc, F, D, false, true);
            }

            // 4. Post-LayerNorm (only need first n_tok * stack_factor frames, or all T_enc)
            {
                const uint32_t need_enc = std::min<uint32_t>(T_enc, n_tok * static_cast<uint32_t>(c.stack_factor));
                AudioLnParams plp{ae.post_ln_w().byte_off, ae.post_ln_b().byte_off, need_enc, D, c.ln_eps};
                [enc setComputePipelineState:pso_aud_ln_f32_];
                [enc setBuffer:buf_audio_mmproj_ offset:0 atIndex:0];
                [enc setBuffer:aud_x_ offset:0 atIndex:1];
                [enc setBuffer:aud_post_ offset:0 atIndex:2];
                [enc setBytes:&plp length:sizeof(plp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(need_enc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 5. Ultravox v0.6 Projector (trimmed to exact real n_tok!)
            //    Stack 8 -> RMSNorm(10240) -> linear_1(10240->4096) -> SwiGLU_swapped(2048) -> RMSNorm(2048) -> linear_2(2048->2048)
            {
                AudioStackParams sp{ae.mm_norm_pre_w().byte_off, T_enc, n_tok, D, static_cast<uint32_t>(c.stack_factor), c.rms_eps};
                [enc setComputePipelineState:pso_aud_stack_];
                [enc setBuffer:buf_audio_mmproj_ offset:0 atIndex:0];
                [enc setBuffer:aud_post_ offset:0 atIndex:1];
                [enc setBuffer:aud_stk_f16_ offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_tok_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_gemm(ae.mm_mlp1_w(), nullptr, aud_stk_f16_, aud_m1_, n_tok, S, PM, false, false);

                AudioSwigluParams swp{ae.mm_norm_mid_w().byte_off, n_tok, P, c.rms_eps};
                [enc setComputePipelineState:pso_aud_swiglu_];
                [enc setBuffer:buf_audio_mmproj_ offset:0 atIndex:0];
                [enc setBuffer:aud_m1_ offset:0 atIndex:1];
                [enc setBuffer:aud_m1_f16_ offset:0 atIndex:2];
                [enc setBytes:&swp length:sizeof(swp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_tok_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_gemm(ae.mm_mlp2_w(), nullptr, aud_m1_f16_, aud_out_, n_tok, P, P, false, false);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                err = "audio GPU: Metal command buffer error";
                return false;
            }

            out.n_tokens = static_cast<int>(n_tok);
            out.merge_w = 0;
            out.merge_h = 0;
            out.n_temporal = 1;
            out.embeddings.resize(static_cast<size_t>(n_tok) * static_cast<size_t>(P));
            std::memcpy(out.embeddings.data(), aud_out_.contents, out.embeddings.size() * sizeof(float));
            return true;
        }
    }

    // ========================================================================
    // GPU-Accelerated Vision Encoder (27 ViT layers + 2x2 Merger in ONE CB!)
    // ========================================================================
    bool init_vision_gpu(const VisionEncoder& ve, std::string& err) override {
        @autoreleasepool {
            if (!ve.loaded() || !ve.mmproj_base() || ve.mmproj_bytes() == 0) {
                err = "vision GPU: encoder not loaded";
                return false;
            }
            const uint8_t* mbase = model_->file().mmap_base();
            uint64_t avail = ve.mmproj_bytes();
            if (mbase && ve.mmproj_base() >= mbase) {
                const uint64_t off = static_cast<uint64_t>(ve.mmproj_base() - mbase);
                if (off < model_->file().file_size()) avail = model_->file().file_size() - off;
            }
            buf_mmproj_ = wrap_or_copy(dev_, ve.mmproj_base(), ve.mmproj_bytes(), avail, "vision_mmproj");
            if (!buf_mmproj_) {
                err = "vision GPU: failed to wrap mmproj weights";
                return false;
            }
            std::printf("[obsidian-metal] Vision GPU active (%.1f MiB zero-copy mmproj, simdgroup_matrix BF16 ViT)\n",
                        static_cast<double>(ve.mmproj_bytes()) / double(1ull << 20));
            std::fflush(stdout);
            return true;
        }
    }

    bool encode_vision_gpu(
        const VisionEncoder& ve,
        const RgbImage& img,
        EncodedImage& out,
        std::string& err,
        int max_pixels = 589824) override
    {
        std::vector<float> x_host, rope_host;
        int gx = 0, gy = 0;
        if (!ve.prepare_patches(img, max_pixels, x_host, rope_host, gx, gy, err)) return false;
        return run_vit_gpu_from_patches(ve, x_host, rope_host, gx, gy, out, err);
    }

    bool encode_vision_pair_gpu(
        const VisionEncoder& ve,
        const RgbImage& img_a,
        const RgbImage& img_b,
        EncodedImage& out,
        std::string& err,
        int max_pixels = 393216) override
    {
        std::vector<float> x_host, rope_host;
        int gx = 0, gy = 0;
        if (!ve.prepare_patches_pair(img_a, img_b, max_pixels, x_host, rope_host, gx, gy, err)) return false;
        return run_vit_gpu_from_patches(ve, x_host, rope_host, gx, gy, out, err);
    }

    bool run_vit_gpu_from_patches(
        const VisionEncoder& ve,
        const std::vector<float>& x_host,
        const std::vector<float>& rope_host,
        int gx,
        int gy,
        EncodedImage& out,
        std::string& err)
    {
        @autoreleasepool {
            if (!buf_mmproj_) {
                if (!init_vision_gpu(ve, err)) return false;
            }

            const auto& vc = ve.config();
            const int M = vc.merge_size;
            const int Np = gx * gy;
            const int E = vc.embd;
            const int H = vc.heads;
            const int D = E / H;
            const int n_merged = Np / (M * M);
            const int merge_dim = E * M * M;

            // Ensure scratch buffers fit Np patches
            if (Np > vit_cap_patches_) {
                const uint64_t np64 = static_cast<uint64_t>(Np);
                const uint64_t nm64 = static_cast<uint64_t>(std::max(1, n_merged));
                vit_x_       = alloc_shared(dev_, np64 * E * 4, "vit_x");
                vit_ln_      = alloc_shared(dev_, np64 * E * 4, "vit_ln");
                vit_qkv_     = alloc_shared(dev_, np64 * 3 * E * 4, "vit_qkv");
                vit_Q_       = alloc_shared(dev_, np64 * E * 4, "vit_Q");
                vit_K_       = alloc_shared(dev_, np64 * E * 4, "vit_K");
                vit_V_       = alloc_shared(dev_, np64 * E * 4, "vit_V");
                vit_attn_    = alloc_shared(dev_, np64 * E * 4, "vit_attn");
                vit_ffn_     = alloc_shared(dev_, np64 * vc.ffn * 4, "vit_ffn");
                vit_rope_    = alloc_shared(dev_, np64 * 72 * 4, "vit_rope");
                vit_mm_mid_  = alloc_shared(dev_, nm64 * merge_dim * 4, "vit_mm_mid");
                vit_mm_out_  = alloc_shared(dev_, nm64 * vc.proj_dim * 4, "vit_mm_out");
                const uint64_t np_pad64 = ((np64 + 63ull) / 64ull) * 64ull;
                vit_bf16_    = alloc_shared(dev_, np_pad64 * std::max<uint64_t>(uint64_t(vc.ffn), uint64_t(merge_dim)) * 2ull, "vit_bf16");
                if (!vit_x_ || !vit_ln_ || !vit_qkv_ || !vit_Q_ || !vit_K_ || !vit_V_ ||
                    !vit_attn_ || !vit_ffn_ || !vit_rope_ || !vit_mm_mid_ || !vit_mm_out_) {
                    vit_cap_patches_ = 0;
                    err = "vision GPU: failed to allocate ViT scratch buffers";
                    return false;
                }
                vit_cap_patches_ = Np;
            }

            std::memcpy(vit_x_.contents, x_host.data(), x_host.size() * sizeof(float));
            std::memcpy(vit_rope_.contents, rope_host.data(), rope_host.size() * sizeof(float));

            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!cb || !enc) { err = "vision GPU: command buffer failed"; return false; }

            auto disp_ln = [&](const VisionTensorRef* w, const VisionTensorRef* b, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t rows, uint32_t cols) {
                VitLnParams p{w->section_off, b->section_off, rows, cols, vc.eps};
                [enc setComputePipelineState:pso_vit_ln_];
                [enc setBuffer:src         offset:0 atIndex:0];
                [enc setBuffer:buf_mmproj_ offset:0 atIndex:1];
                [enc setBuffer:dst         offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto disp_gemm = [&](const VisionTensorRef* w, const VisionTensorRef* b, id<MTLBuffer> X, id<MTLBuffer> Y, uint32_t T, uint32_t K, uint32_t N, uint32_t gelu, uint32_t res) {
                const uint32_t T_pad = ((T + 63u) / 64u) * 64u;
                if (has_mpp_ && pso_vit_gemm_direct_ && vit_bf16_ && (N % 64u == 0u) && (K % 4u == 0u) &&
                    (uint64_t(T_pad) * uint64_t(K) * 2ull <= vit_bf16_.length)) {
                    struct VitBf16CastParams { uint32_t T, T_pad, K; } cp{T, T_pad, K};
                    [enc setComputePipelineState:pso_vit_f32_to_bf16_];
                    [enc setBuffer:X         offset:0 atIndex:0];
                    [enc setBuffer:vit_bf16_ offset:0 atIndex:1];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                    const uint32_t total4 = T_pad * (K >> 2);
                    [enc dispatchThreadgroups:MTLSizeMake((total4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    VitGemmParams p{w->section_off, b->section_off, T, K, N, gelu, res};
                    [enc setComputePipelineState:pso_vit_gemm_direct_];
                    [enc setBuffer:buf_mmproj_ offset:0 atIndex:0];
                    [enc setBuffer:vit_bf16_   offset:0 atIndex:1];
                    [enc setBuffer:Y           offset:0 atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, T_pad / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                VitGemmParams p{w->section_off, b->section_off, T, K, N, gelu, res};
                [enc setComputePipelineState:pso_vit_gemm_];
                [enc setBuffer:buf_mmproj_ offset:0 atIndex:0];
                [enc setBuffer:X           offset:0 atIndex:1];
                [enc setBuffer:Y           offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:(has_mpp_ ? MTLSizeMake((N + 63u) / 64u, (T + 63u) / 64u, 1) : MTLSizeMake((N + 31u) / 32u, (T + 63u) / 64u, 1)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
            for (int l = 0; l < vc.layers; ++l) {
                const std::string pfx = "v.blk." + std::to_string(l) + ".";
                const auto* ln1w = ve.find_tensor(pfx + "ln1.weight");
                const auto* ln1b = ve.find_tensor(pfx + "ln1.bias");
                const auto* qkvw = ve.find_tensor(pfx + "attn_qkv.weight");
                const auto* qkvb = ve.find_tensor(pfx + "attn_qkv.bias");
                const auto* aow  = ve.find_tensor(pfx + "attn_out.weight");
                const auto* aob  = ve.find_tensor(pfx + "attn_out.bias");
                const auto* ln2w = ve.find_tensor(pfx + "ln2.weight");
                const auto* ln2b = ve.find_tensor(pfx + "ln2.bias");
                const auto* fuw  = ve.find_tensor(pfx + "ffn_up.weight");
                const auto* fub  = ve.find_tensor(pfx + "ffn_up.bias");
                const auto* fdw  = ve.find_tensor(pfx + "ffn_down.weight");
                const auto* fdb  = ve.find_tensor(pfx + "ffn_down.bias");
                if (!ln1w || !ln1b || !qkvw || !qkvb || !aow || !aob || !ln2w || !ln2b || !fuw || !fub || !fdw || !fdb) {
                    [enc endEncoding];
                    err = "vision GPU: missing tensor at layer " + std::to_string(l);
                    return false;
                }

                disp_ln(ln1w, ln1b, vit_x_, vit_ln_, uint32_t(Np), uint32_t(E));
                disp_gemm(qkvw, qkvb, vit_ln_, vit_qkv_, uint32_t(Np), uint32_t(E), uint32_t(3 * E), 0u, 0u);

                {
                    VitRopeParams rp{uint32_t(Np), uint32_t(E), uint32_t(H), uint32_t(D)};
                    [enc setComputePipelineState:pso_vit_rope_];
                    [enc setBuffer:vit_qkv_  offset:0 atIndex:0];
                    [enc setBuffer:vit_rope_ offset:0 atIndex:1];
                    [enc setBuffer:vit_Q_    offset:0 atIndex:2];
                    [enc setBuffer:vit_K_    offset:0 atIndex:3];
                    [enc setBuffer:vit_V_    offset:0 atIndex:4];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H, Np, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                {
                    VitAttnParams ap{uint32_t(Np), uint32_t(E), uint32_t(H), uint32_t(D), attn_scale};
                    [enc setComputePipelineState:pso_vit_attn_];
                    [enc setBuffer:vit_Q_    offset:0 atIndex:0];
                    [enc setBuffer:vit_K_    offset:0 atIndex:1];
                    [enc setBuffer:vit_V_    offset:0 atIndex:2];
                    [enc setBuffer:vit_attn_ offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(H, (Np + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }

                disp_gemm(aow, aob, vit_attn_, vit_x_, uint32_t(Np), uint32_t(E), uint32_t(E), 0u, 1u);
                disp_ln(ln2w, ln2b, vit_x_, vit_ln_, uint32_t(Np), uint32_t(E));
                disp_gemm(fuw, fub, vit_ln_, vit_ffn_, uint32_t(Np), uint32_t(E), uint32_t(vc.ffn), 1u, 0u);
                disp_gemm(fdw, fdb, vit_ffn_, vit_x_, uint32_t(Np), uint32_t(vc.ffn), uint32_t(E), 0u, 1u);
            }

            const auto* plnw = ve.find_tensor("v.post_ln.weight");
            const auto* plnb = ve.find_tensor("v.post_ln.bias");
            const auto* mm0w = ve.find_tensor("mm.0.weight");
            const auto* mm0b = ve.find_tensor("mm.0.bias");
            const auto* mm2w = ve.find_tensor("mm.2.weight");
            const auto* mm2b = ve.find_tensor("mm.2.bias");
            if (!plnw || !plnb || !mm0w || !mm0b || !mm2w || !mm2b) {
                [enc endEncoding];
                err = "vision GPU: missing merger tensors";
                return false;
            }
            disp_ln(plnw, plnb, vit_x_, vit_ln_, uint32_t(Np), uint32_t(E));
            disp_gemm(mm0w, mm0b, vit_ln_, vit_mm_mid_, uint32_t(n_merged), uint32_t(merge_dim), uint32_t(merge_dim), 1u, 0u);
            disp_gemm(mm2w, mm2b, vit_mm_mid_, vit_mm_out_, uint32_t(n_merged), uint32_t(merge_dim), uint32_t(vc.proj_dim), 0u, 0u);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                err = "vision GPU command buffer error: " + std::string(cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                return false;
            }

            out.grid_w = gx;
            out.grid_h = gy;
            out.merge_w = gx / M;
            out.merge_h = gy / M;
            out.n_tokens = n_merged;
            out.embeddings.resize(static_cast<size_t>(n_merged) * static_cast<size_t>(vc.proj_dim));
            std::memcpy(out.embeddings.data(), vit_mm_out_.contents, out.embeddings.size() * sizeof(float));
            return true;
        }
    }

private:
    Qwen4Model* model_ = nullptr;
    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;
    bool has_mpp_ = false;
    std::vector<id<MTLLibrary>> libs_;

    // Weight MTLBuffers (zero-copy over mmap)
    id<MTLBuffer> buf_dense_ = nil;
    id<MTLBuffer> buf_dense_i8_ = nil;
    id<MTLBuffer> buf_hc_fp8_ = nil;
    id<MTLBuffer> buf_head_i8_ = nil;
    id<MTLBuffer> buf_embd_ = nil;
    id<MTLBuffer> buf_experts_ = nil;

    // Single-token decode PSOs
    id<MTLComputePipelineState> pso_embed_ = nil;
    id<MTLComputePipelineState> pso_hc_norm_ = nil;
    id<MTLComputePipelineState> pso_gemv_fp8_ = nil;
    id<MTLComputePipelineState> pso_gemv_fp8_m_ = nil;
    id<MTLComputePipelineState> pso_gemv_fp8_wm_ = nil;
    id<MTLComputePipelineState> pso_hc_mix_ = nil;
    id<MTLComputePipelineState> pso_hc_write_ = nil;
    id<MTLComputePipelineState> pso_hc_down_inj_ = nil;
    id<MTLComputePipelineState> pso_hc_up_mix_ = nil;
    id<MTLComputePipelineState> pso_hc_write_norm_ = nil;
    id<MTLComputePipelineState> pso_gemv_i8_ = nil;
    id<MTLComputePipelineState> pso_gemv_i8_pair_ = nil;
    id<MTLComputePipelineState> pso_gemv_i8_tri_ = nil;
    id<MTLComputePipelineState> pso_gemv_i8_m_ = nil;
    id<MTLComputePipelineState> pso_gemv_i8_wm_ = nil;
    id<MTLComputePipelineState> pso_shexp_fused_ = nil;
    id<MTLComputePipelineState> pso_gemv_bf16_ = nil;
    id<MTLComputePipelineState> pso_gemv_bf16_m_ = nil;
    id<MTLComputePipelineState> pso_gemv_bf16_w_ = nil;
    id<MTLComputePipelineState> pso_ple_norm_ = nil;
    id<MTLComputePipelineState> pso_ple_conv_ = nil;
    id<MTLComputePipelineState> pso_gdn_conv_ = nil;
    id<MTLComputePipelineState> pso_gdn_ab_ = nil;
    id<MTLComputePipelineState> pso_gdn_step_ = nil;
    id<MTLComputePipelineState> pso_gdn_conv_b_ = nil;
    id<MTLComputePipelineState> pso_gdn_hist_upd_ = nil;
    id<MTLComputePipelineState> pso_gdn_ab_b_ = nil;
    id<MTLComputePipelineState> pso_gdn_step_b_ = nil;
    id<MTLComputePipelineState> pso_qsa_norm_rope_ = nil;
    id<MTLComputePipelineState> pso_kv_app_fp16_ = nil;
    id<MTLComputePipelineState> pso_kv_app_nvfp4_ = nil;
    id<MTLComputePipelineState> pso_idx_append_ = nil;
    id<MTLComputePipelineState> pso_qsa_norm_rope_b_ = nil;
    id<MTLComputePipelineState> pso_kv_app_fp16_b_ = nil;
    id<MTLComputePipelineState> pso_kv_app_nvfp4_b_ = nil;
    id<MTLComputePipelineState> pso_idx_append_b_ = nil;
    id<MTLComputePipelineState> pso_idx_score_ = nil;
    id<MTLComputePipelineState> pso_idx_select_ = nil;
    id<MTLComputePipelineState> pso_qsa_attn_ = nil;
    id<MTLComputePipelineState> pso_qsa_attn_splitk_ = nil;
    id<MTLComputePipelineState> pso_qsa_attn_merge_ = nil;
    id<MTLComputePipelineState> pso_idx_score_b_ = nil;
    id<MTLComputePipelineState> pso_idx_select_b_ = nil;
    id<MTLComputePipelineState> pso_qsa_attn_b_ = nil;
    id<MTLComputePipelineState> pso_router_ = nil;
    id<MTLComputePipelineState> pso_swiglu_ = nil;
    id<MTLComputePipelineState> pso_shexp_gate_ = nil;
    id<MTLComputePipelineState> pso_moe_gu_ = nil;
    id<MTLComputePipelineState> pso_moe_down_ = nil;

    // Batched simdgroup_matrix prefill & speculative verify PSOs
    id<MTLComputePipelineState> pso_gemm_i8_b_ = nil;
    id<MTLComputePipelineState> pso_f32_to_f16_ = nil;
    id<MTLComputePipelineState> pso_gemm_i8_direct_mpp_ = nil;
    id<MTLBuffer> buf_x_f16_ = nil;
    id<MTLComputePipelineState> pso_gemm_fp8_b_ = nil;
    id<MTLComputePipelineState> pso_gemm_bf16_b_ = nil;
    id<MTLComputePipelineState> pso_gemm_i8_t8_ = nil;
    id<MTLComputePipelineState> pso_gemm_fp8_t8_ = nil;
    id<MTLComputePipelineState> pso_gemm_bf16_t8_ = nil;
    id<MTLComputePipelineState> pso_embed_b_ = nil;
    id<MTLComputePipelineState> pso_embed_vis_ = nil;
    id<MTLComputePipelineState> pso_vit_ln_ = nil;
    id<MTLComputePipelineState> pso_vit_gemm_ = nil;
    id<MTLComputePipelineState> pso_vit_f32_to_bf16_ = nil;
    id<MTLComputePipelineState> pso_vit_gemm_direct_ = nil;
    id<MTLBuffer> vit_bf16_ = nil;
    id<MTLComputePipelineState> pso_vit_attn_ = nil;
    id<MTLComputePipelineState> pso_aud_im2col_ = nil;
    id<MTLComputePipelineState> pso_aud_pos_ = nil;
    id<MTLComputePipelineState> pso_aud_ln_f16_ = nil;
    id<MTLComputePipelineState> pso_aud_ln_f32_ = nil;
    id<MTLComputePipelineState> pso_aud_to_f16_ = nil;
    id<MTLComputePipelineState> pso_aud_gemm_mma_ = nil;
    id<MTLComputePipelineState> pso_aud_gemm_mpp_ = nil;
    id<MTLComputePipelineState> pso_aud_attn_ = nil;
    id<MTLComputePipelineState> pso_aud_stack_ = nil;
    id<MTLComputePipelineState> pso_aud_swiglu_ = nil;
    id<MTLBuffer> buf_audio_mmproj_ = nil;
    id<MTLBuffer> aud_mel_ = nil, aud_col_ = nil, aud_c1_ = nil;
    id<MTLBuffer> aud_x_ = nil, aud_ln_f16_ = nil, aud_q_ = nil, aud_k_ = nil, aud_v_ = nil, aud_ao_ = nil;
    id<MTLBuffer> aud_ff_ = nil, aud_ff_f16_ = nil, aud_post_ = nil;
    id<MTLBuffer> aud_stk_f16_ = nil, aud_m1_ = nil, aud_m1_f16_ = nil, aud_out_ = nil;
    id<MTLComputePipelineState> pso_vit_rope_ = nil;

    // GPU Vision Encoder buffers (zero-copy mmproj + reusable scratch)
    id<MTLBuffer> buf_mmproj_ = nil;
    int vit_cap_patches_ = 0;
    id<MTLBuffer> vit_x_ = nil, vit_ln_ = nil, vit_qkv_ = nil;
    id<MTLBuffer> vit_Q_ = nil, vit_K_ = nil, vit_V_ = nil;
    id<MTLBuffer> vit_attn_ = nil, vit_ffn_ = nil, vit_rope_ = nil;
    id<MTLBuffer> vit_mm_mid_ = nil, vit_mm_out_ = nil;
    id<MTLComputePipelineState> pso_hc_norm_b_ = nil;
    id<MTLComputePipelineState> pso_hc_mix_b_ = nil;
    id<MTLComputePipelineState> pso_hc_write_b_ = nil;
    id<MTLComputePipelineState> pso_hc_write_norm_b_ = nil;
    id<MTLComputePipelineState> pso_gemm_bf16_narrow_ = nil;
    id<MTLComputePipelineState> pso_qsa_attn_b_mma_ = nil;
    id<MTLComputePipelineState> pso_router_b_ = nil;
    id<MTLComputePipelineState> pso_swiglu_b_ = nil;
    id<MTLComputePipelineState> pso_shexp_gate_b_ = nil;
    id<MTLComputePipelineState> pso_moe_gu_b_ = nil;
    id<MTLComputePipelineState> pso_moe_down_b_ = nil;
    id<MTLComputePipelineState> pso_moe_buckets_ = nil;
    id<MTLComputePipelineState> pso_moe_grp_gu_ = nil;
    id<MTLComputePipelineState> pso_moe_grp_down_ = nil;
    id<MTLComputePipelineState> pso_moe_grp_gu_hw_ = nil;
    id<MTLComputePipelineState> pso_moe_grp_down_hw_ = nil;
    id<MTLComputePipelineState> pso_moe_combine_ = nil;
    id<MTLComputePipelineState> pso_tap_copy_b_ = nil;

    // GPU DFlash2 PSOs & buffers
    const Dflash2Drafter* df_ = nullptr;
    bool df_has_committed_ = false;
    int df_min_pos_ = 0;
    int df_vocab_uploaded_ = 0;
    id<MTLBuffer> buf_df_weights_ = nil;
    std::vector<id<MTLBuffer>> df_ring_k_, df_ring_v_;
    id<MTLBuffer> df_taps_in_ = nil, df_ctx_ = nil, df_ctx_n_ = nil;
    id<MTLBuffer> df_x_ = nil, df_xn_ = nil, df_dyn_ = nil, df_conv_out_ = nil;
    id<MTLBuffer> df_q_ = nil, df_kb_ = nil, df_vb_ = nil, df_attn_out_ = nil;
    id<MTLBuffer> df_tmp_ = nil, df_gate_ = nil, df_up_ = nil, df_selh_ = nil;
    id<MTLBuffer> df_vocab_ = nil, df_partials_ = nil, df_topk_ids_ = nil, df_topk_lp_ = nil;
    id<MTLBuffer> df_out_ids_ = nil, df_out_conf_ = nil;
    id<MTLComputePipelineState> pso_df_q8_ = nil;
    id<MTLComputePipelineState> pso_df_bf16_ = nil;
    id<MTLComputePipelineState> pso_df_q8_mma_ = nil;
    id<MTLComputePipelineState> pso_df_bf16_mma_ = nil;
    id<MTLComputePipelineState> pso_df_q8_t8_ = nil;
    id<MTLComputePipelineState> pso_df_bf16_t8_ = nil;
    id<MTLComputePipelineState> pso_df_embed_ = nil;
    id<MTLComputePipelineState> pso_df_norm_ = nil;
    id<MTLComputePipelineState> pso_df_conv2_ = nil;
    id<MTLComputePipelineState> pso_df_qk_rope_ = nil;
    id<MTLComputePipelineState> pso_df_gqa_ = nil;
    id<MTLComputePipelineState> pso_df_head_p1_ = nil;
    id<MTLComputePipelineState> pso_df_head_p2_ = nil;
    id<MTLComputePipelineState> pso_df_walk_ = nil;
};

} // namespace

std::unique_ptr<ComputeBackend> create_metal_backend() {
    return std::make_unique<MetalBackend>();
}

bool obsidian_decode_image_apple(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    @autoreleasepool {
        if (!data || size == 0) { err = "vision: empty image data"; return false; }
        CFDataRef cfdata = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, static_cast<CFIndex>(size), kCFAllocatorNull);
        if (!cfdata) { err = "vision: CFDataCreate failed"; return false; }
        CGImageSourceRef src = CGImageSourceCreateWithData(cfdata, nullptr);
        CFRelease(cfdata);
        if (!src) { err = "vision: ImageIO could not recognize image format"; return false; }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) { err = "vision: ImageIO failed to decode image frame"; return false; }

        const size_t w = CGImageGetWidth(img);
        const size_t h = CGImageGetHeight(img);
        if (w == 0 || h == 0 || w > 16384 || h > 16384) {
            CGImageRelease(img);
            err = "vision: invalid image dimensions";
            return false;
        }
        std::vector<uint8_t> rgba(w * h * 4u, 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            rgba.data(), w, h, 8, w * 4u, cs,
            static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(cs);
        if (!ctx) {
            CGImageRelease(img);
            err = "vision: CGBitmapContextCreate failed";
            return false;
        }
        // Fill white background before drawing so transparent PNGs render cleanly
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)));
        CGContextDrawImage(ctx, CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), img);
        CGContextRelease(ctx);
        CGImageRelease(img);

        out.width = static_cast<int>(w);
        out.height = static_cast<int>(h);
        out.rgb.resize(w * h * 3u);
        for (size_t i = 0, n = w * h; i < n; ++i) {
            out.rgb[i * 3 + 0] = rgba[i * 4 + 0];
            out.rgb[i * 3 + 1] = rgba[i * 4 + 1];
            out.rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }
        return true;
    }
}

void print_metal_doctor_report() {
    @autoreleasepool {
        uint64_t mem_bytes = 0;
        size_t mlen = sizeof(mem_bytes);
        sysctlbyname("hw.memsize", &mem_bytes, &mlen, nullptr, 0);
        uint32_t wired_mb = 0;
        size_t wlen = sizeof(wired_mb);
        const bool has_wired = (sysctlbyname("iogpu.wired_limit_mb", &wired_mb, &wlen, nullptr, 0) == 0);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        std::printf("Obsidian Hardware Doctor (Apple Silicon / Metal)\n");
        std::printf("  Host Unified RAM       : %.1f GiB\n", static_cast<double>(mem_bytes) / double(1ull << 30));
        if (has_wired) {
            std::printf("  iogpu.wired_limit_mb   : %u MiB%s\n", wired_mb, wired_mb == 0 ? " (macOS default)" : "");
        }
        if (!dev) {
            std::printf("  Metal GPU              : NONE DETECTED (CPU reference fallback only)\n");
            return;
        }
        const double rec_gib = static_cast<double>(dev.recommendedMaxWorkingSetSize) / double(1ull << 30);
        const double max_buf = static_cast<double>(dev.maxBufferLength) / double(1ull << 30);
        const char* family = "Apple7 or older";
        if ([dev supportsFamily:MTLGPUFamilyApple9]) family = "Apple9+ (M3/M4/M5 Dynamic Caching + Fast MMA)";
        else if ([dev supportsFamily:MTLGPUFamilyApple8]) family = "Apple8 (M2)";
        else if ([dev supportsFamily:MTLGPUFamilyApple7]) family = "Apple7 (M1)";

        std::printf("  Metal GPU              : %s\n", [dev.name UTF8String]);
        std::printf("  GPU Family             : %s\n", family);
        std::printf("  Unified Memory         : %s\n", dev.hasUnifiedMemory ? "YES (zero-copy mmap enabled)" : "NO");
        std::printf("  Recommended WorkingSet : %.2f GiB\n", rec_gib);
        std::printf("  Max Single MTLBuffer   : %.2f GiB\n", max_buf);
        if (rec_gib < 23.0) {
            std::printf("  [ACTION RECOMMENDED]   : Raise wired GPU cap before serving 35B MoE:\n");
            if (mem_bytes >= (44ull << 30)) {
                std::printf("                           sudo sysctl iogpu.wired_limit_mb=40960\n");
            } else {
                std::printf("                           sudo sysctl iogpu.wired_limit_mb=30720\n");
            }
        } else {
            std::printf("  [STATUS]               : READY for 100%% GPU-resident Qwen4-35B-A3B NVFP4!\n");
        }
    }
}

} // namespace obsidian
