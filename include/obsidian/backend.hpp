#pragma once

#include "obsidian/model.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace obsidian {

class Dflash2Drafter;
class VisionEncoder;
class AudioEncoder;
struct RgbImage;
struct EncodedImage;

// Projected visual embeddings injected into the language model input stream at `token_pos`
struct VisualEmbedSpan {
    int token_pos = 0;           // Absolute prompt token index where visual tokens begin
    int n_tokens = 0;            // Number of consecutive <|image_pad|> tokens replaced
    int merge_w = 0;             // Merged spatial grid width (nx) for 3D M-RoPE
    int merge_h = 0;             // Merged spatial grid height (ny) for 3D M-RoPE
    int n_temporal = 1;          // Temporal pairs (1=image, N_pairs=native video)
    const float* embeddings = nullptr; // [n_tokens * n_embd] contiguous float32
    uint64_t media_hash = 0;     // Content hash for exact KV prefix-cache validation
};

// Optional capture sink for DFlash2 hidden-state taps (e.g. target_layers = [19,23,27,31,35]).
// For token index `row`, writes `n_targets` vectors of length `n_embd` at:
//   out_taps + (row * n_targets + k) * n_embd
struct TapCapture {
    const int* target_layers = nullptr;
    int n_targets = 0;
    float* out_taps = nullptr;
    int max_rows = 0;
    bool gpu_only = false; // If true, keep captured taps in Metal session GPU buffer with zero CPU readback
};

// Per-session mutable KV & recurrence state owned by a ComputeBackend
struct SessionHandle {
    virtual ~SessionHandle() = default;
    virtual void reset() = 0;
    virtual int  current_pos() const = 0;
    virtual int  kv_capacity() const = 0;
    virtual uint64_t kv_bytes_used() const = 0;
    // Fast GPU-to-GPU checkpoint save/restore & cross-slot system-prompt clone (ckpt_id: 0=system, 1=turn)
    virtual bool save_checkpoint(int /*ckpt_id*/) { return false; }
    virtual bool restore_checkpoint(int /*ckpt_id*/, int /*target_pos*/) { return false; }
    virtual bool clone_checkpoint_from(const SessionHandle& /*src*/, int /*ckpt_id*/, int /*target_pos*/) { return false; }
    // Interleaved 3D M-RoPE table [n_cells * 3] (t, h, w) for multimodal prompts; cells >= n_cells shift by tail_delta
    virtual void set_mrope(const int32_t* /*pos_thw*/, int /*n_cells*/, int /*tail_delta*/) {}
};

struct StepStats {
    double total_ms   = 0.0;
    double embed_ms   = 0.0;
    double ple_ms     = 0.0;
    double hc_ms      = 0.0;
    double gdn_ms     = 0.0;
    double qsa_ms     = 0.0;
    double moe_ms     = 0.0;
    double head_ms    = 0.0;
};

// Unified interface implemented by BOTH CpuBackend (verified reference)
// and MetalBackend (Apple Silicon M5 Max Metal 3.2/4.0).
class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    virtual std::string name() const = 0;
    virtual bool init(Qwen4Model& model, std::string& err) = 0;

    virtual std::unique_ptr<SessionHandle> create_session(int max_ctx, KvFormat kv_fmt, std::string& err) = 0;

    // Single-token decode step: advances session at pos, writes vocab_size logits to out_logits (if non-null).
    // If `taps` is non-null, writes 1 row of target-layer hidden taps to `taps->out_taps`.
    virtual bool forward_token(
        SessionHandle& session,
        int32_t token_id,
        int pos,
        float* out_logits,
        StepStats* stats,
        std::string& err,
        const TapCapture* taps = nullptr) = 0;

    // Optional zero-copy Unified Memory single-token decode: avoids copying 1 MiB of logits per token.
    // Returns false with empty `err` if unsupported (caller falls back to `forward_token`).
    virtual bool forward_token_zerocopy(
        SessionHandle& session,
        int32_t token_id,
        int pos,
        const float*& out_logits_ptr,
        StepStats* stats,
        std::string& err,
        const TapCapture* taps = nullptr) {
        (void)session; (void)token_id; (void)pos; (void)out_logits_ptr; (void)stats; (void)err; (void)taps;
        return false;
    }

    // Batched prompt prefill: processes tokens[0..n-1] starting at pos0; writes final token's logits if non-null.
    // If `taps` is non-null, writes the LAST `min(n_tokens, taps->max_rows)` tokens' taps to `taps->out_taps`.
    // If `visual_spans` is non-null, overrides token embeddings for positions covered by spans (absolute pos).
    virtual bool forward_prompt(
        SessionHandle& session,
        const int32_t* tokens,
        int n_tokens,
        int pos0,
        float* out_last_logits,
        StepStats* stats,
        std::string& err,
        const TapCapture* taps = nullptr,
        const VisualEmbedSpan* visual_spans = nullptr,
        int n_visual_spans = 0,
        const std::atomic<bool>* cancel_flag = nullptr) = 0;

    // Speculative verification pass for `n_tokens` candidate tokens `[anchor, draft_0, ..., draft_{W-2}]`
    // starting at `pos0`.
    // For each position `t = 0..n_tokens-1`, invokes `accept_cb(t, logits_t)`:
    //   - `accept_cb` inspects `logits_t`, records the verified emitted token, and returns `true` if
    //     `t + 1 < n_tokens` AND the verified token matches `tokens[t + 1]` (continue verifying), or `false` to stop.
    // On exit, `out_accepted` is the number of tokens committed to the session (1 <= out_accepted <= n_tokens),
    // session state is exact for `pos0 + out_accepted`, and `taps` (if non-null) contains the `out_accepted` rows.
    virtual bool forward_verify(
        SessionHandle& session,
        const int32_t* tokens,
        int n_tokens,
        int pos0,
        const std::function<bool(int, const float*)>& accept_cb,
        int& out_accepted,
        std::string& err,
        const TapCapture* taps = nullptr) = 0;

    // Optional GPU-accelerated DFlash2 hooks (implemented by MetalBackend for ~1.8 ms GPU drafting!)
    virtual bool init_dflash2_gpu(const Dflash2Drafter& /*df*/, std::string& /*err*/) { return false; }
    virtual void reset_dflash2_gpu() {}
    virtual bool dflash2_commit_gpu(const float* /*taps*/, int /*n_tokens*/, int /*pos0*/, std::string& /*err*/) { return false; }
    virtual bool dflash2_commit_session_taps_gpu(SessionHandle& /*session*/, int /*n_tokens*/, int /*pos0*/, std::string& /*err*/) { return false; }
    virtual bool dflash2_draft_gpu(
        int32_t /*anchor*/,
        int /*pos*/,
        const uint32_t* /*active_vocab*/,
        int /*n_vocab*/,
        std::vector<int32_t>& /*out_ids*/,
        std::vector<float>& /*out_conf*/,
        std::string& /*err*/) { return false; }

    // Optional GPU-accelerated Vision Encoder hooks (MetalBackend: all 27 ViT layers + merger on GPU!)
    virtual bool init_vision_gpu(const VisionEncoder& /*ve*/, std::string& /*err*/) { return false; }
    virtual bool encode_vision_gpu(
        const VisionEncoder& /*ve*/,
        const RgbImage& /*img*/,
        EncodedImage& /*out*/,
        std::string& /*err*/,
        int /*max_pixels*/ = 589824) { return false; }

    virtual bool encode_vision_pair_gpu(
        const VisionEncoder& /*ve*/,
        const RgbImage& /*img_a*/,
        const RgbImage& /*img_b*/,
        EncodedImage& /*out*/,
        std::string& /*err*/,
        int /*max_pixels*/ = 393216) {
        return false;
    }

    // Optional GPU-accelerated Native Audio Encoder hooks (MetalBackend: Whisper-large-v3-turbo + Ultravox 0.6!)
    virtual bool init_audio_gpu(const AudioEncoder& /*ae*/, std::string& /*err*/) { return false; }
    virtual bool encode_audio_gpu(
        const AudioEncoder& /*ae*/,
        const float* /*mel_128x3000*/,
        int /*n_real_frames*/,
        EncodedImage& /*out*/,
        std::string& /*err*/) { return false; }
};

std::unique_ptr<ComputeBackend> create_cpu_backend(int n_threads = 0);
#ifdef OBSIDIAN_HAS_METAL
std::unique_ptr<ComputeBackend> create_metal_backend();
void print_metal_doctor_report();
#endif

} // namespace obsidian
