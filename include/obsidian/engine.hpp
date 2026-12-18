#pragma once

#include "obsidian/backend.hpp"
#include "obsidian/dflash2.hpp"
#include "obsidian/model.hpp"
#include "obsidian/session_pool.hpp"
#include "obsidian/tokenizer.hpp"
#include "obsidian/vision.hpp"
#include "obsidian/audio.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace obsidian {

struct SamplingParams {
    float temperature = 0.7f;
    int   top_k       = 20;
    float top_p       = 0.95f;
    float min_p       = 0.05f;
    int   max_tokens  = 2048;
    int   thinking_budget = 0; // 0 = unlimited, >0 = max tokens inside <think> before auto-closing
    uint64_t seed     = 42;
    bool  greedy      = false;
    std::vector<std::string> stop;
};

struct GenerateResult {
    std::string text;
    std::string thinking;
    std::vector<int32_t> tokens;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms  = 0.0;
    double draft_ms   = 0.0;
    int spec_rounds   = 0;
    int spec_accepted = 0;
    double spec_avg_accepted = 0.0;
    std::string stop_reason = "end_turn";
};

struct EngineMetrics {
    uint64_t total_requests = 0;
    uint64_t failed_requests = 0;
    int      active_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_cached_tokens = 0;
    uint64_t total_generated_tokens = 0;
    double   total_prefill_ms = 0.0;
    double   total_decode_ms = 0.0;
    uint64_t total_spec_rounds = 0;
    uint64_t total_spec_accepted = 0;
    int      num_slots = 1;
    uint64_t kv_bytes_used = 0;
    std::vector<int> slot_cached_tokens;
};

class ObsidianEngine {
public:
    bool init(
        const std::string& basalt_path,
        MemProfile profile,
        int max_ctx,
        KvFormat kv_fmt,
        bool force_cpu,
        int cpu_threads,
        std::string& err,
        bool enable_dflash2 = true,
        int n_slots = 1,
        const std::string& audio_mmproj_path = {});

    const Qwen4Model&   model()     const { return model_; }
    const BpeTokenizer& tokenizer() const { return tokenizer_; }
    const ComputeBackend& backend() const { return *backend_; }
    const MemoryPlan&   plan()      const { return plan_; }
    bool dflash2_active() const { return use_dflash2_ && dflash2_.loaded(); }
    bool dflash2_on_gpu() const { return dflash2_gpu_; }
    bool vision_active()  const { return vision_.loaded(); }
    bool vision_on_gpu()  const { return vision_gpu_; }
    bool audio_active()   const { return audio_.loaded() && audio_gpu_; }
    bool audio_on_gpu()   const { return audio_gpu_; }
    int  audio_ple_id()   const { return audio_.cfg().ple_media_id; }
    EngineMetrics metrics() const;

    // Fast lock-guarded media cache lookup/store (checked before base64/JPEG decode!)
    bool lookup_media_cache(uint64_t media_hash, EncodedImage& out) const;
    void store_media_cache(uint64_t media_hash, const EncodedImage& enc);

    // Pre-prefill a system prompt into Slot 0 ckpt[0] at startup so the first request is warm
    bool warmup_system_prompt(const std::string& sys_text, int& out_tokens, double& out_ms, std::string& err);

    // Encode a video clip as native Qwen4 temporal frame pairs (Conv3d + 3D M-RoPE) with LRU cache
    bool encode_audio(
        const std::vector<float>& pcm16k,
        uint64_t media_hash,
        EncodedImage& out,
        double& out_media_ms,
        std::string& err,
        const std::atomic<bool>* cancel_flag = nullptr);

    bool encode_video_frames(
        const std::vector<RgbImage>& frames,
        uint64_t media_hash,
        EncodedImage& out,
        double& out_media_ms,
        std::string& err,
        int max_pixels_per_pair = 393216,
        const std::atomic<bool>* cancel_flag = nullptr);

    // Encode an RGB image (with LRU media cache + Metal GPU ViT acceleration)
    bool encode_image_rgb(
        const RgbImage& img,
        uint64_t media_hash,
        EncodedImage& out,
        double& out_media_ms,
        std::string& err,
        int max_pixels = 589824,
        const std::atomic<bool>* cancel_flag = nullptr);

    // Token callback receives (token_id, piece_text); return false to cancel generation early
    bool generate(
        const std::vector<int32_t>& prompt_tokens,
        const SamplingParams& sp,
        const std::function<bool(int32_t, const std::string&)>& on_token,
        GenerateResult& out,
        std::string& err);

    // Multimodal generation with visual embedding spans, x-session-id prefix pinning, and side-lane preemption
    bool generate_multimodal(
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<VisualEmbedSpan>& visual_spans,
        const SamplingParams& sp,
        const std::function<bool(int32_t, const std::string&)>& on_token,
        GenerateResult& out,
        std::string& err,
        const std::atomic<bool>* cancel_flag = nullptr,
        const std::string& session_id = {},
        bool is_aside = false);

    // Raw logits evaluation of a prompt (used for parity testing)
    bool eval_prompt_logits(
        const std::vector<int32_t>& prompt_tokens,
        std::vector<float>& out_logits,
        StepStats* stats,
        std::string& err);

    void clear_session();

private:
    int32_t sample_token(const float* logits, int vocab_size, const SamplingParams& sp, std::mt19937_64& rng) const;

    Qwen4Model model_;
    MemoryPlan plan_;
    BpeTokenizer tokenizer_;
    Dflash2Drafter dflash2_;
    bool use_dflash2_ = false;
    bool dflash2_gpu_ = false;
    VisionEncoder vision_;
    bool vision_gpu_ = false;
    AudioEncoder audio_;
    bool audio_gpu_ = false;
    struct MediaCacheEntry { uint64_t hash = 0; EncodedImage enc; };
    std::deque<MediaCacheEntry> media_cache_;
    std::unique_ptr<ComputeBackend> backend_;
    SessionPool pool_;
    int dflash2_slot_id_ = -1;
    std::vector<float> logits_;
    EngineMetrics metrics_;
    mutable std::mutex mu_;
    mutable std::condition_variable gpu_cv_;
    bool gpu_busy_ = false;
    bool main_active_ = false;
    std::atomic<int> aside_waiting_{0};
    mutable std::mutex metrics_mu_;
    std::atomic<int> active_requests_{0};
};

} // namespace obsidian
