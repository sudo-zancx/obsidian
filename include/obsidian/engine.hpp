#pragma once

#include "obsidian/backend.hpp"
#include "obsidian/dflash2.hpp"
#include "obsidian/model.hpp"
#include "obsidian/tokenizer.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace obsidian {

struct SamplingParams {
    float temperature = 0.7f;
    int   top_k       = 20;
    float top_p       = 0.95f;
    float min_p       = 0.05f;
    int   max_tokens  = 2048;
    uint64_t seed     = 42;
    bool  greedy      = false;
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
        bool enable_dflash2 = true);

    const Qwen4Model&   model()     const { return model_; }
    const BpeTokenizer& tokenizer() const { return tokenizer_; }
    const ComputeBackend& backend() const { return *backend_; }
    const MemoryPlan&   plan()      const { return plan_; }
    bool dflash2_active() const { return use_dflash2_ && dflash2_.loaded(); }

    // Token callback receives (token_id, piece_text); return false to cancel generation early
    bool generate(
        const std::vector<int32_t>& prompt_tokens,
        const SamplingParams& sp,
        const std::function<bool(int32_t, const std::string&)>& on_token,
        GenerateResult& out,
        std::string& err);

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
    std::unique_ptr<ComputeBackend> backend_;
    std::unique_ptr<SessionHandle> session_;
    std::vector<int32_t> cached_tokens_;
    std::vector<float> logits_;
    std::mutex mu_;
};

} // namespace obsidian
