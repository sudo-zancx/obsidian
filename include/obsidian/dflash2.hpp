#pragma once

#include "obsidian/model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace obsidian {

struct Dflash2Config {
    int layers       = 5;
    int block        = 8;
    int mask_id      = 248077;
    int window       = 2048;
    int n_head       = 16;
    int n_kv         = 2;
    int head_dim     = 128;
    int ff           = 6144;
    int conv_group   = 16;
    int rank         = 256;
    int top_k        = 16;
    float rope_theta = 1e7f;
    float eps        = 1e-6f;
    bool causal      = true;
    std::vector<int> target_layers; // e.g. [19, 23, 27, 31, 35]
};

enum class Dflash2WeightType : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
};

struct Dflash2Mat {
    const uint8_t* data = nullptr;
    uint64_t section_off = 0;
    int rows = 0;
    int cols = 0;
    Dflash2WeightType type = Dflash2WeightType::BF16;
};

struct Dflash2Layer {
    Dflash2Mat q, k, v, o;
    Dflash2Mat gate, up, down;
    Dflash2Mat conv_a, conv_f;
    uint64_t attn_norm_off = 0, post_norm_off = 0, q_norm_off = 0, k_norm_off = 0;
    uint64_t base_a_off = 0, base_f_off = 0;
    std::vector<float> attn_norm, post_norm, q_norm, k_norm;
    std::vector<float> base_a, base_f;
};

// Zero-copy DFlash2 parallel block-8 speculative drafter.
// Reads weights directly from the `.basalt` v2 `dflash2` section (524 MiB)
// and shares the target model's `token_embd` (Q8_0) and `head_i8` (INT8).
class Dflash2Drafter {
public:
    bool load(const Qwen4Model& model, int n_threads, std::string& err);
    void reset();

    bool loaded() const { return loaded_; }
    const Dflash2Config& config() const { return cfg_; }
    int tap_count() const { return static_cast<int>(cfg_.target_layers.size()); }
    int tap_dim() const { return tap_count() * n_embd_; }

    // Commit accepted target hidden-state taps for `n_tokens` at [pos0 .. pos0 + n_tokens - 1].
    // `taps` has shape [n_tokens, tap_count * n_embd].
    void commit(const float* taps, int n_tokens, int pos0);

    // Note tokens seen in prompt/context so they are always included in the draft shortlist.
    void note_context_tokens(const int32_t* ids, int count);

    // Draft `block - 1` speculative tokens following `anchor` at position `pos`.
    // Returns drafted token IDs (`out_ids`, length `block - 1`) and confidences (`out_conf`).
    void draft(
        int32_t anchor,
        int pos,
        std::vector<int32_t>& out_ids,
        std::vector<float>& out_conf);

    // Accessors for Metal backend zero-copy GPU execution
    const uint8_t* section_base() const { return section_base_; }
    uint64_t section_bytes() const { return section_bytes_; }
    const std::vector<uint32_t>& draft_vocab() const { return draft_vocab_; }
    const std::vector<uint32_t>& active_vocab() const { return active_vocab_; }
    const Dflash2Mat& fc_mat() const { return fc_; }
    const Dflash2Mat& sel_h_mat() const { return sel_h_; }
    uint64_t hidden_norm_off() const { return hidden_norm_off_; }
    uint64_t norm_off() const { return norm_off_; }
    uint64_t pred_cb_off() const { return pred_cb_off_; }
    uint64_t succ_cb_off() const { return succ_cb_off_; }
    const std::vector<Dflash2Layer>& layers() const { return layers_; }
    int ring_cap() const { return cap_; }

private:
    void matvec(const Dflash2Mat& w, const float* x, float* y) const;
    void matmul(const Dflash2Mat& w, const float* X, float* Y, int T) const;

    bool loaded_ = false;
    const Qwen4Model* model_ = nullptr;
    int n_embd_ = 2048;
    int vocab_size_ = 248320;
    int n_threads_ = 1;

    Dflash2Config cfg_;
    const uint8_t* section_base_ = nullptr;
    uint64_t section_bytes_ = 0;
    std::vector<uint8_t> owned_section_;

    Dflash2Mat fc_;
    Dflash2Mat sel_h_;
    uint64_t hidden_norm_off_ = 0;
    uint64_t norm_off_ = 0;
    uint64_t pred_cb_off_ = 0;
    uint64_t succ_cb_off_ = 0;
    std::vector<float> hidden_norm_;
    std::vector<float> norm_;
    const uint16_t* pred_cb_ = nullptr; // [vocab, rank] BF16
    const uint16_t* succ_cb_ = nullptr; // [vocab, rank] BF16
    std::vector<Dflash2Layer> layers_;

    // Optional compact draft vocabulary from `mtp/draft_vocab` + dynamically observed context tokens
    std::vector<uint32_t> draft_vocab_;
    std::vector<uint8_t>  vocab_present_;
    std::vector<uint32_t> active_vocab_;

    // Circular KV ring buffers: [layers][cap * n_kv * head_dim] FP16
    int cap_ = 0;
    int min_pos_ = 0;
    bool has_committed_ = false;
    std::vector<std::vector<uint16_t>> ring_k_;
    std::vector<std::vector<uint16_t>> ring_v_;
    std::vector<float> inv_freq_;
    std::vector<float> mask_emb_;
};

} // namespace obsidian
