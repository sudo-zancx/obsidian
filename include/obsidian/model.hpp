#pragma once

#include "obsidian/basalt_format.hpp"
#include "obsidian/quant.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace obsidian {

struct PleConsts {
    static constexpr int kNgramSize     = 3;
    static constexpr int kHeadsPerNgram = 8;
    static constexpr int kNumHeads      = 16; // 2-gram (8) + 3-gram (8)
    static constexpr int kHeadDim       = 128;
    static constexpr int kHistory       = 9;  // dilated conv taps at t-9, t-6, t-3, t

    uint64_t mult[kNgramSize]  = {};
    uint64_t vocab[kNumHeads]  = {};
    uint64_t offset[kNumHeads] = {};
    int32_t  eos_token_id      = 248044;
};

struct ModelConfig {
    std::string name;
    std::string architecture;

    int n_layers        = 40;
    int n_embd          = 2048;
    int vocab_size      = 248320;
    int max_ctx_train   = 1048576;

    // Hyper-Connections
    int hc              = 4;
    int hc_lr           = 256;
    float rms_eps       = 1e-6f;

    // Gated DeltaNet (SSM) - 30 layers (layer % 4 != 3)
    int ssm_conv_kernel = 4;
    int ssm_state_size  = 128;
    int ssm_k_heads     = 16;   // group_count
    int ssm_v_heads     = 32;   // time_step_rank
    int ssm_value_dim   = 4096; // inner_size = 32 * 128
    int ssm_conv_ch     = 8192; // 2 * 16 * 128 + 32 * 128

    // QSA Attention - 10 layers (layer % 4 == 3)
    int qsa_interval    = 4;
    int n_heads         = 16;
    int n_kv_heads      = 2;
    int head_dim        = 256;
    int rope_dim        = 64;
    float rope_theta    = 10000000.0f;
    int idx_heads       = 4;
    int idx_dim         = 128;
    int idx_top_k       = 2048;
    int idx_block       = 4;

    // MoE
    int n_experts       = 256;
    int n_experts_used  = 8;
    int moe_ff          = 512;
    int shared_ff       = 512;
    bool norm_topk      = true;

    // PLE (Layer 1 only)
    int ple_layer       = 1;
    PleConsts ple;

    bool is_qsa(int layer) const noexcept { return (layer % qsa_interval) == (qsa_interval - 1); }
    int  n_qsa_layers() const noexcept    { return n_layers / qsa_interval; }
    int  n_gdn_layers() const noexcept    { return n_layers - n_qsa_layers(); }
    int  qsa_ordinal(int layer) const noexcept { return layer / qsa_interval; }
    int  gdn_ordinal(int layer) const noexcept { return layer - (layer / qsa_interval); }
};

enum class KvFormat : int {
    FP16  = 0,
    INT8  = 1,
    NVFP4 = 2, // FWHT-256 rotated NVFP4 (4.5 bits/elem -> ~5.6 GiB for full 1M ctx!)
};

enum class MemProfile : int {
    AUTO = 0,
    M5_36GB = 36,
    M5_48GB = 48,
    M5_64GB = 64,
    M5_128GB = 128,
};

struct MemoryPlan {
    MemProfile profile = MemProfile::AUTO;
    uint64_t system_ram_bytes = 0;
    uint64_t target_wired_budget = 0;

    bool experts_resident_gpu = true;   // 16.88 GiB NVFP4 experts 100% resident on GPU/Unified Memory
    bool ple_resident_ram     = false;  // false on 36GB (uses 128 MB LRU + Apple NVMe pread -> 1,152 B/tok!); true on >=48GB
    bool use_mmap_zero_copy   = true;   // Apple Silicon newBufferWithBytesNoCopy over mmap
    KvFormat kv_format        = KvFormat::NVFP4;
    int max_ctx               = 262144; // elastic ceiling (up to 1,048,576)
    int kv_initial_cells      = 32768;  // grows elastically in 32K chunks
    size_t ple_lru_bytes      = 128ull << 20;

    double estimated_wired_gib() const;
    std::string summary() const;
};

MemoryPlan plan_memory_for_apple_silicon(const ModelConfig& cfg, MemProfile req, int requested_ctx, KvFormat req_kv);

// ============================================================================
// Tensor views into loaded/mapped sections
// ============================================================================
struct I8MatrixView {
    const int8_t* codes  = nullptr; // [n_out, n_in] row-major
    const float*  scales = nullptr; // [n_out]
    uint64_t codes_section_off  = 0;
    uint64_t scales_section_off = 0;
    int n_in  = 0;
    int n_out = 0;
};

struct Fp8MatrixView {
    const uint8_t*  codes  = nullptr; // [rows, cols] E4M3FN
    const uint16_t* scales = nullptr; // [rows] BF16
    uint64_t codes_section_off  = 0;
    uint64_t scales_section_off = 0;
    int rows = 0;
    int cols = 0;
};

struct DenseTensorView {
    const void* data = nullptr;
    uint64_t section_off = 0;
    uint64_t bytes = 0;
    int kind = 0; // 2=F32, 4=BF16, 5=F16
    int64_t ne0 = 0;
    int64_t ne1 = 0;
};

struct LayerWeights {
    bool is_qsa = false;

    // Hyper-Connections (attn + ffn halves)
    DenseTensorView hc_attn_norm;   // F32 [8192]
    Fp8MatrixView   hc_attn_down;   // FP8 [256, 8192]
    Fp8MatrixView   hc_attn_up;     // FP8 [8192, 256]
    DenseTensorView hc_attn_inject; // BF16 [4, 8192]

    DenseTensorView hc_ffn_norm;    // F32 [8192]
    Fp8MatrixView   hc_ffn_down;    // FP8 [256, 8192]
    Fp8MatrixView   hc_ffn_up;      // FP8 [8192, 256]
    DenseTensorView hc_ffn_inject;  // BF16 [4, 8192]

    // GDN weights (when !is_qsa)
    I8MatrixView    attn_qkv;       // INT8 [8192, 2048]
    I8MatrixView    attn_gate;      // INT8 [4096, 2048]
    I8MatrixView    ssm_out;        // INT8 [2048, 4096]
    DenseTensorView ssm_alpha;      // BF16 [32, 2048]
    DenseTensorView ssm_beta;       // BF16 [32, 2048]
    DenseTensorView ssm_conv1d;     // F32 [8192, 4]
    DenseTensorView ssm_norm;       // F32 [128]
    DenseTensorView ssm_dt_bias;    // F32 [32]
    DenseTensorView ssm_a;          // F32 [32]

    // QSA weights (when is_qsa)
    I8MatrixView    attn_q;         // INT8 [8192, 2048]  (16 heads * 2 * 256)
    I8MatrixView    attn_k;         // INT8 [512, 2048]   (2 kv_heads * 256)
    I8MatrixView    attn_v;         // INT8 [512, 2048]
    I8MatrixView    attn_output;    // INT8 [2048, 4096]
    DenseTensorView attn_q_norm;    // F32 [256]
    DenseTensorView attn_k_norm;    // F32 [256]
    DenseTensorView idx_q_proj;     // BF16 [512, 2048]   (4 heads * 128)
    DenseTensorView idx_k_proj;     // BF16 [128, 2048]
    DenseTensorView idx_q_norm;     // F32 [128]
    DenseTensorView idx_k_norm;     // F32 [128]

    // MoE Router + Shared Expert
    DenseTensorView ffn_gate_inp;        // BF16 [256, 2048]
    DenseTensorView ffn_gate_inp_shexp;  // BF16 [2048]
    I8MatrixView    ffn_gate_shexp;      // INT8 [512, 2048]
    I8MatrixView    ffn_up_shexp;        // INT8 [512, 2048]
    I8MatrixView    ffn_down_shexp;      // INT8 [2048, 512]

    // Routed NVFP4 Experts (256 experts x 1,769,488 bytes each)
    uint64_t experts_section_off = 0;
    uint64_t expert_blob_bytes   = 0;
};

struct PleWeightsView {
    DenseTensorView key;        // BF16 [8192, 2048]
    DenseTensorView value;      // BF16 [2048, 2048]
    DenseTensorView norm_key;   // F32 [8192]
    DenseTensorView norm_query; // F32 [8192]
    DenseTensorView norm_conv;  // F32 [8192]
    DenseTensorView conv1d_f16; // F16 [8192, 4]
};

// High-speed PLE reader with hot-row LRU cache (keeps 36GB Mac RAM free!)
// Reads 16 IQ4_NL rows of 72 bytes = 1,152 bytes per token on cache miss.
class PleReader {
public:
    bool init(const BasaltFile* file, const PleConsts& consts, bool resident_ram, size_t lru_bytes, std::string& err);
    void gather_token(int32_t token, const int32_t prev[2], float* out_2048);
    void gather_batch(const int32_t* tokens, int T, const int32_t prev[2], float* out_2048_x_T);

    uint64_t hits() const   { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const { return misses_.load(std::memory_order_relaxed); }
    bool is_resident() const { return !ram_table_.empty(); }

    static void compute_ngram_rows(int32_t token, const int32_t prev[2], const PleConsts& c, uint32_t out_rows[16]);

private:
    const BasaltFile* file_ = nullptr;
    PleConsts consts_{};
    uint64_t table_file_off_ = 0;
    uint64_t n_rows_ = 0;
    static constexpr uint32_t kRowBytes = 72; // 128 / 32 * 18 (IQ4_NL)

    std::vector<uint8_t> ram_table_; // populated only if resident_ram == true (48GB+ optional)

    // Fixed-size direct-mapped / 2-way cache for 72-byte rows (zero mallocs during decode!)
    struct CacheSlot {
        uint32_t row_id = 0xFFFFFFFFu;
        uint8_t  data[kRowBytes];
    };
    std::vector<CacheSlot> cache_;
    uint32_t cache_mask_ = 0;
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
};

class Qwen4Model {
public:
    bool load(const std::string& basalt_path, const MemoryPlan& plan, std::string& err);

    const ModelConfig& config() const { return cfg_; }
    const MemoryPlan&  plan()   const { return plan_; }
    const BasaltFile&  file()   const { return file_; }

    const LayerWeights& layer(int l) const { return layers_[l]; }
    const PleWeightsView& ple_weights() const { return ple_w_; }
    PleReader& ple_reader() { return ple_reader_; }
    const PleReader& ple_reader() const { return ple_reader_; }

    // Output head
    DenseTensorView output_hc_norm;
    Fp8MatrixView   output_hc_down;
    Fp8MatrixView   output_hc_up;
    I8MatrixView    lm_head;

    // Embeddings (Q8_0, [vocab, 2048] -> 515 MiB)
    const uint8_t* token_embd_ptr() const { return token_embd_.data(); }
    uint64_t token_embd_bytes() const     { return token_embd_.size(); }

    // Section raw pointers (either heap buffers or zero-copy mmap pointers!)
    const uint8_t* dense_base()    const { return dense_ptr_; }
    uint64_t       dense_bytes()   const { return dense_bytes_; }
    const uint8_t* dense_i8_base() const { return dense_i8_ptr_; }
    uint64_t       dense_i8_bytes()const { return dense_i8_bytes_; }
    const uint8_t* hc_fp8_base()   const { return hc_fp8_ptr_; }
    uint64_t       hc_fp8_bytes()  const { return hc_fp8_bytes_; }
    const uint8_t* head_i8_base()  const { return head_i8_ptr_; }
    uint64_t       head_i8_bytes() const { return head_i8_bytes_; }
    const uint8_t* experts_base()  const { return experts_ptr_; }
    uint64_t       experts_bytes() const { return experts_bytes_; }

    // Helper: read one NVFP4 expert blob (either direct pointer from mmap/RAM or pread fallback)
    const uint8_t* expert_blob_ptr(int layer, int expert_id, std::vector<uint8_t>& scratch) const;

private:
    BasaltFile  file_;
    ModelConfig cfg_;
    MemoryPlan  plan_;

    std::vector<LayerWeights> layers_;
    PleWeightsView ple_w_;
    PleReader ple_reader_;

    // Backing buffers when not zero-copy mmap'd
    std::vector<uint8_t> dense_buf_;
    std::vector<uint8_t> dense_i8_buf_;
    std::vector<uint8_t> hc_fp8_buf_;
    std::vector<uint8_t> head_i8_buf_;
    std::vector<uint8_t> token_embd_;

    const uint8_t* dense_ptr_    = nullptr; uint64_t dense_bytes_    = 0;
    const uint8_t* dense_i8_ptr_ = nullptr; uint64_t dense_i8_bytes_ = 0;
    const uint8_t* hc_fp8_ptr_   = nullptr; uint64_t hc_fp8_bytes_   = 0;
    const uint8_t* head_i8_ptr_  = nullptr; uint64_t head_i8_bytes_  = 0;
    const uint8_t* experts_ptr_  = nullptr; uint64_t experts_bytes_  = 0;
    uint64_t experts_file_off_   = 0;

    bool parse_config(std::string& err);
    bool bind_weights(std::string& err);
};

} // namespace obsidian
