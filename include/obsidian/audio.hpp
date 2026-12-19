#pragma once

#include "obsidian/vision.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace obsidian {

struct AudioConfig {
    int   n_mel         = 128;
    int   d_model       = 1280;
    int   n_layers      = 32;
    int   n_heads       = 20;
    int   ffn_dim       = 5120;
    int   max_source_pos = 1500;
    int   stack_factor  = 8;
    int   proj_dim      = 2048;
    int   proj_mid      = 4096;
    float ln_eps        = 1e-5f;
    float rms_eps       = 1e-6f;
    int   sample_rate   = 16000;
    int   n_fft         = 400;
    int   hop_length    = 160;
    int   ple_media_id  = 248056; // Qwen4 image/media placeholder ID for PLE hashing
};

struct AudioTensorView {
    uint64_t byte_off = 0; // relative to GGUF data_base
    uint32_t ggml_type = 0; // 0=F32, 1=F16, 30=BF16
    uint64_t ne[4] = {0, 0, 0, 0};
    bool valid() const { return ne[0] > 0; }
};

struct AudioLayerViews {
    AudioTensorView ln1_w, ln1_b;
    AudioTensorView q_w, q_b;
    AudioTensorView k_w;
    AudioTensorView v_w, v_b;
    AudioTensorView o_w, o_b;
    AudioTensorView ln2_w, ln2_b;
    AudioTensorView ffn_up_w, ffn_up_b;
    AudioTensorView ffn_down_w, ffn_down_b;
};

class AudioEncoder {
public:
    ~AudioEncoder();

    bool load_gguf(const std::string& path, std::string& err);
    bool loaded() const { return loaded_; }

    const AudioConfig& cfg() const { return cfg_; }
    const uint8_t* data_base() const { return data_base_; }
    size_t data_bytes() const { return data_bytes_; }

    const AudioTensorView& conv1_w() const { return conv1_w_; }
    const AudioTensorView& conv1_b() const { return conv1_b_; }
    const AudioTensorView& conv2_w() const { return conv2_w_; }
    const AudioTensorView& conv2_b() const { return conv2_b_; }
    const AudioTensorView& pos_embd() const { return pos_embd_; }
    const AudioTensorView& post_ln_w() const { return post_ln_w_; }
    const AudioTensorView& post_ln_b() const { return post_ln_b_; }
    const std::vector<AudioLayerViews>& layers() const { return layers_; }
    const AudioTensorView& mm_norm_pre_w() const { return mm_norm_pre_w_; }
    const AudioTensorView& mm_mlp1_w() const { return mm_mlp1_w_; }
    const AudioTensorView& mm_norm_mid_w() const { return mm_norm_mid_w_; }
    const AudioTensorView& mm_mlp2_w() const { return mm_mlp2_w_; }

    // Exact OpenAI Whisper 128-bin log-mel spectrogram (3000 frames, [128, 3000] mel-major)
    // Returns real clip frame count in out_real_frames (1..3000) and real Ultravox token count in out_n_tokens.
    bool compute_whisper_mel(
        const float* pcm16k,
        size_t n_samples,
        std::vector<float>& out_mel_128x3000,
        int& out_real_frames,
        int& out_n_tokens,
        std::vector<float>* out_acoustic_261 = nullptr) const;

    bool has_sidebranch() const { return sb_loaded_; }
    void apply_sidebranch(
        const std::vector<float>& acoustic_261,
        int n_tokens,
        std::vector<float>& inout_embeddings) const;

private:
    bool loaded_ = false;
    AudioConfig cfg_{};

    void* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    const uint8_t* data_base_ = nullptr;
    size_t data_bytes_ = 0;

    AudioTensorView conv1_w_, conv1_b_, conv2_w_, conv2_b_;
    AudioTensorView pos_embd_, post_ln_w_, post_ln_b_;
    std::vector<AudioLayerViews> layers_;
    AudioTensorView mm_norm_pre_w_, mm_mlp1_w_, mm_norm_mid_w_, mm_mlp2_w_;

    // Precomputed Whisper Mel DSP tables
    std::vector<float> hann_;       // [400]
    std::vector<float> mel_fb_;     // [128 * 201]
    std::vector<float> dft_cos_;    // [201 * 400]
    std::vector<float> dft_sin_;    // [201 * 400]

    void init_mel_tables();
    bool try_load_sidebranch(const std::string& gguf_path);

    // Optional v6 Dedicated 4-Token Acoustic-Prosody Encoder (appends 4 uncontested [4, 2048] tokens)
    // Stream A: LN(256) -> Linear(256->256) -> SiLU
    // Stream B: Linear(12->256) -> SiLU -> Linear(256->256) -> SiLU
    // Fuse:     LN(512) -> Linear(512->4*2048)
    bool sb_loaded_ = false;
    std::vector<float> sb_spec_norm_w_, sb_spec_norm_b_; // [256]
    std::vector<float> sb_spec_fc1_w_,  sb_spec_fc1_b_;  // [256, 256]
    std::vector<float> sb_pros_fc1_w_,  sb_pros_fc1_b_;  // [256, 12]
    std::vector<float> sb_pros_fc2_w_,  sb_pros_fc2_b_;  // [256, 256]
    std::vector<float> sb_fuse_norm_w_, sb_fuse_norm_b_; // [512]
    std::vector<float> sb_out_proj_w_,  sb_out_proj_b_;  // [8192, 512]
};

// Fast in-memory WAV (PCM16/24/32/F32) or raw PCM16 decoder + ffmpeg fallback for mp3/m4a/ogg/webm
bool decode_audio_memory(
    const uint8_t* data,
    size_t size,
    const std::string& fmt_hint,
    std::vector<float>& out_pcm16k,
    std::string& err);

} // namespace obsidian
