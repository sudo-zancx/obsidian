#pragma once

#include "obsidian/basalt_format.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace obsidian {

struct VisionConfig {
    int image_size   = 768;
    int patch_size   = 16;
    int embd         = 1152;
    int ffn          = 4304;
    int layers       = 27;
    int heads        = 16;
    int merge_size   = 2;
    int proj_dim     = 2048;
    float eps        = 1e-6f;
    float mean[3]    = {0.5f, 0.5f, 0.5f};
    float std_dev[3] = {0.5f, 0.5f, 0.5f};
    std::string projector_type = "qwen3vl_merger";
};

struct VisionTensorRef {
    std::string name;
    uint32_t type = 0; // 0=F32, 1=F16, 30=BF16
    std::vector<int64_t> ne;
    const uint8_t* data = nullptr;
    uint64_t section_off = 0;
    uint64_t bytes = 0;
};

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // [height * width * 3]
};

struct EncodedImage {
    int grid_w = 0;      // patches along X (multiple of 2)
    int grid_h = 0;      // patches along Y (multiple of 2)
    int merge_w = 0;     // grid_w / 2
    int merge_h = 0;     // grid_h / 2
    int n_temporal = 1;  // 1 for image, N_pairs for temporal video
    int n_tokens = 0;    // n_temporal * merge_w * merge_h
    std::vector<float> embeddings; // [n_tokens * 2048]
};

// Pure helper math (shared with unit tests)
void vision_smart_resize_dims(int src_w, int src_h, int factor, int min_pixels, int max_pixels, int& out_w, int& out_h);
void vision_patch_pos(int t, int gx, int& py, int& px);
void vision_axis_taps(int out_n, int i, int& i0, int& i1, float& d);
bool load_rgb_image_file(const std::string& path, RgbImage& out, std::string& err);
bool decode_image_memory(const uint8_t* data, size_t size, RgbImage& out, std::string& err);
bool decode_video_frames_memory(const uint8_t* data, size_t size, int max_frames, float fps, std::vector<RgbImage>& out_frames, std::string& err);
#ifdef OBSIDIAN_HAS_METAL
bool obsidian_decode_image_apple(const uint8_t* data, size_t size, RgbImage& out, std::string& err);
#endif

// Native Qwen3-VL / Qwen4 ViT Vision Encoder reading `vision/mmproj` GGUF from `.basalt` v2
class VisionEncoder {
public:
    bool load_from_basalt(const BasaltFile& bf, int n_threads, std::string& err);
    bool loaded() const { return loaded_; }
    const VisionConfig& config() const { return cfg_; }
    size_t tensor_count() const { return tensors_.size(); }

    // Prepare normalized patch embeddings [Np * embd] and 2D RoPE table [Np * 36 * 2] (shared by CPU & Metal GPU)
    bool prepare_patches(
        const RgbImage& img,
        int max_pixels,
        std::vector<float>& out_x,
        std::vector<float>& out_rope,
        int& out_gx,
        int& out_gy,
        std::string& err) const;

    // Prepare paired temporal frame patches (Qwen4 Conv3d: w0*frame_a + w1*frame_b + bias + 2D pos)
    bool prepare_patches_pair(
        const RgbImage& img_a,
        const RgbImage& img_b,
        int max_pixels,
        std::vector<float>& out_x,
        std::vector<float>& out_rope,
        int& out_gx,
        int& out_gy,
        std::string& err) const;

    // Encode a temporal frame pair on CPU
    bool encode_rgb_pair(const RgbImage& img_a, const RgbImage& img_b, EncodedImage& out, std::string& err, int max_pixels = 393216) const;

    // Encode an RGB image into [n_tokens, 2048] projected embeddings ready for language model injection
    bool encode_rgb(const RgbImage& img, EncodedImage& out, std::string& err, int max_pixels = 589824) const;

    const VisionTensorRef* find_tensor(const std::string& name) const;
    const uint8_t* mmproj_base() const { return base_; }
    uint64_t mmproj_bytes() const { return bytes_; }

private:
    bool loaded_ = false;
    int n_threads_ = 1;
    VisionConfig cfg_;
    const uint8_t* base_ = nullptr;
    uint64_t bytes_ = 0;
    std::vector<uint8_t> owned_;
    std::unordered_map<std::string, VisionTensorRef> tensors_;
    std::vector<float> patch_w_sum_; // Pre-summed (w0+w1) [embd * 3 * P * P] FP32 for static images
    std::vector<float> patch_w0_;    // Frame-0 temporal Conv3d weights [embd * 3 * P * P] FP32
    std::vector<float> patch_w1_;    // Frame-1 temporal Conv3d weights [embd * 3 * P * P] FP32
};

} // namespace obsidian
