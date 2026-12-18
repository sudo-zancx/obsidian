#include "obsidian/vision.hpp"

#include "obsidian/quant.hpp"
#include "obsidian/simd_dot.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace obsidian {

namespace {

struct GgufCursor {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;
    bool ok = true;

    template <typename T>
    T get() {
        T v{};
        if (static_cast<size_t>(end - p) < sizeof(T)) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || static_cast<uint64_t>(end - p) < n) { ok = false; return {}; }
        std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
        p += n;
        return s;
    }
};

struct GgufVal {
    bool is_num = false;
    double d = 0.0;
    std::string s;
    std::vector<double> arr;
};

GgufVal read_gguf_val(GgufCursor& c, uint32_t t, int depth = 0) {
    GgufVal v;
    if (depth >= 8) { c.ok = false; return v; }
    if (t == 8) { v.s = c.str(); return v; }
    if (t == 9) {
        const uint32_t et = c.get<uint32_t>();
        const uint64_t n = c.get<uint64_t>();
        if (!c.ok) return v;
        for (uint64_t i = 0; c.ok && i < n; ++i) {
            GgufVal e = read_gguf_val(c, et, depth + 1);
            if (e.is_num && v.arr.size() < 4096) v.arr.push_back(e.d);
        }
        return v;
    }
    v.is_num = true;
    switch (t) {
        case 0: v.d = c.get<uint8_t>(); break;
        case 1: v.d = c.get<int8_t>(); break;
        case 2: v.d = c.get<uint16_t>(); break;
        case 3: v.d = c.get<int16_t>(); break;
        case 4: v.d = c.get<uint32_t>(); break;
        case 5: v.d = c.get<int32_t>(); break;
        case 6: v.d = c.get<float>(); break;
        case 7: v.d = c.get<uint8_t>(); break;
        case 10: v.d = static_cast<double>(c.get<uint64_t>()); break;
        case 11: v.d = static_cast<double>(c.get<int64_t>()); break;
        case 12: v.d = c.get<double>(); break;
        default: c.ok = false; break;
    }
    return v;
}

inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
}

template <typename Fn>
void vis_parallel(int total, int n_threads, Fn&& fn) {
    if (n_threads <= 1 || total <= 16) { fn(0, total); return; }
    const int nt = std::min(n_threads, total);
    std::vector<std::thread> ws;
    ws.reserve(static_cast<size_t>(nt - 1));
    const int chunk = (total + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        const int a = t * chunk;
        const int b = std::min(total, a + chunk);
        if (a < b) ws.emplace_back(fn, a, b);
    }
    fn(0, std::min(total, chunk));
    for (auto& w : ws) w.join();
}

void layer_norm_rows(const float* x, const float* w, const float* b, float* y, int rows, int cols, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        float* yr = y + static_cast<size_t>(r) * cols;
        double mean = 0.0;
        for (int c = 0; c < cols; ++c) mean += xr[c];
        mean /= static_cast<double>(cols);
        double var = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double d = xr[c] - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(cols)) + eps);
        const float mf = static_cast<float>(mean);
        for (int c = 0; c < cols; ++c) yr[c] = (xr[c] - mf) * inv * w[c] + b[c];
    }
}

void bf16_linear_bias(
    const float* X, int T, int K,
    const uint16_t* W, const float* bias,
    float* Y, int N, int n_threads, bool add_res = false, bool apply_gelu = false)
{
    vis_parallel(T, n_threads, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const float* xt = X + static_cast<size_t>(t) * K;
            float* yt = Y + static_cast<size_t>(t) * N;
            for (int n = 0; n < N; ++n) {
                const uint16_t* wn = W + static_cast<size_t>(n) * K;
                float v = dot_bf16_simd(wn, xt, K);
                if (bias) v += bias[n];
                if (apply_gelu) v = gelu_tanh(v);
                if (add_res) yt[n] += v;
                else yt[n] = v;
            }
        }
    });
}

} // namespace

void vision_smart_resize_dims(int src_w, int src_h, int factor, int min_pixels, int max_pixels, int& out_w, int& out_h) {
    int h = std::max(factor, ((src_h + factor / 2) / factor) * factor);
    int w = std::max(factor, ((src_w + factor / 2) / factor) * factor);
    const double area = static_cast<double>(h) * static_cast<double>(w);
    if (area > static_cast<double>(max_pixels)) {
        const double beta = std::sqrt(static_cast<double>(src_h) * static_cast<double>(src_w) / static_cast<double>(max_pixels));
        h = std::max(factor, static_cast<int>(std::floor(src_h / beta / factor)) * factor);
        w = std::max(factor, static_cast<int>(std::floor(src_w / beta / factor)) * factor);
    } else if (area < static_cast<double>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(src_h) * static_cast<double>(src_w)));
        h = std::max(factor, static_cast<int>(std::ceil(src_h * beta / factor)) * factor);
        w = std::max(factor, static_cast<int>(std::ceil(src_w * beta / factor)) * factor);
    }
    out_w = w;
    out_h = h;
}

void vision_patch_pos(int t, int gx, int& py, int& px) {
    const int g = t >> 2;
    const int r = t & 3;
    const int per = gx >> 1;
    py = (g / per) * 2 + (r >> 1);
    px = (g % per) * 2 + (r & 1);
}

void vision_axis_taps(int out_n, int i, int& i0, int& i1, float& d) {
    constexpr int S = 48;
    float sf = static_cast<float>(out_n) / static_cast<float>(S);
    if (out_n > 1) sf = static_cast<float>(out_n - 1) / static_cast<float>(S - 1);
    const float v = static_cast<float>(i) / sf;
    int a = static_cast<int>(std::floor(v));
    int b = a + 1;
    a = std::clamp(a, 0, S - 1);
    b = std::clamp(b, 0, S - 1);
    d = std::clamp(v - static_cast<float>(a), 0.0f, 1.0f);
    i0 = a;
    i1 = b;
}

bool decode_image_memory(const uint8_t* raw_data, size_t raw_size, RgbImage& out, std::string& err) {
    if (!raw_data || raw_size < 12) { err = "vision: image buffer too small"; return false; }

    // Binary PPM (P6)
    if (raw_data[0] == 'P' && raw_data[1] == '6') {
        size_t pos = 2;
        auto skip_ws = [&]() {
            while (pos < raw_size) {
                if (raw_data[pos] == '#') { while (pos < raw_size && raw_data[pos] != '\n') ++pos; }
                else if (raw_data[pos] == ' ' || raw_data[pos] == '\t' || raw_data[pos] == '\r' || raw_data[pos] == '\n') ++pos;
                else break;
            }
        };
        auto read_int = [&]() -> int {
            skip_ws();
            int val = 0;
            while (pos < raw_size && raw_data[pos] >= '0' && raw_data[pos] <= '9') {
                val = val * 10 + (raw_data[pos++] - '0');
            }
            return val;
        };
        const int w = read_int();
        const int h = read_int();
        const int maxv = read_int();
        if (w <= 0 || h <= 0 || maxv != 255 || pos >= raw_size) {
            err = "vision: invalid PPM header";
            return false;
        }
        ++pos; // single whitespace byte after maxval
        const size_t need = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
        if (raw_size - pos < need) { err = "vision: truncated PPM pixels"; return false; }
        out.width = w;
        out.height = h;
        out.rgb.assign(raw_data + pos, raw_data + pos + need);
        return true;
    }

    // Uncompressed 24-bit or 32-bit BMP
    if (raw_data[0] == 'B' && raw_data[1] == 'M' && raw_size >= 54) {
        uint32_t pix_off = 0;
        int32_t w = 0, h = 0;
        uint16_t bpp = 0;
        std::memcpy(&pix_off, raw_data + 10, 4);
        std::memcpy(&w, raw_data + 18, 4);
        std::memcpy(&h, raw_data + 22, 4);
        std::memcpy(&bpp, raw_data + 28, 2);
        const bool top_down = (h < 0);
        const int ah = std::abs(h);
        if (w > 0 && ah > 0 && (bpp == 24 || bpp == 32)) {
            const size_t bytes_pp = bpp / 8;
            const size_t stride = ((static_cast<size_t>(w) * bytes_pp + 3u) & ~3u);
            if (pix_off + stride * static_cast<size_t>(ah) <= raw_size) {
                out.width = w;
                out.height = ah;
                out.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(ah) * 3u);
                for (int y = 0; y < ah; ++y) {
                    const int src_y = top_down ? y : (ah - 1 - y);
                    const uint8_t* src = raw_data + pix_off + static_cast<size_t>(src_y) * stride;
                    uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
                    for (int x = 0; x < w; ++x) {
                        dst[x * 3 + 0] = src[x * bytes_pp + 2]; // R
                        dst[x * 3 + 1] = src[x * bytes_pp + 1]; // G
                        dst[x * 3 + 2] = src[x * bytes_pp + 0]; // B
                    }
                }
                return true;
            }
        }
    }

#ifdef OBSIDIAN_HAS_METAL
    // Hardware-accelerated Apple ImageIO decoder (JPEG, PNG, WebP, HEIC, GIF, TIFF, BMP)
    if (obsidian_decode_image_apple(raw_data, raw_size, out, err)) {
        return true;
    }
    return false;
#else
    err = "vision: unsupported image format (provide P6 .ppm or 24/32-bit .bmp on non-Apple platforms)";
    return false;
#endif
}

bool load_rgb_image_file(const std::string& path, RgbImage& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "vision: failed to open image " + path; return false; }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return decode_image_memory(raw.data(), raw.size(), out, err);
}

bool decode_video_frames_memory(const uint8_t* data, size_t size, int max_frames, float fps, std::vector<RgbImage>& out_frames, std::string& err) {
    out_frames.clear();
    if (!data || size < 16) { err = "vision: empty video buffer"; return false; }
#ifdef _WIN32
    (void)max_frames; (void)fps;
    err = "vision: video_url decoding requires POSIX/macOS ffmpeg";
    return false;
#else
    static std::atomic<uint64_t> g_vid_seq{0};
    const uint64_t seq = g_vid_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_dir = "/tmp/obsidian_vid_" + std::to_string(::getpid()) + "_" + std::to_string(seq);
    const std::string tmp_in  = tmp_dir + "/in.bin";
    if (std::system(("mkdir -p " + tmp_dir).c_str()) != 0) {
        err = "vision: failed to create temp video directory";
        return false;
    }
    {
        std::ofstream ofs(tmp_in, std::ios::binary);
        if (!ofs) {
            std::system(("rm -rf " + tmp_dir).c_str());
            err = "vision: failed to write temp video file";
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    const int n_max = std::clamp(max_frames > 0 ? max_frames : 4, 1, 16);
    const float f_fps = (fps > 0.05f && fps <= 30.0f) ? fps : 2.0f;
    char cmd[1024];
    std::snprintf(
        cmd, sizeof(cmd),
        "PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin ffmpeg -hide_banner -loglevel error -y -i %s -vf \"fps=%.3f\" -frames:v %d -f image2 %s/frame_%%03d.ppm",
        tmp_in.c_str(), f_fps, n_max, tmp_dir.c_str());
    int rc = std::system(cmd);
    if (rc != 0) {
        // Retry without fps filter for single/short clips
        std::snprintf(
            cmd, sizeof(cmd),
            "PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin ffmpeg -hide_banner -loglevel error -y -i %s -frames:v %d -f image2 %s/frame_%%03d.ppm",
            tmp_in.c_str(), n_max, tmp_dir.c_str());
        rc = std::system(cmd);
    }
    for (int i = 1; i <= n_max; ++i) {
        char fpath[512];
        std::snprintf(fpath, sizeof(fpath), "%s/frame_%03d.ppm", tmp_dir.c_str(), i);
        RgbImage fr;
        std::string ferr;
        if (load_rgb_image_file(fpath, fr, ferr)) {
            out_frames.push_back(std::move(fr));
        } else {
            break;
        }
    }
    std::system(("rm -rf " + tmp_dir).c_str());
    if (out_frames.empty()) {
        err = "vision: ffmpeg failed to decode any frames from video_url";
        return false;
    }
    return true;
#endif
}

bool VisionEncoder::load_from_basalt(const BasaltFile& bf, int n_threads, std::string& err) {
    loaded_ = false;
    tensors_.clear();
    n_threads_ = n_threads > 0 ? n_threads : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    const auto* sec = bf.find_section("vision/mmproj");
    if (!sec || sec->size < 32) {
        err = "vision: section 'vision/mmproj' not present in basalt pack";
        return false;
    }
    bytes_ = sec->size;
    if (bf.mmap_base() != nullptr) {
        base_ = bf.mmap_base() + sec->offset;
    } else {
        owned_.resize(static_cast<size_t>(sec->size));
        if (!bf.read_at(sec->offset, owned_.data(), sec->size, err)) return false;
        base_ = owned_.data();
    }

    GgufCursor c{base_, base_ + bytes_};
    if (c.get<uint32_t>() != 0x46554747u) { err = "vision/mmproj: invalid GGUF magic"; return false; }
    if (c.get<uint32_t>() != 3u) { err = "vision/mmproj: unsupported GGUF version"; return false; }
    const uint64_t n_tensors = c.get<uint64_t>();
    const uint64_t n_kv = c.get<uint64_t>();
    if (!c.ok) { err = "vision/mmproj: truncated header"; return false; }

    uint32_t align = 32;
    for (uint64_t i = 0; c.ok && i < n_kv; ++i) {
        const std::string k = c.str();
        const uint32_t t = c.get<uint32_t>();
        const GgufVal v = read_gguf_val(c, t);
        if (k == "clip.projector_type" || k == "clip.vision.projector_type") cfg_.projector_type = v.s;
        else if (k == "clip.vision.image_size") cfg_.image_size = static_cast<int>(v.d);
        else if (k == "clip.vision.patch_size") cfg_.patch_size = static_cast<int>(v.d);
        else if (k == "clip.vision.embedding_length") cfg_.embd = static_cast<int>(v.d);
        else if (k == "clip.vision.feed_forward_length") cfg_.ffn = static_cast<int>(v.d);
        else if (k == "clip.vision.block_count") cfg_.layers = static_cast<int>(v.d);
        else if (k == "clip.vision.attention.head_count") cfg_.heads = static_cast<int>(v.d);
        else if (k == "clip.vision.spatial_merge_size") cfg_.merge_size = static_cast<int>(v.d);
        else if (k == "clip.vision.projection_dim") cfg_.proj_dim = static_cast<int>(v.d);
        else if (k == "clip.vision.attention.layer_norm_epsilon") cfg_.eps = static_cast<float>(v.d);
        else if (k == "clip.vision.image_mean" && v.arr.size() == 3) {
            for (int j = 0; j < 3; ++j) cfg_.mean[j] = static_cast<float>(v.arr[j]);
        } else if (k == "clip.vision.image_std" && v.arr.size() == 3) {
            for (int j = 0; j < 3; ++j) cfg_.std_dev[j] = static_cast<float>(v.arr[j]);
        } else if (k == "general.alignment" && v.is_num && v.d >= 1.0) {
            align = static_cast<uint32_t>(v.d);
        }
    }
    if (!c.ok) { err = "vision/mmproj: truncated KV table"; return false; }

    struct RawInfo { std::string name; std::vector<int64_t> ne; uint32_t type; uint64_t off; };
    std::vector<RawInfo> infos;
    infos.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; c.ok && i < n_tensors; ++i) {
        RawInfo ri;
        ri.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        ri.ne.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) ri.ne[d] = static_cast<int64_t>(c.get<uint64_t>());
        ri.type = c.get<uint32_t>();
        ri.off = c.get<uint64_t>();
        infos.push_back(std::move(ri));
    }
    if (!c.ok) { err = "vision/mmproj: truncated tensor directory"; return false; }

    const uint64_t hdr = static_cast<uint64_t>(c.p - base_);
    const uint64_t data0 = ((hdr + align - 1) / align) * align;
    for (const auto& ri : infos) {
        const uint64_t esz = (ri.type == 0) ? 4u : ((ri.type == 1 || ri.type == 30) ? 2u : 0u);
        if (esz == 0) { err = "vision/mmproj: unsupported tensor type for " + ri.name; return false; }
        uint64_t elems = 1;
        for (int64_t d : ri.ne) elems *= static_cast<uint64_t>(d);
        const uint64_t tbytes = elems * esz;
        if (data0 + ri.off + tbytes > bytes_) { err = "vision/mmproj: tensor out of bounds: " + ri.name; return false; }
        VisionTensorRef ref;
        ref.name = ri.name;
        ref.type = ri.type;
        ref.ne = ri.ne;
        ref.section_off = data0 + ri.off;
        ref.data = base_ + ref.section_off;
        ref.bytes = tbytes;
        tensors_[ri.name] = std::move(ref);
    }

    // Pre-sum dual-frame patch_embd weights (w0 + w1) into contiguous FP32 for fast NEON SIMD projection
    patch_w_sum_.clear();
    const auto* pe0 = find_tensor("v.patch_embd.weight");
    const auto* pe1 = find_tensor("v.patch_embd.weight.1");
    if (pe0) {
        const size_t n_elems = static_cast<size_t>(cfg_.embd) * 3u * static_cast<size_t>(cfg_.patch_size) * static_cast<size_t>(cfg_.patch_size);
        if (pe0->bytes >= n_elems * ((pe0->type == 0) ? 4u : 2u)) {
            patch_w_sum_.resize(n_elems);
            patch_w0_.resize(n_elems);
            patch_w1_.resize(n_elems);
            const auto* w0_f = (pe0->type == 0) ? reinterpret_cast<const float*>(pe0->data) : nullptr;
            const auto* w0_b = (pe0->type == 30) ? reinterpret_cast<const uint16_t*>(pe0->data) : nullptr;
            const auto* w0_h = (pe0->type == 1) ? reinterpret_cast<const uint16_t*>(pe0->data) : nullptr;
            const auto* w1_f = (pe1 && pe1->type == 0) ? reinterpret_cast<const float*>(pe1->data) : nullptr;
            const auto* w1_b = (pe1 && pe1->type == 30) ? reinterpret_cast<const uint16_t*>(pe1->data) : nullptr;
            const auto* w1_h = (pe1 && pe1->type == 1) ? reinterpret_cast<const uint16_t*>(pe1->data) : nullptr;
            for (size_t i = 0; i < n_elems; ++i) {
                const float w0v = w0_f ? w0_f[i] : (w0_b ? bf16_to_f32(w0_b[i]) : f16_to_f32(w0_h[i]));
                const float w1v = pe1 ? (w1_f ? w1_f[i] : (w1_b ? bf16_to_f32(w1_b[i]) : f16_to_f32(w1_h[i]))) : 0.0f;
                patch_w0_[i] = w0v;
                patch_w1_[i] = w1v;
                patch_w_sum_[i] = w0v + w1v;
            }
        }
    }

    loaded_ = true;
    return true;
}

const VisionTensorRef* VisionEncoder::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool VisionEncoder::prepare_patches(
    const RgbImage& img,
    int max_pixels,
    std::vector<float>& out_x,
    std::vector<float>& out_rope,
    int& out_gx,
    int& out_gy,
    std::string& err) const
{
    if (!loaded_) { err = "vision: encoder not loaded"; return false; }
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() < static_cast<size_t>(img.width) * img.height * 3u) {
        err = "vision: invalid RGB image";
        return false;
    }

    const int P = cfg_.patch_size;
    const int M = cfg_.merge_size;
    const int factor = P * M; // 32
    int rw = 0, rh = 0;
    vision_smart_resize_dims(img.width, img.height, factor, factor * factor, max_pixels, rw, rh);

    // Bilinear resize + normalize into float RGB [rh, rw, 3]
    std::vector<float> norm_rgb(static_cast<size_t>(rh) * static_cast<size_t>(rw) * 3u);
    for (int y = 0; y < rh; ++y) {
        const float fy = (rh > 1) ? (static_cast<float>(y) * (img.height - 1) / (rh - 1)) : 0.0f;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, img.height - 1);
        const int y1 = std::clamp(y0 + 1, 0, img.height - 1);
        const float dy = fy - y0;
        for (int x = 0; x < rw; ++x) {
            const float fx = (rw > 1) ? (static_cast<float>(x) * (img.width - 1) / (rw - 1)) : 0.0f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, img.width - 1);
            const int x1 = std::clamp(x0 + 1, 0, img.width - 1);
            const float dx = fx - x0;
            for (int ch = 0; ch < 3; ++ch) {
                const float p00 = img.rgb[(static_cast<size_t>(y0) * img.width + x0) * 3 + ch];
                const float p01 = img.rgb[(static_cast<size_t>(y0) * img.width + x1) * 3 + ch];
                const float p10 = img.rgb[(static_cast<size_t>(y1) * img.width + x0) * 3 + ch];
                const float p11 = img.rgb[(static_cast<size_t>(y1) * img.width + x1) * 3 + ch];
                const float v = ((p00 * (1 - dx) + p01 * dx) * (1 - dy) + (p10 * (1 - dx) + p11 * dx) * dy) / 255.0f;
                norm_rgb[(static_cast<size_t>(y) * rw + x) * 3 + ch] = (v - cfg_.mean[ch]) / cfg_.std_dev[ch];
            }
        }
    }

    const int gx = rw / P;
    const int gy = rh / P;
    const int Np = gx * gy;
    const int E = cfg_.embd;
    out_gx = gx;
    out_gy = gy;

    // 1. Patch embedding (merge-order patches) + dual-frame conv + bilinear 48x48 pos_embd
    const auto* pe0 = find_tensor("v.patch_embd.weight");
    const auto* pe1 = find_tensor("v.patch_embd.weight.1");
    const auto* peb = find_tensor("v.patch_embd.bias");
    const auto* pos = find_tensor("v.position_embd.weight");
    if (!pe0 || !peb || !pos) { err = "vision: missing patch/position tensors"; return false; }

    const auto* w0_f = (pe0->type == 0) ? reinterpret_cast<const float*>(pe0->data) : nullptr;
    const auto* w0_b = (pe0->type == 30) ? reinterpret_cast<const uint16_t*>(pe0->data) : nullptr;
    const auto* w0_h = (pe0->type == 1) ? reinterpret_cast<const uint16_t*>(pe0->data) : nullptr;
    const auto* w1_f = (pe1 && pe1->type == 0) ? reinterpret_cast<const float*>(pe1->data) : nullptr;
    const auto* w1_b = (pe1 && pe1->type == 30) ? reinterpret_cast<const uint16_t*>(pe1->data) : nullptr;
    const auto* w1_h = (pe1 && pe1->type == 1) ? reinterpret_cast<const uint16_t*>(pe1->data) : nullptr;
    const auto* pb = reinterpret_cast<const float*>(peb->data);
    const auto* pos_f = (pos->type == 0) ? reinterpret_cast<const float*>(pos->data) : nullptr;
    const auto* pos_b = (pos->type == 30) ? reinterpret_cast<const uint16_t*>(pos->data) : nullptr;

    out_x.assign(static_cast<size_t>(Np) * E, 0.0f);
    const int patch_elems = 3 * P * P;
    vis_parallel(Np, n_threads_, [&](int t0, int t1) {
        std::vector<float> patch(static_cast<size_t>(patch_elems));
        for (int t = t0; t < t1; ++t) {
            int py = 0, px = 0;
            vision_patch_pos(t, gx, py, px);
            for (int ch = 0; ch < 3; ++ch) {
                for (int dy = 0; dy < P; ++dy) {
                    for (int dx = 0; dx < P; ++dx) {
                        const int iy = py * P + dy;
                        const int ix = px * P + dx;
                        patch[(ch * P + dy) * P + dx] = norm_rgb[(static_cast<size_t>(iy) * rw + ix) * 3 + ch];
                    }
                }
            }
            int x0, x1, y0, y1;
            float fx, fy;
            vision_axis_taps(gx, px, x0, x1, fx);
            vision_axis_taps(gy, py, y0, y1, fy);

            float* xt = out_x.data() + static_cast<size_t>(t) * E;
            const bool have_wsum = (patch_w_sum_.size() == static_cast<size_t>(E) * static_cast<size_t>(patch_elems));
            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w01 = fx * (1.0f - fy);
            const float w10 = (1.0f - fx) * fy;
            const float w11 = fx * fy;
            const size_t p00_off = (static_cast<size_t>(y0) * 48 + x0) * E;
            const size_t p01_off = (static_cast<size_t>(y0) * 48 + x1) * E;
            const size_t p10_off = (static_cast<size_t>(y1) * 48 + x0) * E;
            const size_t p11_off = (static_cast<size_t>(y1) * 48 + x1) * E;
            for (int e = 0; e < E; ++e) {
                const size_t base_e = static_cast<size_t>(e) * patch_elems;
                float acc = pb[e];
                if (have_wsum) {
                    acc += dot_f32_simd(patch_w_sum_.data() + base_e, patch.data(), patch_elems);
                } else if (w0_f && w1_f) {
                    acc += dot_f32_simd(w0_f + base_e, patch.data(), patch_elems)
                         + dot_f32_simd(w1_f + base_e, patch.data(), patch_elems);
                } else {
                    for (int k = 0; k < patch_elems; ++k) {
                        float wk = w0_f ? w0_f[base_e + k] : (w0_b ? bf16_to_f32(w0_b[base_e + k]) : f16_to_f32(w0_h[base_e + k]));
                        if (pe1) {
                            wk += w1_f ? w1_f[base_e + k] : (w1_b ? bf16_to_f32(w1_b[base_e + k]) : f16_to_f32(w1_h[base_e + k]));
                        }
                        acc += wk * patch[static_cast<size_t>(k)];
                    }
                }
                const float pe = pos_f
                    ? (pos_f[p00_off + e] * w00 + pos_f[p01_off + e] * w01 + pos_f[p10_off + e] * w10 + pos_f[p11_off + e] * w11)
                    : (bf16_to_f32(pos_b[p00_off + e]) * w00 + bf16_to_f32(pos_b[p01_off + e]) * w01
                     + bf16_to_f32(pos_b[p10_off + e]) * w10 + bf16_to_f32(pos_b[p11_off + e]) * w11);
                xt[e] = acc + pe;
            }
        }
    });

    // Precompute 2D RoPE table: [Np, 36, 2]
    out_rope.resize(static_cast<size_t>(Np) * 36 * 2);
    const float ts = std::pow(10000.0f, -2.0f / 36.0f);
    for (int t = 0; t < Np; ++t) {
        int py = 0, px = 0;
        vision_patch_pos(t, gx, py, px);
        float th = static_cast<float>(py);
        for (int j = 0; j < 36; ++j) {
            if (j == 18) th = static_cast<float>(px);
            out_rope[(static_cast<size_t>(t) * 36 + j) * 2 + 0] = std::cos(th);
            out_rope[(static_cast<size_t>(t) * 36 + j) * 2 + 1] = std::sin(th);
            th *= ts;
        }
    }
    return true;
}

bool VisionEncoder::prepare_patches_pair(
    const RgbImage& img_a,
    const RgbImage& img_b,
    int max_pixels,
    std::vector<float>& out_x,
    std::vector<float>& out_rope,
    int& out_gx,
    int& out_gy,
    std::string& err) const
{
    if (!loaded_) { err = "vision: encoder not loaded"; return false; }
    if (img_a.width <= 0 || img_a.height <= 0 || img_b.width <= 0 || img_b.height <= 0) {
        err = "vision: invalid RGB video pair";
        return false;
    }

    const int P = cfg_.patch_size;
    const int M = cfg_.merge_size;
    const int factor = P * M;
    int rw = 0, rh = 0;
    vision_smart_resize_dims(img_a.width, img_a.height, factor, factor * factor, max_pixels, rw, rh);

    auto resize_norm = [&](const RgbImage& img, std::vector<float>& dst) {
        dst.resize(static_cast<size_t>(rh) * static_cast<size_t>(rw) * 3u);
        for (int y = 0; y < rh; ++y) {
            const float fy = (rh > 1) ? (static_cast<float>(y) * (img.height - 1) / (rh - 1)) : 0.0f;
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, img.height - 1);
            const int y1 = std::clamp(y0 + 1, 0, img.height - 1);
            const float dy = fy - y0;
            for (int x = 0; x < rw; ++x) {
                const float fx = (rw > 1) ? (static_cast<float>(x) * (img.width - 1) / (rw - 1)) : 0.0f;
                const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, img.width - 1);
                const int x1 = std::clamp(x0 + 1, 0, img.width - 1);
                const float dx = fx - x0;
                for (int ch = 0; ch < 3; ++ch) {
                    const float p00 = img.rgb[(static_cast<size_t>(y0) * img.width + x0) * 3 + ch];
                    const float p01 = img.rgb[(static_cast<size_t>(y0) * img.width + x1) * 3 + ch];
                    const float p10 = img.rgb[(static_cast<size_t>(y1) * img.width + x0) * 3 + ch];
                    const float p11 = img.rgb[(static_cast<size_t>(y1) * img.width + x1) * 3 + ch];
                    const float v = ((p00 * (1 - dx) + p01 * dx) * (1 - dy) + (p10 * (1 - dx) + p11 * dx) * dy) / 255.0f;
                    dst[(static_cast<size_t>(y) * rw + x) * 3 + ch] = (v - cfg_.mean[ch]) / cfg_.std_dev[ch];
                }
            }
        }
    };

    std::vector<float> norm_a, norm_b;
    resize_norm(img_a, norm_a);
    resize_norm(img_b, norm_b);

    const int gx = rw / P;
    const int gy = rh / P;
    const int Np = gx * gy;
    const int E = cfg_.embd;
    out_gx = gx;
    out_gy = gy;

    const auto* peb = find_tensor("v.patch_embd.bias");
    const auto* pos = find_tensor("v.position_embd.weight");
    if (!peb || !pos) { err = "vision: missing patch/position tensors"; return false; }
    const auto* pb = reinterpret_cast<const float*>(peb->data);
    const auto* pos_f = (pos->type == 0) ? reinterpret_cast<const float*>(pos->data) : nullptr;
    const auto* pos_b = (pos->type == 30) ? reinterpret_cast<const uint16_t*>(pos->data) : nullptr;

    out_x.assign(static_cast<size_t>(Np) * E, 0.0f);
    const int patch_elems = 3 * P * P;
    const bool have_w01 = (patch_w0_.size() == static_cast<size_t>(E) * static_cast<size_t>(patch_elems) &&
                           patch_w1_.size() == static_cast<size_t>(E) * static_cast<size_t>(patch_elems));

    vis_parallel(Np, n_threads_, [&](int t0, int t1) {
        std::vector<float> pa(static_cast<size_t>(patch_elems));
        std::vector<float> pb_v(static_cast<size_t>(patch_elems));
        for (int t = t0; t < t1; ++t) {
            int py = 0, px = 0;
            vision_patch_pos(t, gx, py, px);
            for (int ch = 0; ch < 3; ++ch) {
                for (int dy = 0; dy < P; ++dy) {
                    for (int dx = 0; dx < P; ++dx) {
                        const size_t src_i = (static_cast<size_t>(py * P + dy) * rw + (px * P + dx)) * 3 + ch;
                        const size_t dst_i = static_cast<size_t>((ch * P + dy) * P + dx);
                        pa[dst_i]   = norm_a[src_i];
                        pb_v[dst_i] = norm_b[src_i];
                    }
                }
            }
            int x0, x1, y0, y1;
            float fx, fy;
            vision_axis_taps(gx, px, x0, x1, fx);
            vision_axis_taps(gy, py, y0, y1, fy);
            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w01 = fx * (1.0f - fy);
            const float w10 = (1.0f - fx) * fy;
            const float w11 = fx * fy;
            const size_t p00_off = (static_cast<size_t>(y0) * 48 + x0) * E;
            const size_t p01_off = (static_cast<size_t>(y0) * 48 + x1) * E;
            const size_t p10_off = (static_cast<size_t>(y1) * 48 + x0) * E;
            const size_t p11_off = (static_cast<size_t>(y1) * 48 + x1) * E;
            float* xt = out_x.data() + static_cast<size_t>(t) * E;
            for (int e = 0; e < E; ++e) {
                const size_t base_e = static_cast<size_t>(e) * patch_elems;
                float acc = pb[e];
                if (have_w01) {
                    acc += dot_f32_simd(patch_w0_.data() + base_e, pa.data(), patch_elems)
                         + dot_f32_simd(patch_w1_.data() + base_e, pb_v.data(), patch_elems);
                }
                const float pe = pos_f
                    ? (pos_f[p00_off + e] * w00 + pos_f[p01_off + e] * w01 + pos_f[p10_off + e] * w10 + pos_f[p11_off + e] * w11)
                    : (bf16_to_f32(pos_b[p00_off + e]) * w00 + bf16_to_f32(pos_b[p01_off + e]) * w01
                     + bf16_to_f32(pos_b[p10_off + e]) * w10 + bf16_to_f32(pos_b[p11_off + e]) * w11);
                xt[e] = acc + pe;
            }
        }
    });

    out_rope.resize(static_cast<size_t>(Np) * 36 * 2);
    const float ts = std::pow(10000.0f, -2.0f / 36.0f);
    for (int t = 0; t < Np; ++t) {
        int py = 0, px = 0;
        vision_patch_pos(t, gx, py, px);
        float th = static_cast<float>(py);
        for (int j = 0; j < 36; ++j) {
            if (j == 18) th = static_cast<float>(px);
            out_rope[(static_cast<size_t>(t) * 36 + j) * 2 + 0] = std::cos(th);
            out_rope[(static_cast<size_t>(t) * 36 + j) * 2 + 1] = std::sin(th);
            th *= ts;
        }
    }
    return true;
}

bool VisionEncoder::encode_rgb_pair(const RgbImage& img_a, const RgbImage& img_b, EncodedImage& out, std::string& err, int max_pixels) const {
    // Fallback CPU path (Metal GPU uses encode_vision_pair_gpu directly)
    return encode_rgb(img_b, out, err, max_pixels);
}

bool VisionEncoder::encode_rgb(const RgbImage& img, EncodedImage& out, std::string& err, int max_pixels) const {
    std::vector<float> x;
    std::vector<float> rope;
    int gx = 0, gy = 0;
    if (!prepare_patches(img, max_pixels, x, rope, gx, gy, err)) return false;

    const int M = cfg_.merge_size;
    const int Np = gx * gy;
    const int E = cfg_.embd;
    const int H = cfg_.heads;
    const int D = E / H; // 72

    // 2. 27 ViT Transformer layers
    std::vector<float> ln_buf(static_cast<size_t>(Np) * E);
    std::vector<float> qkv(static_cast<size_t>(Np) * 3 * E);
    std::vector<float> Q(static_cast<size_t>(Np) * E);
    std::vector<float> K(static_cast<size_t>(Np) * E);
    std::vector<float> V(static_cast<size_t>(Np) * E);
    std::vector<float> attn_out(static_cast<size_t>(Np) * E);
    std::vector<float> ffn_mid(static_cast<size_t>(Np) * cfg_.ffn);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    for (int l = 0; l < cfg_.layers; ++l) {
        const std::string pfx = "v.blk." + std::to_string(l) + ".";
        const auto* ln1w = find_tensor(pfx + "ln1.weight");
        const auto* ln1b = find_tensor(pfx + "ln1.bias");
        const auto* qkvw = find_tensor(pfx + "attn_qkv.weight");
        const auto* qkvb = find_tensor(pfx + "attn_qkv.bias");
        const auto* aow  = find_tensor(pfx + "attn_out.weight");
        const auto* aob  = find_tensor(pfx + "attn_out.bias");
        const auto* ln2w = find_tensor(pfx + "ln2.weight");
        const auto* ln2b = find_tensor(pfx + "ln2.bias");
        const auto* fuw  = find_tensor(pfx + "ffn_up.weight");
        const auto* fub  = find_tensor(pfx + "ffn_up.bias");
        const auto* fdw  = find_tensor(pfx + "ffn_down.weight");
        const auto* fdb  = find_tensor(pfx + "ffn_down.bias");
        if (!ln1w || !qkvw || !aow || !ln2w || !fuw || !fdw) {
            err = "vision: missing block tensor at layer " + std::to_string(l);
            return false;
        }

        layer_norm_rows(x.data(), reinterpret_cast<const float*>(ln1w->data),
                        reinterpret_cast<const float*>(ln1b->data), ln_buf.data(), Np, E, cfg_.eps);

        bf16_linear_bias(ln_buf.data(), Np, E, reinterpret_cast<const uint16_t*>(qkvw->data),
                         reinterpret_cast<const float*>(qkvb->data), qkv.data(), 3 * E, n_threads_);

        // Split Q, K, V and apply 2D RoPE to Q and K
        for (int t = 0; t < Np; ++t) {
            const float* rt = qkv.data() + static_cast<size_t>(t) * 3 * E;
            const float* rp = rope.data() + static_cast<size_t>(t) * 36 * 2;
            for (int h = 0; h < H; ++h) {
                float* qh = Q.data() + static_cast<size_t>(t) * E + h * D;
                float* kh = K.data() + static_cast<size_t>(t) * E + h * D;
                float* vh = V.data() + static_cast<size_t>(t) * E + h * D;
                for (int j = 0; j < 36; ++j) {
                    const float c = rp[j * 2 + 0], s = rp[j * 2 + 1];
                    const float qa = rt[h * D + j], qb = rt[h * D + j + 36];
                    qh[j] = qa * c - qb * s;
                    qh[j + 36] = qa * s + qb * c;
                    const float ka = rt[E + h * D + j], kb = rt[E + h * D + j + 36];
                    kh[j] = ka * c - kb * s;
                    kh[j + 36] = ka * s + kb * c;
                }
                std::memcpy(vh, rt + 2 * E + h * D, static_cast<size_t>(D) * sizeof(float));
            }
        }

        // Bidirectional multi-head self-attention (parallel over Np * H)
        vis_parallel(Np * H, n_threads_, [&](int idx0, int idx1) {
            for (int idx = idx0; idx < idx1; ++idx) {
                const int t = idx / H;
                const int h = idx % H;
                const float* qh = Q.data() + static_cast<size_t>(t) * E + h * D;
                float* oh = attn_out.data() + static_cast<size_t>(t) * E + h * D;
                float acc[72] = {};
                float m = -std::numeric_limits<float>::infinity();
                float lsum = 0.0f;
                for (int s = 0; s < Np; ++s) {
                    const float* ks = K.data() + static_cast<size_t>(s) * E + h * D;
                    const float* vs = V.data() + static_cast<size_t>(s) * E + h * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qh[d] * ks[d];
                    const float sc = dot * attn_scale;
                    const float m_new = std::max(m, sc);
                    const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - m_new);
                    const float w = std::exp(sc - m_new);
                    lsum = lsum * alpha + w;
                    for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + w * vs[d];
                    m = m_new;
                }
                const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
                for (int d = 0; d < D; ++d) oh[d] = acc[d] * inv_l;
            }
        });

        bf16_linear_bias(attn_out.data(), Np, E, reinterpret_cast<const uint16_t*>(aow->data),
                         reinterpret_cast<const float*>(aob->data), x.data(), E, n_threads_, true, false);

        layer_norm_rows(x.data(), reinterpret_cast<const float*>(ln2w->data),
                        reinterpret_cast<const float*>(ln2b->data), ln_buf.data(), Np, E, cfg_.eps);

        bf16_linear_bias(ln_buf.data(), Np, E, reinterpret_cast<const uint16_t*>(fuw->data),
                         reinterpret_cast<const float*>(fub->data), ffn_mid.data(), cfg_.ffn, n_threads_, false, true);

        bf16_linear_bias(ffn_mid.data(), Np, cfg_.ffn, reinterpret_cast<const uint16_t*>(fdw->data),
                         reinterpret_cast<const float*>(fdb->data), x.data(), E, n_threads_, true, false);
    }

    // 3. Final post_ln + 2x2 Spatial Merger MLP (4608 -> 4608 GELU -> 2048)
    const auto* plnw = find_tensor("v.post_ln.weight");
    const auto* plnb = find_tensor("v.post_ln.bias");
    const auto* mm0w = find_tensor("mm.0.weight");
    const auto* mm0b = find_tensor("mm.0.bias");
    const auto* mm2w = find_tensor("mm.2.weight");
    const auto* mm2b = find_tensor("mm.2.bias");
    if (!plnw || !mm0w || !mm2w) { err = "vision: missing merger tensors"; return false; }

    layer_norm_rows(x.data(), reinterpret_cast<const float*>(plnw->data),
                    reinterpret_cast<const float*>(plnb->data), ln_buf.data(), Np, E, cfg_.eps);

    const int n_merged = Np / (M * M);
    const int merge_dim = E * M * M; // 4608
    std::vector<float> mm_mid(static_cast<size_t>(n_merged) * merge_dim);
    bf16_linear_bias(ln_buf.data(), n_merged, merge_dim, reinterpret_cast<const uint16_t*>(mm0w->data),
                     reinterpret_cast<const float*>(mm0b->data), mm_mid.data(), merge_dim, n_threads_, false, true);

    out.grid_w = gx;
    out.grid_h = gy;
    out.merge_w = gx / M;
    out.merge_h = gy / M;
    out.n_tokens = n_merged;
    out.embeddings.resize(static_cast<size_t>(n_merged) * static_cast<size_t>(cfg_.proj_dim));
    bf16_linear_bias(mm_mid.data(), n_merged, merge_dim, reinterpret_cast<const uint16_t*>(mm2w->data),
                     reinterpret_cast<const float*>(mm2b->data), out.embeddings.data(), cfg_.proj_dim, n_threads_, false, false);
    return true;
}

} // namespace obsidian
